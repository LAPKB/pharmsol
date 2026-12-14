//! Regional enclosures for deterministic DSL models with fixed assay errors.
mod affine;
mod calendar;
pub use calendar::{OdeDesignReading, OdeRepeatedDesign};
mod compartments;
mod compiler;
mod expansion;
pub use expansion::{
    AffineReadout, GaussianBand, GaussianPatch, OdeBands, OdeCircuit, OdeExpansion, OdeLogContact,
    OdeMetric, OdeObservation, OdePatch, OdeProjection, OdeProposal, OdeResponsePair,
    OdeResponseUpper, OdeScale, OdeScaling, OdeScore, OdeTrace, OdeTrialReading,
};
pub use expansion::{OdeAffineResidual, OdeContractedPatch, OdePatchControl};
pub use expansion::{OdeImpulseCone, OdeImpulseInput, OdeImpulseReading, OdePulseShape};
mod interval;
mod ode;
mod residual;
mod response;
mod schedule;
pub use response::{Jet, ResponseRow, Responses};
mod series;
pub use interval::{rounding_supported, Interval};
pub use ode::Integration;

/// For every common normalized displacement u in [-1,1]^d, a whole
/// subject's log likelihood differs from center + slopes dot u by at
/// most error. The same u must be used for every subject in one cell.
#[derive(Clone, Debug, PartialEq)]
pub struct LogPlane {
    pub center: f64,
    pub slopes: Vec<f64>,
    pub error: f64,
    /// Independent upper limit from residual ranges and a common-parameter
    /// tangent over the entire trajectory. This can tighten the log plane.
    pub upper: f64,
    /// A second upper plane from a residual tangent. When present,
    /// log k_i(u) <= intercept + slopes dot u on the entire box.
    pub tangent: Option<LogTangent>,
    /// A suggested common displacement. Its quality is never assumed.
    pub proposal: Option<Vec<f64>>,
}

/// A one-sided bound on a trajectory log likelihood.
#[derive(Clone, Debug, PartialEq)]
pub struct LogTangent {
    pub intercept: f64,
    pub slopes: Vec<f64>,
}

/// A rejection is explicit. Callers must never treat an unresolved cell
/// as having zero likelihood or omit it from a global upper bound.
#[derive(Debug, thiserror::Error)]
pub enum RegionError {
    #[error("unsupported validated model ({0})")]
    Unsupported(String),
    #[error("invalid regional simulation input ({0})")]
    Invalid(String),
    #[error("unresolved enclosure ({0})")]
    Unresolved(String),
}

type Result<T> = std::result::Result<T, RegionError>;

use crate::{AssayErrorModels, Censor, Data, Occasion};
use affine::A;
use compiler::{Equations, Lag};
use interval::Interval as I;
use ode::Segment;
use rayon::prelude::*;
use schedule::{Action, FrozenAssays, Settings, Timeline};
use series::Inputs;
use RegionError::{Invalid, Unresolved};

/// A fixed statistical model and a fixed ordered cohort. A single compiled
/// source is used for both singleton evaluations and regional enclosures.
pub struct RegionalModel {
    input_hash: [u8; 32],
    equations: Equations,
    scalar_map: Option<expansion::ScalarMap>,
    affine_plan: Option<expansion::AffinePlan>,
    // A structural test on this immutable field only. Keep both hits and misses.
    trial_affine: std::sync::OnceLock<Option<compiler::Program>>,
    // Use the zero-based cohort index in diagnostics, never the patient ID.
    subjects: Vec<(usize, Vec<Plan>)>,
    calendars: Option<calendar::Calendars>,
    errors: FrozenAssays,
    normalizer: I,
    config: Integration,
    patch_control: Option<OdePatchControl>,
}

enum Plan {
    Fixed(Timeline),
    Moving(Box<Occasion>),
}

/// Work and enclosures for one parameter box.
#[derive(Debug, PartialEq)]
pub struct Enclosure {
    /// One plane per patient in Data iteration order.
    pub patients: Vec<LogPlane>,
    /// All attempted time steps, including rejected trials.
    pub attempts: usize,
}

impl RegionError {
    /// Adding context must never make a hard failure eligible for retry.
    fn at(self, patient: usize, occasion: usize) -> Self {
        let detail = |why: String| format!("patient {patient}, occasion {occasion} ({why})");
        match self {
            Invalid(s) => Invalid(detail(s)),
            Self::Unsupported(s) => Self::Unsupported(detail(s)),
            Unresolved(s) => Unresolved(detail(s)),
        }
    }
}

fn check_arithmetic() -> Result<()> {
    // Invalid arithmetic on any worker is different from a valid
    // integration that merely failed to meet a tighter tolerance.
    let supported = rounding_supported();
    #[cfg(test)]
    let supported = supported && !test_environment::REJECT.with(std::cell::Cell::get);
    if !supported {
        return Err(Invalid(
            "requires normal IEEE rounding, subnormals and thread-safe MPFR".into(),
        ));
    }
    Ok(())
}

impl RegionalModel {
    /// Compile supported smooth ODEs or built-in analytical structures
    /// from the ordinary pharmsol DSL.
    /// No handwritten sensitivity, parameter bound function or JIT is needed.
    pub fn new(
        source: &str,
        data: &Data,
        errors: &AssayErrorModels,
        config: Integration,
    ) -> Result<Self> {
        config.validate()?;
        check_arithmetic()?;
        if data.is_empty() {
            return Err(Invalid("empty cohort".into()));
        }
        let equations = Equations::compile(source)?;
        for (label, e) in errors.iter() {
            if e.optimize() {
                return Err(Invalid("only fixed assay factors are supported".into()));
            }
            if !equations
                .info
                .outputs
                .iter()
                .any(|o| o.name == label.as_str())
            {
                return Err(Invalid(format!("unresolved assay label {label}")));
            }
        }
        // Hash inputs before replacing assays with their prepared representation.
        // Data and assays serialize in subject / event order and sorted map order.
        // Use fixed-width binary encoding so even a non-finite value on an
        // ignored output is distinct from a missing observation. No encoded
        // data is retained. Never decode external bincode in this path.
        use sha2::{Digest, Sha256};
        let mut inputs = Sha256::new();
        inputs.update(b"pharmsol.regions.inputs.v1\0");
        bincode::serialize_into(&mut inputs, &(source, data, errors))
            .map_err(|_| Invalid("cannot fingerprint regional inputs".into()))?;
        let input_hash = inputs.finalize().into();
        let mut errors = FrozenAssays::new(errors);
        let subjects = data
            .iter()
            .enumerate()
            .map(|(index, s)| {
                for (j, occ) in s.occasions().iter().enumerate() {
                    schedule::check_infusions(occ)
                        .map_err(|why| Invalid(format!("patient {index}, occasion {j} ({why})")))?;
                }
                let timelines = s
                    .occasions()
                    .iter()
                    .map(|occ| match &equations.lag {
                        Lag::Fixed(_) => {
                            Timeline::prepare(&equations.info, &equations.lag, &[], occ, &errors)
                                .map(Plan::Fixed)
                        }
                        Lag::Dynamic(_) => {
                            errors.prepare_moving(occ);
                            Ok(Plan::Moving(Box::new(occ.clone())))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((index, timelines))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            input_hash,
            trial_affine: Default::default(),
            affine_plan: expansion::AffinePlan::compile(&equations, &subjects, &errors),
            scalar_map: expansion::ScalarMap::compile(&equations.rhs),
            calendars: calendar::Calendars::compile(&equations, &subjects)
                .map(|c| c.with_sources(data)),
            equations,
            subjects,
            errors,
            normalizer: I::point(0.5) * (I::point(2.) * I::pi()).ln(),
            config,
            patch_control: None,
        })
    }
    /// Names in required support-point order.
    pub fn parameters(&self) -> &[String] {
        &self.equations.info.parameters
    }
    /// Number of response channels declared in the model, including
    /// channels with no measurements in this particular dataset.
    pub fn output_count(&self) -> usize {
        self.equations.info.outputs.len()
    }
    pub fn subject_count(&self) -> usize {
        self.subjects.len()
    }

    /// SHA-256 check for accidental changes in private replay inputs.
    ///
    /// Covers the exact model text, serialized ordered data, fixed assay
    /// definitions and integration controls, including optional patch controls.
    /// The caller checks the parameter box separately. This conservatively
    /// distinguishes whitespace or identifier changes. It neither authenticates
    /// the records nor pins the software version. Keep it with the private data.
    pub fn replay_fingerprint(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"pharmsol.regions.replay.v1\0");
        h.update(self.input_hash);
        h.update((self.config.order as u64).to_le_bytes());
        h.update(self.config.remainder_target.to_bits().to_le_bytes());
        h.update((self.config.max_attempts as u64).to_le_bytes());
        if let Some(p) = self.patch_control {
            h.update([1]);
            h.update((p.order as u64).to_le_bytes());
            h.update(p.rate.to_bits().to_le_bytes());
            h.update(p.ceiling.to_bits().to_le_bytes());
        } else {
            h.update([0]);
        }
        h.finalize().into()
    }

    /// Enclose each subject's joint log likelihood on a closed box.
    /// The reference model is the real solution of the declared ODE, using
    /// frozen binary64 inputs and assay SDs. Failures never drop a subject.
    pub fn enclose(&self, bounds: &[(f64, f64)]) -> Result<Enclosure> {
        check_arithmetic()?;
        if bounds.len() != self.parameters().len()
            || bounds
                .iter()
                .any(|&(a, b)| !a.is_finite() || !b.is_finite() || a > b || !(b - a).is_finite())
        {
            return Err(Invalid("parameter box shape or range".into()));
        }
        let params = bounds
            .iter()
            .enumerate()
            .map(|(i, &(l, h))| A::coordinate(l, h, i))
            .collect::<Vec<_>>();
        // Indexed collection keeps the data order. A serial fold also
        // selects the first failed patient deterministically. Each worker
        // can reuse row storage when evaluating a group of subjects.
        let mut attempts = 0;
        let mut patients = Vec::with_capacity(self.subjects.len());
        let push = |(p, work)| {
            patients.push(p);
            attempts += work;
        };
        if self.subjects.len() == 1 || rayon::current_num_threads() == 1 {
            let mut rows = vec![];
            let mut push = push;
            for k in 0..self.subjects.len() {
                push(self.patient(k, &params, &mut rows)?);
            }
        } else {
            let ordered = (0..self.subjects.len())
                .into_par_iter()
                .map_init(Vec::new, |rows, k| self.patient(k, &params, rows))
                .collect::<Vec<_>>();
            let mut push = push;
            for outcome in ordered {
                push(outcome?);
            }
        }
        Ok(Enclosure { patients, attempts })
    }

    /// Independent jobs with an ordered result for every input, including
    /// failures. Uses the caller's Rayon pool, also for the patient jobs.
    /// No solver or population state is shared between these evaluations.
    pub fn enclose_batch(&self, boxes: &[&[(f64, f64)]]) -> Vec<Result<Enclosure>> {
        boxes.par_iter().map(|b| self.enclose(b)).collect()
    }

    fn patient(
        &self,
        k: usize,
        params: &[A],
        rows: &mut Vec<residual::Row>,
    ) -> Result<(LogPlane, usize)> {
        // The FPU mode and the MPFR exponent range are thread-local.
        check_arithmetic()?;
        let (id, occasions) = &self.subjects[k];
        let mut work = 0;
        rows.clear();
        for (j, plan) in occasions.iter().enumerate() {
            let moving;
            let timeline = match plan {
                Plan::Fixed(t) => t,
                Plan::Moving(occ) => {
                    moving = Timeline::prepare(
                        &self.equations.info,
                        &self.equations.lag,
                        params,
                        occ,
                        &self.errors,
                    )
                    .map_err(|e| Unresolved(format!("patient {id}, occasion {j} ({e})")))?;
                    &moving
                }
            };
            self.occasion(timeline, params, rows, &mut work)
                .map_err(|e| Unresolved(format!("patient {id}, occasion {j} ({e})")))?;
        }
        let p = residual::enclose(rows, params.len(), self.normalizer)
            .ok_or_else(|| Unresolved(format!("patient {id} score is too wide")))?;
        Ok((p, work))
    }

    /// Zero-width boxes use exactly the same integration and assay rules.
    pub fn at(&self, point: &[f64]) -> Result<Enclosure> {
        self.enclose(&point.iter().map(|&x| (x, x)).collect::<Vec<_>>())
    }
    fn occasion(
        &self,
        timeline: &Timeline,
        params: &[A],
        rows: &mut Vec<residual::Row>,
        attempts: &mut usize,
    ) -> Result<()> {
        let eq = &self.equations;
        let zero = vec![A::zero(); eq.info.state_len];
        let mut x = eq
            .init
            .evaluate(&zero, &timeline.initial.inputs(params))
            .ok_or_else(|| Unresolved("initial state".into()))?;
        for action in &timeline.actions {
            match action {
                Action::Bolus {
                    state,
                    input,
                    amount,
                    at,
                } => {
                    // Route properties see the delayed time, zero state and
                    // zero infusion rates, just like the normal DSL driver.
                    let delivered = if let Some(fa) = &eq.bioavailability {
                        let f = fa
                            .evaluate(&zero, &at.inputs(params))
                            .ok_or_else(|| Unresolved("bioavailability".into()))?;
                        f[*input].scale(I::point(*amount))
                    } else {
                        A::value(*amount)
                    };
                    x[*state] = x[*state].add(&delivered);
                }
                Action::Analytical(at, from) => {
                    if *attempts >= self.config.max_attempts {
                        return Err(Unresolved("analytical segment budget".into()));
                    }
                    *attempts += 1;
                    let k = eq
                        .info
                        .analytical
                        .ok_or_else(|| Unresolved("analytical structure".into()))?;
                    let p = eq
                        .rhs
                        .evaluate(&x, &at.inputs(params))
                        .ok_or_else(|| Unresolved("structural parameters".into()))?;
                    let rate = at.rates.first().copied().unwrap_or(I::ZERO);
                    compartments::advance(k, &p, &mut x, rate, from, &at.time)?;
                }
                Action::Advance(at, to) => Segment {
                    rhs: &eq.rhs,
                    params,
                    rates: &at.rates,
                    covariates: &at.covariates,
                    config: self.config,
                }
                .advance(&mut x, &at.time, to, attempts)?,
                Action::Score {
                    at,
                    output,
                    y,
                    inv_sd,
                    log_sd,
                    censor,
                } => {
                    // An affine approximation to a positive product can cross
                    // zero even if a direct interval evaluation stays positive.
                    // Retry the same static equation with independent intervals.
                    // No clipping or changes to the law or the event order.
                    let preds = eq
                        .outputs
                        .evaluate(&x, &at.inputs(params))
                        .or_else(|| {
                            let loose = params.iter().map(A::forget).collect::<Vec<_>>();
                            let states = x.iter().map(A::forget).collect::<Vec<_>>();
                            let mut inputs = at.inputs(&loose);
                            inputs.time = inputs.time.forget();
                            eq.outputs.evaluate(&states, &inputs)
                        })
                        .ok_or_else(|| {
                            Unresolved(format!("output near t={}", at.time.range().midpoint()))
                        })?;
                    let z = A::value(*y).sub(&preds[*output]).scale(*inv_sd);
                    if !z.range().is_valid() {
                        return Err(Unresolved(format!(
                            "assay score near t={}",
                            at.time.range().midpoint()
                        )));
                    }
                    rows.push(residual::Row {
                        z: if *censor == Censor::ALOQ {
                            z.scale(-I::ONE)
                        } else {
                            z
                        },
                        log_sd: *log_sd,
                    });
                }
            }
        }
        Ok(())
    }
}
impl Settings {
    fn inputs<'a>(&'a self, parameters: &'a [A]) -> Inputs<'a> {
        Inputs {
            time: self.time.clone(),
            parameters,
            rates: &self.rates,
            covariates: &self.covariates,
        }
    }
}

#[cfg(test)]
mod test_environment {
    use super::*;
    use std::cell::Cell;

    // Model a worker whose MPFR/FPU state fails the C guard. Changing the
    // process floating-point environment in a Rust test would be unsafe.
    std::thread_local!(pub(super) static REJECT: Cell<bool> = const { Cell::new(false) });

    #[test]
    fn arithmetic_failures_are_local_and_never_eligible_for_retry() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let outcomes = pool.broadcast(|ctx| {
            REJECT.with(|flag| flag.set(ctx.index() == 1));
            let result = check_arithmetic().map_err(|e| e.at(1, 0));
            REJECT.with(|flag| flag.set(false));
            result
        });
        assert!(outcomes[0].is_ok());
        assert!(matches!(outcomes[1], Err(Invalid(_))));
        assert!(pool
            .broadcast(|_| check_arithmetic().is_ok())
            .into_iter()
            .all(|ok| ok));
        assert!(matches!(
            Unresolved("step limit".into()).at(0, 0),
            Unresolved(_)
        ));
        assert!(matches!(
            RegionError::Unsupported("model".into()).at(0, 0),
            RegionError::Unsupported(_)
        ));
    }
}
