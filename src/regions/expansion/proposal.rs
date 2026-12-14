//! Floating-point proposal engine. No enclosure, acceptance decision or
//! certificate may depend on this approximation. Keep this evaluator
//! separate from the outward arithmetic in the rest of the module.
use super::super::{
    calendar,
    compiler::{Op, Program},
    schedule::CertifiedDuration,
    Action, Invalid, Lag, Plan,
    RegionError::Unsupported,
    RegionalModel, Result, Settings, Timeline, Unresolved,
};
use crate::Censor;
use rayon::prelude::*;

mod jets;
mod radau;
mod rk;
use jets::{Layout, Tape};
use rk::Stepper;

/// Approximate conditional log likelihoods for search only.
/// All three tables are in subject order. An unrequested derivative
/// has an empty row for each subject. No entry is a validated bound.
#[derive(Debug, Clone)]
pub struct OdeProposal {
    /// Joint log likelihood of the subject's measurements, at one site.
    pub logs: Vec<f64>,
    /// First derivatives in the original physical coordinates.
    pub gradients: Vec<Vec<f64>>,
    /// Actual second derivatives by upper rows (00, 01, ..., 11, ...).
    /// There is no factor of one half in this table.
    pub hessians: Vec<Vec<f64>>,
    /// Actual attempted steps, including rejections. Identical fixed
    /// calendars can share one integration. An implicit trial
    /// comprises one full step and two half steps.
    pub attempts: usize,
}

/// First-order trial derivatives and the curvature of the response
/// model with predictions linearized at one physical location.
#[derive(Clone, Debug)]
pub struct OdeMetric {
    /// Log likelihood of the complete patient trajectory.
    pub log: f64,
    /// Derivatives in physical parameter coordinates.
    pub gradient: Vec<f64>,
    /// Positive Gauss–Newton matrix by upper rows. This omits terms
    /// involving second derivatives of predictions. It is not a bound.
    pub metric: Vec<f64>,
    /// Attempted steps in the numerical integrator.
    pub attempts: usize,
}

/// One numerical response in signed assay units. Applying a factor
/// t replaces the standardized residual by observed - t * predicted.
/// The optional Gaussian log normalizer is absent for a log CDF.
/// Only use these for proposing a location.
#[derive(Clone, Copy, Debug)]
pub struct OdeTrialReading {
    pub observed: f64,
    pub predicted: f64,
    pub gaussian: Option<f64>,
}
impl OdeTrialReading {
    /// Log score and slope with respect to the response multiplier.
    /// Its second derivative lies in [-predicted²,0] in exact arithmetic.
    pub fn scaled(&self, t: f64) -> (f64, f64) {
        let z = self.observed - t * self.predicted;
        if let Some(c) = self.gaussian {
            (c - 0.5 * z * z, z * self.predicted)
        } else {
            let (f, g, _) = log_phi(z);
            (f, -g * self.predicted)
        }
    }
}

type Trial = (OdeProposal, Vec<Vec<OdeTrialReading>>);
type TrialRow = (Vec<f64>, usize, Vec<OdeTrialReading>);

impl RegionalModel {
    /// Evaluate one **heuristic** trial site at derivative order 0, 1 or 2.
    ///
    /// Forward differentiation of the field propagates sensitivities with
    /// the states on fixed schedules. The adaptive controller is not
    /// differentiated. Local tolerances are 2e-8 relative and at most 1e-10
    /// absolute in the running units of each state and channel. These are not global error guarantees.
    /// Moving lags and discontinuous instructions are unsupported. As with
    /// other numerical sensitivities, derivatives at nonsmooth points can
    /// be unreliable even when the solver succeeds.
    ///
    /// Re-evaluate candidate sites with [Self::ode_values] or
    /// [Self::ode_patch] before making any certified claim.
    pub fn ode_proposal(&self, site: &[f64], order: usize) -> Result<OdeProposal> {
        self.trial_rows::<false>(&self.subjects, site, order)
            .map(|p| p.0)
    }

    /// Retain the intermediate responses at no additional integration
    /// cost, in patient and score order. No readout is an enclosure.
    /// Always score a chosen new location in its physical coordinates.
    pub fn ode_trial_readings(&self, site: &[f64], order: usize) -> Result<Trial> {
        self.trial_rows::<true>(&self.subjects, site, order)
    }

    /// Evaluate only one subject, indexed from zero in Data order.
    /// Returns one row per table with the same heuristic semantics as
    /// [Self::ode_proposal]. Other subjects are neither solved nor scanned.
    pub fn ode_patient_proposal(
        &self,
        patient: usize,
        site: &[f64],
        order: usize,
    ) -> Result<OdeProposal> {
        let subject = self
            .subjects
            .get(patient)
            .ok_or_else(|| Invalid("invalid ODE proposal patient index".into()))?;
        self.trial_rows::<false>(std::slice::from_ref(subject), site, order)
            .map(|p| p.0)
    }

    /// Evaluate one trajectory and the curvature of the observation
    /// loss with respect to the linearized predictions. This has the
    /// same accuracy limits as [Self::ode_patient_proposal]. Useful for
    /// damped Gauss–Newton steps without second-order sensitivities.
    pub fn ode_patient_metric(&self, patient: usize, site: &[f64]) -> Result<OdeMetric> {
        let row = self
            .subjects
            .get(patient)
            .ok_or_else(|| Invalid("invalid ODE metric patient index".into()))?;
        let mut engine = self.trial_engine(std::slice::from_ref(row), site, 1)?;
        let d = site.len();
        let mut scores = TrialScore::new(engine.layout);
        let mut metric = vec![0.; Layout::new(d, 2)?.size - (d + 1)];
        let mut attempts = 0;
        for plan in &row.1 {
            let Plan::Fixed(t) = plan else {
                return Err(Unsupported("moving proposal clock".into()));
            };
            engine.occasion(t, &mut attempts, |action, pred| {
                let curvature = scores.push::<false>(action, pred)?;
                if curvature != 0. {
                    let mut k = 0;
                    for i in 1..=d {
                        let scaled = -curvature * pred[i];
                        for &v in &pred[i..] {
                            metric[k] += scaled * v;
                            k += 1;
                        }
                    }
                }
                Ok(())
            })?;
        }
        let (mut values, attempts, _) = scores.finish(attempts)?;
        if metric.iter().any(|v| !v.is_finite()) {
            return Err(Unresolved("nonfinite ODE proposal metric".into()));
        }
        let log = values.remove(0);
        Ok(OdeMetric {
            log,
            gradient: values,
            metric,
            attempts,
        })
    }

    fn trial_rows<const KEEP: bool>(
        &self,
        subjects: &[(usize, Vec<Plan>)],
        site: &[f64],
        order: usize,
    ) -> Result<Trial> {
        let engine = self.trial_engine(subjects, site, order)?;
        self.collect_trials::<KEEP>(engine, subjects)
    }

    fn trial_engine<'a>(
        &'a self,
        subjects: &[(usize, Vec<Plan>)],
        site: &[f64],
        order: usize,
    ) -> Result<Engine<'a>> {
        if site.len() != self.parameters().len() || site.iter().any(|a| !a.is_finite()) || order > 2
        {
            return Err(Invalid(
                "invalid ODE proposal site or derivative order".into(),
            ));
        }
        let eq = &self.equations;
        if eq.info.analytical.is_some() || !matches!(eq.lag, Lag::Fixed(_)) {
            return Err(Unsupported(
                "ODE proposals require fixed ODE schedules".into(),
            ));
        }
        let layout = Layout::new(site.len(), order)?;
        // The structural affine test selects linear collocation.
        // This time-dependent coefficient tape is never used in the proof.
        let affine = self.trial_affine.get_or_init(|| {
            (1..=radau::MAX_STATES)
                .contains(&eq.info.state_len)
                .then(|| super::linear::affine_field(&eq.rhs))
                .flatten()
        });
        Engine::new(self, subjects, site, layout, affine.as_ref())
    }

    fn collect_trials<const KEEP: bool>(
        &self,
        mut engine: Engine<'_>,
        subjects: &[(usize, Vec<Plan>)],
    ) -> Result<Trial> {
        let layout = engine.layout;
        // The single-patient API uses a borrowed slice. Never reuse
        // full-cohort indices with a different slice or patient order.
        let groups = self
            .calendars
            .as_ref()
            .filter(|_| std::ptr::eq(subjects, &self.subjects[..]));
        let rows = if let Some(groups) = groups {
            groups.evaluate(
                None,
                engine,
                |w, i, raw| w.patient::<KEEP>(&subjects[i].1, raw),
                |i, raw| TrialScore::replay::<KEEP>(layout, &subjects[i].1, raw),
            )?
        } else if subjects.len() == 1 || rayon::current_num_threads() == 1 {
            subjects
                .iter()
                .map(|(_, p)| engine.patient::<KEEP>(p, None))
                .collect::<Result<Vec<_>>>()?
        } else {
            // Independent, reusable scratch per worker. Preserve input order.
            subjects
                .par_iter()
                .map_init(|| engine.clone(), |w, (_, p)| w.patient::<KEEP>(p, None))
                .collect::<Result<Vec<_>>>()?
        };
        let mut out = OdeProposal {
            logs: Vec::with_capacity(rows.len()),
            gradients: Vec::with_capacity(rows.len()),
            hessians: Vec::with_capacity(rows.len()),
            attempts: 0,
        };
        let mut data = if KEEP {
            Vec::with_capacity(rows.len())
        } else {
            vec![]
        };
        for (row, attempts, readings) in rows {
            if KEEP {
                data.push(readings);
            }
            out.logs.push(row[0]);
            out.gradients.push(row[1..1 + layout.d].to_vec());
            out.hessians.push(row[1 + layout.d..].to_vec());
            out.attempts = out
                .attempts
                .checked_add(attempts)
                .ok_or_else(|| Unresolved("ODE trial step count overflow".into()))?;
        }
        Ok((out, data))
    }
}

#[derive(Clone)]
enum Solver<'a> {
    General {
        field: Tape<'a>,
        stepper: Stepper<'a>,
    },
    Implicit(radau::Family<'a>),
}

#[derive(Clone)]
struct Engine<'a> {
    layout: Layout,
    init: Tape<'a>,
    outputs: Tape<'a>,
    availability: Option<Tape<'a>>,
    solver: Solver<'a>,
    state: Vec<f64>,
    zero: Vec<f64>,
    limit: usize,
}

impl<'a> Engine<'a> {
    fn new(
        model: &'a RegionalModel,
        subjects: &[(usize, Vec<Plan>)],
        site: &[f64],
        layout: Layout,
        affine: Option<&'a Program>,
    ) -> Result<Self> {
        let eq = &model.equations;
        let n = eq
            .info
            .state_len
            .checked_mul(layout.size)
            .ok_or_else(|| Invalid("too many ODE proposal channels".into()))?;
        let varying = subjects.iter().flat_map(|(_, plans)| plans).any(|p| {
            let Plan::Fixed(t) = p else { return true };
            t.actions.iter().any(|a| {
                matches!(a, Action::Advance(at, _) if
                at.covariates.iter().any(|&(_, b)| b != super::I::ZERO))
            })
        });
        let map = |p| Tape::new(p, site, layout, None, varying);
        Ok(Self {
            layout,
            init: map(&eq.init)?,
            outputs: map(&eq.outputs)?,
            availability: eq.bioavailability.as_ref().map(map).transpose()?,
            solver: if let Some(p) = affine {
                let mut tape = map(p)?;
                tape.sparsify(p);
                Solver::Implicit(radau::Family::new(tape, layout, eq.info.state_len, p))
            } else {
                Solver::General {
                    field: Tape::new(&eq.rhs, site, layout, Some(&eq.init), varying)?,
                    stepper: Stepper::new(
                        n,
                        layout.size,
                        radau::Nonlinear::new(&eq.rhs, site, layout, varying),
                    ),
                }
            },
            state: vec![0.; n],
            zero: vec![0.; n],
            limit: model.config.max_attempts,
        })
    }

    fn patient<const KEEP: bool>(
        &mut self,
        plans: &[Plan],
        mut raw: Option<&mut Vec<f64>>,
    ) -> Result<TrialRow> {
        let mut scores = TrialScore::new(self.layout);
        let mut attempts = 0;
        for plan in plans {
            let Plan::Fixed(t) = plan else {
                return Err(Unsupported("moving proposal clock".into()));
            };
            self.occasion(t, &mut attempts, |action, pred| {
                scores.push::<KEEP>(action, pred)?;
                if let Some(out) = &mut raw {
                    out.extend_from_slice(pred);
                }
                Ok(())
            })?;
        }
        scores.finish(attempts)
    }

    fn occasion(
        &mut self,
        t: &Timeline,
        attempts: &mut usize,
        mut observe: impl FnMut(&Action, &[f64]) -> Result<()>,
    ) -> Result<()> {
        if !t.lag_clocks.is_empty() {
            return Err(Unsupported("moving proposal clock".into()));
        }
        // Keep the full calendar when constructing interpolation pieces:
        // a future knot can influence a previous measurement. Once those
        // pieces are frozen, actions strictly after the last score cannot
        // affect a causal trajectory or any of its parameter derivatives.
        let Some(last) = t
            .actions
            .iter()
            .rposition(|e| matches!(e, Action::Score { .. }))
        else {
            return Ok(());
        };
        self.init.at(&t.initial, &self.zero)?;
        self.init.read_all(&mut self.state);
        match &mut self.solver {
            Solver::General { field, stepper } => {
                field.reset();
                stepper.reset(&self.state);
            }
            Solver::Implicit(family) => family.reset(&self.state),
        }
        let stride = self.layout.size;
        for event in &t.actions[..=last] {
            match event {
                Action::Bolus {
                    state,
                    input,
                    amount,
                    at,
                } => {
                    if *amount != 0. {
                        if let Solver::General { field, .. } = &mut self.solver {
                            field.jump(*state);
                        }
                    }
                    let x = &mut self.state[state * stride..(state + 1) * stride];
                    if let Some(fa) = &mut self.availability {
                        fa.at(at, &self.zero)?;
                        for (v, &a) in x.iter_mut().zip(fa.read(*input)) {
                            *v += amount * a;
                        }
                    } else {
                        x[0] += amount;
                    }
                    if x.iter().any(|v| !v.is_finite()) {
                        return Err(Unresolved("ODE proposal bolus".into()));
                    }
                }
                Action::Advance(at, to) => {
                    let from = at.time.range().midpoint();
                    let duration = match at.scalar_duration {
                        None => to.range().midpoint() - from,
                        Some(CertifiedDuration::Fixed(h)) => h.midpoint(),
                        _ => return Err(Unsupported("moving proposal duration".into())),
                    };
                    match &mut self.solver {
                        Solver::Implicit(implicit) => {
                            implicit.advance(&mut self.state, at, duration, attempts, self.limit)?
                        }
                        Solver::General { field, stepper } => stepper.advance(
                            field,
                            &mut self.state,
                            at,
                            duration,
                            attempts,
                            self.limit,
                        )?,
                    }
                }
                Action::Analytical(..) => return Err(Unsupported("analytical proposal".into())),
                Action::Score { at, output, .. } => {
                    self.outputs.at(at, &self.state)?;
                    observe(event, self.outputs.read(*output))?;
                }
            }
        }
        Ok(())
    }
}

struct TrialScore {
    layout: Layout,
    total: Vec<f64>,
    readings: Vec<OdeTrialReading>,
}

impl TrialScore {
    fn new(layout: Layout) -> Self {
        Self {
            layout,
            total: vec![0.; layout.size],
            readings: Vec::new(),
        }
    }

    fn push<const KEEP: bool>(&mut self, action: &Action, pred: &[f64]) -> Result<f64> {
        let Action::Score {
            y,
            inv_sd,
            log_sd,
            censor,
            ..
        } = action
        else {
            return Err(Invalid("expected an ODE proposal observation".into()));
        };
        let sign = if *censor == Censor::ALOQ { -1. } else { 1. };
        let inv = sign * inv_sd.midpoint();
        let z = (y - pred[0]) * inv;
        if !z.is_finite() {
            return Err(Unresolved("invalid ODE proposal residual".into()));
        }
        let (value, g, h) = match (*censor, *log_sd) {
            (Censor::None, Some(ld)) => (-0.5 * z * z - LOG_NORMALIZER - ld.midpoint(), -z, -1.),
            (Censor::BLOQ | Censor::ALOQ, None) => log_phi(z),
            _ => return Err(Invalid("inconsistent ODE proposal observation".into())),
        };
        if KEEP {
            self.readings.push(OdeTrialReading {
                observed: y * inv,
                predicted: pred[0] * inv,
                gaussian: log_sd.map(|ld| -LOG_NORMALIZER - ld.midpoint()),
            });
        }
        self.layout
            .accumulate(&mut self.total, pred, value, -inv * g, inv * inv * h);
        Ok(inv * inv * h)
    }

    fn finish(self, attempts: usize) -> Result<TrialRow> {
        if self.total.iter().all(|z| z.is_finite()) {
            Ok((self.total, attempts, self.readings))
        } else {
            Err(Unresolved("nonfinite ODE proposal score".into()))
        }
    }

    fn replay<const KEEP: bool>(layout: Layout, plans: &[Plan], raw: &[f64]) -> Result<TrialRow> {
        let mut scores = Self::new(layout);
        calendar::replay(plans, raw.chunks(layout.size), |_, action, pred| {
            if pred.len() != layout.size {
                return Err(Invalid("incomplete ODE proposal channels".into()));
            }
            scores.push::<KEEP>(action, pred).map(|_| ())
        })?;
        scores.finish(0)
    }
}

const LOG_NORMALIZER: f64 = 0.918_938_533_204_672_7;

// log Φ(z), λ(z)=φ(z)/Φ(z), and −λ(z)(z+λ(z)). In the negative
// tail use Laplace's continued fraction for λ(−x)−x directly. This
// avoids both CDF underflow and cancellation in the second derivative.
fn log_phi(z: f64) -> (f64, f64, f64) {
    use statrs::function::erf::erfc;
    let pdf = -0.5 * z * z - LOG_NORMALIZER;
    if z < -8. {
        let mut tail = 0.;
        for k in (1..=32).rev() {
            tail = k as f64 / (tail - z);
        }
        let lambda = tail - z;
        return (pdf - lambda.ln(), lambda, -lambda * tail);
    }
    let small_tail = 0.5 * erfc(z.abs() * std::f64::consts::FRAC_1_SQRT_2);
    let log = if z < 0. {
        small_tail.ln()
    } else {
        (-small_tail).ln_1p()
    };
    let lambda = (pdf - log).exp();
    (log, lambda, -lambda * (z + lambda))
}
