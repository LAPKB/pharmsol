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
use std::fmt;

mod jets;
mod radau;
mod rk;
use jets::{Kind, Layout, Tape};
use rk::Stepper;

/// Approximate conditional log likelihoods for search only.
/// All three tables are in subject order. An unrequested derivative
/// has an empty row for each subject. No entry is a validated bound.
#[derive(Clone)]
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

impl fmt::Debug for OdeProposal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OdeProposal")
            .field("patients", &self.logs.len())
            .field("attempts", &self.attempts)
            .finish_non_exhaustive()
    }
}

/// First-order trial derivatives and the curvature of the response
/// model with predictions linearized at one physical location.
#[derive(Clone)]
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

impl fmt::Debug for OdeMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OdeMetric")
            .field("parameters", &self.gradient.len())
            .field("attempts", &self.attempts)
            .finish_non_exhaustive()
    }
}

/// One numerical response in signed assay units. Applying a factor
/// t replaces the standardized residual by observed - t * predicted.
/// The optional Gaussian log normalizer is absent for a log CDF.
/// Only use these for proposing a location.
#[derive(Clone, Copy)]
pub struct OdeTrialReading {
    /// Signed observation or censoring threshold divided by its assay SD.
    pub observed: f64,
    /// Model prediction with the same sign and scaling as the observation.
    pub predicted: f64,
    /// Gaussian log normalizer for an uncensored reading.
    pub gaussian: Option<f64>,
}

impl fmt::Debug for OdeTrialReading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OdeTrialReading").finish_non_exhaustive()
    }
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

    /// As [Self::ode_proposal], retaining signed, standardized responses
    /// in patient and score order without any extra integrations.
    /// These readings contain patient data. Debug output omits their values.
    /// Re-evaluate the chosen location in physical coordinates before use.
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
        let mut metric = vec![0.; Layout::new(d, 2)?.size - (d + 1)];
        let (mut values, attempts, _) = engine.patient::<false>(row, |pred, curvature| {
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
        })?;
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
        let mut engine = self.trial_engine(subjects, site, order)?;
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
                |w, i, mut raw| {
                    w.patient::<KEEP>(&subjects[i], |pred, _| {
                        if let Some(out) = &mut raw {
                            out.extend_from_slice(pred);
                        }
                    })
                },
                |i, raw| TrialScore::replay::<KEEP>(layout, &subjects[i].1, raw),
            )?
        } else if subjects.len() == 1 || rayon::current_num_threads() == 1 {
            subjects
                .iter()
                .map(|p| engine.patient::<KEEP>(p, |_, _| {}))
                .collect::<Result<Vec<_>>>()?
        } else {
            // Independent, reusable scratch per worker. Preserve input order.
            subjects
                .par_iter()
                .map_init(|| engine.clone(), |w, p| w.patient::<KEEP>(p, |_, _| {}))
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

    fn trial_engine<'a>(
        &'a self,
        subjects: &[(usize, Vec<Plan>)],
        site: &'a [f64],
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
        let map = |p| Tape::new(p, site, layout, Kind::Values, varying);
        // Share only the index plan. Allow at most 1M doubles of
        // cached output across the pool for this proposal.
        let readouts = if subjects.len() > 1 && std::ptr::eq(subjects, &self.subjects[..]) {
            let plan = self
                .trial_readouts
                .get_or_init(|| calendar::Readouts::compile(self));
            plan.as_ref()
                .filter(|m| m.count <= (1 << 20) / layout.size / rayon::current_num_threads())
        } else {
            None
        };
        Ok(Engine {
            layout,
            readouts,
            slots: [].iter(),
            values: vec![],
            init: map(&eq.init)?,
            outputs: map(&eq.outputs)?,
            availability: eq
                .bioavailability
                .as_ref()
                .map(|p| map(p).map(|tape| (tape, p, site)))
                .transpose()?,
            solver: if let Some(p) = affine.as_ref() {
                let tape = Tape::new(p, site, layout, Kind::Affine, varying)?;
                Solver::Implicit(radau::Family::new(tape, layout, eq.info.state_len, p))
            } else {
                Solver::General {
                    field: Tape::new(&eq.rhs, site, layout, Kind::Dynamics(&eq.init), varying)?,
                    stepper: Stepper::new(
                        n,
                        layout.size,
                        radau::Nonlinear::new(&eq.rhs, site, layout, varying),
                    ),
                }
            },
            state: vec![0.; n],
            zero: vec![0.; n],
            limit: self.config.max_attempts,
        })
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
    readouts: Option<&'a calendar::Readouts>,
    slots: std::slice::Iter<'a, usize>,
    values: Vec<f64>,
    availability: Option<(Tape<'a>, &'a Program, &'a [f64])>,
    solver: Solver<'a>,
    state: Vec<f64>,
    zero: Vec<f64>,
    limit: usize,
}

impl Engine<'_> {
    fn patient<const KEEP: bool>(
        &mut self,
        (index, plans): &(usize, Vec<Plan>),
        mut record: impl FnMut(&[f64], f64),
    ) -> Result<TrialRow> {
        if let Some(m) = self.readouts {
            self.slots = m.rows[*index].iter();
            if self.values.is_empty() {
                self.values = vec![f64::NAN; m.count * self.layout.size];
            }
        }
        let mut scores = TrialScore::new(self.layout);
        let mut attempts = 0;
        for plan in plans {
            let Plan::Fixed(t) = plan else {
                return Err(Unsupported("moving proposal clock".into()));
            };
            self.occasion(t, &mut attempts, |action, pred| {
                record(pred, scores.push::<KEEP>(action, pred)?);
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
                    if let Some((fa, p, site)) = &mut self.availability {
                        let (active, mut retry);
                        let scale = match fa.at(at, &self.zero) {
                            Ok(()) => fa.read(*input),
                            Err(Unsupported(_)) if p.results.len() > 1 => {
                                // Another route can be undefined at this delivery.
                                active = p.slice(&[p.results[*input]]);
                                retry = Tape::new(&active, site, self.layout, Kind::Values, true)?;
                                retry.at(at, &self.zero)?;
                                retry.read(0)
                            }
                            Err(e) => return Err(e),
                        };
                        for (v, &a) in x.iter_mut().zip(scale) {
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
                    if let Some(&j) = self.slots.next().filter(|&&j| j != usize::MAX) {
                        let v = &mut self.values[j * stride..(j + 1) * stride];
                        if v[0].is_nan() {
                            self.outputs.at(at, &self.state)?;
                            v.copy_from_slice(self.outputs.read(*output));
                        }
                        observe(event, v)?;
                    } else {
                        self.outputs.at(at, &self.state)?;
                        observe(event, self.outputs.read(*output))?;
                    }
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
        let curvature = inv * inv * h;
        self.layout
            .accumulate(&mut self.total, pred, value, -inv * g, curvature);
        Ok(curvature)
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
#[cfg(test)]
mod readout_memory {
    use super::*;
    use crate::{
        AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
        SubjectBuilderExt,
    };

    fn fixed(source: &str, data: Data, label: &str) -> RegionalModel {
        let errors = Errors::new()
            .add(
                label,
                Error::additive_fixed(ErrorPoly::new(0.2, 0., 0., 0.), 0.),
            )
            .unwrap();
        RegionalModel::new(source, &data, &errors, Default::default()).unwrap()
    }

    #[test]
    fn readout_memory_caps_across_layouts() {
        let params = (0..64)
            .map(|p| format!("p{p}"))
            .collect::<Vec<_>>()
            .join(", ");
        let src=format!("name = wide\nkind = ode\nparams = {params}\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = p0*time\n");
        let subjects = (0..2)
            .map(|i| {
                let mut s = Subject::builder(i.to_string());
                for k in 0..512 {
                    s = s.observation(k as f64, 1., "cp");
                }
                s.observation(513. + i as f64, 2., "cp").build()
            })
            .collect();
        let m = fixed(&src, Data::new(subjects), "cp");
        let test = |order| m.trial_engine(&m.subjects, &[0.2; 64], order).unwrap();
        assert_eq!(calendar::Readouts::compile(&m).unwrap().count, 512);
        assert!(test(0).readouts.is_some());
        assert!(test(2).readouts.is_none());
    }
}
