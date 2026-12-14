//! Second-order parameter enclosures and validated time integration.
//! A curvature entry is an interval remainder coefficient valid over
//! a region. It need not contain the Hessian everywhere in that region.
use super::I;
mod algebra;
mod chart;
mod contracted;
pub use contracted::{OdeAffineResidual, OdeContractedPatch};
mod bands;
pub use bands::{GaussianBand, GaussianPatch, OdeBands, OdeResponseUpper};
mod bridge;
pub(super) mod clock;
mod flow;
mod fractional;
mod linear;
pub(super) use fractional::ScalarMap;
pub(super) use linear::AffinePlan;
pub use linear::{AffineReadout, OdeCircuit, OdeTrace};
pub use linear::{OdeImpulseCone, OdeImpulseInput, OdeImpulseReading, OdePulseShape};
mod observation;
pub use observation::OdeObservation;
mod precision;
mod projection;
pub use precision::OdePatchControl;
pub use projection::OdeProjection;
mod proposal;
pub use proposal::{OdeMetric, OdeProposal, OdeTrialReading};
mod scale;
pub use scale::{OdeResponsePair, OdeScale, OdeScaling};
mod score;
mod series;

/// For each common physical displacement v, enclose a + b'v + v'Cv.
/// C is symmetric, stored by upper rows (00, 01, ..., 11, 12, ...).
#[derive(Clone, Debug, PartialEq)]
pub struct OdeExpansion {
    pub value: I,
    pub gradient: Vec<I>,
    pub curvature: Vec<I>,
}

/// A patient's supporting plane in standardized observations, after
/// substitution of its residual polynomials. Let a be log_peak and let
/// r² be twice the loss below a at a physical site. For the true tangent
/// T and t² = contact_squared at the trial residuals, both
/// log_likelihood <= T and a + t²/2 - T <= t r hold pointwise.
/// A measured residual contributes its square to the squared norm.
/// A signed censoring limit z contributes -2 log Phi(z).
#[derive(Clone, Debug, PartialEq)]
pub struct OdeLogContact {
    pub tangent: OdeExpansion,
    pub log_peak: I,
    pub contact_squared: I,
}

/// Two enclosures of one subject's entire log likelihood, including
/// the assay normalization. The direct bound can be much tighter for
/// observations far from the observed concentration.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeScore {
    pub log: OdeExpansion,
    pub bound: I,
}

use super::{
    calendar, check_arithmetic,
    compiler::{Op, Program},
    Action, Invalid, Lag, Plan, RegionError, RegionalModel, Result, Settings, Timeline, Unresolved,
    A,
};
use crate::Censor;
use flow::Segment;
use rayon::prelude::*;
use score::Reading;
use series::Inputs;
type J = OdeExpansion;

// Recognize readouts that are state projections after exact normalization.
// Unused instructions in a compiled slice are literal zeros. Distinguish
// them from exact units, including a fixed, normalized scale. A variable
// at anchor value one must keep its gradient. Reject other instructions,
// including for outputs that have no matching observations.
fn state_projection(code: &Program, params: &[J]) -> Option<Vec<usize>> {
    #[derive(Clone, Copy)]
    enum Value {
        State(usize),
        Unit,
        Zero,
    }
    let mut ids = Vec::<Value>::with_capacity(code.ops.len());
    for &op in &code.ops {
        let value = match op {
            Op::State(j) => Value::State(j),
            Op::Constant(1.) => Value::Unit,
            Op::Constant(0.) => Value::Zero,
            Op::Parameter(i)
                if params[i].gradient.is_empty()
                    && params[i].curvature.is_empty()
                    && params[i].value == I::ONE =>
            {
                Value::Unit
            }
            Op::Div(i, j) | Op::Mul(i, j) if matches!(ids[j], Value::Unit) => ids[i],
            Op::Mul(i, j) if matches!(ids[i], Value::Unit) => ids[j],
            _ => return None,
        };
        ids.push(value);
    }
    code.results
        .iter()
        .map(|&j| {
            if let Value::State(i) = ids[j] {
                Some(i)
            } else {
                None
            }
        })
        .collect()
}

/// A reusable trajectory enclosure at a given anchor. Pricing a
/// subregion needs no new time integration. Bounds are closed and the
/// anchor is always in the original region (possibly on its boundary).
#[derive(Debug)]
pub struct OdePatch {
    bounds: Vec<(f64, f64)>,
    center: Vec<f64>,
    patients: Vec<Vec<Reading>>,
    normalizer: I,
    pivot: Option<usize>,
    attempts: usize,
    retries: usize,
}

fn validate(cell: &[(f64, f64)], n: usize) -> Result<()> {
    check_arithmetic()?;
    if cell.len() != n
        || cell
            .iter()
            .any(|&(l, h)| !l.is_finite() || !h.is_finite() || l > h || !(h - l).is_finite())
    {
        return Err(Invalid("invalid ODE box".into()));
    }
    Ok(())
}
fn shifted(bounds: &[(f64, f64)], center: &[f64]) -> Vec<I> {
    bounds
        .iter()
        .zip(center)
        .map(|(&(l, h), &m)| I::new(l, h) - I::point(m))
        .collect()
}

impl OdePatch {
    /// Actual attempted steps, counted once for shared fixed calendars.
    pub fn attempts(&self) -> usize {
        self.attempts
    }
    /// Whole occasions reintegrated after a failed regional enclosure.
    /// Their initial and replacement work both contribute to `attempts()`.
    pub fn retries(&self) -> usize {
        self.retries
    }
    pub fn anchor(&self) -> &[f64] {
        &self.center
    }
    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }
    /// Outward enclosures of physical displacements, also for subboxes
    /// that do not contain this patch's anchor.
    pub fn displacement(&self, cell: &[(f64, f64)]) -> Result<Vec<I>> {
        validate(cell, self.bounds.len())?;
        if cell
            .iter()
            .zip(&self.bounds)
            .any(|(&(a, b), &(l, h))| a < l || b > h)
        {
            return Err(Invalid("subregion outside the ODE patch".into()));
        }
        let v = shifted(cell, &self.center);
        if v.iter().any(|w| !w.is_valid()) {
            return Err(Unresolved("displacement overflow".into()));
        }
        Ok(v)
    }
    pub fn scores(&self, cell: &[(f64, f64)]) -> Result<Vec<OdeScore>> {
        let v = self.displacement(cell)?;
        let scale = self.pivot.map(|j| self.center[j]);
        self.at(cell, &v, scale)
    }
    /// Recenter only the independent reciprocal scale on a subregion.
    /// The output displacements match the returned coefficient basis.
    /// No time integration is performed.
    pub fn price_scores(&self, cell: &[(f64, f64)]) -> Result<(Vec<OdeScore>, Vec<I>)> {
        let mut v = self.displacement(cell)?;
        let scale = self.pivot.map(|j| {
            let (l, h) = cell[j];
            let m = l.midpoint(h);
            v[j] = I::new(l, h) - I::point(m);
            m
        });
        Ok((self.at(cell, &v, scale)?, v))
    }
    /// Translate the finite displacement polynomial of each *reading*
    /// to the child midpoint, before forming squared residuals or tails.
    /// The new coefficient boxes are algebraic enclosures on this child.
    /// In particular the linear coefficient need not be a derivative there.
    pub fn centered_scores(&self, cell: &[(f64, f64)]) -> Result<(Vec<OdeScore>, Vec<I>)> {
        let v = self.displacement(cell)?;
        let m = v.iter().map(|x| I::point(x.midpoint())).collect::<Vec<_>>();
        let w = v.iter().zip(&m).map(|(&x, &u)| x - u).collect::<Vec<_>>();
        let scale = self.pivot.map(|pivot| score::Scale {
            pivot,
            anchor: I::point(self.center[pivot]),
            range: I::new(cell[pivot].0, cell[pivot].1),
        });
        let scores = self
            .patients
            .iter()
            .map(|rows| {
                score::score(rows, &w, self.normalizer, scale, Some(&m))
                    .ok_or_else(|| Unresolved("translated ODE trajectory score".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((scores, w))
    }
    fn at(&self, cell: &[(f64, f64)], v: &[I], scale: Option<f64>) -> Result<Vec<OdeScore>> {
        let scale = self.pivot.zip(scale).map(|(pivot, c)| score::Scale {
            pivot,
            anchor: I::point(c),
            range: I::new(cell[pivot].0, cell[pivot].1),
        });
        self.patients
            .iter()
            .map(|rows| {
                score::score(rows, v, self.normalizer, scale, None)
                    .ok_or_else(|| Unresolved("ODE trajectory score".into()))
            })
            .collect()
    }
    /// One upper polynomial for each patient's log likelihood over this
    /// entire unscaled patch. The argument is a trial displacement from
    /// the anchor, used only to choose the tangent for each reading.
    /// Use the returned polynomials only as upper bounds. Their values
    /// are not conditional log likelihoods at any particular point.
    pub fn log_tangents(&self, displacement: &[f64]) -> Option<Vec<OdeExpansion>> {
        Some(
            self.log_contacts(displacement)?
                .into_iter()
                .map(|x| x.tangent)
                .collect(),
        )
    }

    /// Keep the contact norm and assay ceiling alongside the tangent from
    /// [Self::log_tangents]. All data are in the same order as [Self::scores].
    /// The trial displacement chooses a contact only and need not be feasible.
    pub fn log_contacts(&self, displacement: &[f64]) -> Option<Vec<OdeLogContact>> {
        check_arithmetic().ok()?;
        if self.pivot.is_some()
            || self.center.len() != displacement.len()
            || displacement.iter().any(|a| !a.is_finite())
        {
            return None;
        }
        self.patients
            .iter()
            .map(|rows| score::tangent(rows, displacement, self.normalizer))
            .collect()
    }
    /// Conditional log likelihoods at the anchor, in Data iteration order.
    pub fn anchor_logs(&self) -> Result<Vec<I>> {
        check_arithmetic()?;
        self.patients
            .iter()
            .map(|rows| {
                let mut s = I::ZERO;
                for r in rows {
                    let pivot = self.pivot.map(|j| I::point(self.center[j]));
                    s = s + observation::log_term(r, pivot, self.normalizer);
                }
                if s.is_valid() {
                    Ok(s)
                } else {
                    Err(Unresolved("anchor likelihood".into()))
                }
            })
            .collect()
    }
}

impl RegionalModel {
    /// Integrate one smooth ODE region, generating first derivatives
    /// and finite second-order remainders from the compiled expressions.
    /// Subjects with identical fixed schedules can share the raw
    /// trajectory. Each observation is still scored for its own patient.
    /// A zero-width coordinate is checked in a small neighborhood first.
    /// At a branch tie a point evaluation can succeed without a valid
    /// derivative. In that case use [Self::ode_values] for a value only.
    pub fn ode_patch(&self, bounds: &[(f64, f64)], anchor: &[f64]) -> Result<OdePatch> {
        self.physical_patch(bounds, anchor, None)
    }
    /// As [Self::ode_patch] for a strictly increasing nonempty list of
    /// subject indices. An upper bound for the full population must
    /// independently cover every omitted subject on this entire box.
    pub fn ode_patch_subset(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        subjects: &[usize],
    ) -> Result<OdePatch> {
        self.validate_subjects(subjects)?;
        self.physical_patch(bounds, anchor, Some(subjects))
    }
    fn physical_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        selected: Option<&[usize]>,
    ) -> Result<OdePatch> {
        // A vanishing second jet at a singleton does not imply a
        // structurally zero source. For example sqrt(p^4) has nonzero
        // curvature even though p^4 has a zero second jet at p=0.
        if bounds.iter().any(|&(a, b)| a == b) {
            validate(bounds, self.parameters().len())?;
            if !anchor
                .iter()
                .zip(bounds)
                .all(|(&m, &(l, h))| l <= m && m <= h)
            {
                return Err(Invalid("anchor must lie in the ODE region".into()));
            }
            let check = bounds
                .iter()
                .map(|&(a, b)| {
                    if a == b {
                        (a.next_down(), b.next_up())
                    } else {
                        (a, b)
                    }
                })
                .collect::<Vec<_>>();
            let mut patch = self.build_selected_patch(&check, anchor, true, None, selected)?;
            patch.bounds = bounds.to_vec();
            Ok(patch)
        } else {
            self.build_selected_patch(bounds, anchor, true, None, selected)
        }
    }
    /// Evaluate a box in the transformed coordinates of [OdeScale].
    /// The original DSL is evaluated at V=1 and (if paired) K=H.
    /// Always check the structural identity against this particular model.
    pub fn ode_scaled_patch(
        &self,
        scale: OdeScale,
        bounds: &[(f64, f64)],
        anchor: &[f64],
    ) -> Result<OdePatch> {
        validate(bounds, self.parameters().len())?;
        scale.check(self, bounds.len())?;
        let p = scale.pivot;
        if bounds[p].0 <= 0.
            || scale.paired.is_some_and(|k| bounds[k].0 <= 0.)
            || anchor.len() != bounds.len()
            || anchor
                .iter()
                .zip(bounds)
                .any(|(&m, &(l, h))| !(l <= m && m <= h))
        {
            return Err(Invalid("invalid scaled ODE patch".into()));
        }
        self.build_shape_patch(p, bounds, anchor, None)
    }
    fn build_shape_patch(
        &self,
        p: usize,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        selected: Option<&[usize]>,
    ) -> Result<OdePatch> {
        let mut cell = bounds.to_vec();
        // Keep the neighborhood guard on singleton shape coordinates.
        for (j, (l, h)) in cell.iter_mut().enumerate() {
            if *l == *h && j != p {
                *l = l.next_down();
                *h = h.next_up();
            }
        }
        let mut x = anchor.to_vec();
        x[p] = 1.;
        cell[p] = (1., 1.);
        // The normalization is exact for every shape displacement. Integrate
        // only those coordinates. Reading::lifted will supply the complete
        // scale derivative and shape/scale cross terms during pricing.
        let omitted = (x.len() > 1).then_some(p);
        let mut patch = self.build_selected_patch(&cell, &x, true, omitted, selected)?;
        patch.pivot = Some(p);
        patch.bounds = bounds.to_vec();
        patch.center = anchor.to_vec();
        Ok(patch)
    }
    /// Replay one site without carrying unused derivative channels.
    /// The returned values include the Gaussian normalization constants.
    /// The count is attempted steps, once per distinct fixed calendar
    /// when sharing applies.
    pub fn ode_values(&self, site: &[f64]) -> Result<(Vec<I>, usize)> {
        let cell = site.iter().map(|&x| (x, x)).collect::<Vec<_>>();
        let p = self.build_patch(&cell, site, false, None)?;
        Ok((p.anchor_logs()?, p.attempts))
    }
    /// Current numerical controls. The local remainder target does not by
    /// itself bound the width of a population score interval.
    pub fn integration(&self) -> super::Integration {
        self.config
    }

    /// Replay one physical site at the same or a stricter local step
    /// tolerance. This leaves every model setting and the replay identity
    /// unchanged. Compare resulting intervals, not step targets. A smaller
    /// target may cost more work, widen the interval or fail to resolve.
    pub fn ode_values_at_target(&self, site: &[f64], target: f64) -> Result<(Vec<I>, usize)> {
        if !(target > 0. && target <= self.config.remainder_target) {
            return Err(Invalid(
                "expected a positive, non-increasing ODE remainder target".into(),
            ));
        }
        let config = super::Integration {
            remainder_target: target,
            ..self.config
        };
        let (people, attempts) = self.point_readings(site, config, |_, action, prediction| {
            let row = ode_reading(action, prediction, &[])?;
            Ok(observation::log_term(&row, None, self.normalizer))
        })?;
        let logs = people
            .into_iter()
            .map(|terms| {
                let score = terms.into_iter().fold(I::ZERO, |s, t| s + t);
                if score.is_valid() {
                    Ok(score)
                } else {
                    Err(Unresolved("nonfinite ODE point score".into()))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((logs, attempts))
    }

    fn build_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        regional: bool,
        omitted: Option<usize>,
    ) -> Result<OdePatch> {
        self.build_selected_patch(bounds, anchor, regional, omitted, None)
    }
    fn build_selected_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        regional: bool,
        omitted: Option<usize>,
        selected: Option<&[usize]>,
    ) -> Result<OdePatch> {
        validate(bounds, self.parameters().len())?;
        if self.equations.info.analytical.is_some() {
            return Err(RegionError::Unsupported(
                "ODE patches require an ODE model".into(),
            ));
        }
        if anchor.len() != bounds.len()
            || anchor
                .iter()
                .zip(bounds)
                .any(|(&m, &(l, h))| !m.is_finite() || m < l || m > h)
        {
            return Err(Invalid("anchor must lie in the ODE region".into()));
        }
        let mut v = if regional {
            shifted(bounds, anchor)
        } else {
            vec![]
        };
        if let Some(p) = omitted {
            debug_assert!(regional && bounds[p] == (1., 1.) && anchor[p] == 1.);
            v.remove(p);
        }
        let params = anchor
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                if regional && omitted != Some(i) {
                    let column = i - usize::from(omitted.is_some_and(|p| p < i));
                    J::parameter(a, column, v.len())
                } else {
                    J::constant(I::point(a))
                }
            })
            .collect::<Vec<_>>();
        self.run_patch(bounds, anchor, regional, omitted, &v, &params, selected)
    }
    #[allow(clippy::too_many_arguments)]
    fn run_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        regional: bool,
        omitted: Option<usize>,
        v: &[I],
        params: &[J],
        selected: Option<&[usize]>,
    ) -> Result<OdePatch> {
        let (mut patients, attempts, retries) = self.collect_readings(
            bounds,
            (regional, self.config),
            v,
            params,
            selected,
            |_, action, prediction| ode_reading(action, prediction, v),
        )?;
        if let Some(p) = omitted {
            // Return to public coordinate order. The lifted score will
            // replace the normalized model's zero pivot row and column.
            for r in patients.iter_mut().flatten() {
                let z = &mut r.z;
                z.gradient.insert(p, I::ZERO);
                let mut c = z.curvature.iter();
                z.curvature = algebra::pairs(bounds.len())
                    .map(|(i, j)| {
                        if i == p || j == p {
                            I::ZERO
                        } else {
                            *c.next().unwrap()
                        }
                    })
                    .collect();
            }
        }
        Ok(OdePatch {
            center: anchor.to_vec(),
            bounds: bounds.to_vec(),
            normalizer: self.normalizer,
            pivot: None,
            patients,
            attempts,
            retries,
        })
    }

    // Both final point replay and split-trajectory forecasting must use
    // the same calendars, tie ordering, fallback policy and work counts.
    // The usual patch pays no storage cost for forecast-only fields.
    fn collect_readings<T: Send>(
        &self,
        bounds: &[(f64, f64)],
        (regional, config): (bool, super::Integration),
        v: &[I],
        params: &[J],
        selected: Option<&[usize]>,
        read: impl Fn(usize, &Action, &J) -> Result<T> + Sync,
    ) -> Result<(Vec<Vec<T>>, usize, usize)> {
        let affine = bounds
            .iter()
            .enumerate()
            .map(|(i, &(l, h))| A::coordinate(l, h, i))
            .collect::<Vec<_>>();
        let transitions = linear::Transitions::new(&self.equations.rhs, params, v);
        let run = |(id, plans): &(usize, Vec<Plan>),
                   mut raw: Option<&mut Vec<J>>|
         -> Result<(Vec<T>, usize, usize)> {
            check_arithmetic()?;
            let mut attempts = 0;
            let mut retries = 0;
            let mut rows = vec![];
            for (j, plan) in plans.iter().enumerate() {
                let fresh;
                let schedule = match plan {
                    Plan::Fixed(t) => t,
                    Plan::Moving(occ) => {
                        fresh = clock::prepare(
                            &self.equations,
                            &affine,
                            occ,
                            &self.errors,
                            regional,
                            bounds,
                        )?;
                        &fresh
                    }
                };
                let mark = rows.len();
                let raw_mark = raw.as_ref().map_or(0, |p| p.len());
                let mut mesh = precision::Mesh::new(config, self.patch_control, params, v);
                loop {
                    let result = self.ode_occasion(
                        schedule,
                        params,
                        v,
                        &transitions,
                        (&mut attempts, &mut mesh, config),
                        |action, prediction| {
                            rows.push(read(j, action, prediction)?);
                            if let Some(out) = &mut raw {
                                out.push(prediction.clone());
                            }
                            Ok(())
                        },
                    );
                    match result {
                        Ok(()) => break,
                        Err(Unresolved(_))
                            if mesh.dispatch == precision::Dispatch::Retry
                                && attempts < config.max_attempts =>
                        {
                            // A broad cell can defeat an earlier Taylor panel.
                            // Retry the entire occasion once. Discard its
                            // predictions, mesh and state but charge its work.
                            retries += 1;
                            rows.truncate(mark);
                            if let Some(out) = &mut raw {
                                out.truncate(raw_mark);
                            }
                            mesh = precision::Mesh {
                                dispatch: precision::Dispatch::Rescue,
                                config: mesh.config,
                                ..Default::default()
                            };
                        }
                        Err(e) => return Err(e.at(*id, j)),
                    }
                }
            }
            Ok((rows, attempts, retries))
        };
        let n = selected.map_or(self.subjects.len(), <[usize]>::len);
        let mut patients = Vec::with_capacity(n);
        let mut attempts = 0usize;
        let mut retries = 0usize;
        let mut push = |r: Result<(Vec<T>, usize, usize)>| -> Result<()> {
            let (rows, n, k) = r?;
            attempts = attempts
                .checked_add(n)
                .ok_or_else(|| Unresolved("ODE step count overflow".into()))?;
            retries = retries
                .checked_add(k)
                .ok_or_else(|| Unresolved("ODE retry count overflow".into()))?;
            patients.push(rows);
            Ok(())
        };
        let at = |i: usize| run(&self.subjects[selected.map_or(i, |idx| idx[i])], None);
        if let Some(groups) = self.calendars.as_ref().filter(|_| n > 1) {
            let results = groups.evaluate(
                selected,
                (),
                |_, i, raw| run(&self.subjects[i], raw),
                |i, raw| {
                    let (id, plans) = &self.subjects[i];
                    let mut rows = Vec::with_capacity(raw.len());
                    calendar::replay(plans, raw.iter(), |j, action, pred| {
                        let row = read(j, action, pred).map_err(|e| e.at(*id, j))?;
                        rows.push(row);
                        Ok(())
                    })?;
                    Ok((rows, 0, 0))
                },
            )?;
            for row in results {
                push(Ok(row))?;
            }
        } else if n == 1 || rayon::current_num_threads() == 1 {
            for i in 0..n {
                push(at(i))?;
            }
        } else {
            // A broad region often fails at an early patient. Let jobs
            // with a larger index omit redundant work, while preserving
            // every earlier result and the exact serial failure order.
            use std::sync::atomic::{AtomicUsize, Ordering};
            let failed = AtomicUsize::new(n);
            let results = (0..n)
                .into_par_iter()
                .map(|i| {
                    if i > failed.load(Ordering::Relaxed) {
                        return None;
                    }
                    let row = at(i);
                    if row.is_err() {
                        failed.fetch_min(i, Ordering::Relaxed);
                    }
                    Some(row)
                })
                .collect::<Vec<_>>();
            for result in results {
                // A skipped row is always preceded by a returned failure.
                // Keep the error explicit even under an internal mismatch.
                push(result.ok_or_else(|| Unresolved("incomplete ODE patch".into()))?)?;
            }
        }
        Ok((patients, attempts, retries))
    }

    fn ode_occasion(
        &self,
        schedule: &Timeline,
        params: &[J],
        v: &[I],
        transitions: &linear::Transitions<'_>,
        (attempts, mesh, config): (&mut usize, &mut precision::Mesh, super::Integration),
        mut observe: impl FnMut(&Action, &J) -> Result<()>,
    ) -> Result<()> {
        let eq = &self.equations;
        let zero = vec![J::constant(I::ZERO); eq.info.state_len];
        let no_step = J::constant(I::ZERO);
        // Affine clocks are order guards only. Re-evaluate the original
        // lag at the original dose time in the anchored algebra.
        let mut clocks = vec![];
        if let Lag::Dynamic(code) = &eq.lag {
            let loads = code
                .ops
                .iter()
                .all(|op| matches!(op, Op::Parameter(_) | Op::Constant(_)));
            for c in &schedule.lag_clocks {
                let r = c.position.range();
                if r.lower() == r.upper() && v.is_empty() {
                    continue;
                }
                if c.tied {
                    return Err(Unresolved("lag sensitivity at an event tie".into()));
                }
                let mut t = J::constant(c.source.time.a);
                match code.ops[code.results[c.input]] {
                    Op::Parameter(j) if loads => t.axpy(I::ONE, &params[j]),
                    Op::Constant(u) if loads => t.value = t.value + I::point(u),
                    _ => {
                        let inp = Inputs {
                            params,
                            at: &c.source,
                            time: &t,
                            h: &no_step,
                            nonnegative: &[],
                        };
                        let lag = inp
                            .eval(code, &zero, v)
                            .ok_or_else(|| Unresolved("dynamic lag".into()))?;
                        t.axpy(I::ONE, &lag[c.input]);
                    }
                }
                if r.lower() == r.upper() {
                    t.value = r;
                }
                clocks.push((&c.position, t));
            }
        }
        let clock = |a: &A| -> Result<J> {
            if let Some((_, t)) = clocks.iter().find(|(p, _)| p.a == a.a && p.b == a.b) {
                return Ok(t.clone());
            }
            if a.b.is_empty()
                && (a.a.lower() == a.a.upper()
                    || ((v.is_empty() || matches!(&eq.lag, Lag::Fixed(_)))
                        && schedule.lag_clocks.is_empty()
                        && a.a.is_valid()))
            {
                return Ok(J::constant(a.a));
            }
            Err(Unresolved("unmatched moving clock".into()))
        };
        let static_eval = |prog: &super::compiler::Program,
                           at: &Settings,
                           state: &[J],
                           pos: &[bool]|
         -> Result<Vec<J>> {
            let time = clock(&at.time)?;
            Inputs {
                params,
                at,
                time: &time,
                h: &no_step,
                nonnegative: pos,
            }
            .eval(prog, state, v)
            .ok_or_else(|| {
                Unresolved(format!(
                    "static expression near t={}",
                    time.value.midpoint()
                ))
            })
        };
        let projection = state_projection(&eq.outputs, params);
        let mut x = static_eval(&eq.init, &schedule.initial, &zero, &[])?;
        for p in &mut x {
            p.dense(v.len());
        }
        let mut pos = x
            .iter()
            .map(|p| p.range(v).lower() >= 0.)
            .collect::<Vec<_>>();
        let mut scalar = self
            .scalar_map
            .as_ref()
            .map(|m| fractional::Plan::new(m, params, v));
        for action in &schedule.actions {
            match action {
                Action::Bolus {
                    state,
                    amount,
                    at,
                    input,
                } => {
                    let delivered = if let Some(fa) = &eq.bioavailability {
                        static_eval(fa, at, &zero, &[])?[*input].scale(I::point(*amount))
                    } else {
                        J::constant(I::point(*amount))
                    };
                    if delivered.curvature.iter().any(|c| *c != I::ZERO) {
                        mesh.transfer.clear();
                    }
                    x[*state].axpy(I::ONE, &delivered);
                    pos[*state] = (pos[*state] && delivered.range(v).lower() >= 0.)
                        || x[*state].range(v).lower() >= 0.;
                }
                Action::Advance(at, to) => {
                    Segment {
                        rhs: &eq.rhs,
                        params,
                        config,
                        at,
                        v,
                    }
                    .advance(
                        &mut x,
                        &mut pos,
                        &clock(&at.time)?,
                        &clock(to)?,
                        (scalar.as_mut(), transitions),
                        (attempts, mesh),
                    )
                    .inspect_err(|_| {
                        if mesh.dispatch == precision::Dispatch::Deferred {
                            mesh.dispatch = precision::Dispatch::Retry;
                        }
                    })?;
                }
                Action::Analytical(..) => {
                    return Err(RegionError::Unsupported(
                        "analytical segment in an ODE".into(),
                    ))
                }
                Action::Score { at, output, .. } => {
                    if let Some(ix) = &projection {
                        observe(action, &x[ix[*output]])?;
                    } else {
                        let preds = static_eval(&eq.outputs, at, &x, &pos)?;
                        observe(action, &preds[*output])?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn ode_reading(action: &Action, prediction: &J, v: &[I]) -> Result<Reading> {
    let Action::Score {
        y,
        inv_sd,
        log_sd,
        censor,
        ..
    } = action
    else {
        return Err(Invalid("expected an ODE observation".into()));
    };
    let mut z = J::constant(I::point(*y));
    z.axpy(-I::ONE, prediction);
    z.dense(v.len());
    let inv = if *censor == Censor::ALOQ {
        -*inv_sd
    } else {
        *inv_sd
    };
    let z = z.scale(inv);
    if !z.range(v).is_valid() {
        return Err(Unresolved("nonfinite ODE residual".into()));
    }
    Ok(Reading {
        z,
        observed: I::point(*y) * inv,
        log_sd: *log_sd,
    })
}

#[cfg(test)]
mod readouts {
    use super::*;
    #[test]
    fn exact_scale_projection_preserves_implicit_zeros_and_variable_axes() {
        let mut code = Program {
            ops: vec![
                Op::Constant(0.),
                Op::State(0),
                Op::Parameter(0),
                Op::Div(1, 2),
            ],
            results: vec![3],
        };
        let fixed = [J::constant(I::ONE)];
        assert_eq!(state_projection(&code, &fixed), Some(vec![0]));
        assert!(state_projection(&code, &[J::parameter(1., 0, 1)]).is_none());
        code.ops[3] = Op::Div(1, 0);
        assert!(state_projection(&code, &fixed).is_none());
        code.ops[3] = Op::Mul(1, 0);
        assert!(state_projection(&code, &fixed).is_none());
        code.ops[3] = Op::Div(1, 2);
        code.results.push(0);
        assert!(state_projection(&code, &fixed).is_none());
    }
}
