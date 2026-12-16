//! Validated first derivatives with one separate box remainder.
//! Each residual is z(c+v)=z(c)+g(c)·v+R(v), for the same displacement
//! v throughout the population. R is enclosed directly, without storing
//! the second-order coefficient matrix. No Hessian claim follows.
use super::{
    check_arithmetic, clock, shifted, validate, Action, Invalid, Plan, RegionError, RegionalModel,
    Result, Timeline, Unresolved, I, J,
};
use crate::Censor;
use rayon::prelude::*;
mod algebra;
mod flow;
use algebra::Affine;
use flow::Segment;

/// Standardized residual at a common anchor. For an uncensored reading,
/// z=(y-prediction)/sd and log_sd contains ln(sd). Both censoring tails
/// are oriented to log Phi(z), with log_sd absent.
#[derive(Clone)]
pub struct OdeAffineResidual {
    pub value: I,
    pub gradient: Vec<I>,
    /// Full additive deviation from the affine part on the original box.
    pub remainder: I,
    pub log_sd: Option<I>,
}

impl std::fmt::Debug for OdeAffineResidual {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeAffineResidual").finish_non_exhaustive()
    }
}

/// The solved calendar in parameter or affine chart coordinates.
/// A subbox may reuse the whole-box remainder unchanged.
pub struct OdeContractedPatch {
    bounds: Vec<(f64, f64)>,
    anchor: Vec<f64>,
    rows: Vec<Vec<OdeAffineResidual>>,
    normalizer: I,
    attempts: usize,
}

impl std::fmt::Debug for OdeContractedPatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeContractedPatch")
            .field("patients", &self.rows.len())
            .field("attempts", &self.attempts)
            .finish_non_exhaustive()
    }
}

impl OdeContractedPatch {
    pub fn attempts(&self) -> usize {
        self.attempts
    }
    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }
    pub fn anchor(&self) -> &[f64] {
        &self.anchor
    }
    pub fn rows(&self) -> &[Vec<OdeAffineResidual>] {
        &self.rows
    }
    /// The common 0.5 ln(2 pi) for ordinary Gaussian readings.
    pub fn normalizer(&self) -> I {
        self.normalizer
    }

    pub fn displacement(&self, cell: &[(f64, f64)]) -> Result<Vec<I>> {
        validate(cell, self.bounds.len())?;
        if cell
            .iter()
            .zip(&self.bounds)
            .any(|(&(a, b), &(l, h))| a < l || b > h)
        {
            return Err(Invalid("subregion outside the contracted patch".into()));
        }
        let v = shifted(cell, &self.anchor);
        if v.iter().any(|r| !r.is_valid()) {
            return Err(Unresolved("contracted displacement overflow".into()));
        }
        Ok(v)
    }

    fn at(&self, displacement: Option<&[I]>) -> Result<Vec<I>> {
        check_arithmetic()?;
        let centered = displacement.map(|v| {
            v.iter()
                .map(|&d| {
                    let center = I::point(d.midpoint());
                    (center, d - center)
                })
                .collect::<Vec<_>>()
        });
        self.rows
            .iter()
            .map(|patient| {
                let mut s = I::ZERO;
                let mut intercept = I::ZERO;
                let mut slopes = vec![I::ZERO; displacement.map_or(0, |v| v.len())];
                for row in patient {
                    let mut z = row.value;
                    if let (Some(v), Some(center)) = (displacement, &centered) {
                        let mut at_mid = row.value + row.remainder;
                        for ((&b, &d), &(m, _)) in row.gradient.iter().zip(v).zip(center) {
                            z = z + b * d;
                            at_mid = at_mid + b * m;
                        }
                        z = z + row.remainder;
                        // Expand around any real scalar reference. The
                        // intercept keeps the full unknown row remainder.
                        // Summing slopes before ranging the common v-m
                        // retains cancellation across the trajectory.
                        let a = I::point(at_mid.midpoint());
                        let (value, first, half_second) = if let Some(ld) = row.log_sd {
                            (
                                I::point(-0.5) * a.square() - self.normalizer - ld,
                                -a,
                                I::point(-0.5),
                            )
                        } else {
                            // (log Phi)'' is the variance of a truncated
                            // standard normal minus one, in [-1,0].
                            (
                                a.log_phi(),
                                super::score::mills(a, self.normalizer),
                                I::new(-0.5, 0.),
                            )
                        };
                        intercept = intercept
                            + value
                            + first * (at_mid - a)
                            + half_second * (z - a).square();
                        for (g, &b) in slopes.iter_mut().zip(&row.gradient) {
                            *g = *g + first * b;
                        }
                    }
                    s = s + if let Some(ld) = row.log_sd {
                        I::point(-0.5) * z.square() - self.normalizer - ld
                    } else {
                        z.log_phi()
                    };
                }
                if let Some(center) = &centered {
                    let common = slopes
                        .iter()
                        .zip(center)
                        .fold(intercept, |r, (&g, &(_, v))| r + g * v);
                    if common.is_valid() {
                        s = super::algebra::intersect(s, common);
                    }
                }
                if s.is_valid() {
                    Ok(s)
                } else {
                    Err(Unresolved("contracted log likelihood".into()))
                }
            })
            .collect()
    }
    pub fn anchor_logs(&self) -> Result<Vec<I>> {
        self.at(None)
    }
    /// A finite log polynomial for each patient, in the coordinates
    /// returned by [Self::displacement]. For each actual displacement
    /// choose the compatible intercept a=z0+R(v) for every row. The
    /// Gaussian log polynomial for a+b·v is exact. A censoring tail uses
    /// a directed Taylor remainder for log Phi over the segment from a.
    ///
    /// The returned polynomial coefficients need not be the likelihood,
    /// gradient or Hessian of the true model at the anchor. For the actual
    /// anchor likelihood use [Self::anchor_logs].
    pub fn scores(&self, cell: &[(f64, f64)]) -> Result<Vec<super::OdeScore>> {
        let v = self.displacement(cell)?;
        self.rows
            .iter()
            .map(|patient| {
                let rows = patient
                    .iter()
                    .map(|r| {
                        let mut z = J::zero(v.len());
                        z.value = r.value + r.remainder;
                        z.gradient.copy_from_slice(&r.gradient);
                        // The surrogate is affine for this choice of a. Its
                        // quadratic log terms arise only from the assay map.
                        super::score::Reading {
                            z,
                            observed: I::ZERO,
                            log_sd: r.log_sd,
                        }
                    })
                    .collect::<Vec<_>>();
                super::score::score(&rows, &v, self.normalizer, None, None)
                    .ok_or_else(|| Unresolved("contracted log polynomial".into()))
            })
            .collect()
    }
    /// Bound each log likelihood by intersecting the direct row ranges
    /// with a common-displacement log expansion on this subbox.
    pub fn logs(&self, cell: &[(f64, f64)]) -> Result<Vec<I>> {
        let v = self.displacement(cell)?;
        if v.iter().all(|&d| d == I::ZERO) {
            self.at(None)
        } else {
            self.at(Some(&v))
        }
    }
}

impl RegionalModel {
    /// Validate a fixed-calendar ODE on a box of physical parameters.
    /// Unproved branches and singular startups return an error. Callers
    /// must keep such boxes in the cover or invoke another verifier.
    pub fn ode_contracted_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
    ) -> Result<OdeContractedPatch> {
        self.contracted_map(bounds, anchor, None)
    }
    /// As [Self::ode_contracted_patch] with parameters origin + matrix * z.
    /// Rows correspond to physical parameters, columns to the coordinates z.
    /// No inverse is assumed. The caller must cover its original domain.
    pub fn ode_contracted_chart_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        origin: &[f64],
        matrix: &[Vec<f64>],
    ) -> Result<OdeContractedPatch> {
        self.contracted_map(bounds, anchor, Some((origin, matrix)))
    }

    fn contracted_map(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        chart: Option<(&[f64], &[Vec<f64>])>,
    ) -> Result<OdeContractedPatch> {
        let d = self.parameters().len();
        validate(bounds, d)?;
        if !self.ode_fixed_calendar() {
            return Err(RegionError::Unsupported(
                "contracted ODE requires a fixed calendar".into(),
            ));
        }
        if d == 0
            || anchor.len() != d
            || anchor
                .iter()
                .zip(bounds)
                .any(|(&c, &(l, h))| !(l <= c && c <= h))
        {
            return Err(Invalid("invalid contracted ODE anchor".into()));
        }
        // A singleton value alone cannot prove a derivative at a branch.
        let guard = bounds
            .iter()
            .map(|&(l, h)| {
                if l == h {
                    (l.next_down(), h.next_up())
                } else {
                    (l, h)
                }
            })
            .collect::<Vec<_>>();
        validate(&guard, d)?;
        let v = shifted(&guard, anchor);
        let params = if let Some((origin, matrix)) = chart {
            if origin.len() != d
                || matrix.len() != d
                || origin.iter().any(|a| !a.is_finite())
                || matrix
                    .iter()
                    .any(|r| r.len() != d || r.iter().any(|a| !a.is_finite()))
            {
                return Err(Invalid("invalid contracted chart".into()));
            }
            origin
                .iter()
                .zip(matrix)
                .map(|(&o, row)| {
                    let mut p = J::zero(d);
                    p.value = I::point(o);
                    for (j, (&a, &c)) in row.iter().zip(anchor).enumerate() {
                        p.gradient[j] = I::point(a);
                        p.value = p.value + I::point(a) * I::point(c);
                    }
                    p
                })
                .collect::<Vec<_>>()
        } else {
            anchor
                .iter()
                .enumerate()
                .map(|(i, &a)| J::parameter(a, i, d))
                .collect()
        };
        if v.iter().any(|w| !w.is_valid())
            || params.iter().any(|p| !p.valid() || !p.range(&v).is_valid())
        {
            return Err(Unresolved("contracted chart overflow".into()));
        }
        let run = |(_, plans): &(usize, Vec<Plan>)| -> Result<(Vec<OdeAffineResidual>, usize)> {
            check_arithmetic()?;
            let mut rows = vec![];
            let mut attempts = 0;
            for plan in plans {
                let Plan::Fixed(t) = plan else {
                    return Err(RegionError::Unsupported("moving ODE events".into()));
                };
                self.contracted_occasion(t, &params, &v, &mut rows, &mut attempts)?;
            }
            Ok((rows, attempts))
        };
        let results = if self.subjects.len() == 1 || rayon::current_num_threads() == 1 {
            self.subjects.iter().map(run).collect::<Result<Vec<_>>>()?
        } else {
            self.subjects
                .par_iter()
                .map(run)
                .collect::<Vec<_>>()
                .into_iter()
                .collect::<Result<Vec<_>>>()?
        };
        let mut rows = Vec::with_capacity(results.len());
        let mut attempts = 0usize;
        for (r, n) in results {
            rows.push(r);
            attempts = attempts
                .checked_add(n)
                .ok_or_else(|| Unresolved("ODE step count overflow".into()))?;
        }
        Ok(OdeContractedPatch {
            bounds: bounds.to_vec(),
            anchor: anchor.to_vec(),
            rows,
            normalizer: self.normalizer,
            attempts,
        })
    }

    fn contracted_occasion(
        &self,
        t: &Timeline,
        params: &[J],
        v: &[I],
        rows: &mut Vec<OdeAffineResidual>,
        attempts: &mut usize,
    ) -> Result<()> {
        let eq = &self.equations;
        let segment = |at| Segment {
            rhs: &eq.rhs,
            params,
            config: self.config,
            at,
            v,
        };
        let fixed = |at: &super::A| {
            if at.b.is_empty() && at.a.is_valid() {
                Ok(at.a)
            } else {
                Err(Unresolved("nonconstant contracted clock".into()))
            }
        };
        if !t.lag_clocks.is_empty() {
            return Err(Unresolved("unproved fixed lag".into()));
        }
        let zeros = vec![Affine::constant(I::ZERO); eq.info.state_len];
        let mut x = segment(&t.initial)
            .eval(&eq.init, &zeros, fixed(&t.initial.time)?, I::ZERO)
            .ok_or_else(|| Unresolved("contracted initial conditions".into()))?;
        for y in &mut x {
            y.dense(v.len());
        }
        for action in &t.actions {
            match action {
                Action::Bolus {
                    state,
                    amount,
                    at,
                    input,
                } => {
                    let bio = if let Some(fa) = &eq.bioavailability {
                        fa.availability(*input, |p| {
                            segment(at)
                                .eval(p, &zeros, fixed(&at.time)?, I::ZERO)
                                .ok_or_else(|| Unresolved("contracted availability".into()))
                        })?
                    } else {
                        Affine::constant(I::ONE)
                    };
                    x[*state].axpy(I::point(*amount), &bio);
                    if !x[*state].range(v).is_valid() {
                        return Err(Unresolved("nonfinite contracted bolus".into()));
                    }
                }
                Action::Advance(at, to) => {
                    let from = fixed(&at.time)?;
                    let duration = clock::duration(
                        at,
                        params,
                        v,
                        &J::constant(from),
                        &J::constant(fixed(to)?),
                    )?;
                    if !duration.gradient.is_empty() || !duration.curvature.is_empty() {
                        return Err(Unresolved("nonconstant contracted duration".into()));
                    }
                    segment(at).advance(&mut x, from, duration.value, attempts)?;
                }
                Action::Analytical(..) => {
                    return Err(RegionError::Unsupported(
                        "analytical step in contracted ODE".into(),
                    ))
                }
                Action::Score {
                    at,
                    output,
                    y,
                    inv_sd,
                    log_sd,
                    censor,
                } => {
                    let pred = segment(at)
                        .eval(&eq.outputs, &x, fixed(&at.time)?, I::ZERO)
                        .ok_or_else(|| Unresolved("contracted output".into()))?;
                    let sign = match (censor, log_sd) {
                        (Censor::None, Some(ld)) if ld.is_valid() => I::ONE,
                        (Censor::BLOQ, None) => I::ONE,
                        (Censor::ALOQ, None) => -I::ONE,
                        _ => return Err(Invalid("invalid contracted censoring".into())),
                    };
                    let mut z = Affine::constant(I::point(*y));
                    z.axpy(-I::ONE, &pred[*output]);
                    z.dense(v.len());
                    z.scale(sign * *inv_sd);
                    if !z.range(v).is_valid() {
                        return Err(Unresolved("nonfinite contracted residual".into()));
                    }
                    rows.push(OdeAffineResidual {
                        value: z.value,
                        gradient: z.gradient,
                        remainder: z.remainder,
                        log_sd: *log_sd,
                    });
                }
            }
        }
        Ok(())
    }
}
