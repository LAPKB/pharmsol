//! Optional affine change of coordinates for a fixed event calendar.
//! The caller is responsible for covering the original parameter box.
//! This module validates the *forward* map on a full box of new coordinates,
//! even at points whose image lies outside the original parameter bounds.
use super::{
    shifted, validate, Invalid, Lag, OdePatch, Plan, RegionError, RegionalModel, Result,
    Unresolved, I, J,
};

impl RegionalModel {
    pub fn ode_fixed_calendar(&self) -> bool {
        self.equations.info.analytical.is_none()
            && matches!(self.equations.lag, Lag::Fixed(_))
            && self
                .subjects
                .iter()
                .all(|(_, p)| p.iter().all(|t| matches!(t, Plan::Fixed(_))))
    }
    /// Validate p=origin+matrix*z for every z in the specified chart box.
    /// Rows correspond to physical parameters. All coefficients are the
    /// exact real values of the supplied binary64 inputs. Center evaluation
    /// uses outward arithmetic too. No inverse or rank assumption is needed.
    pub fn ode_chart_patch(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        origin: &[f64],
        matrix: &[Vec<f64>],
    ) -> Result<OdePatch> {
        self.chart_patients(bounds, anchor, origin, matrix, None)
    }

    /// As [Self::ode_chart_patch] for a strictly increasing nonempty
    /// selection of subject indices. The result has only these patients,
    /// in this order. A population bound must account independently for
    /// every other subject.
    pub fn ode_chart_subset(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        origin: &[f64],
        matrix: &[Vec<f64>],
        subjects: &[usize],
    ) -> Result<OdePatch> {
        self.validate_subjects(subjects)?;
        self.chart_patients(bounds, anchor, origin, matrix, Some(subjects))
    }
    pub(super) fn validate_subjects(&self, subjects: &[usize]) -> Result<()> {
        if subjects.is_empty()
            || subjects.windows(2).any(|p| p[0] >= p[1])
            || subjects.last().is_none_or(|&j| j >= self.subjects.len())
        {
            return Err(Invalid("invalid ODE subject selection".into()));
        }
        Ok(())
    }

    fn chart_patients(
        &self,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        origin: &[f64],
        matrix: &[Vec<f64>],
        subjects: Option<&[usize]>,
    ) -> Result<OdePatch> {
        let d = self.parameters().len();
        validate(bounds, d)?;
        if !self.ode_fixed_calendar() {
            return Err(RegionError::Unsupported(
                "ODE coordinate changes require a fixed calendar".into(),
            ));
        }
        if d == 0
            || anchor.len() != d
            || origin.len() != d
            || matrix.len() != d
            || origin.iter().any(|a| !a.is_finite())
            || matrix
                .iter()
                .any(|r| r.len() != d || r.iter().any(|a| !a.is_finite()))
            || anchor
                .iter()
                .zip(bounds)
                .any(|(&c, &(l, h))| !(l <= c && c <= h))
        {
            return Err(Invalid("invalid affine ODE map".into()));
        }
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
        let mut params = Vec::with_capacity(d);
        for (&o, row) in origin.iter().zip(matrix) {
            let mut jet = J::zero(d);
            jet.value = I::point(o);
            for (j, (&a, &c)) in row.iter().zip(anchor).enumerate() {
                jet.gradient[j] = I::point(a);
                jet.value = jet.value + I::point(a) * I::point(c);
            }
            if !jet.valid() || !jet.range(&v).is_valid() {
                return Err(Unresolved("affine ODE image overflows".into()));
            }
            params.push(jet);
        }
        let mut patch = self.run_patch(&guard, anchor, true, None, &v, &params, subjects)?;
        patch.bounds = bounds.to_vec();
        Ok(patch)
    }
}

impl OdePatch {
    /// Floating point guide for changing coordinates. Sum the outer
    /// products of standardized residual slopes at the anchor. Slopes
    /// of censored readings concern the standardized limit. No upper
    /// bound or rejection may be inferred from this diagnostic.
    pub fn slope_metric(&self, weights: &[f64]) -> Option<Vec<Vec<f64>>> {
        if self.pivot.is_some()
            || self.patients.len() != weights.len()
            || weights.iter().any(|&a| !a.is_finite() || a < 0.)
        {
            return None;
        }
        let d = self.center.len();
        let mut out = vec![vec![0.; d]; d];
        for (patient, &w) in self.patients.iter().zip(weights) {
            for reading in patient {
                let b = &reading.z.gradient;
                if b.len() != d {
                    return None;
                }
                for (i, &r) in b.iter().enumerate() {
                    for (j, &s) in b.iter().enumerate() {
                        out[i][j] += w * r.midpoint() * s.midpoint();
                    }
                }
            }
        }
        out.iter().flatten().all(|x| x.is_finite()).then_some(out)
    }
}
