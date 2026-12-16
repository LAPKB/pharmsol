use super::super::OdePatch;
use super::{
    check_arithmetic, degrees, validate, Invalid, RegionalModel, Result, Unresolved, Unsupported, I,
};

/// A common inverse scale with zero or more compensating parameters.
///
/// The pivot V becomes s=1/V. Each partner (j,true) becomes H=K/V,
/// and (j,false) becomes H=K V. The physical parameters are V=1/s and
/// K=H/s or K=H s respectively. A transformed box can contain infeasible
/// combinations. Every physical restriction must use the SAME scale s.
/// A public map describes coordinates only. [RegionalModel::ode_shape_patch]
/// rechecks the full structural proof before evaluating any equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OdeScaling {
    /// Index of the positive divisor V.
    pub pivot: usize,
    /// Distinct nonpivot indices with the ratio flag described above.
    pub partners: Vec<(usize, bool)>,
}

impl OdeScaling {
    fn weights(&self, n: usize) -> Result<Vec<i32>> {
        let invalid = || Invalid("invalid ODE scaling indices".into());
        if self.pivot >= n || self.partners.len() >= n {
            return Err(invalid());
        }
        let mut w = vec![0; n];
        w[self.pivot] = 1;
        for &(j, ratio) in &self.partners {
            if j >= n || w[j] != 0 {
                return Err(invalid());
            }
            w[j] = if ratio { 1 } else { -1 };
        }
        Ok(w)
    }

    /// Outward rectangular image of a physical box. A singleton also
    /// gives a rigorous enclosure of the corresponding transformed site.
    pub fn transform(&self, domain: &[(f64, f64)]) -> Result<Vec<(f64, f64)>> {
        validate(domain, domain.len())?;
        let w = self.weights(domain.len())?;
        let v = I::new(domain[self.pivot].0, domain[self.pivot].1);
        let mut image = domain.to_vec();
        for (i, &power) in w.iter().enumerate() {
            if power == 0 {
                continue;
            }
            let (lo, hi) = domain[i];
            if lo <= 0. || v.lower() <= 0. {
                return Err(Invalid("ODE scale requires positive coordinates".into()));
            }
            let k = I::new(lo, hi);
            let x = if i == self.pivot {
                v.reciprocal()
            } else if power == 1 {
                k / v
            } else {
                k * v
            };
            if !x.is_valid() || x.lower() <= 0. {
                return Err(Unresolved("ODE scale range overflow or underflow".into()));
            }
            image[i] = (x.lower(), x.upper());
        }
        Ok(image)
    }

    /// Rounded transformed site for initialization or partitioning only.
    pub fn forward(&self, site: &[f64]) -> Result<Vec<f64>> {
        check_arithmetic()?;
        let w = self.weights(site.len())?;
        let v = site[self.pivot];
        let mut image = site.to_vec();
        for (i, &power) in w.iter().enumerate() {
            let k = site[i];
            if !v.is_finite() || v <= 0. || !k.is_finite() || (power != 0 && k <= 0.) {
                return Err(Invalid("invalid physical ODE scale site".into()));
            }
            if power == 0 {
                continue;
            }
            let x = if i == self.pivot {
                v.recip()
            } else if power == 1 {
                k / v
            } else {
                k * v
            };
            if !x.is_finite() || x <= 0. {
                return Err(Unresolved("ODE scale site overflow or underflow".into()));
            }
            image[i] = x;
        }
        Ok(image)
    }
}

impl RegionalModel {
    /// Discover common output scalings with invariant dynamics, event
    /// clocks and initial conditions. Returns at most one sparse map per
    /// pivot, preferring fewer partners. This is a sufficient search.
    /// An empty result calls for the ordinary physical-coordinate solver.
    pub fn ode_scalings(&self, domain: &[(f64, f64)]) -> Result<Vec<OdeScaling>> {
        validate(domain, self.parameters().len())?;
        let Some(vectors) = degrees::candidates(self, domain) else {
            return Ok(vec![]);
        };
        let mut maps = vec![None::<OdeScaling>; domain.len()];
        for weights in vectors {
            let count = weights.iter().filter(|&&w| w != 0).count() - 1;
            for (pivot, slot) in maps.iter_mut().enumerate() {
                if weights[pivot] != 1 || slot.as_ref().is_some_and(|m| m.partners.len() <= count) {
                    continue;
                }
                let partners = weights
                    .iter()
                    .enumerate()
                    .filter(|&(i, &w)| i != pivot && w != 0)
                    .map(|(i, &w)| (i, w == 1))
                    .collect();
                let map = OdeScaling { pivot, partners };
                if map.transform(domain).is_ok() {
                    *slot = Some(map);
                }
            }
        }
        let mut maps = maps.into_iter().flatten().collect::<Vec<_>>();
        maps.sort_by_key(|s| (s.partners.len(), s.pivot));
        Ok(maps)
    }

    /// Validate and integrate a region in [OdeScaling] coordinates.
    /// For t>0 the checked degrees give identical states at parameters
    /// t^w K and all outputs multiplied by t^-1. Setting t=1/V removes
    /// the pivot from the dynamics. The original prediction is s times
    /// its normalized value, including at a moved observation clock.
    pub fn ode_shape_patch(
        &self,
        scaling: &OdeScaling,
        bounds: &[(f64, f64)],
        anchor: &[f64],
    ) -> Result<OdePatch> {
        self.shape_patients(scaling, bounds, anchor, None)
    }
    /// Evaluate [Self::ode_shape_patch] on the selected patient rows.
    /// Indices must be unique, increasing and in Data order. A bound on
    /// the full cohort must account separately for all remaining rows.
    pub fn ode_shape_subset(
        &self,
        scaling: &OdeScaling,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        subjects: &[usize],
    ) -> Result<OdePatch> {
        self.validate_subjects(subjects)?;
        self.shape_patients(scaling, bounds, anchor, Some(subjects))
    }
    fn shape_patients(
        &self,
        scaling: &OdeScaling,
        bounds: &[(f64, f64)],
        anchor: &[f64],
        subjects: Option<&[usize]>,
    ) -> Result<OdePatch> {
        validate(bounds, self.parameters().len())?;
        let weights = scaling.weights(bounds.len())?;
        if !degrees::verified(self, &weights) {
            return Err(Unsupported("unproved ODE scaling symmetry".into()));
        }
        if anchor.len() != bounds.len()
            || anchor
                .iter()
                .zip(bounds)
                .zip(&weights)
                .any(|((&m, &(l, h)), &w)| !(l <= m && m <= h) || (w != 0 && l <= 0.))
        {
            return Err(Invalid("invalid scaled ODE patch".into()));
        }
        self.build_shape_patch(scaling.pivot, bounds, anchor, subjects)
    }
}
