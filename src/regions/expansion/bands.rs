//! Direct trajectory enclosures. A common positive multiplier on every
//! output can be varied cheaply, without further integration. Only a
//! separately checked symmetry identifies it with a model parameter.
use super::{check_arithmetic, validate, Invalid, RegionalModel, Result, Unresolved, I};
use crate::Censor;
mod censor;
pub use censor::OdeResponseUpper;

#[derive(Clone, Copy, Debug)]
pub(in crate::regions) struct Band {
    pub(in crate::regions) y: f64,
    pub(in crate::regions) prediction: I,
    pub(in crate::regions) inv_sd: I,
    pub(in crate::regions) log_sd: Option<I>,
    pub(in crate::regions) censor: Censor,
}
pub struct OdeBands {
    pub(in crate::regions) rows: Vec<Vec<Band>>,
}

impl std::fmt::Debug for OdeBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeBands")
            .field("patients", &self.rows.len())
            .finish_non_exhaustive()
    }
}
impl RegionalModel {
    /// An independent prediction interval per reading. Only a complete
    /// cohort is returned. Parameter coordinates are those of the original
    /// equations. Set a normalized scale to one *before* calling this.
    pub fn ode_bands(&self, bounds: &[(f64, f64)]) -> Result<Option<OdeBands>> {
        validate(bounds, self.parameters().len())?;
        let bands = self
            .scalar_bands(bounds)
            .or_else(|| self.affine_bands(bounds));
        if let Some(b) = &bands {
            if b.rows.len() != self.subject_count()
                || b.rows.iter().flatten().any(|r| {
                    !r.prediction.is_valid()
                        || !r.inv_sd.is_valid()
                        || r.inv_sd.lower() <= 0.
                        || !r.y.is_finite()
                        || r.log_sd.is_some_and(|x| !x.is_valid())
                })
            {
                return Err(Unresolved("incomplete ODE screen".into()));
            }
        }
        Ok(bands)
    }
    /// Joint conditional log likelihoods in data order. A failure to
    /// obtain a direct interval leaves this box for a different check.
    pub fn ode_screen(&self, bounds: &[(f64, f64)]) -> Result<Option<Vec<I>>> {
        self.ode_bands(bounds)?.map(|b| b.logs(I::ONE)).transpose()
    }
}
/// One patient's log normalization and (observed, prediction) intervals,
/// both in assay SD units. The same positive multiplier can be applied
/// to every prediction on a proven homogeneous submodel.
pub struct GaussianBand {
    pub normalization: I,
    pub readings: Vec<(I, I)>,
}

impl std::fmt::Debug for GaussianBand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianBand")
            .field("readings", &self.readings.len())
            .finish_non_exhaustive()
    }
}
impl OdeBands {
    /// Prepare a cheap repeated scale search on purely measured data.
    /// For pricing with censored readings see [Self::quadratic_upper].
    pub fn gaussians(&self) -> Option<Vec<GaussianBand>> {
        let norm = Self::validate(I::ONE).ok()?;
        self.rows
            .iter()
            .map(|rows| {
                let mut offset = I::ZERO;
                let mut readings = Vec::with_capacity(rows.len());
                for r in rows {
                    offset = offset - norm - r.log_sd?;
                    let y = I::point(r.y) * r.inv_sd;
                    let x = r.prediction * r.inv_sd;
                    if !y.is_valid() || !x.is_valid() {
                        return None;
                    }
                    readings.push((y, x));
                }
                offset.is_valid().then_some(GaussianBand {
                    normalization: offset,
                    readings,
                })
            })
            .collect()
    }
    fn validate(multiplier: I) -> Result<I> {
        check_arithmetic()?;
        if !multiplier.is_valid() || multiplier.lower() <= 0. {
            return Err(Invalid("positive finite multiplier required".into()));
        }
        static NORMALIZER: std::sync::OnceLock<I> = std::sync::OnceLock::new();
        Ok(*NORMALIZER.get_or_init(|| I::point(0.5) * (I::point(2.) * I::pi()).ln()))
    }
    /// Log likelihood enclosures if every prediction is multiplied by
    /// the specified positive factor. Pass one for the original outputs.
    pub fn logs(&self, multiplier: I) -> Result<Vec<I>> {
        let norm = Self::validate(multiplier)?;
        self.rows
            .iter()
            .map(|patient| {
                let mut s = I::ZERO;
                for r in patient {
                    let z = (I::point(r.y) - r.prediction * multiplier) * r.inv_sd;
                    if !z.is_valid() {
                        return Err(Unresolved("residual overflow".into()));
                    }
                    s = s + match (r.censor, r.log_sd) {
                        (Censor::None, Some(ld)) => I::point(-0.5) * z.square() - norm - ld,
                        (Censor::BLOQ, None) => z.log_phi(),
                        (Censor::ALOQ, None) => (-z).log_phi(),
                        _ => return Err(Invalid("mismatched censor type".into())),
                    };
                }
                if s.is_valid() {
                    Ok(s)
                } else {
                    Err(Unresolved("direct log likelihood".into()))
                }
            })
            .collect()
    }
    /// Unverified quadratic profiles c+b*s-a*s²/2 using prediction
    /// midpoints. Arbitrary box midpoints need not correspond to any
    /// one feasible trajectory. Return these for proposal ranking only.
    pub fn trial_quadratics(&self) -> Option<Vec<[f64; 3]>> {
        let norm = 0.5 * std::f64::consts::TAU.ln();
        self.rows
            .iter()
            .map(|rows| {
                let (mut a, mut b, mut c) = (0., 0., 0.);
                for r in rows {
                    let w = r.inv_sd.midpoint();
                    let (p, y) = (r.prediction.midpoint() * w, r.y * w);
                    a += p * p;
                    b += p * y;
                    c -= norm + r.log_sd?.midpoint() + 0.5 * y * y;
                }
                (a.is_finite() && b.is_finite() && c.is_finite()).then_some([a, b, c])
            })
            .collect()
    }
    /// A shared-scale upper bound for fixed assays. For a predicted
    /// interval `[a,b]` and `s > 0` the best possible log density is a constant
    /// minus the squared distance to `[as,bs]` divided by twice the variance.
    /// This is concave in s. Use a tangent at m and sum by patient. The
    /// sum of positive multiples of the exponentials of these tangents is
    /// convex. Its maximum on a closed interval is at a common endpoint.
    /// The two entries for each patient are upper log values only.
    pub fn tangent(&self, multiplier: I) -> Result<Option<Vec<[f64; 2]>>> {
        let norm = Self::validate(multiplier)?;
        let m = I::point(multiplier.midpoint());
        let left = I::point(multiplier.lower()) - m;
        let right = I::point(multiplier.upper()) - m;
        let mut out = Vec::with_capacity(self.rows.len());
        for rows in &self.rows {
            let (mut value, mut slope) = (I::ZERO, I::ZERO);
            for r in rows {
                let Some(ld) = r.log_sd else {
                    // For a positive scale the favorable end of a readout
                    // interval is fixed for an entire censoring tail.
                    let (p, sign) = match r.censor {
                        Censor::BLOQ => (r.prediction.lower(), I::ONE),
                        Censor::ALOQ => (r.prediction.upper(), -I::ONE),
                        Censor::None => return Ok(None),
                    };
                    let dz = -sign * I::point(p) * r.inv_sd;
                    let z = sign * I::point(r.y) * r.inv_sd + m * dz;
                    if !z.is_valid() {
                        return Ok(None);
                    }
                    value = value + z.log_phi();
                    slope = slope + dz * super::score::mills(z, norm);
                    continue;
                };
                value = value - norm - ld;
                for (p, positive) in [(r.prediction.lower(), false), (r.prediction.upper(), true)] {
                    let p = I::point(p);
                    let z = (I::point(r.y) - m * p) * r.inv_sd;
                    if !z.is_valid() {
                        return Ok(None);
                    }
                    let t = if positive {
                        I::new(z.lower().max(0.), z.upper().max(0.))
                    } else {
                        I::new(z.lower().min(0.), z.upper().min(0.))
                    };
                    value = value - I::point(0.5) * t.square();
                    slope = slope + t * p * r.inv_sd;
                }
            }
            let (l, h) = (value + slope * left, value + slope * right);
            if !(l.is_valid() && h.is_valid()) {
                return Ok(None);
            }
            out.push([l.upper(), h.upper()]);
        }
        Ok(Some(out))
    }
}

/// A measured patient's standardized observations and certified
/// *residual* jets in the normalized model. A row is (y/sd, (y−μ)/sd).
/// Only shape displacements apply. Set the scale displacement to zero.
/// The Gaussian log normalizer here includes every measured reading.
pub struct GaussianPatch<'a> {
    pub normalization: I,
    pub readings: Vec<(I, &'a super::OdeExpansion)>,
}

impl std::fmt::Debug for GaussianPatch<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianPatch")
            .field("readings", &self.readings.len())
            .finish_non_exhaustive()
    }
}
impl super::OdePatch {
    /// Expose a reusable, unscaled trajectory expansion only when the
    /// independent scale symmetry and pivot were proved for this patch.
    pub fn scaled_gaussians(&self, pivot: usize) -> Option<Vec<GaussianPatch<'_>>> {
        if self.pivot != Some(pivot) || check_arithmetic().is_err() {
            return None;
        }
        self.gaussian_rows()
    }
    /// Standardized observations and residuals on a physical or
    /// normalized box with no implicit pivot. There is no assumption
    /// about a common multiplier or its relation to the model here.
    pub fn measured(&self) -> Option<Vec<GaussianPatch<'_>>> {
        if self.pivot.is_some() || check_arithmetic().is_err() {
            return None;
        }
        self.gaussian_rows()
    }
    fn gaussian_rows(&self) -> Option<Vec<GaussianPatch<'_>>> {
        self.patients
            .iter()
            .map(|rows| {
                let mut offset = I::ZERO;
                let mut readings = Vec::with_capacity(rows.len());
                for r in rows {
                    offset = offset - self.normalizer - r.log_sd?;
                    readings.push((r.observed, &r.z));
                }
                offset.is_valid().then_some(GaussianPatch {
                    normalization: offset,
                    readings,
                })
            })
            .collect()
    }
}
