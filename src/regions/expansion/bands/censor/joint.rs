use super::super::GaussianBand;
use super::upper;
use crate::regions::expansion::{
    algebra::{intersect, pairs},
    AffineReadout, OdePatch, I,
};

// A quadratic touching at t with a verified curvature for the
// entire residual interval. The peak is f(t)+M(t)^2/(2k).
fn curved(z: I, trial: f64, normalizer: I) -> Option<(I, I, I)> {
    if !z.is_valid() || !trial.is_finite() {
        return None;
    }
    let t = I::point(trial.clamp(z.lower(), z.upper()));
    let (a, m, k) = crate::regions::expansion::score::contact(t.lower(), z.upper(), normalizer)?;
    if k <= 1e-6 {
        return None;
    }
    let factor = I::point(k).sqrt();
    let w = m / factor;
    let shift = factor * t + w;
    let peak = a + I::point(0.5) * w.square();
    (shift.is_valid() && peak.is_valid() && peak.upper() < 1e4).then_some((factor, shift, peak))
}

/// An upper for pricing two response multipliers. Both components use
/// signed assay units. An upper tail reverses observation AND prediction.
/// An interval-valued observation is a virtual threshold for pricing only.
/// Each affine form is centered at the requested subcell midpoint.
pub struct OdeResponseUpper {
    pub bands: Vec<GaussianBand>,
    pub forms: Vec<Vec<AffineReadout>>,
}
impl OdePatch {
    /// Form signed quadratic majorants for predictions in this patch,
    /// after multiplying each by its indicated positive response scale.
    /// The caller must separately justify that scale relation. This
    /// routine does not use a physical parameter value as a score.
    pub fn response_upper(
        &self,
        cell: &[(f64, f64)],
        scales: [I; 2],
        second: &[Vec<bool>],
    ) -> Option<OdeResponseUpper> {
        self.response_majorant(cell, scales, second, None)
    }

    /// As in [Self::response_upper], but use a fixed contact and a
    /// verified curvature bound when available. The response, virtual
    /// threshold and all affine coefficients then use the same changed
    /// units. These rows are valid for upper pricing only.
    pub fn response_contact(
        &self,
        cell: &[(f64, f64)],
        scales: [I; 2],
        second: &[Vec<bool>],
        at: [f64; 2],
    ) -> Option<OdeResponseUpper> {
        self.response_majorant(cell, scales, second, Some(at))
    }

    fn response_majorant(
        &self,
        cell: &[(f64, f64)],
        scales: [I; 2],
        second: &[Vec<bool>],
        at: Option<[f64; 2]>,
    ) -> Option<OdeResponseUpper> {
        if self.pivot.is_some()
            || second.len() != self.patients.len()
            || scales.iter().any(|u| !u.is_valid() || u.lower() <= 0.)
        {
            return None;
        }
        let v = self.displacement(cell).ok()?;
        let mid = cell
            .iter()
            .map(|&(l, h)| I::point(l.midpoint(h)))
            .collect::<Vec<_>>();
        let shift = mid
            .iter()
            .zip(&self.center)
            .map(|(&m, &x)| m - I::point(x))
            .collect::<Vec<_>>();
        let local = mid
            .iter()
            .zip(cell)
            .map(|(&m, &(l, h))| I::new(l, h) - m)
            .collect::<Vec<_>>();
        let mut bands = Vec::new();
        let mut forms = Vec::new();
        for (patient, mask) in self.patients.iter().zip(second) {
            if patient.len() != mask.len() {
                return None;
            }
            let mut normalization = I::ZERO;
            let mut readings = Vec::new();
            let mut lines = Vec::new();
            for (r, &flag) in patient.iter().zip(mask) {
                let z = &r.z;
                if z.gradient.len() != v.len() || z.curvature.len() != v.len() * (v.len() + 1) / 2 {
                    return None;
                }
                // Rewrite z0 + g·v + v'Cv around v=m+u before
                // enclosing the square. No common residual is dropped.
                let mut offset = r.observed - z.value;
                let mut direction = z.gradient.iter().map(|&x| -x).collect::<Vec<_>>();
                for (&g, &x) in z.gradient.iter().zip(&shift) {
                    offset = offset - g * x;
                }
                for ((i, j), &c) in pairs(v.len()).zip(&z.curvature) {
                    if i == j {
                        offset = offset - c * (shift[i].square() + local[i].square());
                        direction[i] = direction[i] - I::point(2.) * c * shift[i];
                    } else {
                        let w = I::point(2.) * c;
                        offset = offset - w * (shift[i] * shift[j] + local[i] * local[j]);
                        direction[i] = direction[i] - w * shift[j];
                        direction[j] = direction[j] - w * shift[i];
                    }
                }
                let line = direction
                    .iter()
                    .zip(&local)
                    .fold(offset, |s, (&d, &h)| s + d * h);
                let mut x = intersect(r.observed - z.range(&v), line);
                if !x.is_valid() || !line.is_valid() || !offset.is_valid() {
                    return None;
                }
                let mut y = r.observed;
                if let Some(sd) = r.log_sd {
                    normalization = normalization - self.normalizer - sd;
                } else {
                    let j = usize::from(flag);
                    let range = y - scales[j] * x;
                    if let Some((factor, shift, peak)) = at.and_then(|v| {
                        let t = y.midpoint() - v[j] * offset.midpoint();
                        curved(range, t, self.normalizer)
                    }) {
                        x = factor * x;
                        y = factor * y - shift;
                        offset = factor * offset;
                        for u in &mut direction {
                            *u = factor * *u;
                        }
                        normalization = normalization + peak;
                    } else {
                        let (contact, peak) = upper(range)?;
                        y = y - contact;
                        normalization = normalization + peak;
                    }
                }
                if !y.is_valid()
                    || !x.is_valid()
                    || !offset.is_valid()
                    || direction.iter().any(|a| !a.is_valid())
                    || !normalization.is_valid()
                {
                    return None;
                }
                readings.push((y, x));
                lines.push(AffineReadout { offset, direction });
            }
            bands.push(GaussianBand {
                normalization,
                readings,
            });
            forms.push(lines);
        }
        Some(OdeResponseUpper { bands, forms })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn curved_contact_dominates_the_actual_tail_over_the_entire_interval() {
        let n = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let mut useful = 0;
        for l in [-80., -40., -17., -3., -0.125, 0., 0.5, 2., 5., 12.] {
            for w in [0., 1e-14, 0.125, 0.5, 1.5, 3., 5., 12., 32.] {
                let z = I::new(l, l + w);
                for at in [l - 0.5, l, z.midpoint(), z.upper(), z.upper() + 0.5] {
                    let Some((r, q, peak)) = curved(z, at, n) else {
                        continue;
                    };
                    useful += 1;
                    let eval = |t: I| peak - I::point(0.5) * (r * t - q).square();
                    let t = I::point(at.clamp(z.lower(), z.upper()));
                    let y = eval(t);
                    let exact = t.log_phi();
                    assert!(
                        y.is_valid() && y.lower() <= exact.upper() && y.upper() >= exact.lower()
                    );
                    for j in 0..=32 {
                        let w = I::point((l + j as f64 * (w / 32.)).clamp(z.lower(), z.upper()));
                        let y = eval(w);
                        assert!(
                            y.is_valid() && y.upper() >= w.log_phi().lower(),
                            "{z:?} {w:?} {r:?}"
                        );
                    }
                }
            }
        }
        assert!(useful > 120);
    }
}
