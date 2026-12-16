//! Log-CDF upper bounds in the same quadratic form as measured rows.
//! The artificial reading can vary across the box. All uses must take
//! a supremum over its interval. It is never a likelihood for replay.
use super::{Band, Censor, GaussianBand, OdeBands, I};
mod joint;
pub use joint::OdeResponseUpper;

// g(z) = log Phi(z) + z^2 / 2 is convex. Indeed, up to a constant
// it is the log of the integral of exp(zu-u²/2) for u>=0. For any b>=l,
// g(z) - bz + b²/2 on [l,min(h,b)] is bounded at its endpoints.
// On [b,h], when nonempty, use monotonicity of log Phi. Thus
// log Phi(z) <= c - dist(z, [b,max(h,b)])²/2 for all z in [l,h].
fn upper(z: I) -> Option<(I, I)> {
    if !z.is_valid() {
        return None;
    }
    let (a, t) = (I::point(z.lower()), I::point(z.upper()));
    let (l, h) = (a.log_phi(), t.log_phi());
    // An uninformative but rigorous cap for a tail if the endpoint
    // evaluation or the interpolation cannot be represented.
    let flat = Some((
        z,
        if h.is_valid() {
            I::point(h.upper().min(0.))
        } else {
            I::ZERO
        },
    ));
    if !l.is_valid() || !h.is_valid() {
        return flat;
    }
    let width = z.upper() - z.lower();
    if width == 0. || !width.is_finite() {
        return flat;
    }
    let delta = (h.midpoint() - l.midpoint()).max(0.);
    // The following root is only a trial. Both endpoints, including
    // the case of a zero-width right residual, are checked below.
    let b = if delta >= 0.5 * width * width {
        z.midpoint() + delta / width
    } else {
        z.lower() + (2. * delta).sqrt()
    };
    if !b.is_finite() || b < z.lower() {
        return flat;
    }
    let contact = I::point(b);
    let half = I::point(0.5);
    let left = l + half * (a - contact).square();
    let right = if b <= z.upper() {
        h
    } else {
        h + half * (t - contact).square()
    };
    if !left.is_valid() || !right.is_valid() {
        return flat;
    }
    let c = left.upper().max(right.upper());
    Some((I::new(b, b.max(z.upper())), I::point(c)))
}

impl OdeBands {
    /// An **upper** for pricing nonnegative scale rectangles, including
    /// either direction of Gaussian censoring. Each entry is in assay
    /// units. For scale `t = scales[second[i][j] as usize]`, maximize
    /// `normalization - sum((y - t * x)^2)/2` over the returned intervals.
    ///
    /// Intervals for x enclose the actual unscaled readout. The y
    /// intervals can represent a virtual threshold for a tail. This is
    /// an upper only on the stated scales. Never use as a point score,
    /// lower bound, or source of responses. Use `logs` for exact replay.
    pub fn quadratic_upper(
        &self,
        scales: [I; 2],
        second: &[Vec<bool>],
    ) -> Option<Vec<GaussianBand>> {
        let norm = Self::validate(I::ONE).ok()?;
        if self.rows.len() != second.len() || scales.iter().any(|u| !u.is_valid() || u.lower() < 0.)
        {
            return None;
        }
        self.rows
            .iter()
            .zip(second)
            .map(|(patient, flags)| {
                if patient.len() != flags.len() {
                    return None;
                }
                let mut c = I::ZERO;
                let mut readings = Vec::with_capacity(patient.len());
                for (
                    &Band {
                        y,
                        prediction,
                        inv_sd,
                        log_sd,
                        censor,
                    },
                    &flag,
                ) in patient.iter().zip(flags)
                {
                    let x = prediction * inv_sd;
                    let mut obs = I::point(y) * inv_sd;
                    if !obs.is_valid() || !x.is_valid() {
                        return None;
                    }
                    match (censor, log_sd) {
                        (Censor::None, Some(ld)) => c = c - norm - ld,
                        (Censor::BLOQ | Censor::ALOQ, None) => {
                            let sign = if censor == Censor::BLOQ {
                                I::ONE
                            } else {
                                -I::ONE
                            };
                            let z = sign * (obs - scales[usize::from(flag)] * x);
                            let (contact, peak) = upper(z)?;
                            obs = obs - sign * contact;
                            c = c + peak;
                        }
                        _ => return None,
                    }
                    if !obs.is_valid() {
                        return None;
                    }
                    readings.push((obs, x));
                }
                c.is_valid().then_some(GaussianBand {
                    normalization: c,
                    readings,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_cdf_directions_have_a_checked_quadratic_majorant() {
        for u in [-100., -40., -16., -8., -3., -0.1, 0., 0.25, 4., 16., 100.] {
            for w in [0., f64::EPSILON, 1e-8, 0.125, 2., 10., 46., 200.] {
                let z = I::new(u, u + w);
                let (contact, c) = upper(z).unwrap();
                for j in 0..=32 {
                    let t = (u + w * j as f64 / 32.).clamp(z.lower(), z.upper());
                    let value = I::point(t);
                    let top = c - I::point(0.5) * (value - contact).square();
                    let truth = value.log_phi();
                    assert!(
                        top.is_valid() && truth.is_valid() && top.upper() >= truth.lower(),
                        "{z:?} {t} {top:?} {truth:?} {contact:?}"
                    );
                }
            }
        }
        let (contact, c) = upper(I::new(-1., 0.)).unwrap();
        assert!(contact.lower() > 0. && c.upper() < 0.);
        let (contact, c) = upper(I::new(0., 100.)).unwrap();
        assert_eq!(contact.upper(), 100.);
        assert!(c.upper() < 1e-12 && contact.lower() > 1.);
        assert!(upper(I::ONE / I::ZERO).is_none());
    }
    #[test]
    fn irregular_assays_and_signed_predictions_include_zero_on_either_scale() {
        let make = |censor, mu: I| Band {
            y: -0.75,
            prediction: mu,
            inv_sd: I::point(4.),
            log_sd: None,
            censor,
        };
        let b = OdeBands {
            rows: vec![vec![
                make(Censor::BLOQ, I::new(-2., -1.)),
                make(Censor::ALOQ, I::new(-1., 1.)),
            ]],
        };
        let axes = [I::new(0.125, 0.75), I::new(0., 1.5)];
        let mask = [vec![false, true]];
        let major = b.quadratic_upper(axes, &mask).unwrap();
        assert!(b.gaussians().is_none());
        assert!(b.quadratic_upper(axes, &[vec![false]]).is_none());
        assert!(b.quadratic_upper([-I::ONE, I::ONE], &mask).is_none());
        let r = &major[0];
        for i in 0..=16 {
            for j in 0..=16 {
                let m = I::point(0.125 + 0.625 * i as f64 / 16.);
                let n = I::point(1.5 * j as f64 / 16.);
                for (p, q) in [(-2., -1.), (-1., 1.), (-1.5, 0.125), (-1.75, -0.5)] {
                    let a = I::point(-3.) - m * I::point(4. * p);
                    let t = n * I::point(4. * q) - I::point(-3.);
                    let truth = a.log_phi() + t.log_phi();
                    let bound = r.normalization
                        - I::point(0.5)
                            * ((r.readings[0].0 - m * I::point(4. * p)).square()
                                + (r.readings[1].0 - n * I::point(4. * q)).square());
                    assert!(bound.is_valid() && truth.is_valid() && bound.upper() >= truth.lower());
                }
            }
        }
    }
}
