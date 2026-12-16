//! Directed log-CDF and inverse Mills enclosures on frequently repeated
//! child boxes. Only segments of width <=1/128 around dyadic centers
//! are used. Scalar likelihood replay always uses MPFR directly.
use super::{mills, I};
use std::sync::OnceLock;

const ORDER: usize = 9;
const COUNT: usize = 4097;
const STEP: f64 = 1. / 128.;
static TILES: [OnceLock<Option<Tile>>; COUNT] = [const { OnceLock::new() }; COUNT];
struct Tile {
    center: I,
    log: I,
    series: [I; ORDER + 1],
}
// M=φ/Φ satisfies M'=−M(x+M). Coefficient k is M^(k)/k!.
// M' in [-1,0] follows from the one-sided truncated Gaussian variance.
fn coefficients(x: I, m: I) -> [I; ORDER + 1] {
    let mut a = [I::ZERO; ORDER + 1];
    a[0] = m;
    for j in 0..ORDER {
        let mut b = x * a[j];
        if j > 0 {
            b = b + a[j - 1];
        }
        for r in 0..=j {
            b = b + a[r] * a[j - r];
        }
        a[j + 1] = -b / I::point((j + 1) as f64);
    }
    a
}
impl Tile {
    fn new(t: f64) -> Option<Self> {
        let c = I::point(t);
        let y = c.log_phi();
        let normalizer = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let slope = mills(c, normalizer);
        if !y.is_valid() || !slope.is_valid() {
            return None;
        }
        let mut exact = coefficients(c, slope);
        let radius = I::symmetric(STEP / 2.);
        let tube = coefficients(c + radius, slope + radius);
        // Keep derivatives through order eight at the center. For
        // the ninth use the whole tube, including both endpoints.
        exact[ORDER] = tube[ORDER];
        exact.iter().all(|x| x.is_valid()).then_some(Self {
            center: c,
            log: y,
            series: exact,
        })
    }
    fn value(&self, t: f64) -> Option<(I, I)> {
        let h = I::point(t) - self.center;
        // A nextafter pad on the difference can put exact half steps
        // beyond the tube. Redo that subtraction exactly by Sterbenz
        // (or use the input itself if the center is zero).
        let h = if h.magnitude() > STEP / 2. {
            let d = t - self.center.lower();
            if d.abs() > STEP / 2. {
                return None;
            }
            I::point(d)
        } else {
            h
        };
        let mut m = self.series[ORDER];
        let mut p = m / I::point((ORDER + 1) as f64);
        for k in (0..ORDER).rev() {
            m = self.series[k] + h * m;
            p = self.series[k] / I::point((k + 1) as f64) + h * p;
        }
        let y = self.log + h * p;
        if !y.is_valid() || !m.is_valid() {
            return None;
        }
        let y = I::new(y.lower(), y.upper().min(0.));
        let m = I::new(m.lower().max(0.), m.upper());
        (y.is_valid() && m.is_valid()).then_some((y, m))
    }
}
fn at(x: f64) -> Option<(I, I)> {
    if !x.is_finite() || x.abs() > 16. {
        return None;
    }
    let n = (x / STEP).round() as i32;
    TILES[(n + 2048) as usize]
        .get_or_init(|| Tile::new(n as f64 * STEP))
        .as_ref()?
        .value(x)
}
pub(super) fn range(x: I, norm: I) -> (I, I) {
    if x.is_valid() && x.lower() >= -16. && x.upper() <= 16. {
        if let (Some((a, b)), Some((c, d))) = (at(x.lower()), at(x.upper())) {
            let log = I::new(a.lower(), c.upper());
            let slope = I::new(d.lower(), b.upper());
            if log.is_valid() && slope.is_valid() {
                return (log, slope);
            }
        }
    }
    (x.log_phi(), mills(x, norm))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_directed_mpfr_near_ties_and_tails() {
        let n = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        for j in -128..=128 {
            for dx in [-0.5, -0.49, -0.25, 0., 0.25, 0.499, 0.5] {
                let x = (16. * (j as f64) + dx) * STEP;
                let u = I::point(x);
                let (l, m) = range(u, n);
                let log = u.log_phi();
                let slope = mills(u, n);
                for (a, b) in [(l, log), (m, slope)] {
                    assert!(
                        super::super::intersect(a, b).is_valid(),
                        "{x:?} {a:?} {b:?}"
                    );
                    assert!(a.upper() - a.lower() < 1e-10, "{a:?}");
                }
            }
        }
    }
    #[test]
    fn extrema_of_opposite_monotonicity_come_from_opposite_endpoints() {
        let norm = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let (log, slope) = range(I::new(-15.84, 12.32), norm);
        for x in [-15., -0.1, 0., 2., 11.] {
            let l = I::point(x).log_phi();
            let m = mills(I::point(x), norm);
            assert!(log.contains(l.midpoint()) && slope.contains(m.midpoint()));
        }
    }
}
