//! Directed clock functions for a regional expansion. The scalar replay
//! and fallback keep the independently rounded, full-precision path.
use super::{intersect, Coefficients, I};

// Derivative k of phi_2(t) = integral_0^1 (1-x) exp(t x) dx.
// The nth Taylor coefficient is 1/(n! (n+k+1)(n+k+2)).
// For n<=15, k<=2 the integer denominator is below 2^53.
// At |t|<=1/2 the tail is bounded by
// (1/2)^16/(16!*17*18)/(1-1/34) < 2^-64.
// Every Horner partial has magnitude below two, so each coefficient,
// product and sum has absolute error <= 2^-53. Geometric accumulation
// gives less than 6*2^-53+2^-64 < 2^-50 including the tail.
const fn coefficients() -> [[f64; 16]; 3] {
    let mut a = [[0.; 16]; 3];
    let mut k = 0;
    while k < 3 {
        let mut f = 1_u64;
        let mut n = 0;
        while n <= 15 {
            if n > 0 {
                f *= n as u64;
            }
            a[k][n] = 1. / ((n + k + 1) as u64 * (n + k + 2) as u64 * f) as f64;
            n += 1;
        }
        k += 1;
    }
    a
}
const COEFF: [[f64; 16]; 3] = coefficients();
pub(super) fn moment(u: I, k: usize) -> I {
    if !u.is_valid() || u.magnitude() > 0.5 || k > 2 {
        return I::INVALID;
    }
    if u == I::ZERO && k == 0 {
        return I::point(0.5);
    }
    let endpoint = |x: f64| {
        let mut p = COEFF[k][15];
        for &t in COEFF[k][..15].iter().rev() {
            p = t + x * p;
        }
        p
    };
    let pad = 4. * f64::EPSILON;
    let a = endpoint(u.lower());
    let b = if u.lower() == u.upper() {
        a
    } else {
        endpoint(u.upper())
    };
    I::new((a - pad).next_down(), (b + pad).next_up())
}
fn basis(u: I) -> Option<(I, I, I)> {
    if !u.is_valid() {
        return None;
    }
    if u.magnitude() <= 0.5 {
        let q = moment(u, 0);
        let p = I::ONE + u * q;
        return Some((I::ONE + u * p, p, q));
    }
    let e = u.fast_exp();
    let p = (e - I::ONE) / u;
    let q = (p - I::ONE) / u;
    (e.is_valid() && p.is_valid() && q.is_valid()).then_some((e, p, q))
}
impl Coefficients {
    // At a proposed artificial time z0 the exact remaining physical
    // duration is h−T(z0). Every intermediate rate stays between a/c
    // and b. This applies also to a negative correction since both
    // points lie on the nonnegative-time branch. Then T' = c + X>0.
    fn local(self) -> Option<(I, I)> {
        if !self.valid() {
            return None;
        }
        let Self { a, b, c, x, h } = self;
        let guess = I::point(self.guess());
        if !guess.is_valid() || guess.lower() < 0. {
            return None;
        }
        let (e, p, q) = basis(b * guess)?;
        let at = x * e + a * guess * p;
        let difference = h - guess * (c + x * p + a * guess * q);
        let rate = (a / c).hull(b);
        let correction = at + rate * difference;
        let upper = x + I::new(0., h.upper()) * rate;
        if !upper.is_valid() || !correction.is_valid() || !at.is_valid() {
            return None;
        }
        let y = intersect(correction, I::new(0., upper.upper()));
        if !y.is_valid() {
            return None;
        }
        // The flow of a smooth scalar autonomous equation is monotone
        // in physical time on this orbit, so X stays in hull(at,y).
        let root = intersect(
            guess + difference / (c + at.hull(y)),
            I::new(0., (h / c).upper()),
        );
        if !root.is_valid() {
            return None;
        }
        let (exp, first, _) = basis(b * root)?;
        let y = intersect(y, x * exp + a * root * first);
        y.is_valid().then_some((root, y))
    }
    pub(super) fn regional(self) -> Option<(I, I)> {
        let (z, mut y) = self.local()?;
        let damping = self.a - self.b * self.c;
        if damping.is_valid()
            && damping.lower() >= 0.
            && self.x.lower() < self.x.upper()
            && y.upper() - y.lower() > 1.1 * (self.x.upper() - self.x.lower())
        {
            let mid = I::point(self.x.midpoint());
            let center = Self { x: mid, ..self }.local()?.1;
            y = intersect(y, center + I::new(0., 1.) * (self.x - mid));
        }
        y.is_valid().then_some((z, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directed_small_moments_cover_the_independent_series() {
        for n in -1024..=1024 {
            let u = I::point(n as f64 / 2048.);
            for k in 0..3 {
                let r = super::super::phi(u, 2, k);
                let m = moment(u, k);
                assert!(intersect(m, r).is_valid() && m.upper() - m.lower() < 4e-15);
            }
        }
        assert!(!moment(I::point(0.5_f64.next_up()), 0).is_valid());
    }
    #[test]
    fn local_clock_overlaps_interval_newton_including_equilibrium_and_washout() {
        for a in [0., 1e-4, 1., 2., 400.] {
            for b in [-100., -1., -1e-10, 0., 1e-10, 0.2, 12.] {
                for h in [0.001, 0.5, 1., 8.] {
                    for x in [0., 0.5, 1., 50.] {
                        let f = Coefficients {
                            a: I::point(a),
                            b: I::point(b),
                            c: I::point(2.),
                            x: I::point(x),
                            h: I::point(h),
                        };
                        let (u, y) = f.regional().unwrap();
                        let (t, z) = f.solve().unwrap();
                        assert!(
                            intersect(t, u).is_valid() && intersect(y, z).is_valid(),
                            "{a},{b},{x},{h}"
                        );
                    }
                }
            }
        }
    }
}
