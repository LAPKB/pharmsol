//! Rigorous time inversion for dx/dt=(a+b x)/(c+x), x(0)>=0,
//! c>0 and a>=0. A floating-point guess is never used as a proof.
use super::{intersect, I};

#[derive(Clone, Copy)]
pub(super) struct Coefficients {
    pub a: I,
    pub b: I,
    pub c: I,
    pub x: I,
    pub h: I,
}

// phi_r(u)^(k) = integral_0^1 s^k (1-s)^(r-1) exp(su) ds, r=1,2.
// Monotone even for negative u. Near zero sum the convergent Taylor
// series, including a geometric tail on both sides.
fn endpoint(t: f64, r: usize, k: usize) -> I {
    let u = I::point(t);
    if t.abs() <= 0.5 {
        let denom = (k + 1..=k + r).product::<usize>();
        let mut term = I::point(denom as f64).reciprocal();
        if t == 0. {
            return term;
        }
        let mut sum = term;
        for n in 1..=24 {
            term = term * u * I::point((n + k) as f64) / I::point((n * (n + k + r)) as f64);
            sum = sum + term;
            if term.magnitude() < 1e-19 {
                break;
            }
        }
        // Every subsequent term is at most half the preceding one.
        return sum + I::symmetric(term.magnitude());
    }
    let e = u.exp();
    let mut lower = [e; 3];
    for _ in 1..=r {
        lower[0] = (lower[0] - I::ONE) / u;
        for j in 1..=k {
            lower[j] = (lower[j] - I::point(j as f64) * lower[j - 1]) / u;
        }
    }
    lower[k]
}
pub(super) fn phi(t: I, r: usize, k: usize) -> I {
    debug_assert!((1..=2).contains(&r) && k <= 2);
    if !t.is_valid() {
        return I::INVALID;
    }
    let lo = endpoint(t.lower(), r, k);
    let hi = if t.lower() == t.upper() {
        lo
    } else {
        endpoint(t.upper(), r, k)
    };
    if !lo.is_valid() || !hi.is_valid() {
        return I::INVALID;
    }
    I::new(lo.lower().max(0.), hi.upper())
}

impl Coefficients {
    pub fn valid(self) -> bool {
        [self.a, self.b, self.c, self.x, self.h]
            .iter()
            .all(|u| u.is_valid())
            && self.a.lower() >= 0.
            && self.c.lower() > 0.
            && self.x.lower() >= 0.
            && self.h.lower() > 0.
    }
    pub(super) fn guess(self) -> f64 {
        let (a, b, c, x, h) = (
            self.a.midpoint(),
            self.b.midpoint(),
            self.c.midpoint(),
            self.x.midpoint(),
            self.h.midpoint(),
        );
        let (mut l, mut r) = (0., h / c);
        let mut z = h / (c + x);
        for iteration in 0..90 {
            let u = b * z;
            let (g1, g2) = if u.abs() < 1e-5 {
                (
                    1. + u * (0.5 + u * (1. / 6. + u / 24.)),
                    0.5 + u * (1. / 6. + u * (1. / 24. + u / 120.)),
                )
            } else {
                let one = u.exp_m1() / u;
                (one, (one - 1.) / u)
            };
            let f = z * (c + x * g1 + a * z * g2) - h;
            if f.abs() <= h * 5e-16 {
                break;
            }
            if f < 0. {
                l = z;
            } else {
                r = z;
            }
            let step = z - f / (c + x * u.exp() + a * z * g1);
            if step == z {
                break;
            }
            // With large positive bz, Newton can reduce bz by only
            // one per step. Bisect on a stalled or overflowing trial.
            let stalled = iteration >= 16 || (u > 8. && (step - z).abs() < 0.1 * (r - l));
            z = if !stalled && l < step && step < r {
                step
            } else {
                l.midpoint(r)
            };
        }
        z
    }
    pub fn envelope(self) -> Option<(I, I)> {
        if !self.valid() {
            return None;
        }
        // F(x) is a convex combination of a/c and b for x>=0.
        let rate = self.a / self.c;
        if !rate.is_valid() {
            return None;
        }
        let end = self.x + self.h * I::point(rate.upper().max(self.b.upper()));
        if !end.is_valid() {
            return None;
        }
        let m = I::new(0., end.upper());
        let z = self.h / (self.c + m);
        if !z.is_valid() {
            return None;
        }
        Some((I::new(z.lower().max(0.), z.upper()), m))
    }
    pub fn at(self, z: I) -> I {
        let u = self.b * z;
        let x = self.x * u.exp() + self.a * z * phi(u, 1, 0);
        if !x.is_valid() {
            return I::INVALID;
        }
        I::new(x.lower().max(0.), x.upper())
    }
    fn residual(self, z: I) -> I {
        let u = self.b * z;
        z * (self.c + self.x * phi(u, 1, 0) + self.a * z * phi(u, 2, 0)) - self.h
    }
    fn invert(self) -> Option<(I, I)> {
        let (bracket, maximum) = self.envelope()?;
        let seed = I::point(self.guess().clamp(bracket.lower(), bracket.upper()));
        let f = self.residual(seed);
        if !f.is_valid() {
            return None;
        }
        // T'(z)=c+x(z)>=c for z>=0. A first enclosure using only
        // this lower bound, then one interval Newton contraction.
        let radius = (I::point(f.magnitude()) / self.c).upper();
        let initial = intersect(bracket, seed + I::symmetric(radius));
        if !initial.is_valid() {
            return None;
        }
        let derivative = self.c + self.at(initial.hull(seed));
        let z = intersect(initial, seed - f / derivative);
        if !z.is_valid() {
            return None;
        }
        let y = intersect(self.at(z), maximum);
        y.is_valid().then_some((z, y))
    }
    pub fn solve(self) -> Option<(I, I)> {
        let (z, mut y) = self.invert()?;
        // A contracting scalar flow cannot amplify incoming width.
        // Re-evaluate only when this narrowing can affect the result.
        let slope = self.b * self.c - self.a;
        if slope.is_valid()
            && slope.upper() <= 0.
            && self.x.lower() < self.x.upper()
            && y.upper() - y.lower() > 1.1 * (self.x.upper() - self.x.lower())
        {
            let mid = I::point(self.x.midpoint());
            let tight = Self { x: mid, ..self }.invert()?.1 + I::new(0., 1.) * (self.x - mid);
            y = intersect(y, tight);
        }
        y.is_valid().then_some((z, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn monotone_moments_at_zero_match_both_sides() {
        for (r, k, den) in [
            (1, 0, 1.),
            (1, 1, 2.),
            (1, 2, 3.),
            (2, 0, 2.),
            (2, 1, 6.),
            (2, 2, 12.),
        ] {
            let z = phi(I::symmetric(1e-12), r, k);
            assert!(z.contains(1. / den) && z.upper() - z.lower() < 1e-10);
        }
        // The large-argument recurrence must not miss the origin.
        assert!(!phi(I::new(-10000., -1.), 2, 2).contains(0.));
    }
}
