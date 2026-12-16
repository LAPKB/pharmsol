//! Optional Jacobian tightening in one state coordinate at a time.
//! Parameters, time and the other coordinates are held fixed in each
//! identity, then enclosed by the same intervals as the original tape.
use super::{Row, Vector, I};

/// The original interval derivative and domain check stay mandatory.
pub(super) fn intersect(original: I, extra: I) -> I {
    if !original.is_valid() || !extra.is_valid() {
        return original;
    }
    I::new(
        original.lower().max(extra.lower()),
        original.upper().min(extra.upper()),
    )
}

/// A structural representation C x^k in the selected coordinate.
/// Degree overflow or an unavailable auxiliary coefficient simply
/// declines this optional representation.
#[derive(Clone, Copy)]
pub(super) struct Power {
    k: u16,
    c: I,
}

impl Power {
    fn new(k: u16, c: I) -> Option<Self> {
        c.is_valid().then_some(Self { k, c })
    }

    pub(super) fn constant(c: I) -> Option<Self> {
        Self::new(0, c)
    }
    pub(super) fn variable() -> Option<Self> {
        Self::new(1, I::ONE)
    }

    pub(super) fn add(self, b: Self, subtract: bool) -> Option<Self> {
        if self.k != b.k {
            return None;
        }
        Self::new(self.k, if subtract { self.c - b.c } else { self.c + b.c })
    }

    pub(super) fn product(self, b: Self, square: bool) -> Option<Self> {
        Self::new(
            self.k.checked_add(b.k)?,
            if square {
                self.c.square()
            } else {
                self.c * b.c
            },
        )
    }

    pub(super) fn quotient(self, b: Self) -> Option<Self> {
        Self::new(self.k.checked_sub(b.k)?, self.c / b.c)
    }

    pub(super) fn tighten(self, denominator: &Row, x: &Vector<I>, i: usize, u: I, prior: I) -> I {
        if self.k == 0 {
            return prior;
        }
        let k = I::point(f64::from(self.k));
        let v = denominator.derivative[i];
        let d = denominator.value;
        // x U' = k U permits cancellation without dividing by x.
        if let Some(b) = denominator.power[i] {
            let difference = I::point(f64::from(self.k) - f64::from(b.k));
            return intersect(prior, u * difference / (k * d));
        }
        let Some(mut offset) = denominator.origin else {
            return intersect(prior, u * (d - v * x[i] / k) / d.square());
        };
        for (j, &s) in x.iter().enumerate() {
            if j != i {
                offset = offset + denominator.derivative[j] * s;
            }
        }
        let km1 = I::point(f64::from(self.k - 1));
        let adjusted = u * (offset + (km1 / k) * v * x[i]) / d.square();
        let bound = intersect(prior, adjusted);
        if self.k > 8 {
            return bound;
        }

        // For f=C x^k/(B+A x), k>=2, the second derivative is
        // C x^(k-2)/(B+A x)^3 times
        // k(k-1)B² + 2k(k-2)BAx + (k-1)(k-2)A²x² >= 0.
        // For k=2 the latter is 2B². For k>2 its discriminant
        // in Ax is -4k(k-2)B². Hence f' is monotone on each side
        // of zero. For k=1, f'=CB/(B+A x)^2 is already monotone.
        // The entire original denominator has been checked.
        let endpoint = |at: f64| {
            let s = I::point(at);
            let mut y = self.c;
            for _ in 1..self.k {
                y = y * s;
            }
            y * (k * offset + km1 * v * s) / (offset + v * s).square()
        };
        let lo = endpoint(x[i].lower());
        let hi = endpoint(x[i].upper());
        if !lo.is_valid() || !hi.is_valid() {
            return bound;
        }
        let mut hull = lo.hull(hi);
        if self.k > 1 && x[i].contains(0.) {
            hull = hull.hull(I::ZERO);
        }
        intersect(bound, hull)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Equation, Input::*, I, N};

    #[test]
    fn saturating_quadratic_preserves_a_negative_diagonal() {
        // f=-x²/(1+x), f'=1/(1+x)²-1.
        let eq = Equation {
            tape: vec![
                X(0),
                Mul(0, 0),
                Fixed(-I::ONE),
                Mul(1, 2),
                Fixed(I::ONE),
                Add(4, 0),
                Div(3, 5),
            ],
            outputs: &[6],
        };
        let slope = eq.jacobian(I::ZERO, &[I::new(0.5, 8.); N]).unwrap()[0][0];
        assert!(slope.upper() < -0.55 && slope.lower() > -0.99);
        for x in [0.5, 1., 2., 4., 8.] {
            assert!(slope.contains(1. / ((1. + x) * (1. + x)) - 1.));
        }
    }

    #[test]
    fn derivative_extremum_can_lie_at_zero() {
        // f=x³/(1+x) has positive endpoint derivatives and f'(0)=0.
        let eq = Equation {
            tape: vec![
                X(0),
                Mul(0, 0),
                Mul(0, 1),
                Fixed(I::ONE),
                Add(3, 0),
                Div(2, 4),
            ],
            outputs: &[5],
        };
        let slope = eq.jacobian(I::ZERO, &[I::symmetric(0.25); N]).unwrap()[0][0];
        assert!(slope.contains(0.));
        assert!(slope.lower() >= 0.);
        assert!(eq.jacobian(I::ZERO, &[I::new(-1., 0.); N]).is_none());
    }

    #[test]
    fn matching_degrees_do_not_remove_a_pole() {
        let eq = Equation {
            tape: vec![X(0), Mul(0, 0), Fixed(I::point(2.)), Mul(1, 2), Div(3, 1)],
            outputs: &[4],
        };
        assert_eq!(
            eq.jacobian(I::ZERO, &[I::new(1., 2.); N]).unwrap()[0][0],
            I::ZERO
        );
        assert!(eq.jacobian(I::ZERO, &[I::new(0., 2.); N]).is_none());
    }
}
