//! First-order parameter Taylor models with interval coefficients. Keeping
//! the rounding error in each coefficient avoids a separate rounding budget.
use super::{Interval as I, LogPlane};

/// For the same normalized u throughout an evaluation, a + b.u contains
/// the true value. Constant terms may absorb arbitrary independent errors.
#[derive(Clone, Debug)]
pub(super) struct A {
    pub a: I,
    pub b: Vec<I>,
}

impl A {
    pub fn constant(a: I) -> Self {
        Self { a, b: Vec::new() }
    }
    pub fn value(x: f64) -> Self {
        Self::constant(I::point(x))
    }
    pub fn zero() -> Self {
        Self::constant(I::ZERO)
    }
    pub fn coordinate(lo: f64, hi: f64, j: usize) -> Self {
        if lo == hi {
            return Self::value(lo);
        }
        let half = I::point(0.5);
        let mut b = vec![I::ZERO; j + 1];
        b[j] = (I::point(hi) - I::point(lo)) * half;
        Self {
            a: I::point(lo) * half + I::point(hi) * half,
            b,
        }
    }
    fn coeff(&self, j: usize) -> I {
        self.b.get(j).copied().unwrap_or(I::ZERO)
    }
    pub fn valid(&self) -> bool {
        self.a.is_valid() && self.b.iter().all(|v| v.is_valid())
    }
    fn linear(&self) -> I {
        self.b
            .iter()
            .fold(I::ZERO, |r, c| r + I::symmetric(c.magnitude()))
    }
    pub fn range(&self) -> I {
        self.a + self.linear()
    }
    pub fn forget(&self) -> Self {
        Self::constant(self.range())
    }
    pub fn add(&self, y: &Self) -> Self {
        let n = self.b.len().max(y.b.len());
        Self {
            a: self.a + y.a,
            b: (0..n).map(|j| self.coeff(j) + y.coeff(j)).collect(),
        }
    }
    pub fn sub(&self, y: &Self) -> Self {
        let n = self.b.len().max(y.b.len());
        Self {
            a: self.a - y.a,
            b: (0..n).map(|j| self.coeff(j) - y.coeff(j)).collect(),
        }
    }
    pub fn scale(&self, c: I) -> Self {
        Self {
            a: self.a * c,
            b: self.b.iter().map(|&v| v * c).collect(),
        }
    }
    pub fn mul(&self, y: &Self) -> Self {
        if self.b.is_empty() {
            return y.scale(self.a);
        }
        if y.b.is_empty() {
            return self.scale(y.a);
        }
        let n = self.b.len().max(y.b.len());
        Self {
            a: self.a * y.a + self.linear() * y.linear(),
            b: (0..n)
                .map(|j| self.a * y.coeff(j) + y.a * self.coeff(j))
                .collect(),
        }
    }
    pub fn square(&self) -> Self {
        Self {
            a: self.a.square() + self.linear().square(),
            b: self.b.iter().map(|&v| I::point(2.) * self.a * v).collect(),
        }
    }
    fn unary(&self, image: I, derivative: I, second_over_two: I) -> Self {
        let taylor = Self {
            a: image + second_over_two * self.linear().square(),
            b: self.b.iter().map(|&v| derivative * v).collect(),
        };
        // Invalid derivative bounds cannot be used even at a point in a
        // time jet. The expression must be smooth on the entire tube.
        if !derivative.is_valid() || !second_over_two.is_valid() {
            Self::constant(I::INVALID)
        } else {
            taylor
        }
    }
    pub fn recip(&self) -> Self {
        let r = self.range().reciprocal();
        let a = self.a.reciprocal();
        // Exact remainder of 1/(a+v) after its linear term is v^2/(a^2 (a+v)).
        self.unary(a, -a.square(), a.square() * r)
    }
    pub fn div(&self, y: &Self) -> Self {
        self.mul(&y.recip())
    }
    pub fn exp(&self) -> Self {
        let a = self.a.exp();
        self.unary(a, a, self.range().exp() * I::point(0.5))
    }
    pub fn sin(&self) -> Self {
        self.unary(
            self.a.sin(),
            self.a.cos(),
            I::point(-0.5) * self.range().sin(),
        )
    }
    pub fn cos(&self) -> Self {
        self.unary(
            self.a.cos(),
            -self.a.sin(),
            I::point(-0.5) * self.range().cos(),
        )
    }
    pub fn ln(&self) -> Self {
        let r = self.range();
        if r.lower() <= 0. {
            return Self::constant(I::INVALID);
        }
        self.unary(
            self.a.ln(),
            self.a.reciprocal(),
            I::point(-0.5) * r.reciprocal().square(),
        )
    }
    pub fn sqrt(&self) -> Self {
        let root = self.a.sqrt();
        let r = self.range();
        self.unary(
            root,
            I::point(0.5) / root,
            // Exact remainder coefficient for the square root.
            I::point(-0.5) / (root * (r.sqrt() + root).square()),
        )
    }
    pub fn log_phi(&self, log_sqrt_tau: I) -> Self {
        // d log Phi / dx = phi/Phi. Its second derivative equals the
        // variance of N(0,1) truncated above x, minus one, in [-1,0].
        let m = I::point(self.a.midpoint());
        let c = m.log_phi();
        let d = (I::point(-0.5) * m.square() - log_sqrt_tau - c).exp();
        let dx = self.sub(&Self::constant(m));
        let mut result = dx.scale(d);
        result.a = result.a + c + I::new(-0.5, 0.) * dx.range().square();
        // Direct monotonicity can be much tighter for broad, saturated tails.
        let plain = self.range().log_phi();
        if plain.is_valid() && (!result.valid() || width(plain) < width(result.a)) {
            Self::constant(plain)
        } else {
            result
        }
    }
    /// Reinterpret the interval remainder as a shared local input during a
    /// step. This retains cancellation between x(t) and the flow increment.
    pub fn lift(&self, dimensions: usize, state: usize) -> Self {
        if self.a.lower() == self.a.upper() {
            return self.clone();
        }
        let mut out = self.clone();
        let m = I::point(self.a.midpoint());
        out.b.resize(dimensions + state + 1, I::ZERO);
        out.b[dimensions + state] = I::point((self.a - m).magnitude());
        out.a = m;
        out
    }
    /// Eliminate temporary state coordinates after the step. The original
    /// parameter coordinates must be preserved through every observation.
    pub fn project(mut self, dimensions: usize) -> Self {
        for v in self.b.drain(dimensions.min(self.b.len())..) {
            self.a = self.a + I::symmetric(v.magnitude());
        }
        self
    }
    pub fn plane(&self, dimensions: usize) -> Option<LogPlane> {
        if !self.valid() || self.b.len() > dimensions {
            return None;
        }
        let center = self.a.midpoint();
        let mut error = I::point((self.a - I::point(center)).magnitude());
        let slopes = (0..dimensions)
            .map(|j| {
                let b = self.coeff(j);
                let slope = b.midpoint();
                error = error + I::point((b - I::point(slope)).magnitude());
                slope
            })
            .collect();
        error.is_valid().then_some(LogPlane {
            center,
            slopes,
            error: error.upper(),
            upper: self.range().upper(),
            tangent: None,
            proposal: None,
        })
    }
}
fn width(x: I) -> f64 {
    x.upper() - x.lower()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_coordinates_and_nonlinear_remainder() {
        let x = A::coordinate(0.1, 0.6, 0);
        let y = A::coordinate(1.0, 1.2, 1);
        assert!(x.sub(&x).range().magnitude() < 1e-14);
        let z = x.mul(&y.exp()).div(&y.sqrt()).add(&x.square()).sub(&y.ln());
        let p = z.plane(2).unwrap();
        for j in -8..=8 {
            for k in -8..=8 {
                let (u, v) = (j as f64 / 8., k as f64 / 8.);
                let (x, y) = (0.35 + 0.25 * u, 1.1 + 0.1 * v);
                let truth = x * y.exp() / y.sqrt() + x * x - y.ln();
                assert!((truth - p.center - p.slopes[0] * u - p.slopes[1] * v).abs() <= p.error);
            }
        }
        assert!(A::coordinate(-1., 1., 0).recip().plane(1).is_none());
    }
    #[test]
    fn lifted_state_recovers_contraction() {
        let x = A::constant(I::new(1., 3.));
        let t = x.lift(1, 0);
        let y = t.sub(&t.scale(I::point(0.9))).project(1);
        assert!(y.range().contains(0.1) && y.range().contains(0.3));
        assert!(width(y.range()) < 0.201);
    }
}
