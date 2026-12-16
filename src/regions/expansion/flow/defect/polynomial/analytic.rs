//! Verified composition in the time variable. A series always denotes a
//! pointwise enclosure on [-1,1]. Its coefficient choices MAY depend on
//! time. In particular we never differentiate a compressed enclosure.
//! The derivative channel is enclosed independently by the chain rule.
use super::super::Unary;
use super::{Fraction, Series, I, M};

// A width limit for products used only in the analytic composition.
// The *whole* discarded polynomial is charged to the constant interval.
const DEG: usize = 2 * M;
const ORDER: usize = 32;

impl Series {
    fn with_error(mut self, r: I) -> Option<Self> {
        if !r.is_valid() {
            return None;
        }
        self.0[0] = self.0[0] + r;
        self.0[0].is_valid().then_some(self)
    }
    fn compressed(mut self) -> Option<Self> {
        if self.0.len() > DEG + 1 {
            let mut r = I::ZERO;
            for x in self.0.drain(DEG + 1..) {
                if !x.is_valid() {
                    return None;
                }
                r = r + I::point(x.magnitude());
            }
            if !r.is_valid() {
                return None;
            }
            self = self.with_error(I::symmetric(r.upper()))?;
        }
        self.range()?;
        Some(self)
    }
    fn mul_short(&self, b: &Self) -> Option<Self> {
        self.times(b)?.compressed()
    }

    // Any polynomial q can be used for 1/D. Verify the residual over the
    // continuous panel after each untrusted Newton-Schulz proposal.
    pub(super) fn inverse(&self) -> Option<Self> {
        let full = self.range()?;
        if full.contains(0.) {
            return None;
        }
        if self.0.len() == 1 {
            return Self::new(full.reciprocal()).compressed();
        }
        let den = self.clone().compressed()?;
        let mut q = Self::new(I::point(1. / full.midpoint()));
        let mut best = None;
        let mut width = f64::INFINITY;
        for _ in 0..8 {
            let diff = Self::new(I::ONE).add(&den.times(&q)?, true);
            let e = diff.range()?;
            let err = e / full;
            if !err.is_valid() {
                return None;
            }
            if err.magnitude() < width {
                best = Some(q.clone().with_error(err)?);
                width = err.magnitude();
            }
            if e.magnitude() <= 2e-15 {
                break;
            }
            let delta = q.mul_short(&diff.compressed()?)?;
            let next = q.add(&delta, false);
            q = Self(next.0.iter().map(|x| I::point(x.midpoint())).collect());
        }
        best
    }

    // For exp/sin/cos use the Lagrange tail. For log/sqrt expand in
    // z=(x-c)/c. The coefficients from order one decrease in modulus,
    // so the omitted terms are bounded by a geometric series.
    pub(super) fn compose(&self, f: Unary) -> Option<Self> {
        use Unary::*;
        let raw = self.range()?;
        let c = I::point(self.0[0].midpoint());
        let a = f.value(c);
        if !a.is_valid() {
            return None;
        }
        let relative = matches!(f, Log | Sqrt);
        let mut z = self.add(&Self::new(c), true);
        if relative {
            if raw.lower() <= 0. || c.lower() <= 0. {
                return None;
            }
            z = z.scaled(c.reciprocal());
        }
        z = z.compressed()?;
        let radius = I::point(z.range()?.magnitude());
        if relative && radius.upper() >= 1. {
            return None;
        }
        let large = match f {
            Exp => raw.hull(c).exp(),
            _ => I::ONE,
        };
        if !large.is_valid() {
            return None;
        }
        let mut coefficients = vec![a];
        let mut size = I::ONE;
        let mut tail = None;
        for j in 1..=ORDER + 1 {
            let k = I::point(j as f64);
            let prev = coefficients[j - 1];
            let value = match f {
                Exp => prev / k,
                Log if j == 1 => I::ONE,
                Log => -prev * I::point((j - 1) as f64) / k,
                Sqrt => prev * I::point(1.5 - j as f64) / k,
                Sin | Cos if j == 1 => f.first(c, a),
                Sin | Cos => -coefficients[j - 2] / I::point((j * (j - 1)) as f64),
            };
            if !value.is_valid() {
                return None;
            }
            size = size * radius;
            let error = if relative {
                size * I::point(value.magnitude()) / (I::ONE - radius)
            } else {
                size = size / k;
                large * size
            };
            if !error.is_valid() {
                return None;
            }
            // The threshold selects the cost. The computed tail, even
            // when larger than the requested threshold, is always kept.
            if j > ORDER || error.upper() <= 1e-17 * a.magnitude().max(1e-32) {
                tail = Some(I::symmetric(error.upper()));
                break;
            }
            coefficients.push(value);
        }
        let mut y = Self::new(coefficients.pop()?);
        while let Some(b) = coefficients.pop() {
            y = y.mul_short(&z)?.with_error(b)?;
        }
        y.with_error(tail?)
    }
}

impl Fraction {
    pub(super) fn series(&self) -> Option<Series> {
        self.num
            .clone()
            .compressed()?
            .mul_short(&self.den.inverse()?)
    }

    // A replay needs only the primal series. A box also needs this
    // linear map, once per smooth operation on the current panel.
    pub(super) fn linearize(&self, f: Unary, y: &Self) -> Option<Chain> {
        use Unary::*;
        let inverse = self.den.inverse()?;
        let input = self.num.clone().compressed()?.mul_short(&inverse)?;
        let slope = match f {
            Exp => y.series()?,
            Log => input.inverse()?,
            Sqrt => y.series()?.inverse()?.scaled(I::point(0.5)),
            Sin => input.compose(Cos)?,
            Cos => input.compose(Sin)?.scaled(I::point(-1.)),
        };
        Some(Chain {
            input,
            inverse,
            slope,
        })
    }

    #[cfg(test)]
    pub(super) fn chain(&self, f: Unary, y: &Self, dn: &Series, dd: &Series) -> Option<Series> {
        self.linearize(f, y)?.apply(dn, dd)
    }
}

pub(super) struct Chain {
    input: Series,
    inverse: Series,
    slope: Series,
}

impl Chain {
    // Independent enclosure of f'(N/D) * (dN - N/D dD) / D.
    pub(super) fn apply(&self, dn: &Series, dd: &Series) -> Option<Series> {
        let product = self.input.mul_short(&dd.clone().compressed()?)?;
        let num = dn.add(&product, true).compressed()?;
        num.mul_short(&self.inverse)?.mul_short(&self.slope)
    }
}

#[cfg(test)]
mod tests;
