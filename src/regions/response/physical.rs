//! Additional enclosures for verified optimization in response coordinates.
use super::{Binary::*, Expr, Expr::*, Responses, I};
use crate::regions::rounding_supported;

#[cfg(test)]
mod tests;

const MAX_ACTIVE: usize = 8; // at most 256 joint corners
type Series = [I; 9];

impl Responses {
    /// Number of pairs in each joint coefficient and rate vector.
    pub fn component_count(&self) -> usize {
        self.components.len()
    }

    /// Outward enclosures of the joint (coefficient, rate) vector at corners.
    ///
    /// Proves that the *same* barycentric weights interpolate all entries,
    /// possibly in reciprocal coordinates. Thus every linear functional of
    /// these entries, or ratio of linear functionals with strictly positive
    /// denominator, is bounded by its corner range. This does not apply to
    /// products of entries or nonlinear functions of the rates.
    ///
    /// Bit j of the corner index selects the upper physical endpoint of the
    /// j-th active, nonconstant parameter, in ascending parameter order.
    /// Unsupported forms, invalid intervals and more than eight active
    /// parameters return None.
    pub fn component_vertices(&self, domain: &[(f64, f64)]) -> Option<Vec<Vec<(I, I)>>> {
        if domain.len() != self.dimension || !rounding_supported() {
            return None;
        }
        let mut x = domain
            .iter()
            .map(|&(l, h)| I::new(l, h))
            .collect::<Vec<_>>();
        if !x.iter().all(|v| v.is_valid()) {
            return None;
        }
        let mut active = Vec::new();
        for (c, k) in &self.components {
            for f in [c, k] {
                // In particular reject hidden poles inside a nested quotient,
                // even when simplifying it could give a finite expression.
                if !f.eval(&x, I::ZERO).value.is_valid() {
                    return None;
                }
                f.multiaffine(&x, &mut active, false)?;
            }
        }
        active.sort_unstable();
        let mut corners = Vec::with_capacity(1 << active.len());
        for mask in 0..(1usize << active.len()) {
            for (i, &(j, _)) in active.iter().enumerate() {
                let (lo, hi) = domain[j];
                x[j] = I::point(if mask & (1 << i) == 0 { lo } else { hi });
            }
            let mut row = Vec::with_capacity(self.components.len());
            for (c, k) in &self.components {
                let c = c.eval(&x, I::ZERO).value;
                let k = k.eval(&x, I::ZERO).value;
                if !c.is_valid() || c.lower() < 0. || !k.is_valid() {
                    return None;
                }
                row.push((c, k));
            }
            corners.push(row);
        }
        Some(corners)
    }

    /// Enclose b_j^(r)(x)/r! for all x in k, for orders r = 0,...,8.
    /// With a point interval these are Taylor coefficients. An interval over
    /// a whole segment supplies derivative bounds for the Taylor remainder.
    pub fn basis_taylor(&self, j: usize, k: I) -> Option<[I; 9]> {
        if !k.is_valid() || !rounding_supported() {
            return None;
        }
        let out = self.designs.get(j)?.series(k)?;
        out.iter().all(|x| x.is_valid()).then_some(out)
    }
}

impl Expr {
    // Returns a mask of the active coordinates. Reciprocation distributes
    // through products/quotients but generally fails on sums. Multiplication
    // requires disjoint masks so each coordinate has degree at most one.
    fn multiaffine(
        &self,
        domain: &[I],
        active: &mut Vec<(usize, bool)>,
        inverse: bool,
    ) -> Option<u8> {
        match self {
            Fixed(_) | Design(..) => Some(0),
            Axis | Infused(_) => None,
            Param(j) => {
                let x = domain.get(*j)?;
                if x.lower() == x.upper() {
                    return Some(0);
                }
                if inverse && x.contains(0.) {
                    return None;
                }
                if let Some(i) = active.iter().position(|v| v.0 == *j) {
                    return (active[i].1 == inverse).then_some(1 << i);
                }
                if active.len() == MAX_ACTIVE {
                    return None;
                }
                active.push((*j, inverse));
                Some(1 << (active.len() - 1))
            }
            Exp(a) => (a.multiaffine(domain, active, false)? == 0).then_some(0),
            Bin(op, a, b) => {
                let l = a.multiaffine(domain, active, inverse)?;
                let r = b.multiaffine(domain, active, inverse ^ (*op == Div))?;
                match op {
                    Add | Sub if !inverse || (l | r) == 0 => Some(l | r),
                    Mul | Div if l & r == 0 => Some(l | r),
                    _ => None,
                }
            }
        }
    }

    fn series(&self, k: I) -> Option<Series> {
        let mut out = [I::ZERO; 9];
        match self {
            Param(_) => return None,
            Infused(h) => return infusion(*h, k),
            Fixed(x) | Design(x, _) => out[0] = *x,
            Axis => {
                out[0] = k;
                out[1] = I::ONE;
            }
            Exp(a) => {
                let x = a.series(k)?;
                out[0] = x[0].exp();
                // y' = x' y
                for n in 1..out.len() {
                    out[n] = (1..=n)
                        .fold(I::ZERO, |s, i| s + I::point(i as f64) * x[i] * out[n - i])
                        / I::point(n as f64);
                }
            }
            Bin(Div, a, b) if **b == Axis && !k.contains(0.) => {
                return a
                    .divided_exp(k)
                    .or_else(|| quotient(a.series(k)?, b.series(k)?));
            }
            Bin(op, a, b) => {
                let (x, y) = (a.series(k)?, b.series(k)?);
                out = match op {
                    Add => std::array::from_fn(|i| x[i] + y[i]),
                    Sub => std::array::from_fn(|i| x[i] - y[i]),
                    Mul => product(&x, &y),
                    Div => quotient(x, y)?,
                };
            }
        }
        Some(out)
    }

    // Identify a*k with a independent of k. Only exact zero constants may
    // be dropped, e.g. the unary minus emitted by the compiler as 0 - k.
    fn homogeneous(&self) -> Option<I> {
        match self {
            Axis => Some(I::ONE),
            Fixed(a) | Design(a, _) if *a == I::ZERO => Some(I::ZERO),
            Bin(Sub, a, b) => Some(a.homogeneous()? - b.homogeneous()?),
            Bin(Add, a, b) => Some(a.homogeneous()? + b.homogeneous()?),
            Bin(Mul, a, b) => {
                let (factor, var) = match (&**a, &**b) {
                    (Fixed(v) | Design(v, _), x) | (x, Fixed(v) | Design(v, _)) => (*v, x),
                    _ => return None,
                };
                Some(factor * var.homogeneous()?)
            }
            _ => None,
        }
    }

    // Avoid catastrophic cancellation in high derivatives of products
    // containing (exp(a*k)-1)/k = a ∫₀¹ exp(a*k*t) dt, with either sign.
    fn divided_exp(&self, k: I) -> Option<Series> {
        if let Bin(Mul, a, b) = self {
            if let Some(x) = a.divided_exp(k) {
                return Some(product(&x, &b.series(k)?));
            }
            let y = b.divided_exp(k)?;
            return Some(product(&a.series(k)?, &y));
        }
        let Bin(Sub, a, b) = self else { return None };
        let (sign, f) = match (&**a, &**b) {
            (Exp(f), Fixed(v)) if *v == I::ONE => (I::ONE, f),
            (Fixed(v), Exp(f)) if *v == I::ONE => (-I::ONE, f),
            _ => return None,
        };
        let a = f.homogeneous()?;
        let x = a * k;
        let lo = moments(I::point(x.lower()))?;
        let hi = moments(I::point(x.upper()))?;
        let mut power = sign * a;
        Some(std::array::from_fn(|n| {
            // Moments are increasing on the real axis.
            let y = power * lo[n].hull(hi[n]);
            power = power * a / I::point((n + 1) as f64);
            y
        }))
    }
}

fn product(x: &Series, y: &Series) -> Series {
    std::array::from_fn(|n| (0..=n).fold(I::ZERO, |s, i| s + x[i] * y[n - i]))
}

fn quotient(mut x: Series, y: Series) -> Option<Series> {
    if y[0].contains(0.) || !y[0].is_valid() {
        return None;
    }
    // q*y = x
    for n in 0..x.len() {
        x[n] = (1..=n).fold(x[n], |s, i| s - y[i] * x[n - i]) / y[0];
    }
    Some(x)
}

// Integral of exp(-k t) over [0,h], differentiated under the integral.
// Coefficient n is h (-h)^n / n! times M_n(-kh). Every M_n is increasing,
// so two endpoint calls suffice, including when k contains zero.
pub(super) fn infusion(h: I, k: I) -> Option<Series> {
    let x = -k * h;
    if !x.is_valid() || h.lower() < 0. {
        return None;
    }
    let lower = moments(I::point(x.lower()))?;
    let upper = moments(I::point(x.upper()))?;
    let mut factor = h;
    Some(std::array::from_fn(|i| {
        let v = factor * lower[i].hull(upper[i]);
        factor = -factor * h / I::point((i + 1) as f64);
        v
    }))
}

// M_n(x) = ∫₀¹ t^n exp(x t) dt. Integrate by parts in whichever
// direction avoids dividing nearly equal differences by a small x.
fn moments(x: I) -> Option<Series> {
    let e = x.exp();
    let mut m = [I::ZERO; 9];
    if x.magnitude() <= 3. {
        // The entire remainder is included: exp(x t) is between 1 and e^x.
        let mut next = I::ONE.hull(e) / I::point(33.);
        for n in (0..32).rev() {
            next = (e - x * next) / I::point((n + 1) as f64);
            if n < m.len() {
                m[n] = next;
            }
        }
    } else {
        m[0] = (e - I::ONE) / x;
        for n in 1..m.len() {
            m[n] = (e - I::point(n as f64) * m[n - 1]) / x;
        }
    }
    m.iter().all(|x| x.is_valid()).then_some(m)
}
