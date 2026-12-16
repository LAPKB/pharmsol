//! Scalar replay has no parameter channels. The incoming numerical width
//! still needs a signed transition: summing absolute coefficient errors
//! separately loses contraction even for x' = -x.
use super::super::super::Settings;
use super::super::fractional::logarithm::enclose as broad_log;
use super::{Arithmetic, Inputs, Op, Program, Unary, I, J};
#[cfg(test)]
mod tests;

fn scalar(x: &J) -> I {
    if x.gradient.is_empty() && x.curvature.is_empty() {
        x.value
    } else {
        I::INVALID
    }
}

struct Plain {
    broad: bool,
}
impl Arithmetic for Plain {
    type Core = I;
    type Term = I;
    fn fixed(&self) -> bool {
        true
    }
    fn constant(x: I) -> I {
        x
    }
    fn jet(x: &J) -> I {
        scalar(x)
    }
    fn read(x: &I) -> &I {
        x
    }
    fn range(x: &I) -> I {
        *x
    }
    fn zero(x: &I) -> bool {
        *x == I::ZERO
    }
    fn scale(x: I, a: I) -> I {
        x * a
    }
    fn axpy(x: &mut I, a: I, y: &I) {
        *x = *x + a * *y;
    }
    fn product(x: &mut I, a: I, y: &I, z: &I) {
        *x = *x + (a * *y) * *z;
    }
    fn finish(&self, x: I) -> Option<I> {
        x.is_valid().then_some(x)
    }
    fn quotient(&self, x: I, y: &I) -> Option<I> {
        Some(x / *y)
    }
    fn unary(&self, op: Unary, x: &I) -> Option<I> {
        Some(match (self.broad, op) {
            (true, Unary::Exp) => x.fast_exp(),
            (true, Unary::Log) => broad_log(*x),
            _ => op.value(*x),
        })
    }
}

// For small systems keep the active row on the stack. A larger state
// vector uses the general transfer algebra without any truncation.
struct Signed<const N: usize> {
    delta: [I; N],
}

#[derive(Clone, Copy)]
struct Value<const N: usize> {
    base: I,
    row: [I; N],
    active: u16,
    full: I,
}
impl<const N: usize> Value<N> {
    fn each(mask: u16, mut f: impl FnMut(usize)) {
        let mut m = mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            f(i);
            m &= m - 1;
        }
    }
    fn accumulate(&mut self, a: I, y: &Value<N>) {
        if y.active == 0 || a == I::ZERO {
            return;
        }
        self.active |= y.active;
        Self::each(y.active, |i| self.row[i] = self.row[i] + a * y.row[i]);
    }
}

// For a *single* parameter point any exact divided difference suffices.
// Represent the scalar expression x by x0 + Lx delta, with a common
// delta = incoming state minus its midpoint. The enclosure of Lx can
// depend on delta. This is not a parameter derivative.
impl<const N: usize> Arithmetic for Signed<N> {
    type Core = Value<N>;
    type Term = Value<N>;
    fn fixed(&self) -> bool {
        true
    }
    fn constant(x: I) -> Value<N> {
        Value {
            base: x,
            row: [I::ZERO; N],
            active: 0,
            full: x,
        }
    }
    fn jet(x: &J) -> Value<N> {
        Self::constant(scalar(x))
    }
    fn read(x: &Value<N>) -> &Value<N> {
        x
    }
    fn range(x: &Value<N>) -> I {
        x.full
    }
    fn zero(x: &Value<N>) -> bool {
        x.full == I::ZERO
    }
    fn scale(mut x: Value<N>, a: I) -> Value<N> {
        x.base = x.base * a;
        Value::<N>::each(x.active, |i| x.row[i] = x.row[i] * a);
        x
    }
    fn axpy(x: &mut Value<N>, a: I, y: &Value<N>) {
        x.base = x.base + a * y.base;
        x.accumulate(a, y);
    }
    fn product(x: &mut Value<N>, a: I, y: &Value<N>, z: &Value<N>) {
        // yz - y0 z0 = y0 (z-z0) + z (y-y0).
        Self::axpy(x, a * y.base, z);
        if y.active != 0 {
            x.accumulate(a * z.full, y);
        }
    }
    fn finish(&self, mut x: Value<N>) -> Option<Value<N>> {
        let mut correction = I::ZERO;
        Value::<N>::each(x.active, |i| {
            correction = correction + x.row[i] * self.delta[i]
        });
        x.full = x.base + correction;
        x.full.is_valid().then_some(x)
    }
    fn quotient(&self, mut x: Value<N>, y: &Value<N>) -> Option<Value<N>> {
        if y.active == 0 {
            return Some(Self::scale(x, y.base.reciprocal()));
        }
        // q - q0 = ((x-x0) - q0 (y-y0)) / y. The entire divisor must
        // exclude zero, not just its midpoint.
        let inv = y.full.reciprocal();
        if !inv.is_valid() {
            return None;
        }
        x.base = x.base / y.base;
        x.accumulate(-x.base, y);
        Value::<N>::each(x.active, |i| x.row[i] = x.row[i] * inv);
        Some(x)
    }
    fn unary(&self, op: Unary, x: &Value<N>) -> Option<Value<N>> {
        let mut y = Self::constant(op.value(x.base));
        if x.active != 0 {
            // The mean value theorem requires the *whole* segment.
            let domain = x.base.hull(x.full);
            let slope = match op {
                Unary::Exp => domain.fast_exp(),
                Unary::Sqrt => op.first(domain, domain.sqrt()),
                _ => op.first(domain, y.base),
            };
            if !slope.is_valid() {
                return None;
            }
            y.accumulate(slope, x);
        }
        Some(y)
    }
}

impl Inputs<'_> {
    fn plain(&self, prog: &Program, x: &[J], degree: usize) -> Option<Vec<Vec<I>>> {
        self.run_with(
            prog,
            x.iter().map(Plain::jet),
            &Plain {
                broad: self.h.value != I::ZERO,
            },
            degree,
        )
    }
    // For a state-free code listing return the Taylor coefficients of
    // h * F(t + h z). run_with integrates each coefficient once, so
    // undo the division by k+1. Repeating at a slab-valued t gives a
    // Lagrange remainder without differentiating a numerical solver.
    pub(in super::super) fn fixed_field(
        &self,
        code: &Program,
        order: usize,
    ) -> Option<Vec<Vec<I>>> {
        if code.ops.iter().any(|op| matches!(op, Op::State(_))) {
            return None;
        }
        let init = std::iter::repeat_n(I::ZERO, code.results.len());
        let mut rows = self.run_with(code, init, &Plain { broad: true }, order.checked_add(1)?)?;
        for r in &mut rows {
            if r.len() != order + 2 {
                return None;
            }
            for k in 0..=order {
                r[k] = r[k + 1] * I::point((k + 1) as f64);
                if !r[k].is_valid() {
                    return None;
                }
            }
            r.pop();
        }
        Some(rows)
    }
    pub(super) fn fixed_eval(&self, prog: &Program, x: &[J]) -> Option<Vec<J>> {
        let rows = self.plain(prog, x, 0)?;
        Some(rows.into_iter().map(|r| J::constant(r[0])).collect())
    }
    pub(in super::super) fn fixed_tail(
        &self,
        prog: &Program,
        x: &[J],
        degree: usize,
    ) -> Option<Vec<J>> {
        let rows = self.plain(prog, x, degree)?;
        Some(rows.into_iter().map(|r| J::constant(r[degree])).collect())
    }
    pub(in super::super) fn fixed_end(
        &self,
        prog: &Program,
        x: &[J],
        degree: usize,
        tails: &[J],
    ) -> Option<Vec<J>> {
        match x.len() {
            0..=4 => self.signed_end::<4>(prog, x, degree, tails),
            5..=8 => self.signed_end::<8>(prog, x, degree, tails),
            9..=16 => self.signed_end::<16>(prog, x, degree, tails),
            _ => None,
        }
    }

    fn signed_end<const N: usize>(
        &self,
        prog: &Program,
        x: &[J],
        degree: usize,
        tails: &[J],
    ) -> Option<Vec<J>> {
        if N > u16::BITS as usize || x.len() > N || tails.len() != x.len() {
            return None;
        }
        let mut a = Signed {
            delta: [I::ZERO; N],
        };
        let mut start = Vec::with_capacity(x.len());
        for (i, u) in x.iter().enumerate() {
            let initial = scalar(u);
            if !initial.is_valid() {
                return None;
            }
            let mut y = Signed::<N>::constant(I::point(initial.midpoint()));
            a.delta[i] = initial - y.base;
            if a.delta[i] != I::ZERO {
                y.row[i] = I::ONE;
                y.active = 1 << i;
            }
            start.push(y);
        }
        let states = self.run_with(prog, start.into_iter(), &a, degree)?;
        states
            .into_iter()
            .zip(tails)
            .map(|(row, tail)| {
                let mut y = Signed::<N>::jet(tail);
                for s in row.into_iter().rev() {
                    Signed::<N>::axpy(&mut y, I::ONE, &s);
                }
                Some(J::constant(a.finish(y)?.full))
            })
            .collect()
    }
}

// Fold a state- and time-independent expression once per event interval.
// Its value is still an interval, including all directed rounding. Never
// cache between parameter points, covariate pieces or infusion changes.
pub(in super::super) struct Folded {
    pub program: Program,
    pub params: Vec<J>,
}
impl Folded {
    pub fn new(prog: &Program, params: &[J], at: &Settings) -> Option<Self> {
        use Op::*;
        if !prog
            .ops
            .iter()
            .any(|op| matches!(op, Exp(..) | PowLog(..) | Ln(..) | Cos(..) | Sin(..)))
        {
            return None;
        }
        let mut fixed = Vec::<bool>::with_capacity(prog.ops.len());
        let mut roots = vec![];
        for (j, &op) in prog.ops.iter().enumerate() {
            let known = match op {
                Parameter(..) | Constant(..) | Rate(..) => true,
                Covariate(i) => at.covariates[i].1 == I::ZERO,
                Add(i, l) | Sub(i, l) | Mul(i, l) | Div(i, l) | PowLog(i, l) => {
                    fixed[i] && fixed[l]
                }
                Square(i) | Ln(i) | Exp(i) | Cos(i, _) | Sin(i, _) => fixed[i],
                _ => false,
            };
            fixed.push(known);
            if known && matches!(op, Exp(..) | PowLog(..) | Ln(..) | Cos(..) | Sin(..)) {
                roots.push(j);
            }
        }
        if roots.is_empty() {
            return None;
        }
        let values = Inputs {
            params,
            at,
            time: &J::constant(I::ZERO),
            h: &J::constant(I::ONE),
            nonnegative: &[],
        }
        .run_with(
            &prog.slice(&roots),
            std::iter::empty(),
            &Plain { broad: false },
            0,
        )?;
        let mut params = params.to_vec();
        let mut ops = prog.ops.clone();
        for (k, y) in roots.into_iter().zip(values) {
            ops[k] = Parameter(params.len());
            params.push(J::constant(y[0]));
        }
        let program = Program {
            ops,
            results: prog.results.clone(),
        }
        .slice(&prog.results);
        Some(Self { program, params })
    }
}
