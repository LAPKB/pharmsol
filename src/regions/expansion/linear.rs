//! Exact affine reduction on constant pieces, with an outward matrix
//! exponential. The coefficients can depend nonlinearly on all parameters.
//! Recognize the structure algebraically, before looking at any values.
//!
//! On a smooth interval of length h, augment x with 1 when there is
//! forcing. For the resulting constant generator G the step is exp(hG).
//! The exponential is evaluated in the lifted parameter arithmetic. Its
//! projection gives the scalar matrix exponential at each physical
//! displacement and ordinary derivatives at the anchor. Associativity of
//! the lifted product is not required.
use super::super::{
    compiler::{Op, Program},
    Settings,
};
use super::{
    algebra::{intersect, pairs},
    series::Inputs,
    OdeExpansion as J, I,
};

mod chronological;
mod edge;
mod feedback;
pub(super) fn representatives(code: &Program) -> Vec<usize> {
    feedback::representatives(code)
}
mod impulse;
pub use impulse::{OdeImpulseCone, OdeImpulseInput, OdeImpulseReading, OdePulseShape};
mod paths;
pub(super) use paths::moment;
mod circuit;
pub use circuit::{AffineReadout, OdeCircuit, OdeTrace};
mod screen;
pub(in crate::regions) use screen::AffinePlan;
#[cfg(test)]
mod tests;

/// One symbolic row for the state coefficients of each instruction.
/// Use the original node number for its offset, evaluated at state zero.
/// A dependent denominator, product of two dependent factors, time or
/// a drifting covariate excludes this shortcut on the whole piece.
fn coefficients(rhs: &Program) -> Option<Program> {
    if rhs.ops.iter().any(|op| matches!(op, Op::Time)) {
        return None;
    }
    affine_field(rhs)
}

/// Extract A(t) and b(t) for x'=A(t)x+b(t). The constant matrix
/// exponential additionally excludes time and changing covariates.
pub(super) fn affine_field(rhs: &Program) -> Option<Program> {
    affine_map(rhs, rhs.results.len())
}

// An output map need not have the same number of rows as states.
fn affine_map(rhs: &Program, n: usize) -> Option<Program> {
    let mut ops = rhs.ops.clone();
    let one = ops.len();
    ops.push(Op::Constant(1.));
    let zero = ops.len();
    ops.push(Op::Constant(0.));
    // Empty row => completely independent of the states.
    let mut slopes: Vec<Vec<usize>> = Vec::with_capacity(rhs.ops.len());
    for (j, &op) in rhs.ops.iter().enumerate() {
        let dependent = |k: usize| !slopes[k].is_empty();
        let entry = |k: usize, i: usize| slopes[k].get(i).copied().unwrap_or(zero);
        let mut row = vec![];
        match op {
            Op::State(i) => {
                ops[j] = Op::Constant(0.);
                row = vec![zero; n];
                *row.get_mut(i)? = one;
            }
            Op::Time => {}
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
                if dependent(a) || dependent(b) {
                    if dependent(b)
                        && (matches!(op, Op::Div(..))
                            || (matches!(op, Op::Mul(..)) && dependent(a)))
                    {
                        return None;
                    }
                    row = Vec::with_capacity(n);
                    for i in 0..n {
                        let (u, w) = (entry(a, i), entry(b, i));
                        let coeff = if u == zero && w == zero {
                            zero
                        } else if matches!(op, Op::Add(..)) && u == zero {
                            w
                        } else if matches!(op, Op::Add(..) | Op::Sub(..)) && w == zero {
                            u
                        } else {
                            let term = match op {
                                Op::Add(..) => Op::Add(u, w),
                                Op::Sub(..) => Op::Sub(u, w),
                                Op::Mul(..) if dependent(a) => Op::Mul(u, b),
                                Op::Mul(..) => Op::Mul(a, w),
                                Op::Div(..) => Op::Div(u, b),
                                _ => unreachable!(),
                            };
                            ops.push(term);
                            ops.len() - 1
                        };
                        row.push(coeff);
                    }
                }
            }
            Op::Square(a)
            | Op::Exp(a)
            | Op::Ln(a)
            | Op::Sqrt(a)
            | Op::Sin(a, _)
            | Op::Cos(a, _)
            | Op::Integral(_, a)
                if dependent(a) =>
            {
                return None
            }
            Op::Min(a, b)
            | Op::Max(a, b)
            | Op::HillRatio(a, b)
            | Op::HillFraction(a, b)
            | Op::Compare(_, a, b)
            | Op::PowLog(a, b)
                if dependent(a) || dependent(b) =>
            {
                return None
            }
            Op::Select(t, a, b) if dependent(t) || dependent(a) || dependent(b) => return None,
            Op::Constant(_)
            | Op::Parameter(_)
            | Op::Rate(_)
            | Op::Covariate(_)
            | Op::Square(_)
            | Op::Exp(_)
            | Op::Ln(_)
            | Op::Sqrt(_)
            | Op::Sin(..)
            | Op::Cos(..)
            | Op::Integral(..)
            | Op::Min(..)
            | Op::Max(..)
            | Op::HillRatio(..)
            | Op::HillFraction(..)
            | Op::Compare(..)
            | Op::PowLog(..)
            | Op::Select(..) => {}
        }
        slopes.push(row);
    }
    let mut results = Vec::with_capacity(n * (n + 1));
    for &j in &rhs.results {
        results.extend((0..n).map(|i| slopes[j].get(i).copied().unwrap_or(zero)));
        results.push(j);
    }
    Some(Program { ops, results })
}

/// Along with each jet keep an independent range for the actual
/// projected value. In particular a diagonal exp(-k t) stays small
/// throughout a long washout even if its curvature bound is wide.
#[derive(Clone)]
struct Entry {
    jet: J,
    d: Vec<I>,
    range: I,
}
fn zero(z: &J) -> bool {
    z.value == I::ZERO && z.gradient.iter().chain(&z.curvature).all(|x| *x == I::ZERO)
}
impl Entry {
    fn new(jet: J, v: &[I], range: Option<I>) -> Option<Self> {
        if !jet.valid() {
            return None;
        }
        let d = jet.slopes(v);
        let reconstructed = jet.value + jet.change(v, &d);
        let range = range.map_or(reconstructed, |r| intersect(r, reconstructed));
        range.is_valid().then_some(Self { jet, d, range })
    }
    // Tighten by an equivalent identity within the same chosen lift.
    fn restrict(mut self, slope: impl Fn(usize) -> I) -> Option<Self> {
        for (i, p) in self.d.iter_mut().enumerate() {
            let q = slope(i);
            if q.is_valid() {
                *p = intersect(*p, q);
            }
            if !p.is_valid() {
                return None;
            }
        }
        Some(self)
    }
    fn scalar(x: I) -> Self {
        Self {
            jet: J::constant(x),
            d: vec![],
            range: x,
        }
    }
    fn scale(&self, c: I, v: &[I]) -> Option<Self> {
        Self::new(self.jet.scale(c), v, Some(c * self.range))
    }
    // With max norm over the value, slope and curvature coordinates,
    // this bounds the right action y -> y * self in the ordered product.
    fn right_norm(&self) -> Option<I> {
        let max = |u: &[I]| I::point(u.iter().map(|x| x.magnitude()).fold(0., f64::max));
        let b = I::point(self.jet.value.magnitude()) + max(&self.jet.gradient);
        let c = max(&self.jet.curvature) + I::point(self.range.magnitude()) + max(&self.d);
        (b.is_valid() && c.is_valid()).then(|| I::point(b.upper().max(c.upper())))
    }
}

struct Sum {
    jet: J,
    range: I,
}
impl Sum {
    fn zero() -> Self {
        Self {
            jet: J::constant(I::ZERO),
            range: I::ZERO,
        }
    }
    // Ordered product (58) with the independently tightened [y].
    fn add_product(&mut self, left: &Entry, right: &Entry) {
        self.range = self.range + left.range * right.range;
        let (x, y) = (&left.jet, &right.jet);
        if x.gradient.is_empty() {
            self.jet.axpy(x.value, y);
            return;
        }
        if y.gradient.is_empty() {
            self.jet.axpy(y.value, x);
            return;
        }
        let n = x.gradient.len();
        self.jet.dense(n);
        self.jet.value = self.jet.value + x.value * y.value;
        for i in 0..n {
            self.jet.gradient[i] =
                self.jet.gradient[i] + x.value * y.gradient[i] + y.value * x.gradient[i];
        }
        for (k, (i, j)) in pairs(n).enumerate() {
            let outer = if i == j {
                x.gradient[i] * right.d[i]
            } else {
                I::point(0.5) * (x.gradient[i] * right.d[j] + x.gradient[j] * right.d[i])
            };
            self.jet.curvature[k] = self.jet.curvature[k]
                + x.value * y.curvature[k]
                + right.range * x.curvature[k]
                + outer;
        }
    }
    fn finish(self, v: &[I]) -> Option<Entry> {
        Entry::new(self.jet, v, Some(self.range))
    }
}

fn product(a: &Entry, b: &Entry, v: &[I]) -> Option<Entry> {
    let mut s = Sum::zero();
    s.add_product(a, b);
    let z = s.finish(v)?;
    if a.d.is_empty() || b.d.is_empty() {
        return Some(z);
    }
    // Contract the ordered product with v before intervalizing. For
    // affine a the first term simplifies to (b0+[b]) grad(a)/2.
    let half = I::point(0.5);
    let avg_b = (b.jet.value + b.range) * half;
    let mid_a = a.jet.value
        + half
            * a.jet
                .gradient
                .iter()
                .zip(v)
                .fold(I::ZERO, |z, (&g, &u)| z + g * u);
    z.restrict(|j| {
        avg_b * a.jet.gradient[j] + b.range * (a.d[j] - a.jet.gradient[j]) + mid_a * b.d[j]
    })
}

/// None is an exact structural zero. It never indicates a failed enclosure.
struct Matrix {
    n: usize,
    data: Vec<Option<Entry>>,
}
impl Matrix {
    fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![None; n * n],
        }
    }
    fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = Some(Entry::scalar(I::ONE));
        }
        m
    }
    fn at(&self, i: usize, j: usize) -> Option<&Entry> {
        self.data[i * self.n + j].as_ref()
    }
    fn mul(&self, rhs: &Self, scale: I, add_identity: bool, v: &[I]) -> Option<Self> {
        let n = self.n;
        let mut result = Self::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let mut s = Sum::zero();
                for k in 0..n {
                    if let (Some(x), Some(y)) = (self.at(i, k), rhs.at(k, j)) {
                        s.add_product(x, y);
                    }
                }
                if scale != I::ONE {
                    s.range = s.range * scale;
                    s.jet = s.jet.scale(scale);
                }
                if add_identity && i == j {
                    s.range = s.range + I::ONE;
                    s.jet.value = s.jet.value + I::ONE;
                }
                if !zero(&s.jet) {
                    result.data[i * n + j] = Some(s.finish(v)?);
                }
            }
        }
        Some(result)
    }
    fn action(&self, x: &[J], v: &[I]) -> Option<Vec<J>> {
        let mut input = x
            .iter()
            .map(|u| Entry::new(u.clone(), v, None))
            .collect::<Option<Vec<_>>>()?;
        if self.n > x.len() {
            input.push(Entry::scalar(I::ONE));
        }
        (0..x.len())
            .map(|i| {
                let mut s = Sum::zero();
                for (j, z) in input.iter().enumerate() {
                    if let Some(t) = self.at(i, j) {
                        // Apply signed transitions to incoming uncertainty.
                        s.add_product(z, t);
                    }
                }
                let mut y = s.finish(v)?.jet;
                y.dense(v.len());
                Some(y)
            })
            .collect()
    }
    fn single_edges(&self) -> bool {
        // The off-diagonal graph has no walk of length two.
        (0..self.n).all(|k| {
            !(0..self.n).any(|i| i != k && self.at(i, k).is_some())
                || !(0..self.n).any(|j| j != k && self.at(k, j).is_some())
        })
    }
    fn direct(&self, v: &[I]) -> Option<Self> {
        let n = self.n;
        let z = Entry::scalar(I::ZERO);
        let diag = |i| self.at(i, i).unwrap_or(&z);
        let mut result = Self::zeros(n);
        for i in 0..n {
            result.data[i * n + i] = Some(edge::exponential(diag(i), v)?);
        }
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                if let Some(m) = self.at(i, j) {
                    let kernel = edge::divided_exp(diag(i), diag(j), v)?;
                    let raw = product(m, &kernel, v)?;
                    result.data[i * n + j] = Some(if v.is_empty() {
                        raw
                    } else {
                        edge::shifted(
                            raw,
                            m,
                            &kernel,
                            (diag(i), diag(j)),
                            (result.at(i, i)?, result.at(j, j)?),
                            v,
                        )
                    });
                }
            }
        }
        Some(result)
    }
    fn exponential(&self, v: &[I]) -> Option<Self> {
        if self.single_edges() {
            if let Some(result) = self.direct(v) {
                return Some(result);
            }
        }
        let n = self.n;
        let mut norm = 0_f64;
        for j in 0..n {
            let mut sum = I::ZERO;
            for i in 0..n {
                if let Some(m) = self.at(i, j) {
                    sum = sum + m.right_norm()?;
                }
            }
            if !sum.is_valid() {
                return None;
            }
            norm = norm.max(sum.upper());
        }
        // max column sum bounds the right action on a whole row of
        // coefficients. Pick a binary scale with norm at most 1/2.
        let mut squarings = 0;
        while norm > 0.5 {
            if squarings >= 48 {
                return None;
            }
            norm *= 0.5;
            squarings += 1;
        }
        let factor = I::point(f64::from_bits((1023_u64 - squarings) << 52));
        let mut a = Self::zeros(n);
        let mut path = vec![false; n * n];
        for (k, e) in self.data.iter().enumerate() {
            if let Some(m) = e {
                a.data[k] = Some(m.scale(factor, v)?);
                path[k] = true;
            }
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    path[i * n + j] |= path[i * n + k] && path[k * n + j];
                }
            }
        }
        // Horner recurrence with all powers formed by right multiplication.
        // On each reachable entry the omitted series in every channel
        // is bounded by 2*(1/2)^17/17! < 4.3e-20. An unreachable entry
        // has identically zero omitted terms, including its derivatives.
        let mut result = Self::identity(n);
        for k in (1..=16).rev() {
            result = result.mul(&a, I::point(k as f64).reciprocal(), true, v)?;
        }
        let tail = I::symmetric(4.3e-20);
        for (k, reachable) in path.into_iter().enumerate() {
            if reachable {
                let mut jet = result.data[k]
                    .take()
                    .map_or_else(|| J::zero(v.len()), |e| e.jet);
                jet.dense(v.len());
                result.data[k] = Some(Entry::new(jet.map(|x| x + tail), v, None)?);
            }
        }
        for _ in 0..squarings {
            result = result.mul(&result, I::ONE, false, v)?;
        }
        Some(result)
    }
}

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// One cache per patch. It never survives a change of parameters or box.
/// No interval result depends on the order in which the cache is filled.
pub(super) struct Transitions<'a> {
    program: Option<Program>,
    drift: Option<Program>,
    ordered: bool,
    params: &'a [J],
    v: &'a [I],
    n: usize,
    fields: Mutex<HashMap<Vec<u64>, Arc<Matrix>>>,
    memo: Mutex<HashMap<Vec<u64>, Arc<Matrix>>>,
}
impl<'a> Transitions<'a> {
    pub fn new(rhs: &Program, params: &'a [J], v: &'a [I]) -> Self {
        let n = rhs.results.len();
        let program = if (1..=32).contains(&n) {
            coefficients(rhs)
        } else {
            None
        };
        let drift = if program.is_none()
            && v.is_empty()
            && (1..=8).contains(&n)
            && rhs.ops.iter().any(|op| matches!(op, Op::Time))
        {
            affine_field(rhs)
        } else {
            None
        };
        let ordered = v.is_empty()
            && program
                .as_ref()
                .or(drift.as_ref())
                .is_some_and(|p| chronological::candidate(p, n));
        Self {
            ordered,
            program,
            drift,
            params,
            v,
            n,
            fields: Mutex::new(HashMap::new()),
            memo: Mutex::new(HashMap::new()),
        }
    }
    pub fn ordered_step(
        &self,
        at: &Settings,
        from: I,
        duration: I,
        x: &[J],
        config: crate::regions::Integration,
        attempts: &mut usize,
    ) -> Option<Vec<J>> {
        if !self.ordered || !self.v.is_empty() || self.n != x.len() {
            return None;
        }
        let code = self.program.as_ref().or(self.drift.as_ref())?;
        // A two-state triangular flow can still use the path enclosure
        // at a nonsmooth transit. Keep one attempt for that fallback.
        let transit = self.n == 2
            && [1, 3]
                .iter()
                .any(|&i| matches!(code.ops[code.results[i]], Op::Constant(0.)));
        let limit = config.max_attempts.saturating_sub(usize::from(transit));
        chronological::step(
            code,
            self.params,
            at,
            from,
            duration,
            x,
            config.remainder_target,
            limit,
            attempts,
        )
    }
    pub fn path_available(&self) -> bool {
        self.v.is_empty() && self.n <= 8 && (self.program.is_some() || self.drift.is_some())
    }
    // Scalar replay only. An interval over the actual time argument
    // encloses the same right-continuous covariate piece as the Taylor
    // step. Do not copy point enclosures into parameter derivatives.
    pub fn path_step(&self, at: &Settings, from: I, h: I, x: &[J], parts: usize) -> Option<Vec<J>> {
        if !self.path_available() || parts == 0 || x.len() != self.n {
            return None;
        }
        let code = self.program.as_ref().or(self.drift.as_ref())?;
        let p = self
            .params
            .iter()
            .map(|u| crate::regions::A::constant(u.value))
            .collect::<Vec<_>>();
        let mut state = x.iter().map(|u| u.value).collect::<Vec<_>>();
        let dt = h / I::point(parts as f64);
        let mut memory = feedback::Memory::default();
        for k in 0..parts {
            let time = from + dt * I::point(k as f64);
            state = paths::transfer(code, &p, at, time, dt, &state, &mut memory)?;
        }
        Some(state.into_iter().map(J::constant).collect())
    }

    fn field(&self, at: &Settings) -> Option<Matrix> {
        let affine = self.program.as_ref()?;
        let n = self.n;
        let (params, v) = (self.params, self.v);
        let zero_time = J::constant(I::ZERO);
        let inputs = Inputs {
            params,
            at,
            time: &zero_time,
            h: &zero_time,
            nonnegative: &[],
        };
        let entries = inputs.eval(affine, &[], v)?;
        let force = entries.chunks_exact(n + 1).any(|row| !zero(&row[n]));
        let m = n + usize::from(force);
        let mut generator = Matrix::zeros(m);
        for (k, coeff) in entries.into_iter().enumerate() {
            if !zero(&coeff) {
                let i = k / (n + 1);
                let j = k % (n + 1);
                generator.data[i * m + j] = Some(Entry::new(coeff, v, None)?);
            }
        }
        Some(generator)
    }
    fn transition(&self, field: &Matrix, duration: &J) -> Option<Matrix> {
        let mut scaled = Matrix::zeros(field.n);
        let dt = Entry::new(duration.clone(), self.v, None)?;
        for (u, a) in scaled.data.iter_mut().zip(&field.data) {
            if let Some(rate) = a {
                *u = Some(product(&dt, rate, self.v)?);
            }
        }
        scaled.exponential(self.v)
    }
    pub fn advance(&self, at: &Settings, duration: &J, x: &[J]) -> Option<Vec<J>> {
        self.program.as_ref()?;
        if x.len() != self.n || at.covariates.iter().any(|&(_, s)| s != I::ZERO) {
            return None;
        }
        if self.n > 8 || self.v.len() > 16 {
            return self
                .transition(&self.field(at)?, duration)?
                .action(x, self.v);
        }
        // Exact endpoint bits, including the complete duration jet for
        // moving doses. Rates, covariates and dimensions have fixed arity
        // in a compiled model. A and B occasions may still differ in value.
        let key = std::iter::once(&duration.value)
            .chain(&duration.gradient)
            .chain(&duration.curvature)
            .chain(&at.rates)
            .chain(at.covariates.iter().map(|(c, _)| c))
            .flat_map(|u| [u.lower().to_bits(), u.upper().to_bits()])
            .collect::<Vec<_>>();
        let hit = self.memo.lock().ok()?.get(&key).cloned();
        let flow = if let Some(m) = hit {
            m
        } else {
            // The affine compiler rejects explicit time dependence and the
            // check above excludes covariate drift. Thus the exact rate and
            // covariate suffix alone identifies the unscaled generator.
            let cut = key.len() - 2 * (at.rates.len() + at.covariates.len());
            let inputs = &key[cut..];
            let cached = self.fields.lock().ok()?.get(inputs).cloned();
            let field = if let Some(f) = cached {
                f
            } else {
                let f = Arc::new(self.field(at)?);
                let mut fields = self.fields.lock().ok()?;
                if fields.len() < 16 {
                    fields.insert(inputs.to_vec(), f.clone());
                }
                f
            };
            let m = Arc::new(self.transition(&field, duration)?);
            let mut memo = self.memo.lock().ok()?;
            if memo.len() < 128 {
                memo.insert(key, m.clone());
            }
            m
        };
        let mut result = flow.action(x, self.v)?;
        // Stiff feedback can lose digits after many directed squarings.
        // Tighten physical values only, never jets. Opposite nonempty
        // flow entries signal a possible cycle, not a proof of positivity.
        if self.v.is_empty()
            && result
                .iter()
                .any(|z| z.value.upper() - z.value.lower() > 1e-12 * z.value.magnitude().max(1.))
            && (0..self.n)
                .any(|i| (0..i).any(|j| flow.at(i, j).is_some() && flow.at(j, i).is_some()))
        {
            if let Some(other) = self.path_step(at, at.time.range(), duration.value, x, 1) {
                for (a, b) in result.iter_mut().zip(other) {
                    a.value = intersect(a.value, b.value);
                    if !a.value.is_valid() {
                        return None;
                    }
                }
            }
        }
        Some(result)
    }
}
#[cfg(test)]
fn advance(
    rhs: &Program,
    at: &Settings,
    params: &[J],
    v: &[I],
    duration: &J,
    x: &[J],
) -> Option<Vec<J>> {
    Transitions::new(rhs, params, v).advance(at, duration, x)
}
