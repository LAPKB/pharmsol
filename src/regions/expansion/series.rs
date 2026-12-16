//! Normalized derivatives in local time s, t = t0 + s h, s in [0,1].
//! h can itself depend on the parameters. The projected time polynomial
//! represents the physical solution, the anchor and its variations. For
//! nonlinear unary recurrences we need not identify a unique matrix away
//! from the anchor. See the common integral remainder argument in SE_BB.
use super::{
    super::{
        compiler::{Op, Program},
        series::{compare, integral},
        Settings,
    },
    algebra::{Algebra, Core, Term, Unary},
    OdeExpansion as J, I,
};

mod inline;
mod point;
pub(super) use point::Folded;

// Both the regional and fixed-point solvers use exactly the same time
// recurrence, expression domains and branch tests. A partial sum (Core)
// need only enclose its full range (Term) when another operation reads it.
// A compact row's value, coefficient channels and full range have
// different consumers. The schedule can omit only derived channels.
// A skipped bound cannot stand in for a branch or domain test.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Need {
    Core,
    Jet,
    Range,
}

fn demands(prog: &Program, needs_output_range: bool) -> Vec<Need> {
    use Need::*;
    use Op::*;
    let mut use_at = vec![Core; prog.ops.len()];
    let mut mark = |idx: usize, level| use_at[idx] = use_at[idx].max(level);
    for (j, &op) in prog.ops.iter().enumerate() {
        match op {
            // Ordered products only read the parameter displacement
            // and slope of the right argument.
            Mul(i, l) => {
                mark(i, Jet);
                mark(l, Range);
            }
            Square(i) => mark(i, Range),
            // Quotient coefficients also occur as left factors.
            Div(_, l) => {
                mark(j, Jet);
                mark(l, Range);
            }
            Constant(_) | Rate(_) | State(_) | Time | Parameter(_) | Covariate(_) | Add(..)
            | Sub(..) => {}
            Exp(i) | Ln(i) | Sqrt(i) => {
                mark(j, Range);
                mark(i, Range);
            }
            Cos(i, l) | Sin(i, l) | HillRatio(i, l) | PowLog(i, l) => {
                mark(j, Range);
                mark(i, Range);
                mark(l, Range);
            }
            HillFraction(i, l) | Min(i, l) | Max(i, l) | Compare(_, i, l) => {
                mark(i, Range);
                mark(l, Range);
            }
            Select(test, _, _) | Integral(_, test) => mark(test, Range),
        }
    }
    for &j in &prog.results {
        // A static evaluation exposes the result. For a clock with
        // parameter channels the state recurrence uses h*rhs in full.
        // For constant h this is scalar axpy, reading only the core.
        mark(j, if needs_output_range { Range } else { Core });
    }
    use_at
}

pub(super) trait Arithmetic {
    // Only the compact backend opts into partial internal rows.
    const SELECT: bool = false;
    fn complete(&self, x: Self::Core, _: Need) -> Option<Self::Term> {
        self.finish(x)
    }
    type Core: Clone;
    type Term: Clone;
    fn tape(size: usize) -> Vec<Self::Term> {
        Vec::with_capacity(size)
    }
    fn release(_: Vec<Self::Term>) {}
    fn fixed(&self) -> bool;
    fn constant(x: I) -> Self::Core;
    fn jet(x: &J) -> Self::Core;
    fn read(x: &Self::Term) -> &Self::Core;
    fn range(x: &Self::Term) -> I;
    fn zero(x: &Self::Term) -> bool;
    fn scale(x: Self::Core, a: I) -> Self::Core;
    fn axpy(x: &mut Self::Core, a: I, y: &Self::Core);
    fn product(x: &mut Self::Core, a: I, y: &Self::Term, z: &Self::Term);
    fn finish(&self, x: Self::Core) -> Option<Self::Term>;
    fn quotient(&self, x: Self::Core, y: &Self::Term) -> Option<Self::Core>;
    fn unary(&self, op: Unary, x: &Self::Term) -> Option<Self::Core>;
}

impl Arithmetic for Algebra<'_> {
    type Core = Core;
    type Term = Term;
    fn fixed(&self) -> bool {
        self.v.is_empty()
    }
    fn constant(x: I) -> Core {
        Core::constant(x)
    }
    fn jet(x: &J) -> Core {
        Core::from(x.clone())
    }
    fn read(x: &Term) -> &Core {
        &x.core
    }
    fn range(x: &Term) -> I {
        x.range()
    }
    fn zero(x: &Term) -> bool {
        let p = x.full();
        p.value == I::ZERO && p.gradient.iter().chain(&p.curvature).all(|s| *s == I::ZERO)
    }
    fn scale(x: Core, a: I) -> Core {
        x.scale(a)
    }
    fn axpy(x: &mut Core, a: I, y: &Core) {
        x.axpy(a, y);
    }
    fn product(x: &mut Core, a: I, y: &Term, z: &Term) {
        x.product(a, y, z);
    }
    fn finish(&self, x: Core) -> Option<Term> {
        self.finish(x)
    }
    fn quotient(&self, x: Core, y: &Term) -> Option<Core> {
        self.quotient(x, y)
    }
    fn unary(&self, op: Unary, x: &Term) -> Option<Core> {
        self.unary(op, x)
    }
}

pub(super) struct Inputs<'a> {
    pub params: &'a [J],
    pub at: &'a Settings,
    pub time: &'a J,
    pub h: &'a J,
    pub nonnegative: &'a [bool],
}
fn int(k: usize) -> I {
    I::point(k as f64)
}

// Restrict both the endpoint rule and the direct recurrence to the exact
// three instructions emitted by Builder::power, including the exponent.
fn lowered_power(prog: &Program, j: usize) -> Option<(usize, usize)> {
    if j < 2 {
        return None;
    }
    match (prog.ops[j - 2], prog.ops[j - 1], prog.ops[j]) {
        (Op::PowLog(x, p), Op::Mul(l, e), Op::Exp(m)) if l == j - 2 && m == j - 1 && e == p => {
            Some((x, p))
        }
        _ => None,
    }
}

// Intermediate logarithm and product powers can be skipped only when
// the fused exponential is their sole consumer.
fn private_pair(prog: &Program, j: usize) -> bool {
    use Op::*;
    let uses = |k: usize| k == j - 1 || k == j - 2;
    !prog.results.iter().copied().any(uses)
        && !prog.ops[j + 1..].iter().any(|&op| match op {
            Constant(..) | Rate(..) | Time | Covariate(..) | State(..) | Parameter(..) => false,
            Square(i) | Ln(i) | Exp(i) | Sqrt(i) | Integral(_, i) => uses(i),
            Add(i, l)
            | Sub(i, l)
            | Mul(i, l)
            | Div(i, l)
            | PowLog(i, l)
            | Min(i, l)
            | Max(i, l)
            | Sin(i, l)
            | Cos(i, l)
            | Compare(_, i, l)
            | HillRatio(i, l)
            | HillFraction(i, l) => uses(i) || uses(l),
            Select(c, i, l) => uses(c) || uses(i) || uses(l),
        })
}

// Upper bounds on *time* degree, including all parameter channels.
// Only exact polynomial structure is used. A zero value at one anchor
// says nothing about a clock or parameter derivative. The zeroth term
// is always evaluated, including all denominator and branch checks.
fn time_degrees(prog: &Program, limit: usize, fixed: bool) -> Vec<usize> {
    if limit == 0 {
        return Vec::new();
    }
    let mut degree = Vec::<usize>::with_capacity(prog.ops.len());
    for &op in &prog.ops {
        let d = match op {
            Op::Constant(_) | Op::Rate(_) | Op::Parameter(_) => 0,
            Op::Time | Op::Covariate(_) => 1,
            Op::Add(i, j) | Op::Sub(i, j) => degree[i].max(degree[j]),
            Op::Square(i) => 2 * degree[i],
            Op::Mul(i, j) => degree[i] + degree[j],
            Op::Div(i, j) if degree[j] == 0 => degree[i],
            _ => limit,
        };
        if fixed && matches!(op, Op::Exp(..)) {
            let j = degree.len();
            if let Some((_, p)) = lowered_power(prog, j) {
                if degree[p] == 0 && private_pair(prog, j) {
                    degree[j - 2..].fill(0);
                }
            }
        }
        degree.push(d.min(limit));
    }
    degree
}

impl Inputs<'_> {
    pub fn eval(&self, prog: &Program, x: &[J], v: &[I]) -> Option<Vec<J>> {
        if v.is_empty() {
            return self.fixed_eval(prog, x);
        }
        if Self::compact(prog, x, v, 0) {
            return self.compact_eval(prog, x, v);
        }
        let a = Algebra { v, delta: &[] };
        let initial = x.iter().cloned().map(Core::from);
        let mut table = self.run(prog, initial, &a, 0)?;
        Some(
            table
                .iter_mut()
                .map(|s| s.pop().unwrap().into_jet())
                .collect(),
        )
    }

    pub fn run(
        &self,
        prog: &Program,
        initial: impl Iterator<Item = Core>,
        a: &Algebra<'_>,
        degree: usize,
    ) -> Option<Vec<Vec<Term>>> {
        self.run_with(prog, initial, a, degree)
    }

    pub(super) fn run_with<A: Arithmetic>(
        &self,
        prog: &Program,
        initial: impl Iterator<Item = A::Core>,
        a: &A,
        degree: usize,
    ) -> Option<Vec<Vec<A::Term>>> {
        let mut x = initial
            .map(|u| {
                let mut vec = Vec::with_capacity(degree + 1);
                vec.push(a.finish(u)?);
                Some(vec)
            })
            .collect::<Option<Vec<_>>>()?;
        // Contiguous rows by time order. Static evaluation and the many
        // Picard checks now use a single allocation for all registers.
        let n = prog.ops.len();
        let demands = if A::SELECT {
            demands(prog, degree == 0 || !self.h.gradient.is_empty())
        } else {
            Vec::new()
        };
        let h = a.finish(A::jet(self.h))?;
        let degrees = time_degrees(prog, degree, a.fixed());
        // Row zero contains the whole tape. In higher rows a constant
        // needs no storage: every such register addresses one shared zero.
        let mut stride = 0usize;
        let columns = degrees
            .iter()
            .map(|&d| {
                if d == 0 {
                    0
                } else {
                    stride += 1;
                    stride
                }
            })
            .collect::<Vec<_>>();
        let pos = |j: usize, k: usize| {
            if k == 0 {
                j
            } else if columns[j] == 0 {
                n
            } else {
                n + (k - 1) * stride + columns[j]
            }
        };
        let size = n
            .checked_add(1)?
            .checked_add(stride.checked_mul(degree.saturating_sub(1))?)?;
        let mut v = A::tape(size);
        for k in 0..degree.max(1) {
            if k == 1 {
                v.push(a.finish(A::constant(I::ZERO))?);
            }
            for (j, op) in prog.ops.iter().copied().enumerate() {
                let zero = || A::constant(I::ZERO);
                if k > 0 && k > degrees[j] {
                    if degrees[j] > 0 {
                        v.push(a.finish(zero())?);
                    }
                    continue;
                }
                debug_assert_eq!(v.len(), pos(j, k));
                let pick = |i: usize| A::read(&v[pos(i, k)]).clone();
                let first = |i: usize| A::range(&v[i]);
                let product = |i: usize, l: usize| {
                    let mut r = zero();
                    if k == 0 {
                        A::product(&mut r, I::ONE, &v[i], &v[l]);
                        return r;
                    }
                    for t in k.saturating_sub(degrees[l])..=k.min(degrees[i]) {
                        A::product(&mut r, I::ONE, &v[pos(i, t)], &v[pos(l, k - t)]);
                    }
                    r
                };
                let divide = |i: usize, l: usize| {
                    let mut r = pick(i);
                    if k == 0 {
                        return a.quotient(r, &v[l]);
                    }
                    for t in 1..=k.min(degrees[l]) {
                        A::product(&mut r, -I::ONE, &v[pos(j, k - t)], &v[pos(l, t)]);
                    }
                    a.quotient(r, &v[l])
                };
                let zero_power = |base: usize, exponent: usize| {
                    degree == 0
                        && self.h.value == I::ZERO
                        && A::zero(&v[base])
                        && first(exponent).lower() > 0.
                };
                let core = match op {
                    Op::Time => match k {
                        0 => A::jet(self.time),
                        1 => A::read(&h).clone(),
                        _ => zero(),
                    },
                    Op::Covariate(i) => {
                        let (u, w) = self.at.covariates[i];
                        match k {
                            0 => {
                                let mut p = J::constant(u);
                                p.axpy(w, self.time);
                                A::jet(&p)
                            }
                            1 => A::scale(A::read(&h).clone(), w),
                            _ => zero(),
                        }
                    }
                    Op::Parameter(i) if k == 0 => A::jet(&self.params[i]),
                    Op::Constant(c) if k == 0 => A::constant(I::point(c)),
                    Op::Rate(i) if k == 0 => A::constant(self.at.rates[i]),
                    Op::Parameter(_) | Op::Constant(_) | Op::Rate(_) => zero(),
                    Op::State(i) => {
                        v.push(x[i][k].clone());
                        continue;
                    }
                    Op::Add(i, l) | Op::Sub(i, l) => {
                        let mut r = pick(i);
                        A::axpy(
                            &mut r,
                            if matches!(op, Op::Add(..)) {
                                I::ONE
                            } else {
                                -I::ONE
                            },
                            A::read(&v[pos(l, k)]),
                        );
                        r
                    }
                    Op::Square(i) => product(i, i),
                    Op::Mul(i, l) => product(i, l),
                    Op::Div(i, l) => divide(i, l)?,
                    Op::Min(i, l) | Op::Max(i, l) => {
                        // A face test in flow.rs can justify a smooth extension
                        // through the boundary of the nonnegative orthant.
                        let positive = |i: usize| match prog.ops[i] {
                            Op::State(s) => self.nonnegative.get(s) == Some(&true),
                            _ => false,
                        };
                        let (u, w) = (first(i), first(l));
                        let min = matches!(op, Op::Min(..));
                        if i == l || u.upper() < w.lower() || (u == I::ZERO && positive(l)) {
                            pick(if min { i } else { l })
                        } else if w.upper() < u.lower() || (w == I::ZERO && positive(i)) {
                            pick(if min { l } else { i })
                        } else if u == w && u.lower() == u.upper() && degree == 0 && a.fixed() {
                            A::constant(u)
                        } else {
                            return None;
                        }
                    }
                    Op::Compare(test, i, l) => {
                        let dec = compare(test, first(i), first(l))?;
                        if dec.lower() != dec.upper() {
                            return None;
                        }
                        if k == 0 {
                            A::constant(dec)
                        } else {
                            zero()
                        }
                    }
                    Op::Select(test, i, l) => {
                        if first(test) == I::ONE {
                            pick(i)
                        } else if first(test) == I::ZERO {
                            pick(l)
                        } else {
                            return None;
                        }
                    }
                    Op::Integral(f, i) => {
                        let r = integral(f, first(i))?;
                        if r.lower() != r.upper() {
                            return None;
                        }
                        if k == 0 {
                            A::constant(r)
                        } else {
                            zero()
                        }
                    }
                    Op::HillRatio(i, l) => {
                        if first(i).lower() > 0. && first(l).lower() > 0. {
                            divide(l, i)?
                        } else if first(i).upper() < 0. || (degree == 0 && first(i).upper() <= 0.) {
                            if k == 0 {
                                A::constant(I::ONE)
                            } else {
                                zero()
                            }
                        } else {
                            return None;
                        }
                    }
                    Op::HillFraction(i, l) => {
                        if first(i).lower() > 0. {
                            pick(l)
                        } else if first(i).upper() <= 0. {
                            zero()
                        } else {
                            return None;
                        }
                    }
                    // Only a tagged power with an identically zero base
                    // has this endpoint. Never interpret a user log at zero.
                    Op::PowLog(b, e) if zero_power(b, e) => zero(),
                    Op::Exp(_)
                        if k == 0
                            && lowered_power(prog, j).is_some_and(|(b, e)| zero_power(b, e)) =>
                    {
                        zero()
                    }
                    Op::Exp(i) if k == 0 => a.unary(Unary::Exp, &v[i])?,
                    Op::Ln(i) | Op::PowLog(i, _) if k == 0 => a.unary(Unary::Log, &v[i])?,
                    Op::Sqrt(i) if k == 0 => a.unary(Unary::Sqrt, &v[i])?,
                    Op::Sin(i, _) if k == 0 => a.unary(Unary::Sin, &v[i])?,
                    Op::Cos(i, _) if k == 0 => a.unary(Unary::Cos, &v[i])?,
                    Op::Exp(_)
                        if a.fixed()
                            && lowered_power(prog, j).is_some_and(|(_, e)| degrees[e] == 0) =>
                    {
                        // Only the tagged lowering y=x^p with p constant
                        // in time. k=0 already proved x>0 on the slab.
                        // From x y'=p x' y, k x_0 y_k =
                        // sum_i (p i-(k-i)) x_i y_{k-i}.
                        let (b, e) = lowered_power(prog, j)?;
                        let mut r = zero();
                        for t in 1..=k.min(degrees[b]) {
                            let coeff = int(t) * first(e) - int(k - t);
                            A::product(&mut r, coeff, &v[pos(b, t)], &v[pos(j, k - t)]);
                        }
                        A::scale(a.quotient(r, &v[b])?, int(k).reciprocal())
                    }
                    Op::Exp(i) | Op::Sin(i, _) | Op::Cos(i, _) => {
                        let (l, sign) = match op {
                            Op::Sin(_, l) => (l, I::ONE),
                            Op::Cos(_, l) => (l, -I::ONE),
                            _ => (j, I::ONE),
                        };
                        let mut r = zero();
                        for t in 1..=k.min(degrees[i]) {
                            A::product(&mut r, int(t), &v[pos(i, t)], &v[pos(l, k - t)]);
                        }
                        A::scale(r, sign / int(k))
                    }
                    Op::Ln(i) | Op::PowLog(i, _) => {
                        let mut r = A::scale(pick(i), int(k));
                        for t in 1.max(k.saturating_sub(degrees[i]))..k {
                            A::product(&mut r, -int(t), &v[pos(j, t)], &v[pos(i, k - t)]);
                        }
                        A::scale(a.quotient(r, &v[i])?, int(k).reciprocal())
                    }
                    Op::Sqrt(i) => {
                        let mut r = pick(i);
                        for t in 1..k {
                            A::product(&mut r, -I::ONE, &v[pos(j, t)], &v[pos(j, k - t)]);
                        }
                        A::scale(a.quotient(r, &v[j])?, I::point(0.5))
                    }
                };
                v.push(if A::SELECT {
                    a.complete(core, demands[j])?
                } else {
                    a.finish(core)?
                });
            }
            if degree != 0 {
                for (state, &i) in x.iter_mut().zip(&prog.results) {
                    let mut r = A::constant(I::ZERO);
                    A::product(&mut r, int(k + 1).reciprocal(), &h, &v[pos(i, k)]);
                    state.push(a.finish(r)?);
                }
            }
        }
        let result = if degree == 0 {
            prog.results.iter().map(|&j| vec![v[j].clone()]).collect()
        } else {
            x
        };
        A::release(v);
        Some(result)
    }
}
