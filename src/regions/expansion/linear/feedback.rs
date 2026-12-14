//! Direct screens for linear compartment systems with feedback. All
//! arithmetic below concerns projected values, never derivative channels.
//!
//! Complete a column-substochastic generator A with an absorbing loss
//! state. On a time slab, choose omega >= max(-A_jj) and form the
//! column-stochastic jump matrix B(t) = I + A(t)/omega. For the flow
//! over h, Duhamel expansion after factoring out exp(-omega h) is a
//! Poisson mixture of ordered products of these matrices. All factors
//! lie in the same interval matrix, even with changing coefficients.
//!
//! A separate matrix Q bounds the mean flow from any input time to the
//! end. For j factors the weight of the averaged term is
//!   integral_0^1 exp(-mu u) (mu u)^j/j! du
//!     = sum_{k>=j} exp(-mu) mu^k/(k+1)!,   mu = omega h.
//! Thus Q is the same Poisson mixture of *running averages* of powers.
//! Given b(t) in [b], the response to forcing lies in h [Q] [b] by
//! nonnegativity. The forcing and incoming state may have either sign.

use super::{intersect, Op, Program, I};
use crate::regions::{series::Inputs, A};
use std::collections::BTreeMap;

fn probability(x: I) -> Option<I> {
    if !x.is_valid() {
        return None;
    }
    let clipped = I::new(x.lower().max(0.), x.upper().min(1.));
    clipped.is_valid().then_some(clipped)
}

// Canonicalize a small collection of pure operations by structural
// identity. This also covers repeated expressions such as q / volume,
// which need not share a source instruction. All other nodes are opaque.
pub(super) fn representatives(code: &Program) -> Vec<usize> {
    #[derive(PartialOrd, Ord, PartialEq, Eq)]
    enum Symbol {
        Constant(u64),
        Parameter(usize),
        State(usize),
        Square(usize),
        Time,
        Rate(usize),
        Covariate(usize),
        Add(usize, usize),
        Sub(usize, usize),
        Mul(usize, usize),
        Div(usize, usize),
    }
    let mut ids = Vec::with_capacity(code.ops.len());
    let mut symbols = BTreeMap::new();
    for (i, &op) in code.ops.iter().enumerate() {
        let key = match op {
            Op::Constant(c) => Symbol::Constant(c.to_bits()),
            Op::Parameter(j) => Symbol::Parameter(j),
            Op::Time => Symbol::Time,
            Op::State(j) => Symbol::State(j),
            Op::Square(j) => Symbol::Square(ids[j]),
            Op::Rate(j) => Symbol::Rate(j),
            Op::Covariate(j) => Symbol::Covariate(j),
            Op::Add(a, b) => Symbol::Add(ids[a], ids[b]),
            Op::Sub(a, b) => Symbol::Sub(ids[a], ids[b]),
            Op::Mul(a, b) => Symbol::Mul(ids[a], ids[b]),
            Op::Div(a, b) => Symbol::Div(ids[a], ids[b]),
            _ => {
                ids.push(i);
                continue;
            }
        };
        ids.push(*symbols.entry(key).or_insert(i));
    }
    ids
}

// Restore the exact dependence of the diagonal on transfer rates. Only
// structural identity licenses cancellation. A repeated parameter is
// the same symbol at every load. Every instruction, including
// denominators that cancel, must be valid in the original evaluation.
fn losses(code: &Program, inputs: &Inputs<'_>, n: usize) -> Option<Vec<I>> {
    let all = Program {
        ops: code.ops.clone(),
        results: (0..code.ops.len()).collect(),
    };
    let values = all
        .evaluate(&[], inputs)?
        .iter()
        .map(A::range)
        .collect::<Vec<_>>();
    if values.iter().any(|a| !a.is_valid()) {
        return None;
    }
    let literal = |i: usize| match code.ops[i] {
        Op::Constant(1.) => Some(1),
        Op::Constant(-1.) => Some(-1),
        _ => None,
    };
    let ids = representatives(code);
    let mut result = Vec::with_capacity(n);
    for j in 0..n {
        // Signed multiplicities in -sum_i A_ij, accumulated in reverse
        // topological order. Reject overflow before converting to f64.
        let mut coeff = vec![0_i32; values.len()];
        for &idx in code.results.iter().skip(j).step_by(n + 1) {
            let idx = ids[idx];
            coeff[idx] = coeff[idx].checked_sub(1)?;
        }
        let mut loss = I::ZERO;
        let mut nonnegative = true;
        let mut accumulate = |c: i32, a: I| {
            let term = I::point(f64::from(c)) * a;
            nonnegative &= term.is_valid() && term.lower() >= 0.;
            loss = loss + term;
        };
        for i in (0..coeff.len()).rev() {
            let c = coeff[i];
            if c == 0 {
                continue;
            }
            let mut add = |j: usize, m: i32| -> Option<()> {
                let j = ids[j];
                if j >= i {
                    return None;
                }
                coeff[j] = coeff[j].checked_add(c.checked_mul(m)?)?;
                Some(())
            };
            match code.ops[i] {
                Op::Add(a, b) => {
                    add(a, 1)?;
                    add(b, 1)?;
                }
                Op::Sub(a, b) => {
                    add(a, 1)?;
                    add(b, -1)?;
                }
                Op::Mul(a, b) if literal(a).is_some() => add(b, literal(a)?)?,
                Op::Mul(a, b) | Op::Div(a, b) if literal(b).is_some() => add(a, literal(b)?)?,
                _ => accumulate(c, values[i]),
            }
        }
        if !loss.is_valid() || (!nonnegative && loss.lower() < 0.) {
            return None;
        }
        result.push(I::new(loss.lower().max(0.), loss.upper()));
    }
    Some(result)
}

#[derive(Clone)]
struct Matrix {
    n: usize,
    a: Vec<I>,
}
impl Matrix {
    fn zero(n: usize) -> Self {
        Self {
            n,
            a: vec![I::ZERO; n * n],
        }
    }
    fn identity(n: usize) -> Self {
        let mut s = Self::zero(n);
        for i in 0..n {
            s.a[i * (n + 1)] = I::ONE;
        }
        s
    }
    // A row of A acts on a probability column x of B. For each endpoint
    // cost c, the identity c'x = t + sum_i (c_i-t) x_i is valid at ANY
    // chosen t. Pick a breakpoint near the continuous knapsack optimum.
    // The full expression in directed arithmetic is the only bound.
    fn product(&self, other: &Self) -> Option<Self> {
        let n = self.n;
        let mut out = Self::zero(n);
        let mut order = [0_usize; 9];
        for i in 0..n {
            let row = &self.a[i * n..(i + 1) * n];
            let mut low = [0_f64; 9];
            for sign in [false, true] {
                let cost = |k: usize| {
                    if sign {
                        row[k].upper()
                    } else {
                        -row[k].lower()
                    }
                };
                for (j, a) in order[..n].iter_mut().enumerate() {
                    *a = j;
                }
                order[..n].sort_unstable_by(|&a, &b| cost(b).total_cmp(&cost(a)));
                let top = cost(order[0]);
                for (j, minimum) in low[..n].iter_mut().enumerate() {
                    let mut fill = 0.;
                    for k in 0..n {
                        fill += other.a[k * n + j].lower();
                    }
                    let mut t = top;
                    for &k in &order[..n] {
                        t = cost(k);
                        let bound = other.a[k * n + j];
                        fill += bound.upper() - bound.lower();
                        if fill >= 1. {
                            break;
                        }
                    }
                    let mut v = I::point(t);
                    for k in 0..n {
                        let c = cost(k);
                        if c != t {
                            v = v + (I::point(c) - I::point(t)) * other.a[k * n + j];
                        }
                    }
                    if !v.is_valid() {
                        return None;
                    }
                    let end = v.upper().min(top);
                    if sign {
                        // The pivot can lose relative precision for a tiny
                        // component (e.g. the loss row with near-zero rate).
                        // Intersect with the unshifted nonnegative sum.
                        let direct = (0..n).fold(I::ZERO, |v, k| v + row[k] * other.a[k * n + j]);
                        if !direct.is_valid() {
                            return None;
                        }
                        out.a[i * n + j] = probability(I::new(
                            (*minimum).max(direct.lower()),
                            end.min(direct.upper()),
                        ))?;
                    } else {
                        *minimum = -end;
                    }
                }
            }
        }
        Some(out)
    }
    fn add(&mut self, weight: I, other: &Self) {
        for (a, &b) in self.a.iter_mut().zip(&other.a) {
            *a = *a + weight * b;
        }
    }
    fn complete(&mut self, tail: I) -> Option<()> {
        for y in &mut self.a {
            *y = probability(*y + tail)?;
        }
        // Every column sums to one. In particular a tiny leak is
        // tracked by its own small absolute uncertainty.
        let n = self.n;
        for i in 0..n {
            let absorbing = if i == n - 1 { I::ONE } else { I::ZERO };
            if !intersect(self.a[i * n + n - 1], absorbing).is_valid() {
                return None;
            }
            self.a[i * n + n - 1] = absorbing;
        }
        for j in 0..n - 1 {
            for i in 0..n {
                let mut v = I::ONE;
                for k in 0..n {
                    if k != i {
                        v = v - self.a[k * n + j];
                    }
                }
                let u = self.a[i * n + j];
                if !v.is_valid() {
                    return None;
                }
                self.a[i * n + j] =
                    probability(I::new(v.lower().max(u.lower()), v.upper().min(u.upper())))?;
            }
        }
        Some(())
    }
    fn mix(&self, mu: I) -> Option<(Self, Self)> {
        let n = self.n;
        let mut power = Self::identity(n);
        let mut running = Self::zero(n);
        let mut p = Self::zero(n);
        let mut q = Self::zero(n);
        let mut w = (-mu).fast_exp();
        for k in 0..=18 {
            if k > 0 {
                power = self.product(&power)?;
                w = w * mu / I::point(f64::from(k));
            }
            running.add(I::ONE, &power);
            p.add(w, &power);
            q.add(w / I::point(f64::from(k + 1)), &running);
        }
        // mu<=1/8. Every power and every running average is bounded by
        // one. Tail <= (1/8)^19 / 19! / (1 - 1/160) < 2^-113.
        let tail = I::new(0., f64::from_bits((1023 - 113) << 52));
        p.complete(tail)?;
        q.complete(tail)?;
        if self.a[(n - 1) * n..n * n - 1].iter().all(|&x| x == I::ZERO) {
            // The loss state is unreachable, even in the omitted tail.
            p.a[(n - 1) * n..n * n - 1].fill(I::ZERO);
            q.a[(n - 1) * n..n * n - 1].fill(I::ZERO);
        }
        Some((p, q))
    }
    fn flow(&self, mut mu: I) -> Option<(Self, Self)> {
        let n = self.n;
        if !mu.is_valid() {
            return None;
        }
        mu = I::new(mu.lower().max(0.), mu.upper());
        let mut steps = 0;
        while mu.upper() > 0.125 {
            if steps >= 64 {
                return None;
            }
            mu = mu * I::point(0.5);
            steps += 1;
        }
        let (mut p, mut q) = self.mix(mu)?;
        for _ in 0..steps {
            // The late and early half-slabs can have different matrices.
            // P = P_late P_early, Q = (Q_late + P_late Q_early)/2.
            let mut next = Self::zero(n);
            next.add(I::point(0.5), &q);
            next.add(I::point(0.5), &p.product(&q)?);
            next.complete(I::ZERO)?;
            q = next;
            p = p.product(&p)?;
            p.complete(I::ZERO)?;
        }
        Some((p, q))
    }
}

// A known interval for the sum of incoming states preserves part of
// their dependence between successive observations. Any shift t gives
// a valid enclosure, for signed states as well as positive ones.
fn action(c: &[I], x: &[I], total: Option<I>) -> I {
    let mut y = c.iter().zip(x).fold(I::ZERO, |v, (&a, &b)| v + a * b);
    if let Some(m) = total {
        for t in c.iter().flat_map(|u| [u.lower(), u.upper()]) {
            let t = I::point(t);
            let z = c.iter().zip(x).fold(t * m, |v, (&a, &b)| v + (a - t) * b);
            if z.is_valid() {
                y = intersect(y, z);
            }
        }
    }
    y
}

// One cache per screen or scalar replay. Store no trajectory, dose or
// observation in a transition. The incoming total is specific to one
// trajectory and must be cleared on every new occasion.
#[derive(Default)]
pub(super) struct Memory {
    pub(super) total: Option<I>,
    flows: BTreeMap<Vec<u64>, (Matrix, Matrix)>,
}
impl Memory {
    fn flow(&mut self, b: &Matrix, mu: I) -> Option<&(Matrix, Matrix)> {
        use std::collections::btree_map::Entry;
        if !mu.is_valid() {
            return None;
        }
        // The entire jump matrix and scaled step uniquely determine
        // both transition enclosures. Shape follows from key length.
        let key =
            b.a.iter()
                .chain([&mu])
                .flat_map(|u| [u.lower().to_bits(), u.upper().to_bits()])
                .collect::<Vec<_>>();
        if self.flows.len() >= 64 && !self.flows.contains_key(&key) {
            self.flows.clear();
        }
        Some(match self.flows.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(b.flow(mu)?),
        })
    }
}

pub(super) fn transfer(
    code: &Program,
    inputs: &Inputs<'_>,
    rates: &[I],
    h: I,
    x: &[I],
    memory: &mut Memory,
) -> Option<Vec<I>> {
    let n = x.len();
    let m = n + 1;
    if !(1..=8).contains(&n)
        || rates.len() != n * m
        || code.results.len() != rates.len()
        || !h.is_valid()
        || h.lower() < 0.
        || rates.iter().any(|v| !v.is_valid())
    {
        return None;
    }
    let mut lambda = f64::MIN_POSITIVE;
    for (i, row) in rates.chunks_exact(m).enumerate() {
        lambda = lambda.max(-row[i].lower());
        for (j, c) in row[..n].iter().enumerate() {
            if i != j && c.lower() < 0. {
                return None;
            }
        }
    }
    let leak = losses(code, inputs, n)?;
    let inv = I::point(lambda).reciprocal();
    let mut b = Matrix::identity(m);
    for i in 0..n {
        for j in 0..n {
            b.a[i * m + j] = probability(b.a[i * m + j] + rates[i * m + j] * inv)?;
        }
        b.a[n * m + i] = probability(leak[i] * inv)?;
    }
    b.complete(I::ZERO)?;
    let total = memory.total;
    let (p, q) = memory.flow(&b, h * I::point(lambda))?;
    let force = rates.chunks_exact(m).map(|row| row[n]).collect::<Vec<_>>();
    let positive = x.iter().chain(&force).all(|c| c.lower() >= 0.);
    let mut y = vec![I::ZERO; n];
    for (i, d) in y.iter_mut().enumerate() {
        *d = action(&p.a[i * m..i * m + n], x, total)
            + h * action(&q.a[i * m..i * m + n], &force, None);
        if !d.is_valid() {
            return None;
        }
        if positive {
            *d = I::new(d.lower().max(0.), d.upper());
        }
    }
    // A physical column survives with weight one minus the loss entry.
    let survived = |f: &Matrix| {
        f.a[n * m..n * m + n]
            .iter()
            .map(|&v| probability(I::ONE - v))
            .collect::<Option<Vec<_>>>()
    };
    let mass = action(&survived(p)?, x, total) + h * action(&survived(q)?, &force, None);
    memory.total = mass.is_valid().then_some(mass);
    if let Some(mass) = memory.total {
        for i in 0..n {
            let mut u = mass;
            for (j, &v) in y.iter().enumerate() {
                if j != i {
                    u = u - v;
                }
            }
            if u.is_valid() {
                y[i] = intersect(y[i], u);
            }
        }
    }
    y.iter().all(|v| v.is_valid()).then_some(y)
}
