//! Inline parameter and signed state channels for small systems.
//! The shared time-series interpreter still owns the recurrence, domains
//! and branch checks. Match the arithmetic order in algebra.rs including
//! its independently transported input coefficients. Larger systems use
//! the original dynamically sized algebra.
use super::super::algebra::intersect;
use super::{Algebra, Arithmetic, Core, Inputs, Program, Unary, I, J};

#[cfg(test)]
mod tests;

// Storage limits only. The dynamically sized implementation is the fallback
// for larger dimensions, larger state vectors, or long expression tapes.
// Cap retention independently of peak per-call scratch.
const MAX_ROWS: usize = 16_384;
const KEEP_ROWS: usize = 512;
const D: usize = 8;
const H: usize = D * (D + 1) / 2;
const S: usize = 4;
fn tri(n: usize) -> usize {
    n * (n + 1) / 2
}

#[derive(Clone, Copy)]
struct Jet {
    a: I,
    b: [I; D],
    c: [I; H],
    n: usize,
}
impl Jet {
    const EMPTY: Self = Self {
        a: I::ZERO,
        b: [I::ZERO; D],
        c: [I::ZERO; H],
        n: 0,
    };
    fn pack(x: &J) -> Self {
        let n = x.gradient.len();
        let mut y = Self {
            a: x.value,
            n,
            ..Self::EMPTY
        };
        y.b[..n].copy_from_slice(&x.gradient);
        y.c[..tri(n)].copy_from_slice(&x.curvature);
        y
    }
    fn unpack(&self) -> J {
        J {
            value: self.a,
            gradient: self.b[..self.n].to_vec(),
            curvature: self.c[..tri(self.n)].to_vec(),
        }
    }
    fn valid(&self) -> bool {
        self.a.is_valid()
            && self.b[..self.n].iter().all(|w| w.is_valid())
            && self.c[..tri(self.n)].iter().all(|w| w.is_valid())
    }
    fn axpy(&mut self, a: I, rhs: &Self) {
        self.a = self.a + a * rhs.a;
        self.n = self.n.max(rhs.n);
        #[inline(always)]
        fn apply(x: &mut [I], a: I, y: &[I]) {
            if a == I::ONE {
                for (u, &w) in x.iter_mut().zip(y) {
                    *u = *u + w;
                }
            } else if a == -I::ONE {
                for (u, &w) in x.iter_mut().zip(y) {
                    *u = *u - w;
                }
            } else {
                for (u, &w) in x.iter_mut().zip(y) {
                    *u = *u + a * w;
                }
            }
        }
        apply(&mut self.b, a, &rhs.b[..rhs.n]);
        apply(&mut self.c, a, &rhs.c[..tri(rhs.n)]);
    }
    fn change(&self, v: &[I], terms: &[I; H], d: &mut [I; D]) -> I {
        let n = self.n;
        if n == 0 {
            return I::ZERO;
        }
        let mut q = I::ZERO;
        *d = self.b;
        for (&b, &x) in self.b[..n].iter().zip(&v[..n]) {
            q = q + b * x;
        }
        if self.c[..tri(n)].iter().all(|w| *w == I::ZERO) {
            return q;
        }
        let mut k = 0;
        for i in 0..n {
            for j in i..n {
                let c = self.c[k];
                k += 1;
                if c == I::ZERO {
                    continue;
                }
                d[i] = d[i] + c * v[j];
                if i != j {
                    d[j] = d[j] + c * v[i];
                }
                q = q + c * terms[k - 1];
            }
        }
        let mut r = I::ZERO;
        for j in 0..n {
            r = r + d[j] * v[j];
        }
        intersect(r, q)
    }
}
#[derive(Clone, Copy)]
struct Base {
    base: Jet,
    t: [I; S],
    count: usize,
}
impl Base {
    fn new(base: Jet) -> Self {
        Self {
            base,
            t: [I::ZERO; S],
            count: 0,
        }
    }
    fn add(&mut self, a: I, y: &Self) {
        self.count = self.count.max(y.count);
        for j in 0..y.count {
            self.t[j] = self.t[j] + a * y.t[j];
        }
    }
    fn unpack(&self) -> Core {
        Core {
            base: self.base.unpack(),
            transfer: self.t[..self.count].to_vec(),
        }
    }
}
#[derive(Clone, Copy)]
struct Row {
    core: Base,
    full: Jet,
    rho: I,
    d: [I; D],
    inc: I,
}
struct Inline<'a> {
    v: &'a [I],
    delta: &'a [Jet],
    terms: [I; H],
    small: bool,
}
impl<'a> Inline<'a> {
    fn new(v: &'a [I], delta: &'a [Jet]) -> Option<Self> {
        let mut terms = [I::ZERO; H];
        let mut k = 0;
        for (i, &u) in v.iter().enumerate() {
            for (j, &w) in v.iter().enumerate().skip(i) {
                terms[k] = if i == j {
                    u.square()
                } else {
                    I::point(2.) * u * w
                };
                if !terms[k].is_valid() {
                    return None;
                }
                k += 1;
            }
        }
        if delta.iter().any(|d| !d.valid()) {
            return None;
        }
        let small = v.iter().copied().all(ordinary) && delta.iter().all(Jet::ordinary);
        Some(Self {
            v,
            delta,
            terms,
            small,
        })
    }
    fn correction(&self, x: &Base) -> Jet {
        let mut y = Jet::EMPTY;
        for j in 0..x.count {
            if x.t[j] == I::ZERO {
                continue;
            }
            y.axpy(x.t[j], &self.delta[j]);
        }
        y
    }
}
fn sym(a: &[I; D], b: &[I; D], i: usize, j: usize) -> I {
    if i == j {
        a[i] * b[j]
    } else {
        (a[i] * b[j] + a[j] * b[i]) * I::point(0.5)
    }
}
// A worker can reuse its scratch capacity across Taylor steps. No model or
// coefficient survives release. Reentrant calls get a fresh empty buffer.
thread_local! {
    static TAPE:std::cell::Cell<Vec<Row>> = const { std::cell::Cell::new(Vec::new()) };
}
// The maximum chart has 8 axes and 4 input-state channels. With
// inputs up to 2^128, the full coefficients stay below 2^264 and
// their quadratic projections below 2^540. The two projections
// enclose the same scalar, so their intersection cannot be empty.
// Reject a NaN and use the fully checked path for all larger values.
const SMALL: f64 = f64::from_bits((1023 + 128) << 52);
fn ordinary(x: I) -> bool {
    x.lower() >= -SMALL && x.upper() <= SMALL
}
impl Jet {
    fn ordinary(&self) -> bool {
        ordinary(self.a)
            && self.b[..self.n].iter().copied().all(ordinary)
            && self.c[..tri(self.n)].iter().copied().all(ordinary)
    }
}
impl Inline<'_> {
    fn ordinary(&self, x: &Base) -> bool {
        self.small && x.base.ordinary() && x.t[..x.count].iter().copied().all(ordinary)
    }
    // Only the constant term of the corrected numerator is consumed
    // by division. Sum transfer coefficients in the original order.
    fn with_anchor(&self, mut x: Base) -> Option<(Base, I)> {
        if !self.ordinary(&x) {
            let actual = self.finish(x)?;
            return Some((actual.core, actual.full.a));
        }
        let mut a = x.base.a;
        if x.count > 0 {
            x.base.n = self.v.len();
            let mut r = I::ZERO;
            for j in 0..x.count {
                if x.t[j] != I::ZERO {
                    r = r + x.t[j] * self.delta[j].a;
                }
            }
            a = r + a;
        }
        Some((x, a))
    }
}

impl Arithmetic for Inline<'_> {
    const SELECT: bool = true;
    fn complete(&self, mut core: Base, need: super::Need) -> Option<Row> {
        // Unused projected fields are invalid sentinels. An incorrect
        // future consumer cannot silently interpret them as zero.
        if need == super::Need::Range || !self.ordinary(&core) {
            return self.finish(core);
        }
        let mut full = core.base;
        let mut rho = I::ZERO;
        if core.count > 0 {
            core.base.n = self.v.len();
            if need == super::Need::Core {
                full.a = I::INVALID;
                rho = I::INVALID;
            } else {
                full = self.correction(&core);
                rho = full.a;
                full.axpy(I::ONE, &core.base);
            }
        }
        Some(Row {
            core,
            full,
            rho,
            d: [I::INVALID; D],
            inc: I::INVALID,
        })
    }
    type Core = Base;
    type Term = Row;
    fn tape(size: usize) -> Vec<Row> {
        let mut v = TAPE.try_with(std::cell::Cell::take).unwrap_or_default();
        v.reserve(size);
        v
    }
    fn release(mut v: Vec<Row>) {
        if v.capacity() <= KEEP_ROWS {
            v.clear();
            let _ = TAPE.try_with(|t| t.set(v));
        }
    }
    fn fixed(&self) -> bool {
        false
    }
    fn constant(x: I) -> Base {
        Base::new(Jet { a: x, ..Jet::EMPTY })
    }
    fn jet(x: &J) -> Base {
        Base::new(Jet::pack(x))
    }
    fn read(x: &Row) -> &Base {
        &x.core
    }
    fn range(x: &Row) -> I {
        x.full.a + x.inc
    }
    fn zero(x: &Row) -> bool {
        x.full.a == I::ZERO
            && x.full.b[..x.full.n].iter().all(|w| *w == I::ZERO)
            && x.full.c[..tri(x.full.n)].iter().all(|w| *w == I::ZERO)
    }
    fn scale(mut x: Base, a: I) -> Base {
        let y = &mut x.base;
        y.a = y.a * a;
        for b in &mut y.b[..y.n] {
            *b = *b * a;
        }
        for c in &mut y.c[..tri(y.n)] {
            *c = *c * a;
        }
        for t in &mut x.t[..x.count] {
            *t = *t * a;
        }
        x
    }
    fn axpy(x: &mut Base, a: I, y: &Base) {
        x.base.axpy(a, &y.base);
        x.add(a, y);
    }
    fn product(z: &mut Base, s: I, x: &Row, y: &Row) {
        let (p, q) = (&x.full, &y.full);
        if p.n == 0 && x.core.count == 0 {
            return Self::axpy(z, s * p.a, &y.core);
        }
        if q.n == 0 && y.core.count == 0 {
            return Self::axpy(z, s * q.a, &x.core);
        }
        let (a, b) = (&x.core.base, &y.core.base);
        if y.core.count != 0 {
            z.add(s * p.a, &y.core);
        }
        if x.core.count != 0 {
            z.add(s * q.a, &x.core);
        }
        let z = &mut z.base;
        z.a = z.a + s * (a.a * b.a - x.rho * y.rho);
        z.n = p.n.max(q.n);
        for i in 0..z.n {
            z.b[i] = z.b[i] + s * (p.a * b.b[i] + q.a * a.b[i]);
        }
        // The zero tests below are on exact coefficients of already
        // validated inputs. Keep the final addition even for a zero
        // mixed term, preserving signed-zero conventions.
        if s == I::ONE {
            let mut k = 0;
            for i in 0..z.n {
                for j in i..z.n {
                    let mut f = p.a * b.c[k];
                    if a.c[k] != I::ZERO || p.c[k] != I::ZERO {
                        f = f + q.a * a.c[k] + y.inc * p.c[k];
                    }
                    let mixed = if p.b[i] == I::ZERO && p.b[j] == I::ZERO {
                        I::ZERO
                    } else {
                        sym(&p.b, &y.d, i, j)
                    };
                    z.c[k] = z.c[k] + (f + mixed);
                    k += 1;
                }
            }
            return;
        }
        let mut k = 0;
        for i in 0..z.n {
            for j in i..z.n {
                let f = p.a * b.c[k] + q.a * a.c[k] + y.inc * p.c[k] + sym(&p.b, &y.d, i, j);
                z.c[k] = z.c[k] + s * f;
                k += 1;
            }
        }
    }
    fn finish(&self, mut core: Base) -> Option<Row> {
        if !core.base.valid() || core.t[..core.count].iter().any(|z| !z.is_valid()) {
            return None;
        }
        let mut full = core.base;
        let mut rho = I::ZERO;
        if core.count > 0 {
            core.base.n = self.v.len();
            full = self.correction(&core);
            rho = full.a;
            full.axpy(I::ONE, &core.base);
            if !full.valid() {
                return None;
            }
        }
        let mut d = [I::ZERO; D];
        let inc = full.change(self.v, &self.terms, &mut d);
        if !(full.a + inc).is_valid() {
            return None;
        }
        Some(Row {
            core,
            full,
            rho,
            d,
            inc,
        })
    }
    fn quotient(&self, x: Base, y: &Row) -> Option<Base> {
        let b = &y.core.base;
        let den = y.full.a;
        let range = Self::range(y);
        if den.contains(0.) || range.contains(0.) {
            return None;
        }
        if y.full.n == 0 && y.core.count == 0 {
            return Some(Self::scale(x, den.reciprocal()));
        }
        let (mut q, anchor) = self.with_anchor(x)?;
        let inv = den.reciprocal();
        let reciprocal = range.reciprocal();
        let q0 = anchor * inv;
        q.add(-q0, &y.core);
        for j in 0..q.count {
            q.t[j] = q.t[j] * inv;
        }
        let corr = self.correction(&q);
        let mut g = [I::ZERO; D];
        q.base.n = self.v.len();
        q.base.a = if q.count == 0 {
            q0
        } else {
            let naive = q0 - corr.a;
            if b.a.contains(0.) {
                naive
            } else {
                intersect(naive, (q.base.a + corr.a * y.rho) / b.a)
            }
        };
        for (i, value) in g[..q.base.n].iter_mut().enumerate() {
            q.base.b[i] = (q.base.b[i] - q0 * b.b[i]) * inv;
            *value = q.base.b[i] + corr.b[i];
        }
        let mut k = 0;
        for i in 0..q.base.n {
            for j in i..q.base.n {
                q.base.c[k] = (q.base.c[k] - q0 * b.c[k] - sym(&g, &y.d, i, j) - y.inc * corr.c[k])
                    * reciprocal;
                k += 1;
            }
        }
        Some(q)
    }
    fn unary(&self, op: Unary, x: &Row) -> Option<Base> {
        let delta = self.delta.iter().map(Jet::unpack).collect::<Vec<_>>();
        let alg = Algebra {
            v: self.v,
            delta: &delta,
        };
        let z = alg.unary(op, &alg.finish(x.core.unpack())?)?;
        let mut y = Self::jet(&z.base);
        y.count = z.transfer.len();
        y.t[..y.count].copy_from_slice(&z.transfer);
        Some(y)
    }
}

impl Inputs<'_> {
    pub(in super::super) fn compact(p: &Program, x: &[J], v: &[I], order: usize) -> bool {
        if !(1..=D).contains(&v.len())
            || x.len() > S
            || p.results.len() > S
            || p.ops.len().saturating_mul(order.max(1)) > MAX_ROWS
        {
            return false;
        }
        // Precomputing the complete quadratic displacement table must not
        // reject an unused large parameter. Leave extreme scales to the
        // lazy evaluation in the dynamically sized path.
        let r = I::point(v.iter().map(|u| u.magnitude()).fold(0., f64::max));
        (I::point(2.) * r * r).is_valid()
    }
    pub(super) fn compact_eval(&self, p: &Program, x: &[J], v: &[I]) -> Option<Vec<J>> {
        let a = Inline::new(v, &[])?;
        let rows = self.run_with(p, x.iter().map(Inline::jet), &a, 0)?;
        Some(rows.into_iter().map(|r| r[0].full.unpack()).collect())
    }
    pub(in super::super) fn compact_tail(
        &self,
        p: &Program,
        x: &[J],
        v: &[I],
        order: usize,
    ) -> Option<Vec<J>> {
        let a = Inline::new(v, &[])?;
        let table = self.run_with(p, x.iter().map(Inline::jet), &a, order)?;
        let mut out = Vec::with_capacity(x.len());
        for r in table {
            let mut tail = r.last()?.full.unpack();
            tail.dense(v.len());
            out.push(tail);
        }
        Some(out)
    }
    pub(in super::super) fn compact_end(
        &self,
        p: &Program,
        x: &[J],
        v: &[I],
        order: usize,
        tails: &[J],
    ) -> Option<Vec<J>> {
        if x.len() > S || tails.len() != x.len() {
            return None;
        }
        let mut delta = [Jet::EMPTY; S];
        let mut start = Vec::with_capacity(x.len());
        for (i, u) in x.iter().enumerate() {
            delta[i] = Jet::pack(&u.map(|w| w - I::point(w.midpoint())));
            let mut b = Inline::jet(&u.map(|w| I::point(w.midpoint())));
            b.t[i] = I::ONE;
            b.count = x.len();
            start.push(b);
        }
        let a = Inline::new(v, &delta[..x.len()])?;
        let table = self.run_with(p, start.into_iter(), &a, order)?;
        table
            .into_iter()
            .zip(tails)
            .map(|(r, t)| {
                let mut core = Inline::jet(t);
                for u in r.into_iter().rev() {
                    Inline::axpy(&mut core, I::ONE, &u.core);
                }
                Some(a.finish(core)?.full.unpack())
            })
            .collect()
    }
}
