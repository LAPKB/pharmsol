//! For a fixed displacement v, write x=x0+gx·v+Rx and Δx=gx·v+Rx.
//! The scalar Rx is the full contraction, not a directional derivative.
//! The exact finite identities used throughout the time recurrence are
//!
//!   R(xy) = x0 Ry + y0 Rx + Δx Δy
//!   R(x/y) = [Rx - q0 Ry - (gq·v) Δy] / y,   q0=x0/y0
//!   R(f(x)) = f'(x0) Rx + f''(ξ) (Δx)² / 2.
//!
//! A term is base + L δ with the same signed transition L for value,
//! each anchor derivative, and remainder. The incoming widths δ belong
//! to the initial states of this step. They are applied to the signed
//! sum of all time coefficients, not to each coefficient separately.
use super::super::{
    algebra::{intersect, Unary},
    series::Arithmetic,
    I, J,
};

#[derive(Clone, Debug)]
pub(super) struct Affine {
    pub value: I,
    pub gradient: Vec<I>,
    pub remainder: I,
}

impl Affine {
    pub fn constant(value: I) -> Self {
        Self {
            value,
            gradient: vec![],
            remainder: I::ZERO,
        }
    }

    pub fn dense(&mut self, n: usize) {
        if self.gradient.is_empty() {
            self.gradient.resize(n, I::ZERO);
        }
        debug_assert_eq!(self.gradient.len(), n);
    }
    fn linear(&self, v: &[I]) -> I {
        debug_assert!(self.gradient.is_empty() || self.gradient.len() == v.len());
        self.gradient
            .iter()
            .zip(v)
            .fold(I::ZERO, |s, (&g, &d)| s + g * d)
    }
    pub fn range(&self, v: &[I]) -> I {
        self.value + (self.linear(v) + self.remainder)
    }
    fn valid(&self) -> bool {
        self.value.is_valid()
            && self.remainder.is_valid()
            && self.gradient.iter().all(|a| a.is_valid())
    }
    pub fn map(&self, f: impl Fn(I) -> I) -> Self {
        Self {
            value: f(self.value),
            gradient: self.gradient.iter().copied().map(&f).collect(),
            remainder: f(self.remainder),
        }
    }
    pub fn visit(&mut self, other: &Self, mut f: impl FnMut(I, I) -> I) {
        debug_assert_eq!(self.gradient.len(), other.gradient.len());
        self.value = f(self.value, other.value);
        self.remainder = f(self.remainder, other.remainder);
        for (x, &y) in self.gradient.iter_mut().zip(&other.gradient) {
            *x = f(*x, y);
        }
    }
    pub fn scale(&mut self, k: I) {
        self.value = self.value * k;
        self.remainder = self.remainder * k;
        for a in &mut self.gradient {
            *a = *a * k;
        }
    }
    pub fn axpy(&mut self, k: I, x: &Self) {
        self.value = self.value + k * x.value;
        self.remainder = self.remainder + k * x.remainder;
        accumulate(&mut self.gradient, k, &x.gradient);
    }
}

fn accumulate(x: &mut Vec<I>, k: I, y: &[I]) {
    if y.is_empty() {
        return;
    }
    if x.is_empty() {
        x.resize(y.len(), I::ZERO);
    }
    debug_assert_eq!(x.len(), y.len());
    for (a, &b) in x.iter_mut().zip(y) {
        *a = *a + k * b;
    }
}

#[derive(Clone)]
pub(super) struct Core {
    pub base: Affine,
    pub transfer: Vec<I>,
}
impl Core {
    pub fn plain(base: Affine) -> Self {
        Self {
            base,
            transfer: vec![],
        }
    }
    pub fn axpy(&mut self, k: I, other: &Self) {
        self.base.axpy(k, &other.base);
        accumulate(&mut self.transfer, k, &other.transfer);
    }
}

#[derive(Clone)]
pub(super) struct Term {
    pub core: Core,
    full: Option<Affine>,
    rho: I,
    inc: I,
}
impl Term {
    fn full(&self) -> &Affine {
        self.full.as_ref().unwrap_or(&self.core.base)
    }
    pub fn into_value(self) -> Affine {
        self.full.unwrap_or(self.core.base)
    }
}

pub(super) struct Contract<'a> {
    pub v: &'a [I],
    pub delta: &'a [Affine],
}
impl Contract<'_> {
    fn correction(&self, t: &[I]) -> Option<Affine> {
        let mut e = Affine::constant(I::ZERO);
        if !t.is_empty() {
            if t.len() != self.delta.len() {
                return None;
            }
            for (&a, y) in t.iter().zip(self.delta) {
                if a != I::ZERO {
                    e.axpy(a, y);
                }
            }
        }
        e.valid().then_some(e)
    }
}

impl Arithmetic for Contract<'_> {
    type Core = Core;
    type Term = Term;
    fn fixed(&self) -> bool {
        // Even a time-invariant exponent can carry parameter derivatives.
        false
    }
    fn constant(x: I) -> Core {
        Core::plain(Affine::constant(x))
    }
    fn jet(x: &J) -> Core {
        // Only affine chart parameters and fixed clocks enter the common
        // interpreter this way. Never reinterpret a curvature coefficient.
        if x.curvature.iter().any(|&u| u != I::ZERO) {
            return Self::constant(I::INVALID);
        }
        Core::plain(Affine {
            value: x.value,
            gradient: x.gradient.clone(),
            remainder: I::ZERO,
        })
    }
    fn read(x: &Term) -> &Core {
        &x.core
    }
    fn range(x: &Term) -> I {
        x.full().value + x.inc
    }
    fn zero(x: &Term) -> bool {
        let z = x.full();
        z.value == I::ZERO && z.remainder == I::ZERO && z.gradient.iter().all(|&u| u == I::ZERO)
    }
    fn scale(mut x: Core, k: I) -> Core {
        x.base.scale(k);
        for u in &mut x.transfer {
            *u = *u * k;
        }
        x
    }
    fn axpy(x: &mut Core, k: I, y: &Core) {
        x.axpy(k, y);
    }
    fn product(z: &mut Core, k: I, x: &Term, y: &Term) {
        let (p, q) = (x.full(), y.full());
        if p.gradient.is_empty() && p.remainder == I::ZERO && x.core.transfer.is_empty() {
            z.axpy(k * p.value, &y.core);
            return;
        }
        if q.gradient.is_empty() && q.remainder == I::ZERO && y.core.transfer.is_empty() {
            z.axpy(k * q.value, &x.core);
            return;
        }
        let (a, b) = (&x.core.base, &y.core.base);
        accumulate(&mut z.transfer, k * p.value, &y.core.transfer);
        accumulate(&mut z.transfer, k * q.value, &x.core.transfer);
        // The linear transition has counted the product of imported
        // anchor widths twice. Subtract it once from the constant term.
        z.base.value = z.base.value + k * (a.value * b.value - x.rho * y.rho);
        accumulate(&mut z.base.gradient, k * p.value, &b.gradient);
        accumulate(&mut z.base.gradient, k * q.value, &a.gradient);
        let cross = if std::ptr::eq(x, y) {
            x.inc.square()
        } else {
            x.inc * y.inc
        };
        z.base.remainder =
            z.base.remainder + k * (p.value * b.remainder + q.value * a.remainder + cross);
    }
    fn finish(&self, mut core: Core) -> Option<Term> {
        if !core.base.valid()
            || core.transfer.iter().any(|a| !a.is_valid())
            || (!core.base.gradient.is_empty() && core.base.gradient.len() != self.v.len())
        {
            return None;
        }
        let mut rho = I::ZERO;
        let full = if core.transfer.is_empty() {
            None
        } else {
            core.base.dense(self.v.len());
            let mut e = self.correction(&core.transfer)?;
            rho = e.value;
            e.axpy(I::ONE, &core.base);
            if !e.valid() {
                return None;
            }
            Some(e)
        };
        let p = full.as_ref().unwrap_or(&core.base);
        let inc = p.linear(self.v) + p.remainder;
        if !(p.value + inc).is_valid() {
            return None;
        }
        Some(Term {
            core,
            full,
            rho,
            inc,
        })
    }
    fn quotient(&self, x: Core, y: &Term) -> Option<Core> {
        let den = y.full();
        let range = Self::range(y);
        if !range.is_valid() || den.value.hull(range).contains(0.) {
            return None;
        }
        if y.core.transfer.is_empty() && den.gradient.is_empty() && den.remainder == I::ZERO {
            return Some(Self::scale(x, den.value.reciprocal()));
        }
        let x = self.finish(x)?;
        let (a, b) = (&x.core.base, &y.core.base);
        let q0 = x.full().value / den.value;
        let mut transfer = x.core.transfer.clone();
        accumulate(&mut transfer, -q0, &y.core.transfer);
        let inverse = den.value.reciprocal();
        for t in &mut transfer {
            *t = *t * inverse;
        }
        let corr = self.correction(&transfer)?;
        let mut base = a.clone();
        base.dense(self.v.len());
        base.value = if transfer.is_empty() {
            q0
        } else {
            let raw = q0 - corr.value;
            if b.value.contains(0.) {
                raw
            } else {
                intersect(raw, (a.value + corr.value * y.rho) / b.value)
            }
        };
        for (i, g) in base.gradient.iter_mut().enumerate() {
            let gy = b.gradient.get(i).copied().unwrap_or(I::ZERO);
            *g = (*g - q0 * gy) * inverse;
        }
        // Rq = base_Rq + corr_Rq. Multiplying back by y leaves
        // an extra corr_Rq * Δy after the common transfer cancels.
        let linear = base.linear(self.v) + corr.linear(self.v);
        base.remainder =
            (a.remainder - q0 * b.remainder - (linear + corr.remainder) * y.inc) / range;
        Some(Core { base, transfer })
    }
    fn unary(&self, op: Unary, x: &Term) -> Option<Core> {
        let a = x.full();
        let f = op.value(a.value);
        if !f.is_valid() {
            return None;
        }
        if x.core.transfer.is_empty() && a.gradient.is_empty() && a.remainder == I::ZERO {
            return Some(Self::constant(f));
        }
        let g = op.first(a.value, f);
        let half = op.half_second(a.value.hull(Self::range(x)));
        if !g.is_valid() || !half.is_valid() {
            return None;
        }
        let mut result = Self::scale(x.core.clone(), g);
        let b = x.core.base.value;
        result.base.value = if x.rho == I::ZERO {
            f
        } else {
            let raw = f - g * x.rho;
            let stable = op.value(b) - op.half_second(a.value.hull(b)) * x.rho.square();
            if stable.is_valid() {
                intersect(raw, stable)
            } else {
                raw
            }
        };
        result.base.remainder = result.base.remainder + half * x.inc.square();
        Some(result)
    }
}
