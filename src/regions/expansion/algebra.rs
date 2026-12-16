//! Anchored finite differences with a shared signed transition for the
//! incoming numerical uncertainty. Everything is expressed in physical
//! coordinates. No differentiation of a numerical step controller.
use super::{OdeExpansion as J, I};

pub(super) fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i..n).map(move |j| (i, j)))
}

pub(super) fn intersect(x: I, y: I) -> I {
    if !x.is_valid() || !y.is_valid() {
        return I::INVALID;
    }
    I::new(x.lower().max(y.lower()), x.upper().min(y.upper()))
}

impl J {
    pub(super) fn constant(value: I) -> Self {
        Self {
            value,
            gradient: vec![],
            curvature: vec![],
        }
    }
    pub(super) fn zero(n: usize) -> Self {
        Self {
            value: I::ZERO,
            gradient: vec![I::ZERO; n],
            curvature: vec![I::ZERO; n * (n + 1) / 2],
        }
    }
    pub(super) fn parameter(value: f64, j: usize, n: usize) -> Self {
        let mut r = Self::zero(n);
        r.value = I::point(value);
        r.gradient[j] = I::ONE;
        r
    }
    pub(super) fn dense(&mut self, n: usize) {
        if self.gradient.is_empty() {
            self.gradient.resize(n, I::ZERO);
            self.curvature.resize(n * (n + 1) / 2, I::ZERO);
        }
        debug_assert_eq!(self.gradient.len(), n);
    }
    pub(super) fn valid(&self) -> bool {
        self.value.is_valid()
            && self
                .gradient
                .iter()
                .chain(&self.curvature)
                .all(|a| a.is_valid())
    }
    pub(super) fn map(&self, f: impl Fn(I) -> I) -> Self {
        Self {
            value: f(self.value),
            gradient: self.gradient.iter().copied().map(&f).collect(),
            curvature: self.curvature.iter().copied().map(f).collect(),
        }
    }
    pub(super) fn visit(&mut self, y: &Self, mut f: impl FnMut(I, I) -> I) {
        debug_assert_eq!(self.gradient.len(), y.gradient.len());
        self.value = f(self.value, y.value);
        for (u, &v) in self
            .gradient
            .iter_mut()
            .zip(&y.gradient)
            .chain(self.curvature.iter_mut().zip(&y.curvature))
        {
            *u = f(*u, v);
        }
    }
    pub(super) fn axpy(&mut self, a: I, other: &Self) {
        self.value = self.value + a * other.value;
        if !other.gradient.is_empty() {
            self.dense(other.gradient.len());
            for (p, &q) in self
                .gradient
                .iter_mut()
                .zip(&other.gradient)
                .chain(self.curvature.iter_mut().zip(&other.curvature))
            {
                *p = *p + a * q;
            }
        }
    }
    pub(super) fn scale(&self, a: I) -> Self {
        self.map(|x| x * a)
    }
    // d = b + Cv. The same displacement must be used for every reading.
    pub(super) fn slopes(&self, v: &[I]) -> Vec<I> {
        let mut d = self.gradient.clone();
        for ((i, j), &c) in pairs(d.len()).zip(&self.curvature) {
            d[i] = d[i] + c * v[j];
            if i != j {
                d[j] = d[j] + c * v[i];
            }
        }
        d
    }
    // Intersect two equivalent ranges. The second keeps square signs.
    pub(super) fn change(&self, v: &[I], d: &[I]) -> I {
        let dot = |x: &[I]| x.iter().zip(v).fold(I::ZERO, |s, (&p, &q)| s + p * q);
        if d.is_empty() {
            return I::ZERO;
        }
        let quad =
            pairs(d.len())
                .zip(&self.curvature)
                .fold(dot(&self.gradient), |s, ((i, j), &c)| {
                    s + c * if i == j {
                        v[i].square()
                    } else {
                        I::point(2.) * v[i] * v[j]
                    }
                });
        intersect(dot(d), quad)
    }
    pub(super) fn range(&self, v: &[I]) -> I {
        self.value + self.change(v, &self.slopes(v))
    }
}

/// Each entry z of the anchored triple is represented as base_z + L_z Δ.
/// Each row of Δ is the incoming width about its midpoint in that channel.
/// L is common to the value, every gradient and every curvature entry.
/// This keeps cancellation of incoming errors across the time polynomial.
#[derive(Clone)]
pub(super) struct Core {
    pub base: J,
    pub transfer: Vec<I>,
}
#[derive(Clone)]
pub(super) struct Term {
    pub core: Core,
    full: Option<J>,
    rho: I,
    d: Vec<I>,
    inc: I,
    range: I,
}
pub(super) struct Algebra<'a> {
    pub v: &'a [I],
    pub delta: &'a [J],
}

fn add_scaled(l: &mut Vec<I>, a: I, v: &[I]) {
    if !v.is_empty() {
        if l.is_empty() {
            l.resize(v.len(), I::ZERO);
        }
        debug_assert_eq!(l.len(), v.len());
        for (u, &w) in l.iter_mut().zip(v) {
            *u = *u + a * w;
        }
    }
}
fn sym(x: &[I], y: &[I], i: usize, j: usize) -> I {
    if x.is_empty() || y.is_empty() {
        return I::ZERO;
    }
    if i == j {
        x[i] * y[j]
    } else {
        (x[i] * y[j] + x[j] * y[i]) * I::point(0.5)
    }
}
impl Core {
    pub fn from(base: J) -> Self {
        Self {
            base,
            transfer: vec![],
        }
    }
    pub fn constant(value: I) -> Self {
        Self::from(J::constant(value))
    }
    pub fn scale(mut self, a: I) -> Self {
        self.base.value = self.base.value * a;
        for v in self
            .base
            .gradient
            .iter_mut()
            .chain(&mut self.base.curvature)
            .chain(&mut self.transfer)
        {
            *v = *v * a;
        }
        self
    }
    pub fn axpy(&mut self, a: I, y: &Self) {
        self.base.axpy(a, &y.base);
        add_scaled(&mut self.transfer, a, &y.transfer);
    }
    // Ordered product. Do NOT reverse the quotient times denominator.
    // L_xy = x0 L_y + y0 L_x, where x0 and y0 include incoming uncertainty.
    pub fn product(&mut self, scale: I, x: &Term, y: &Term) {
        let (p, q) = (x.full(), y.full());
        if p.gradient.is_empty() && x.core.transfer.is_empty() {
            self.axpy(scale * p.value, &y.core);
            return;
        }
        if q.gradient.is_empty() && y.core.transfer.is_empty() {
            self.axpy(scale * q.value, &x.core);
            return;
        }
        let (a, b) = (&x.core.base, &y.core.base);
        add_scaled(&mut self.transfer, scale * p.value, &y.core.transfer);
        add_scaled(&mut self.transfer, scale * q.value, &x.core.transfer);
        let z = &mut self.base;
        z.value = z.value + scale * (a.value * b.value - x.rho * y.rho);
        let n = p.gradient.len().max(q.gradient.len());
        z.dense(n);
        for i in 0..n {
            z.gradient[i] =
                z.gradient[i] + scale * (p.value * b.gradient[i] + q.value * a.gradient[i]);
        }
        for (k, (i, j)) in pairs(n).enumerate() {
            let f = p.value * b.curvature[k]
                + q.value * a.curvature[k]
                + y.inc * p.curvature[k]
                + sym(&p.gradient, &y.d, i, j);
            z.curvature[k] = z.curvature[k] + scale * f;
        }
    }
}
impl Term {
    pub fn full(&self) -> &J {
        self.full.as_ref().unwrap_or(&self.core.base)
    }
    pub fn range(&self) -> I {
        self.range
    }
    pub fn constrain(&mut self, r: I) -> Option<()> {
        self.range = intersect(self.range, r);
        self.inc = intersect(self.inc, self.range - self.full().value);
        (self.range.is_valid() && self.inc.is_valid()).then_some(())
    }
    pub fn into_jet(self) -> J {
        self.full.unwrap_or(self.core.base)
    }
}
#[derive(Clone, Copy)]
pub(super) enum Unary {
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
}
impl Unary {
    pub(super) fn value(self, x: I) -> I {
        match self {
            Self::Exp => x.exp(),
            Self::Log => x.ln(),
            Self::Sqrt => x.sqrt(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
        }
    }
    pub(super) fn first(self, x: I, y: I) -> I {
        match self {
            Self::Exp => y,
            Self::Log => x.reciprocal(),
            Self::Sqrt => I::point(0.5) / y,
            Self::Sin => x.cos(),
            Self::Cos => -x.sin(),
        }
    }
    pub(super) fn half_second(self, x: I) -> I {
        match self {
            Self::Exp => I::point(0.5) * x.exp(),
            Self::Log => I::point(-0.5) / x.square(),
            Self::Sqrt => I::point(-0.125) / (x * x.sqrt()),
            Self::Sin => I::point(-0.5) * x.sin(),
            Self::Cos => I::point(-0.5) * x.cos(),
        }
    }
}
impl Algebra<'_> {
    fn correction(&self, transfer: &[I]) -> J {
        let mut e = J::constant(I::ZERO);
        if !transfer.is_empty() {
            debug_assert_eq!(transfer.len(), self.delta.len());
            for (&t, row) in transfer.iter().zip(self.delta) {
                e.axpy(t, row);
            }
        }
        e
    }
    pub fn finish(&self, mut core: Core) -> Option<Term> {
        if !core.base.valid() || core.transfer.iter().any(|x| !x.is_valid()) {
            return None;
        }
        let mut rho = I::ZERO;
        let full = if core.transfer.is_empty() {
            None
        } else {
            core.base.dense(self.v.len());
            let mut r = self.correction(&core.transfer);
            rho = r.value;
            r.axpy(I::ONE, &core.base);
            if !r.valid() {
                return None;
            }
            Some(r)
        };
        let p = full.as_ref().unwrap_or(&core.base);
        let d = p.slopes(self.v);
        let inc = p.change(self.v, &d);
        let range = p.value + inc;
        if !range.is_valid() {
            return None;
        }
        Some(Term {
            core,
            full,
            rho,
            d,
            inc,
            range,
        })
    }
    pub fn quotient(&self, x: Core, y: &Term) -> Option<Core> {
        let den = y.full();
        if den.value.contains(0.) || y.range().contains(0.) {
            return None;
        }
        if den.gradient.is_empty() && y.core.transfer.is_empty() {
            return Some(x.scale(den.value.reciprocal()));
        }
        let actual_x = self.finish(x)?;
        let a = &actual_x.core.base;
        let b = &y.core.base;
        let q0 = actual_x.full().value / den.value;
        let mut t = actual_x.core.transfer.clone();
        add_scaled(&mut t, -q0, &y.core.transfer);
        for z in &mut t {
            *z = *z / den.value;
        }
        let corr = self.correction(&t);
        let mut q = a.clone();
        q.dense(self.v.len());
        q.value = if t.is_empty() {
            q0
        } else {
            // q0 - rho_q = (base_x + rho_q*rho_y)/base_y.
            let naive = q0 - corr.value;
            if b.value.contains(0.) {
                naive
            } else {
                intersect(naive, (a.value + corr.value * y.rho) / b.value)
            }
        };
        let mut g = Vec::with_capacity(self.v.len());
        for (i, p) in q.gradient.iter_mut().enumerate() {
            *p = (*p - q0 * b.gradient[i]) / den.value;
            g.push(*p + corr.gradient.get(i).copied().unwrap_or(I::ZERO));
        }
        for (k, (i, j)) in pairs(self.v.len()).enumerate() {
            let extra = corr.curvature.get(k).copied().unwrap_or(I::ZERO);
            q.curvature[k] =
                (q.curvature[k] - q0 * b.curvature[k] - sym(&g, &y.d, i, j) - y.inc * extra)
                    / y.range();
        }
        Some(Core {
            base: q,
            transfer: t,
        })
    }
    pub fn unary(&self, op: Unary, x: &Term) -> Option<Core> {
        let p = x.full().value;
        let r = op.value(p);
        if !r.is_valid() {
            return None;
        }
        if x.full().gradient.is_empty() && x.core.transfer.is_empty() {
            return Some(Core::constant(r));
        }
        let first = op.first(p, r);
        let mut q = x.core.clone().scale(first);
        let base = x.core.base.value;
        q.base.value = if x.rho == I::ZERO {
            r
        } else {
            let naive = r - first * x.rho;
            let centered = op.value(base) - op.half_second(p.hull(base)) * x.rho.square();
            if centered.is_valid() {
                intersect(naive, centered)
            } else {
                naive
            }
        };
        let half = op.half_second(p.hull(x.range()));
        if !first.is_valid() || !half.is_valid() {
            return None;
        }
        for (c, (i, j)) in q.base.curvature.iter_mut().zip(pairs(self.v.len())) {
            *c = *c
                + half
                    * if i == j {
                        x.d[i].square()
                    } else {
                        x.d[i] * x.d[j]
                    };
        }
        Some(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn j(a: f64, g: [f64; 2], c: [f64; 3]) -> J {
        J {
            value: I::point(a),
            gradient: g.map(I::point).to_vec(),
            curvature: c.map(I::point).to_vec(),
        }
    }
    fn same(a: &J, b: &J) {
        let mut r = a.clone();
        r.visit(b, |s, t| {
            assert!(
                intersect(s, t).is_valid() && (s - t).magnitude() < 1e-10,
                "{s:?} vs {t:?}"
            );
            I::ZERO
        });
    }
    #[test]
    fn only_right_division_recovers_the_full_matrix() {
        let v = [I::ONE, I::ZERO];
        let math = Algebra { v: &v, delta: &[] };
        let x = j(0., [0., 0.], [1., 0., 0.]);
        let y = math.finish(Core::from(j(1., [0., 1.], [0.; 3]))).unwrap();
        let q = math
            .finish(math.quotient(Core::from(x.clone()), &y).unwrap())
            .unwrap();
        let mut right = Core::constant(I::ZERO);
        right.product(I::ONE, &q, &y);
        same(&right.base, &x);
        let mut wrong = Core::constant(I::ZERO);
        wrong.product(I::ONE, &y, &q);
        assert!(wrong.base.curvature[1].contains(0.5));
        assert!(!wrong.base.curvature[1].contains(0.));
    }
    #[test]
    fn signed_transfer_survives_division_with_two_uncertain_states() {
        let v = [I::point(0.125), I::point(-0.25)];
        let delta = [
            j(0.125, [-0.125, 0.5], [1., -0.125, 0.0625]),
            j(-0.25, [0.25, -0.5], [1., 0.25, -0.5]),
        ];
        let op = Algebra {
            v: &v,
            delta: &delta,
        };
        let simple = Algebra { v: &v, delta: &[] };
        let x = op
            .finish(Core {
                base: j(4., [0.5, 0.5], [0., 0., 1.]),
                transfer: vec![I::ONE, I::ZERO],
            })
            .unwrap();
        let y = op
            .finish(Core {
                base: j(2., [0., 1.], [1., 0., 0.]),
                transfer: vec![I::ZERO, I::ONE],
            })
            .unwrap();
        let q = op.finish(op.quotient(x.core.clone(), &y).unwrap()).unwrap();
        let z = simple.finish(Core::from(y.full().clone())).unwrap();
        let direct = simple.quotient(Core::from(x.full().clone()), &z).unwrap();
        same(q.full(), &direct.base);
        let mut result = Core::constant(I::ZERO);
        result.product(I::ONE, &q, &y);
        assert!(result.transfer[0].contains(1.) && result.transfer[1].contains(0.));
        same(&result.base, &x.core.base);
        same(op.finish(result).unwrap().full(), x.full());
    }
}
