//! Automatic reduction of one autonomous linear-fractional state.
//! The field must be (A+B x)/(C+D x) on the nonnegative axis with
//! A >= 0, C,D > 0. No parameter, route, drug or variable names enter.
//! The original denominator must itself be separated. In particular we
//! cannot cancel an x from x/x and then integrate through x = 0.
use super::super::{
    compiler::{Op, Program},
    Settings,
};
use super::{
    algebra::{intersect, pairs, Algebra, Core, Unary},
    series::Inputs,
    I, J,
};

mod comparison;
mod jet;
mod kernel;
pub(super) mod logarithm;
mod root;
mod screen;
use root::{phi, Coefficients};

pub(in crate::regions) struct ScalarMap {
    program: Program,
}
#[derive(Clone, Copy)]
enum Expr {
    Fixed(usize),
    Line(usize, usize),
    Ratio(usize, usize, usize, usize),
}
struct Graph {
    ops: Vec<Op>,
    zero: usize,
    one: usize,
}
impl Graph {
    fn emit(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len() - 1
    }
    fn combine(&mut self, x: usize, y: usize, minus: bool) -> usize {
        if y == self.zero {
            return x;
        }
        if x == self.zero && !minus {
            return y;
        }
        self.emit(if minus { Op::Sub(x, y) } else { Op::Add(x, y) })
    }
    fn product(&mut self, x: usize, y: usize) -> usize {
        // Keep both arguments live even when one happens to be zero.
        if x == self.one {
            return y;
        }
        if y == self.one {
            return x;
        }
        self.emit(Op::Mul(x, y))
    }
    fn sum(&mut self, x: Expr, y: Expr, minus: bool) -> Option<Expr> {
        use Expr::*;
        Some(match (x, y) {
            (Fixed(a), Fixed(b)) => Fixed(self.combine(a, b, minus)),
            (Fixed(a), Line(b, c)) => {
                Line(self.combine(a, b, minus), self.combine(self.zero, c, minus))
            }
            (Line(a, b), Fixed(c)) => Line(self.combine(a, c, minus), b),
            (Line(a, b), Line(c, d)) => Line(self.combine(a, c, minus), self.combine(b, d, minus)),
            (Fixed(e), Ratio(a, b, c, d)) => {
                let (u, w) = (self.product(e, c), self.product(e, d));
                Ratio(self.combine(u, a, minus), self.combine(w, b, minus), c, d)
            }
            (Ratio(a, b, c, d), Fixed(e)) => {
                let (u, w) = (self.product(e, c), self.product(e, d));
                Ratio(self.combine(a, u, minus), self.combine(b, w, minus), c, d)
            }
            _ => return None,
        })
    }
    fn scale(&mut self, x: Expr, y: usize, divide: bool) -> Expr {
        use Expr::*;
        let mut f = |i| {
            if divide {
                self.emit(Op::Div(i, y))
            } else {
                self.product(i, y)
            }
        };
        match x {
            Fixed(i) => Fixed(f(i)),
            Line(a, b) => Line(f(a), f(b)),
            Ratio(a, b, c, d) => Ratio(f(a), f(b), c, d),
        }
    }
}

impl ScalarMap {
    pub(in crate::regions) fn compile(p: &Program) -> Option<Self> {
        use Expr::*;
        if p.results.len() != 1 || !p.ops.iter().any(|op| matches!(op, Op::Div(..))) {
            return None;
        }
        let mut g = Graph {
            ops: p.ops.clone(),
            zero: p.ops.len(),
            one: p.ops.len() + 1,
        };
        g.ops.extend([Op::Constant(0.), Op::Constant(1.)]);
        let mut nodes: Vec<Expr> = Vec::with_capacity(p.ops.len());
        for (i, &op) in p.ops.iter().enumerate() {
            let fixed = |j: usize| matches!(nodes[j], Fixed(_));
            let result = match op {
                Op::Constant(_) | Op::Parameter(_) | Op::Rate(_) | Op::Covariate(_) => Fixed(i),
                Op::State(0) => Line(g.zero, g.one),
                Op::Add(a, b) | Op::Sub(a, b) => {
                    if fixed(a) && fixed(b) {
                        Fixed(i)
                    } else {
                        g.sum(nodes[a], nodes[b], matches!(op, Op::Sub(..)))?
                    }
                }
                Op::Mul(a, b) => match (nodes[a], nodes[b]) {
                    (Fixed(_), Fixed(_)) => Fixed(i),
                    (Fixed(k), x) | (x, Fixed(k)) => g.scale(x, k, false),
                    _ => return None,
                },
                Op::Div(a, b) => match (nodes[a], nodes[b]) {
                    (Fixed(_), Fixed(_)) => Fixed(i),
                    (x, Fixed(k)) => g.scale(x, k, true),
                    (Fixed(j), Line(c, d)) => Ratio(j, g.zero, c, d),
                    (Line(j, k), Line(c, d)) => Ratio(j, k, c, d),
                    _ => return None,
                },
                Op::Max(a, b)
                    if matches!(
                        (p.ops[a], p.ops[b]),
                        (Op::Constant(0.), Op::State(0)) | (Op::State(0), Op::Constant(0.))
                    ) =>
                {
                    Line(g.zero, g.one)
                }
                Op::Max(a, b) | Op::Min(a, b) | Op::PowLog(a, b) if fixed(a) && fixed(b) => {
                    Fixed(i)
                }
                Op::Ln(a)
                | Op::Exp(a)
                | Op::Square(a)
                | Op::Sin(a, _)
                | Op::Cos(a, _)
                | Op::Sqrt(a)
                    if fixed(a) =>
                {
                    Fixed(i)
                }
                _ => return None,
            };
            nodes.push(result);
        }
        let Ratio(a, b, c, d) = nodes[p.results[0]] else {
            return None;
        };
        let aa = g.emit(Op::Div(a, d));
        let bb = g.emit(Op::Div(b, d));
        let cc = g.emit(Op::Div(c, d));
        let program = Program {
            ops: g.ops,
            results: vec![aa, bb, cc, d],
        };
        let program = program.slice(&program.results);
        if program
            .ops
            .iter()
            .any(|op| matches!(op, Op::State(_) | Op::Time))
        {
            return None;
        }
        Some(Self { program })
    }
    #[cfg(test)]
    pub(super) fn advance(&self, at: &Settings, params: &[J], v: &[I], h: &J, x: &J) -> Option<J> {
        Plan::new(self, params, v).advance(at, h, x)
    }
}
/// A plan is bound to the exact parameters, displacement box and RHS of
/// one occasion. The compiler rejects explicit time and state in the
/// coefficient program. Equal rates and stationary covariates are the
/// remaining conditions for identical coefficient jets on another step.
struct Field {
    rates: Vec<I>,
    covariates: Vec<(I, I)>,
    coeff: Vec<J>,
}
pub(super) struct Plan<'a> {
    map: &'a ScalarMap,
    params: &'a [J],
    v: &'a [I],
    fields: Vec<Field>,
}
impl<'a> Plan<'a> {
    pub(super) fn new(map: &'a ScalarMap, params: &'a [J], v: &'a [I]) -> Self {
        Self {
            map,
            params,
            v,
            fields: Vec::new(),
        }
    }
    fn get(&mut self, at: &Settings) -> Option<&[J]> {
        let v = self.v;
        let params = self.params;
        if at.covariates.iter().any(|&(_, s)| s != I::ZERO) {
            return None;
        }
        if let Some(i) = self
            .fields
            .iter()
            .position(|f| f.rates == at.rates && f.covariates == at.covariates)
        {
            return Some(&self.fields[i].coeff);
        }
        let zero = J::constant(I::ZERO);
        let inputs = Inputs {
            params,
            at,
            time: &zero,
            h: &zero,
            nonnegative: &[],
        };
        let coeff = inputs.eval(&self.map.program, &[], v)?;
        if coeff.len() != 4 {
            return None;
        }
        let divisor = coeff[3].range(v);
        if !divisor.is_valid() || divisor.lower() <= 0. {
            return None;
        }
        if self.fields.len() == 8 {
            self.fields.remove(0);
        }
        self.fields.push(Field {
            rates: at.rates.clone(),
            covariates: at.covariates.clone(),
            coeff,
        });
        Some(&self.fields.last()?.coeff)
    }
    pub(super) fn advance(&mut self, at: &Settings, h: &J, x: &J) -> Option<J> {
        let v = self.v;
        let coeff = self.get(at)?;
        let (a, b, c) = (&coeff[0], &coeff[1], &coeff[2]);
        let coeffs = |f: fn(&J) -> I| Coefficients {
            a: f(a),
            b: f(b),
            c: f(c),
            x: f(x),
            h: f(h),
        };
        let broad = Coefficients {
            a: a.range(v),
            b: b.range(v),
            c: c.range(v),
            x: x.range(v),
            h: h.range(v),
        };
        if v.is_empty() && !broad.valid() {
            return None;
        }
        let center = coeffs(|z| z.value);
        let (z0, mut endpoint) = if v.is_empty() {
            center.solve()?
        } else {
            center.regional().or_else(|| center.solve())?
        };
        if v.is_empty() {
            return Some(J::constant(endpoint));
        }
        // The scalar path is entered only with an independent x>=0
        // certificate. Keep the original implicit clock as a fallback.
        let inputs = [a, b, c, x, h];
        let mut out = jet::advance(v, inputs, z0, endpoint).or_else(|| {
            if broad.valid() {
                jet_step(v, inputs, z0, broad)
            } else {
                None
            }
        })?;
        endpoint = intersect(endpoint, out.value);
        if !endpoint.is_valid() {
            return None;
        }
        out.value = endpoint;
        Some(out)
    }
}

fn jet_step(v: &[I], inputs: [&J; 5], z0: I, broad: Coefficients) -> Option<J> {
    let [a, b, c, x, h] = inputs;
    let alg = Algebra { v, delta: &[] };
    let product = |p: &J, q: &J| {
        let mut r = Core::constant(I::ZERO);
        r.product(
            I::ONE,
            &alg.finish(Core::from(p.clone()))?,
            &alg.finish(Core::from(q.clone()))?,
        );
        Some(r.base)
    };
    let moment = |p: &J, r: usize| {
        let d = p.slopes(v);
        let mut y = p.scale(phi(p.value, r, 1));
        y.value = phi(p.value, r, 0);
        let half = I::point(0.5) * phi(p.value.hull(p.range(v)), r, 2);
        for (u, (i, j)) in y.curvature.iter_mut().zip(pairs(d.len())) {
            *u = *u + half * if i == j { d[i].square() } else { d[i] * d[j] };
        }
        y
    };
    let residual = |z: &J| {
        let u = product(b, z)?;
        let mut t = c.clone();
        t.axpy(I::ONE, &product(x, &moment(&u, 1))?);
        t.axpy(I::ONE, &product(&product(a, z)?, &moment(&u, 2))?);
        let mut f = product(&t, z)?;
        f.axpy(-I::ONE, h);
        Some(f)
    };
    // First differentiate T(z)-h=0 at the fixed anchor. Then apply the
    // scalar mean value theorem to the *whole* displaced time residual.
    let mut z = J::zero(v.len());
    z.value = z0;
    let base = residual(&z)?;
    let center = Coefficients {
        a: a.value,
        b: b.value,
        c: c.value,
        x: x.value,
        h: h.value,
    };
    let derivative = c.value + center.at(z0);
    if !derivative.is_valid() || derivative.lower() <= 0. {
        return None;
    }
    for (g, &w) in z.gradient.iter_mut().zip(&base.gradient) {
        *g = -w / derivative;
    }
    let predicted = z.range(v);
    if !predicted.is_valid() || predicted.lower() < 0. {
        return None;
    }
    let mut rem = residual(&z)?;
    rem.value = I::ZERO;
    rem.gradient.fill(I::ZERO);
    let radius = (I::point(rem.range(v).magnitude()) / broad.c).upper();
    let bracket = intersect(broad.envelope()?.0, predicted + I::symmetric(radius));
    if !bracket.is_valid() {
        return None;
    }
    let den = broad.c + broad.at(bracket.hull(predicted));
    if !den.is_valid() || den.lower() <= 0. {
        return None;
    }
    for (p, &q) in z.curvature.iter_mut().zip(&rem.curvature) {
        *p = -q / den;
    }
    let u = product(b, &z)?;
    let e = alg
        .unary(Unary::Exp, &alg.finish(Core::from(u.clone()))?)?
        .base;
    let mut next = product(x, &e)?;
    next.axpy(I::ONE, &product(&product(a, &z)?, &moment(&u, 1))?);
    next.dense(v.len());
    if !next.valid() || !next.range(v).is_valid() {
        return None;
    }
    Some(next)
}
