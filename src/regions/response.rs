//! Recognition of nonnegative sums of scalar responses from the compiled
//! expression tree. This is a sufficient structural test. Any unsupported
//! dependency (including a moving event order) declines the shortcut.
mod linear;
mod physical;

use super::{
    compiler::{Op, Program},
    schedule::{Action, Settings},
    Interval as I, Plan, RegionalModel,
};
use pharmsol_dsl::AnalyticalKernel;

/// Value and first two derivatives on a scalar interval.
#[derive(Clone, Copy, Debug)]
pub struct Jet {
    pub value: I,
    pub first: I,
    pub second: I,
}
impl Jet {
    pub fn constant(value: I) -> Self {
        Self {
            value,
            first: I::ZERO,
            second: I::ZERO,
        }
    }
    pub fn variable(value: I) -> Self {
        Self {
            value,
            first: I::ONE,
            second: I::ZERO,
        }
    }
    pub fn valid(self) -> bool {
        self.value.is_valid() && self.first.is_valid() && self.second.is_valid()
    }
    /// Derivatives from differentiating numerator = quotient * denominator.
    pub fn ratio(self, b: Self) -> Self {
        let value = self.value / b.value;
        let first = (self.first - value * b.first) / b.value;
        let second = (self.second - value * b.second - I::point(2.) * first * b.first) / b.value;
        Self {
            value,
            first,
            second,
        }
    }
    fn product(self, b: Self) -> Self {
        Self {
            value: self.value * b.value,
            first: self.first * b.value + self.value * b.first,
            second: self.second * b.value
                + I::point(2.) * self.first * b.first
                + self.value * b.second,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}
use Binary::*;
// An interval alone cannot identify the real value of an inexact design.
// Retain the origin when folding fixed inputs, including the complete
// operands of a min/max. Repeated DSL expressions need not have the same
// instruction index. Across records we additionally check the input context.
#[derive(Clone, Debug, PartialEq)]
enum Origin {
    Time,
    Covariate(usize),
    Minimum(Expr, Expr),
    Maximum(Expr, Expr),
    // A bolus history has only one component. Inexact histories are never
    // shared between records, even with matching clocks and covariates.
    Elapsed,
}
#[derive(Clone, Debug, PartialEq)]
enum Expr {
    Fixed(I),
    Design(I, Option<Box<Origin>>),
    Param(usize),
    Axis,
    // Integral over a fixed infusion segment. Only the optional scalar
    // ODE recognizer can emit this term.
    Infused(I),
    Exp(Box<Expr>),
    Bin(Binary, Box<Expr>, Box<Expr>),
}
use Expr::*;
fn op(kind: Binary, a: Expr, b: Expr) -> Expr {
    Bin(kind, Box::new(a), Box::new(b))
}
impl Expr {
    fn design(x: I, source: Origin) -> Self {
        let exact = x.is_valid() && x.lower() == x.upper();
        Design(x, (!exact).then(|| Box::new(source)))
    }

    fn lower(p: &Program, id: usize, at: &Settings, left: &mut usize) -> Option<Self> {
        *left = left.checked_sub(1)?;
        let mut get = |j| Self::lower(p, j, at, left);
        Some(match p.ops[id] {
            Op::Time => Self::design(at.time.range(), Origin::Time),
            Op::Covariate(j) => {
                let (a, b) = at.covariates[j];
                Self::design(a + b * at.time.range(), Origin::Covariate(j))
            }
            Op::Constant(c) => Fixed(I::point(c)),
            Op::Parameter(j) => Param(j),
            Op::Exp(i) => Exp(Box::new(get(i)?)),
            Op::Add(i, j) => op(Add, get(i)?, get(j)?),
            Op::Sub(i, j) => op(Sub, get(i)?, get(j)?),
            Op::Mul(i, j) => op(Mul, get(i)?, get(j)?),
            Op::Div(i, j) => op(Div, get(i)?, get(j)?),
            Op::Square(i) => op(Mul, get(i)?, get(i)?),
            Op::Min(i, j) | Op::Max(i, j) => {
                let a = get(i)?;
                let b = get(j)?;
                if a.has_param() || b.has_param() {
                    return None;
                }
                let x = a.eval(&[], I::ZERO).value;
                let y = b.eval(&[], I::ZERO).value;
                if !x.is_valid() || !y.is_valid() {
                    return None;
                }
                if matches!(p.ops[id], Op::Min(..)) {
                    Self::design(
                        I::new(x.lower().min(y.lower()), x.upper().min(y.upper())),
                        Origin::Minimum(a, b),
                    )
                } else {
                    Self::design(
                        I::new(x.lower().max(y.lower()), x.upper().max(y.upper())),
                        Origin::Maximum(a, b),
                    )
                }
            }
            _ => return None,
        })
    }
    fn exact_design(&self) -> bool {
        match self {
            Design(x, _) => x.is_valid() && x.lower() == x.upper(),
            Exp(a) => a.exact_design(),
            Bin(_, a, b) => a.exact_design() && b.exact_design(),
            _ => true,
        }
    }
    fn has_param(&self) -> bool {
        match self {
            Param(_) => true,
            Exp(a) => a.has_param(),
            Bin(_, a, b) => a.has_param() || b.has_param(),
            _ => false,
        }
    }
    fn pure(&self) -> bool {
        match self {
            Design(..) | Axis | Infused(_) => false,
            Exp(a) => a.pure(),
            Bin(_, a, b) => a.pure() && b.pure(),
            _ => true,
        }
    }
    fn eval(&self, p: &[I], k: I) -> Jet {
        match self {
            Fixed(x) | Design(x, _) => Jet::constant(*x),
            Param(j) => Jet::constant(p[*j]),
            Axis => Jet::variable(k),
            Infused(h) => {
                let Some(u) = physical::infusion(*h, k) else {
                    return Jet::constant(I::INVALID);
                };
                Jet {
                    value: u[0],
                    first: u[1],
                    second: I::point(2.) * u[2],
                }
            }
            Exp(a) => {
                let r = a.eval(p, k);
                let value = r.value.exp();
                Jet {
                    value,
                    first: value * r.first,
                    second: value * (r.second + r.first.square()),
                }
            }
            Bin(kind, a, b) => {
                let a = a.eval(p, k);
                let b = b.eval(p, k);
                match kind {
                    Add => Jet {
                        value: a.value + b.value,
                        first: a.first + b.first,
                        second: a.second + b.second,
                    },
                    Sub => Jet {
                        value: a.value - b.value,
                        first: a.first - b.first,
                        second: a.second - b.second,
                    },
                    Mul => a.product(b),
                    Div => a.ratio(b),
                }
            }
        }
    }
    // Ordinary floating point is used only for recovering candidate locations.
    fn trial(&self, p: &[f64], k: f64) -> f64 {
        self.slope(p, k, None).0
    }
    fn slope(&self, p: &[f64], k: f64, j: Option<usize>) -> (f64, f64) {
        match self {
            Fixed(x) | Design(x, _) => (x.midpoint(), 0.),
            Param(i) => (p[*i], f64::from(j == Some(*i))),
            Axis => (k, f64::from(j.is_none())),
            Infused(h) => linear::trial(h.midpoint(), k),
            Exp(a) => {
                let (x, d) = a.slope(p, k, j);
                let y = x.exp();
                (y, y * d)
            }
            Bin(kind, a, b) => {
                let (x, u) = a.slope(p, k, j);
                let (y, v) = b.slope(p, k, j);
                match kind {
                    Add => (x + y, u + v),
                    Sub => (x - y, u - v),
                    Mul => (x * y, x * v + y * u),
                    Div => (x / y, (u - v * (x / y)) / y),
                }
            }
        }
    }
    fn replace(&self, which: &Self) -> Self {
        if self == which {
            return Axis;
        }
        match self {
            Exp(a) => Exp(Box::new(a.replace(which))),
            Bin(k, a, b) => op(*k, a.replace(which), b.replace(which)),
            other => other.clone(),
        }
    }
    // Look for a single repeated scalar expression accounting for all
    // parameter dependence in the basis. Structural equality is required.
    fn univariate(&self) -> Option<(Expr, Expr)> {
        let mut x = self;
        while x.has_param() {
            if x.pure() {
                let template = self.replace(x);
                if !template.has_param() {
                    return Some((x.clone(), template));
                }
            }
            x = match x {
                Bin(_, a, b) => {
                    if a.has_param() {
                        a
                    } else {
                        b
                    }
                }
                Exp(a) => a,
                _ => break,
            };
        }
        None
    }
    fn separate(&self, c: Expr, terms: &mut Vec<(Expr, Expr, Expr)>) -> Option<()> {
        match self {
            Bin(Add, a, b) if !a.pure() && !b.pure() => {
                a.separate(c.clone(), terms)?;
                b.separate(c, terms)
            }
            Bin(Mul, a, b) if a.pure() => b.separate(op(Mul, c, (**a).clone()), terms),
            Bin(Mul, a, b) if b.pure() => a.separate(op(Mul, c, (**b).clone()), terms),
            _ => {
                if let Some((axis, basis)) = self.univariate() {
                    terms.push((c, axis, basis));
                    return Some(());
                }
                if let Bin(Div, a, b) = self {
                    if b.pure() {
                        return a.separate(op(Div, c, (**b).clone()), terms);
                    }
                }
                None
            }
        }
    }
}

/// One Gaussian record with a design index and a frozen assay.
pub struct ResponseRow {
    pub design: usize,
    pub observed: f64,
    pub inv_sd: I,
    pub log_peak: I,
}
/// Identical component coefficients and scalar coordinates apply at every
/// design. The domain can be relaxed to independent coefficient intervals.
pub struct Responses {
    components: Vec<(Expr, Expr)>,
    designs: Vec<Expr>,
    rows: Vec<Vec<ResponseRow>>,
    log: bool,
    dimension: usize,
}
impl Responses {
    pub fn patients(&self) -> &[Vec<ResponseRow>] {
        &self.rows
    }
    pub fn log_scale(&self) -> bool {
        self.log
    }
    pub fn designs(&self) -> usize {
        self.designs.len()
    }
    pub fn basis(&self, j: usize, k: I) -> Option<Jet> {
        let jet = self.designs.get(j)?.eval(&[], k);
        jet.valid().then_some(jet)
    }
    /// Interval pairs (coefficient, scalar coordinate), in expression order.
    pub fn ranges(&self, domain: &[(f64, f64)]) -> Option<Vec<(I, I)>> {
        if domain.len() != self.dimension {
            return None;
        }
        let params = domain
            .iter()
            .map(|&(l, h)| I::new(l, h))
            .collect::<Vec<_>>();
        self.components
            .iter()
            .map(|(c, k)| {
                let c = c.eval(&params, I::ZERO).value;
                let k = k.eval(&params, I::ZERO).value;
                (c.is_valid() && c.lower() >= 0. && k.is_valid()).then_some((c, k))
            })
            .collect()
    }
    pub fn trial_components(&self, p: &[f64]) -> Option<Vec<(f64, f64)>> {
        if p.len() != self.dimension {
            return None;
        }
        Some(
            self.components
                .iter()
                .map(|(c, k)| (c.trial(p, 0.), k.trial(p, 0.)))
                .collect(),
        )
    }
    /// Approximate readouts and physical derivatives. Proposal use only.
    pub fn trial_jacobian(&self, x: &[f64]) -> Option<Vec<(f64, Vec<f64>)>> {
        let parts = self.trial_components(x)?;
        let slopes = self
            .components
            .iter()
            .map(|(c, k)| {
                (0..x.len())
                    .map(|i| (c.slope(x, 0., Some(i)).1, k.slope(x, 0., Some(i)).1))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut result = Vec::new();
        for row in &self.designs {
            let mut raw = 0.;
            let mut grad = vec![0.; x.len()];
            for (&(c, k), ds) in parts.iter().zip(&slopes) {
                let (b, g) = row.slope(&[], k, None);
                raw += c * b;
                for (u, &(dc, dk)) in grad.iter_mut().zip(ds) {
                    *u += dc * b + dk * c * g;
                }
            }
            if self.log {
                for u in &mut grad {
                    *u /= raw;
                }
                raw = raw.ln();
            }
            if !raw.is_finite() || grad.iter().any(|u| !u.is_finite()) {
                return None;
            }
            result.push((raw, grad));
        }
        Some(result)
    }
    pub fn trial_response(&self, j: usize, parts: &[(f64, f64)]) -> Option<f64> {
        let v = self.designs.get(j)?;
        Some(parts.iter().map(|&(c, k)| c * v.trial(&[], k)).sum())
    }
}

impl RegionalModel {
    /// Extract only identities established by the expression structure and
    /// fixed schedule. Dynamic events, opaque readouts and censoring fall back.
    pub fn responses(&self) -> Option<Responses> {
        // Folding a design is interval arithmetic on the calling thread,
        // which may differ from the thread that compiled this model.
        if !super::rounding_supported() {
            return None;
        }
        let eq = &self.equations;
        if eq.outputs.results.len() != 1 || eq.bioavailability.is_some() {
            return None;
        }
        let mut root = eq.outputs.results[0];
        let log = if let Op::Ln(i) = eq.outputs.ops[root] {
            root = i;
            true
        } else {
            false
        };
        let scalar = matches!(
            eq.info.analytical,
            Some(AnalyticalKernel::OneCompartment | AnalyticalKernel::OneCompartmentCl)
        );
        if eq.info.analytical.is_some() && !scalar {
            return None;
        }
        // An explicit readout may hide undefined state trajectories.
        // Skip dynamics only for a proven stationary, route-free system.
        if !scalar
            && (!eq.info.routes.is_empty()
                || [&eq.init, &eq.rhs].iter().any(|program| {
                    program
                        .results
                        .iter()
                        .any(|&i| !matches!(program.ops[i], Op::Constant(0.)))
                }))
        {
            return None;
        }
        let decay = |at: &Settings| {
            let k = Expr::lower(&eq.rhs, eq.rhs.results[0], at, &mut 1024)?;
            let k = if matches!(eq.info.analytical, Some(AnalyticalKernel::OneCompartmentCl)) {
                op(
                    Div,
                    k,
                    Expr::lower(&eq.rhs, eq.rhs.results[1], at, &mut 1024)?,
                )
            } else {
                k
            };
            k.pure().then_some(k)
        };
        let mut contexts = vec![];
        let mut out = Responses {
            components: vec![],
            designs: vec![],
            rows: vec![],
            log,
            dimension: self.parameters().len(),
        };
        for (_, plans) in &self.subjects {
            let mut rows = vec![];
            for plan in plans {
                let Plan::Fixed(timeline) = plan else {
                    return None;
                };
                // An arbitrary fixed bolus schedule gives a sum of exponentials
                // for a scalar homogeneous decay. Keep the actual event order.
                let mut doses = Vec::new();
                let mut elapsed = I::ZERO;
                let rate = if scalar {
                    Some(decay(&timeline.initial)?)
                } else {
                    None
                };
                if scalar && !matches!(eq.init.ops[eq.init.results[0]], Op::Constant(0.)) {
                    return None;
                }
                for action in &timeline.actions {
                    match action {
                        Action::Bolus { state, amount, .. } if scalar => {
                            if *state != 0 || *amount < 0. || doses.len() >= 256 {
                                return None;
                            }
                            doses.push((*amount, elapsed));
                        }
                        Action::Analytical(at, from) if scalar => {
                            if at.rates.iter().any(|r| *r != I::ZERO) {
                                return None;
                            }
                            if Some(decay(at)?) != rate {
                                return None;
                            }
                            elapsed = elapsed + (at.time.range() - from.range());
                        }
                        Action::Score {
                            at,
                            output,
                            y,
                            inv_sd,
                            log_sd,
                            ..
                        } => {
                            if *output != 0 {
                                return None;
                            }
                            let peak = -self.normalizer - (*log_sd)?;
                            let (terms, basis) = if scalar {
                                let scale = match eq.outputs.ops[root] {
                                    Op::Div(a, b) if matches!(eq.outputs.ops[a], Op::State(0)) => {
                                        op(
                                            Div,
                                            Fixed(I::ONE),
                                            Expr::lower(&eq.outputs, b, at, &mut 1024)?,
                                        )
                                    }
                                    Op::Mul(a, b) if matches!(eq.outputs.ops[a], Op::State(0)) => {
                                        Expr::lower(&eq.outputs, b, at, &mut 1024)?
                                    }
                                    Op::State(0) => Fixed(I::ONE),
                                    _ => return None,
                                };
                                if !scale.pure() {
                                    return None;
                                }
                                let mut response = Fixed(I::ZERO);
                                for &(amount, start) in &doses {
                                    response = op(
                                        Add,
                                        response,
                                        op(
                                            Mul,
                                            Fixed(I::point(amount)),
                                            Exp(Box::new(op(
                                                Mul,
                                                Axis,
                                                Expr::design(start - elapsed, Origin::Elapsed),
                                            ))),
                                        ),
                                    );
                                }
                                (vec![(scale, rate.clone()?)], response)
                            } else {
                                let expr = Expr::lower(&eq.outputs, root, at, &mut 2048)?;
                                let mut terms = vec![];
                                expr.separate(Fixed(I::ONE), &mut terms)?;
                                let basis = terms.first()?.2.clone();
                                if terms.iter().any(|(_, _, b)| b != &basis) {
                                    return None;
                                }
                                (terms.into_iter().map(|(c, k, _)| (c, k)).collect(), basis)
                            };
                            if out.components.is_empty() {
                                out.components = terms;
                            } else if out.components != terms {
                                return None;
                            }
                            // Equal outward intervals need not mean equal exact
                            // inputs. Reuse an inexact static row only when its
                            // original clock and covariate coefficients agree.
                            let context = (at.time.range(), at.covariates.clone());
                            let exact = |x: I| x.is_valid() && x.lower() == x.upper();
                            let same_inputs = !scalar
                                && exact(context.0)
                                && context.1.iter().all(|&(a, b)| exact(a) && exact(b));
                            let index = out
                                .designs
                                .iter()
                                .enumerate()
                                .position(|(j, x)| {
                                    *x == basis
                                        && (basis.exact_design()
                                            || (same_inputs && contexts[j] == context))
                                })
                                .unwrap_or_else(|| {
                                    contexts.push(context);
                                    out.designs.push(basis);
                                    out.designs.len() - 1
                                });
                            rows.push(ResponseRow {
                                design: index,
                                observed: *y,
                                inv_sd: *inv_sd,
                                log_peak: peak,
                            });
                        }
                        _ => {}
                    }
                }
            }
            out.rows.push(rows);
        }
        (!out.components.is_empty()).then_some(out)
    }
}
