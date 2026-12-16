//! Lower the ordinary pharmsol execution model to scalar operations shared
//! by interval evaluation and time-series propagation. No JIT is involved.
use super::{RegionError::Unsupported, Result};
use crate::model_info::RuntimeModelInfo;
use pharmsol_dsl::{
    execution::*, AnalyzedBinaryOp as Binary, AnalyzedUnaryOp as Unary, ConstValue,
    MathFunction as Math, ModelKind, RouteKind, ValueType,
};

pub(super) type Id = usize;

#[derive(Clone, Copy, Debug)]
pub(super) enum Op {
    Constant(f64),
    Parameter(usize),
    Time,
    State(usize),
    Rate(usize),
    Covariate(usize),
    Add(Id, Id),
    Sub(Id, Id),
    Mul(Id, Id),
    Div(Id, Id),
    Square(Id),
    Min(Id, Id),
    Max(Id, Id),
    Exp(Id),
    Ln(Id),
    // Only the logarithm introduced by a genuine noninteger power.
    PowLog(Id, Id),
    Sqrt(Id),
    // sin and cos refer to each other's strictly lower time orders.
    Sin(Id, Id),
    Cos(Id, Id),
    HillRatio(Id, Id),
    HillFraction(Id, Id),
    Integral(Math, Id),
    Compare(Binary, Id, Id),
    Select(Id, Id, Id),
}

#[derive(Clone)]
pub(super) struct Program {
    pub ops: Vec<Op>,
    pub results: Vec<Id>,
}

impl Program {
    // At delivery only this input's multiplier is part of the jump. A
    // different route may have an undefined scale then. Keep the common
    // fast path and retry only a failed multi-result evaluation.
    pub fn availability<T>(
        &self,
        input: usize,
        eval: impl Fn(&Self) -> Result<Vec<T>>,
    ) -> Result<T> {
        match eval(self) {
            Err(super::RegionError::Unresolved(_)) if self.results.len() > 1 => {
                let active = self.slice(&[self.results[input]]);
                Ok(eval(&active)?.swap_remove(0))
            }
            all => Ok(all?.swap_remove(input)),
        }
    }

    /// Keep reachable expressions, preserving operation IDs and paired
    /// sine/cosine time recurrences. An unused derived quantity can have
    /// a different domain at initialization or at a route evaluation.
    pub fn slice(&self, results: &[Id]) -> Self {
        use Op::*;
        let mut keep = vec![false; self.ops.len()];
        let mut todo = results.to_vec();
        while let Some(i) = todo.pop() {
            if std::mem::replace(&mut keep[i], true) {
                continue;
            }
            match self.ops[i] {
                Constant(_) | Parameter(_) | Time | State(_) | Rate(_) | Covariate(_) => {}
                Square(x) | Exp(x) | Ln(x) | Sqrt(x) | Integral(_, x) => todo.push(x),
                Add(x, y)
                | Sub(x, y)
                | Mul(x, y)
                | Div(x, y)
                | Min(x, y)
                | Max(x, y)
                | Sin(x, y)
                | Cos(x, y)
                | PowLog(x, y)
                | HillRatio(x, y)
                | HillFraction(x, y)
                | Compare(_, x, y) => todo.extend([x, y]),
                Select(c, x, y) => todo.extend([c, x, y]),
            }
        }
        let ops = self
            .ops
            .iter()
            .zip(keep)
            .map(|(&op, live)| if live { op } else { Constant(0.) })
            .collect();
        Self {
            ops,
            results: results.to_vec(),
        }
    }
}
pub(super) enum Lag {
    Fixed(Vec<f64>),
    Dynamic(Program),
}

pub(super) struct Equations {
    pub init: Program,
    pub rhs: Program,
    pub outputs: Program,
    pub info: RuntimeModelInfo,
    pub lag: Lag,
    pub bioavailability: Option<Program>,
}

impl Equations {
    pub fn compile(source: &str) -> Result<Self> {
        // Folding a clock expression can silently turn a strictly earlier
        // delivery into an observation tie. Retain the scalar operations so
        // both event ordering and the state flow use outward arithmetic.
        let model = pharmsol_dsl::compile_model_preserving_arithmetic(source)
            .map_err(|e| Unsupported(format!("DSL compilation failed ({e})")))?;
        if model.kind == ModelKind::Sde {
            return Err(Unsupported("stochastic model".into()));
        }
        let info = RuntimeModelInfo::from_execution_model(&model);
        let lag = if info.routes.iter().any(|r| r.has_lag) {
            let code = Builder::program(&model, &info, ModelFunctionKind::RouteLag)?;
            let fixed = code
                .results
                .iter()
                .map(|&j| match code.ops[j] {
                    Op::Constant(t) if t.is_finite() => Some(t),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            match fixed {
                Some(v) => Lag::Fixed(v),
                None => Lag::Dynamic(code),
            }
        } else {
            Lag::Fixed(vec![0.; info.route_len])
        };
        let bioavailability = if info.routes.iter().any(|r| r.has_bioavailability) {
            Some(Builder::program(
                &model,
                &info,
                ModelFunctionKind::RouteBioavailability,
            )?)
        } else {
            None
        };
        let init = Builder::program(&model, &info, ModelFunctionKind::Init)?;
        let step = if model.kind == ModelKind::Analytical {
            ModelFunctionKind::Analytical
        } else {
            ModelFunctionKind::Dynamics
        };
        let rhs = Builder::program(&model, &info, step)?;
        let outputs = Builder::program(&model, &info, ModelFunctionKind::Outputs)?;
        Ok(Self {
            info,
            init,
            rhs,
            outputs,
            lag,
            bioavailability,
        })
    }
}

struct Builder {
    ops: Vec<Op>,
    integer_bounds: Vec<Option<u64>>,
    derived: Vec<Option<Id>>,
    locals: Vec<Option<Id>>,
    initialized: Option<Vec<Id>>,
    results: Vec<Id>,
}

impl Builder {
    fn program(
        model: &ExecutionModel,
        info: &RuntimeModelInfo,
        kind: ModelFunctionKind,
    ) -> Result<Program> {
        let size = if matches!(
            kind,
            ModelFunctionKind::RouteLag | ModelFunctionKind::RouteBioavailability
        ) {
            info.route_len
        } else if kind == ModelFunctionKind::Outputs {
            info.output_len
        } else {
            info.state_len
        };
        let mut b = Self {
            ops: vec![Op::Constant(0.)],
            integer_bounds: vec![],
            derived: vec![None; info.derived_len],
            locals: vec![],
            initialized: None,
            results: vec![0; size],
        };
        if let Some(function) = model.function(ModelFunctionKind::Derive) {
            b.function(function)?;
        }
        if kind == ModelFunctionKind::Init {
            b.initialized = Some(vec![0; size]);
        }
        if kind == ModelFunctionKind::Analytical {
            let kernel = info
                .analytical
                .ok_or_else(|| Unsupported("missing analytical structure".into()))?;
            if kernel.state_count() != info.state_len {
                return Err(Unsupported("analytical state layout".into()));
            }
            // Resolve names identically to the JIT step. Derived structural
            // values are evaluated once, at the end of each model segment.
            pharmsol_dsl::AnalyticalStructureInputPlan::for_kernel(
                kernel,
                &info.parameters,
                &info.derived,
            )
            .map_err(|e| Unsupported(format!("analytical projection {e:?}")))?;
            b.results.clear();
            for name in kernel.required_parameter_names() {
                let id = if let Some(j) = info.parameters.iter().position(|v| v == name) {
                    b.push(Op::Parameter(j))
                } else {
                    info.derived
                        .iter()
                        .position(|v| v == name)
                        .and_then(|j| b.derived[j])
                        .ok_or_else(|| Unsupported(format!("missing structural input {name}")))?
                };
                b.results.push(id);
            }
        } else if let Some(function) = model.function(kind) {
            b.function(function)?;
        } else if kind != ModelFunctionKind::Init && size > 0 {
            return Err(Unsupported(format!("missing {kind:?} program")));
        }
        if kind == ModelFunctionKind::Dynamics {
            // Same rule as JitModel. A rate read explicitly is never added twice.
            for route in &info.routes {
                if route.kind != Some(RouteKind::Bolus) && route.inject_input_to_destination {
                    let s = route.destination_offset;
                    let r = b.push(Op::Rate(route.index));
                    b.results[s] = b.push(Op::Add(b.results[s], r));
                }
            }
        }
        let p = Program {
            ops: b.ops,
            results: b.results,
        };
        Ok(p.slice(&p.results))
    }
    fn push(&mut self, node: Op) -> Id {
        let id = self.ops.len();
        self.ops.push(node);
        id
    }
    fn function(&mut self, fun: &ModelFunction) -> Result<()> {
        let FunctionBody::Statements(p) = &fun.body else {
            return Err(Unsupported("non-scalar kernel".into()));
        };
        self.locals = vec![None; p.locals.len()];
        for statement in &p.body.statements {
            use ExecutionTargetKind as Target;
            match &statement.kind {
                ExecutionStmtKind::Let(s) => {
                    let v = self.expr(&s.value)?;
                    self.locals[s.local] = Some(v);
                }
                ExecutionStmtKind::Assign(s) => {
                    let value = self.expr(&s.value)?;
                    match &s.target.kind {
                        Target::Derived(j) => self.derived[*j] = Some(value),
                        Target::StateInit(r) => {
                            let j = offset(r)?;
                            self.results[j] = value;
                            if let Some(init) = &mut self.initialized {
                                init[j] = value;
                            }
                        }
                        Target::StateDerivative(r) => self.results[offset(r)?] = value,
                        Target::Output(j)
                        | Target::RouteLag(j)
                        | Target::RouteBioavailability(j) => self.results[*j] = value,
                        _ => return Err(Unsupported(format!("assignment in {:?}", fun.kind))),
                    }
                }
                _ => return Err(Unsupported(format!("control flow in {:?}", fun.kind))),
            }
        }
        Ok(())
    }
    // The JIT uses wrapping i64 arithmetic on integer expressions. Bound
    // every such intermediate by 2^53 so conversion to real is exact too.
    // Infer only when needed and visit each earlier instruction at most once.
    fn check_integer(&mut self, id: Id) -> Result<()> {
        const LIMIT: u64 = 1 << 53;
        let m = &mut self.integer_bounds;
        for &op in &self.ops[m.len()..=id] {
            let bound = match op {
                Op::Constant(n) if n.fract() == 0. && n.abs() <= LIMIT as f64 => {
                    Some(n.abs() as u64)
                }
                Op::Add(i, j) | Op::Sub(i, j) => m[i].zip(m[j]).and_then(|(a, b)| a.checked_add(b)),
                Op::Mul(i, j) => m[i].zip(m[j]).and_then(|(a, b)| a.checked_mul(b)),
                Op::Min(i, j) | Op::Max(i, j) | Op::Select(_, i, j) => {
                    m[i].zip(m[j]).map(|(a, b)| a.max(b))
                }
                _ => None,
            };
            m.push(bound.filter(|&n| n <= LIMIT));
        }
        if m[id].is_none() {
            return Err(Unsupported(
                "dynamic integer arithmetic outside the proven exact range".into(),
            ));
        }
        Ok(())
    }

    fn expr(&mut self, e: &ExecutionExpr) -> Result<Id> {
        use ExecutionExprKind as E;
        use ExecutionLoad as L;
        Ok(match &e.kind {
            E::Literal(v) => self.push(Op::Constant(number(v, e.ty)?)),
            E::Load(load) => match load {
                L::Time => self.push(Op::Time),
                L::Parameter(i) => self.push(Op::Parameter(*i)),
                L::Covariate(j) => self.push(Op::Covariate(*j)),
                L::State(r) => {
                    let s = offset(r)?;
                    if let Some(init) = &self.initialized {
                        init[s]
                    } else {
                        self.push(Op::State(s))
                    }
                }
                L::RouteInput { index, .. } => self.push(Op::Rate(*index)),
                L::Derived(i) => self.derived[*i]
                    .ok_or_else(|| Unsupported("uninitialized derived value".into()))?,
                L::Local(i) => {
                    self.locals[*i].ok_or_else(|| Unsupported("uninitialized local".into()))?
                }
            },
            E::Unary { op, expr } => {
                let x = self.expr(expr)?;
                match op {
                    Unary::Plus => x,
                    Unary::Minus => self.push(Op::Sub(0, x)),
                    Unary::Not => self.push(Op::Compare(Binary::Eq, x, 0)),
                }
            }
            E::Binary { op, lhs, rhs } => {
                let x = self.expr(lhs)?;
                let y = self.expr(rhs)?;
                let id = match op {
                    Binary::Add => self.push(Op::Add(x, y)),
                    Binary::Sub => self.push(Op::Sub(x, y)),
                    Binary::Mul => self.push(Op::Mul(x, y)),
                    Binary::Div => self.push(Op::Div(x, y)),
                    Binary::Pow => self.power(x, y),
                    other => self.push(Op::Compare(*other, x, y)),
                };
                if e.ty == ValueType::Int && matches!(op, Binary::Add | Binary::Sub | Binary::Mul) {
                    self.check_integer(id)?;
                }
                id
            }
            E::Call {
                callee: ExecutionCall::Math(f),
                args,
            } => {
                let v = args
                    .iter()
                    .map(|arg| self.expr(arg))
                    .collect::<Result<Vec<_>>>()?;
                self.math(*f, &v)?
            }
            E::Call { .. } => return Err(Unsupported("external optimization callback".into())),
        })
    }
    fn power(&mut self, x: Id, y: Id) -> Id {
        if let Op::Constant(n) = self.ops[y] {
            if n.fract() == 0. && n.abs() <= 1024. {
                let a = self.int_power(x, n.abs() as usize);
                if n >= 0. {
                    return a;
                }
                let one = self.push(Op::Constant(1.));
                return self.push(Op::Div(one, a));
            }
        }
        // Tag the lowering. An explicit exp(y*ln(x)) never gets
        // the removable endpoint of pow(0,y) with y>0.
        let l = self.push(Op::PowLog(x, y));
        let p = self.push(Op::Mul(l, y));
        self.push(Op::Exp(p))
    }
    fn int_power(&mut self, x: Id, n: usize) -> Id {
        match n {
            0 => {
                // Keep the base reachable when slicing. The identity
                // x^0 = 1 for finite x does not define (1/p)^0 at p=0.
                let checked_zero = self.push(Op::Mul(0, x));
                let one = self.push(Op::Constant(1.));
                self.push(Op::Add(one, checked_zero))
            }
            1 => x,
            _ => {
                let a = self.int_power(x, n / 2);
                let b = self.push(Op::Square(a));
                if n.is_multiple_of(2) {
                    b
                } else {
                    self.push(Op::Mul(b, x))
                }
            }
        }
    }
    fn math(&mut self, f: Math, args: &[Id]) -> Result<Id> {
        let x = args[0];
        Ok(match f {
            Math::Exp => self.push(Op::Exp(x)),
            Math::Ln | Math::Log => self.push(Op::Ln(x)),
            Math::Sqrt => self.push(Op::Sqrt(x)),
            Math::Min => self.push(Op::Min(x, args[1])),
            Math::Max => self.push(Op::Max(x, args[1])),
            Math::Abs => {
                let negative = self.push(Op::Sub(0, x));
                self.push(Op::Max(x, negative))
            }
            Math::Tanh => {
                let twice = self.push(Op::Add(x, x));
                let e = self.push(Op::Exp(twice));
                let one = self.push(Op::Constant(1.));
                let num = self.push(Op::Sub(e, one));
                let den = self.push(Op::Add(e, one));
                self.push(Op::Div(num, den))
            }
            Math::Pow => self.power(x, args[1]),
            Math::Log2 | Math::Log10 => {
                let b = self.push(Op::Constant(if f == Math::Log2 { 2. } else { 10. }));
                let denom = self.push(Op::Ln(b));
                let numer = self.push(Op::Ln(x));
                self.push(Op::Div(numer, denom))
            }
            Math::Sigmoid => {
                let one = self.push(Op::Constant(1.));
                let z = self.push(Op::Mul(x, args[1]));
                let neg = self.push(Op::Sub(0, z));
                let t = self.push(Op::Exp(neg));
                let den = self.push(Op::Add(one, t));
                self.push(Op::Div(one, den))
            }
            Math::Logit => {
                let one = self.push(Op::Constant(1.));
                let den = self.push(Op::Sub(one, x));
                let odds = self.push(Op::Div(x, den));
                self.push(Op::Ln(odds))
            }
            Math::Sin | Math::Cos | Math::Tan => {
                let sine = self.ops.len();
                let cosine = sine + 1;
                self.push(Op::Sin(x, cosine));
                self.push(Op::Cos(x, sine));
                match f {
                    Math::Sin => sine,
                    Math::Cos => cosine,
                    _ => self.push(Op::Div(sine, cosine)),
                }
            }
            Math::Effect50 => {
                let [min, max, e50, h, dose] = *<&[Id; 5]>::try_from(args)
                    .map_err(|_| Unsupported("effect50 arguments".into()))?;
                let ratio = self.push(Op::HillRatio(dose, e50));
                let power = self.power(ratio, h);
                let one = self.push(Op::Constant(1.));
                let den = self.push(Op::Add(one, power));
                let fraction = self.push(Op::Div(one, den));
                let safe = self.push(Op::HillFraction(dose, fraction));
                let amplitude = self.push(Op::Sub(max, min));
                let change = self.push(Op::Mul(amplitude, safe));
                self.push(Op::Add(min, change))
            }
            Math::Floor | Math::Ceil | Math::Round => self.push(Op::Integral(f, x)),
            Math::IfElse => self.push(Op::Select(x, args[1], args[2])),
        })
    }
}

fn offset(r: &ExecutionStateRef) -> Result<usize> {
    let i = match &r.index {
        None => 0,
        Some(e) => match e.constant {
            Some(ConstValue::Int(i)) if i >= 0 && (i as usize) < r.len => i as usize,
            _ => return Err(Unsupported("dynamic state index".into())),
        },
    };
    Ok(r.base_offset + i)
}
fn number(v: &ConstValue, ty: ValueType) -> Result<f64> {
    match v {
        // An integer overflow in the ordinary DSL can produce a Real
        // literal under an Int expression, e.g. negating a named i64::MIN.
        // Do not admit that fallback as a real-valued input.
        ConstValue::Real(x) if ty != ValueType::Int && x.is_finite() => Ok(*x),
        ConstValue::Bool(b) => Ok(u8::from(*b) as f64),
        ConstValue::Int(n) if n.unsigned_abs() <= 1 << 53 => Ok(*n as f64),
        _ => Err(Unsupported("non-real or unrepresentable literal".into())),
    }
}
