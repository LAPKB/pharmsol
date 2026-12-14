//! A deliberately incomplete sign and monotonicity proof. A successful
//! signal depends monotonically on ONE nonnegative state, is nonnegative
//! on that full half-line, and has the recorded value at state zero.
//! All other quantities in the expression are constant along this occasion.
use super::{Op, Program, I};
mod cascade;
pub(super) use cascade::Cascade;

#[derive(Clone, Copy)]
struct Value {
    range: I,
    // Preserve a direct parameter's identity through exact unit identities.
    // Two different parameters with identical bounds need not agree.
    parameter: Option<usize>,
}
impl Value {
    fn new(range: I) -> Self {
        Self {
            range,
            parameter: None,
        }
    }
    fn same(self, other: Self) -> bool {
        (self.parameter.is_some() && self.parameter == other.parameter)
            || (self.range.lower() == self.range.upper() && self.range == other.range)
    }
    fn divide(self, den: I) -> Self {
        if den == I::ONE {
            self
        } else {
            Self::new(self.range / den)
        }
    }
    fn binary(self, op: Op, b: Self) -> Option<Self> {
        let (x, y) = (self.range, b.range);
        let value = match op {
            Op::Add(..) | Op::Sub(..) if y == I::ZERO => self,
            Op::Add(..) if x == I::ZERO => b,
            Op::Mul(..) if y == I::ONE => self,
            Op::Mul(..) if x == I::ONE => b,
            Op::Add(..) => Self::new(x + y),
            Op::Sub(..) => Self::new(x - y),
            Op::Mul(..) => Self::new(x * y),
            Op::Div(..) => self.divide(y),
            Op::Max(..) => Self::new(I::new(x.lower().max(y.lower()), x.upper().max(y.upper()))),
            Op::Min(..) => Self::new(I::new(x.lower().min(y.lower()), x.upper().min(y.upper()))),
            _ => return None,
        };
        value.range.is_valid().then_some(value)
    }
}

#[derive(Clone, Copy)]
struct Term {
    zero: Value,
    source: Option<usize>,
    falling: bool,
}
impl Term {
    fn number(x: I) -> Self {
        Self {
            zero: Value::new(x),
            source: None,
            falling: false,
        }
    }
    fn scalar(self) -> Option<Value> {
        self.source.is_none().then_some(self.zero)
    }
    fn binary(self, op: Op, b: Self) -> Option<Self> {
        let zero = self.zero.binary(op, b.zero)?;
        if self.source.is_none() && b.source.is_none() {
            return Some(Self { zero, ..self });
        }
        let mut signal = match (self.source, b.source) {
            (Some(_), None) if b.zero.range.lower() >= 0. => self,
            (None, Some(_)) if self.zero.range.lower() >= 0. => b,
            _ => return None,
        };
        match op {
            Op::Add(..) | Op::Mul(..) | Op::Max(..) | Op::Min(..) => {}
            Op::Div(..) if b.source.is_none() && b.zero.range.lower() > 0. => {}
            // An increasing denominator with a strictly positive value at
            // zero stays positive. Its reciprocal reverses the order.
            Op::Div(..) if b.source.is_some() && !b.falling && b.zero.range.lower() > 0. => {
                signal.falling = true;
            }
            _ => return None,
        }
        signal.zero = zero;
        Some(signal)
    }
    fn power(mut self, p: I) -> Option<Self> {
        let x = self.zero.range;
        if p.lower() <= 0. || x.lower() < 0. {
            return None;
        }
        let y = if x == I::ZERO {
            I::ZERO
        } else {
            (p * x.ln()).exp()
        };
        self.zero = Value::new(y);
        y.is_valid().then_some(self)
    }
}

pub(in super::super) struct Table<'a> {
    code: &'a Program,
    terms: Vec<Option<Term>>,
}

#[derive(Clone, Copy)]
pub(in super::super) struct Filter {
    pub parent: Option<usize>,
    pub trough: bool,
    pub rate: I,
    pub baseline: I,
}

impl<'a> Table<'a> {
    pub fn new(code: &'a Program, params: &[I], cov: &[(I, I)]) -> Self {
        let mut t = Self {
            code,
            terms: Vec::with_capacity(code.ops.len()),
        };
        for &op in &code.ops {
            t.terms.push(t.operation(op, params, cov));
        }
        t
    }
    fn operation(&self, op: Op, params: &[I], cov: &[(I, I)]) -> Option<Term> {
        use Op::*;
        let get = |j: usize| self.terms[j];
        let value = match op {
            Constant(c) => Term::number(I::point(c)),
            Parameter(i) => {
                let mut t = Term::number(params[i]);
                t.zero.parameter = Some(i);
                t
            }
            Covariate(i) => Term::number(cov[i].0),
            Rate(_) => Term::number(I::ZERO), // calendar proved there are no rate inputs
            State(i) => Term {
                source: Some(i),
                ..Term::number(I::ZERO)
            },
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Min(a, b) | Max(a, b) => {
                get(a)?.binary(op, get(b)?)?
            }
            Square(a) => {
                let mut t = get(a)?;
                t.zero = Value::new(t.zero.range.square());
                t
            }
            Exp(j) => {
                // Only genuine pow has a defined endpoint at zero. The
                // compiler separately tags its log and the actual exponent.
                if let Mul(a, b) = self.code.ops[j] {
                    if let PowLog(x, y) = self.code.ops[a] {
                        if y == b {
                            return get(x)?.power(get(y)?.scalar()?.range);
                        }
                    }
                }
                let mut t = get(j)?;
                t.zero = Value::new(t.zero.range.exp());
                t
            }
            Sqrt(a) => {
                let mut t = get(a)?;
                t.zero = Value::new(t.zero.range.sqrt());
                t
            }
            Ln(a) => Term::number(get(a)?.scalar()?.range.ln()),
            _ => return None,
        };
        (value.zero.range.is_valid() && (value.source.is_none() || value.zero.range.lower() >= 0.))
            .then_some(value)
    }
    fn scalar(&self, j: usize) -> Option<Value> {
        self.terms[j]?.scalar()
    }
    pub fn constant(&self, slot: usize) -> Option<I> {
        Some(self.scalar(self.code.results[slot])?.range)
    }
    pub fn fixed(&self, node: usize) -> Option<I> {
        Some(self.scalar(node)?.range)
    }
    pub fn nonnegative(&self, node: usize) -> bool {
        self.terms[node].is_some_and(|t| t.zero.range.lower() >= 0.)
    }
    pub fn zero_at_origin(&self, node: usize) -> bool {
        self.terms[node].is_some_and(|t| t.zero.range == I::ZERO)
    }

    // Extract the static multiplier of a state or difference. The
    // multiplier is along one trajectory, independent of all state values.
    pub fn peel(&self, mut j: usize) -> Option<(I, usize)> {
        let mut factor = I::ONE;
        let scalar = |i: usize| self.scalar(i).map(|v| v.range);
        loop {
            j = match self.code.ops[j] {
                Op::Mul(a, b) if scalar(a).is_some() => {
                    factor = factor * scalar(a)?;
                    b
                }
                Op::Mul(a, b) if scalar(b).is_some() => {
                    factor = factor * scalar(b)?;
                    a
                }
                Op::Div(a, b) if scalar(b).is_some() => {
                    factor = factor / scalar(b)?;
                    a
                }
                Op::Add(a, b) if scalar(a) == Some(I::ZERO) => b,
                Op::Add(a, b) | Op::Sub(a, b) if scalar(b) == Some(I::ZERO) => a,
                _ => break,
            };
        }
        factor.is_valid().then_some((factor, j))
    }
    pub fn output(&self, slot: usize) -> Option<(usize, I)> {
        let (factor, node) = self.peel(self.code.results[slot])?;
        let Op::State(s) = self.code.ops[node] else {
            return None;
        };
        (factor.lower() > 0.).then_some((s, factor))
    }
    pub fn row(&self, i: usize, initial: &Table<'_>) -> Option<Filter> {
        let init = initial.scalar(initial.code.results[i])?;
        let (outer, node) = self.peel(self.code.results[i])?;
        let (drive, rate, loss) = match self.code.ops[node] {
            Op::State(j) if j == i && outer.upper() < 0. => (Term::number(I::ZERO), -outer, I::ONE),
            Op::Sub(a, b) if outer.lower() > 0. => {
                let (loss, id) = self.peel(b)?;
                if loss.lower() <= 0. || !matches!(self.code.ops[id],Op::State(j) if j==i) {
                    return None;
                }
                (self.terms[a]?, outer * loss, loss)
            }
            _ => return None,
        };
        // z'=rate*(drive/loss-z). Prove the initial fixed point for
        // parent=0 exactly. Overlap of two intervals is insufficient.
        if !rate.is_valid()
            || rate.lower() <= 0.
            || init.range.lower() < 0.
            || !init.same(drive.zero.divide(loss))
            || (!drive.falling && init.range != I::ZERO)
        {
            return None;
        }
        Some(Filter {
            parent: drive.source,
            trough: drive.falling,
            rate,
            baseline: init.range,
        })
    }
}
