//! Joint comparison of two traces of one compiled expression. Every
//! relative bound [l,h] means l*B <= A <= h*B for the SAME parameters.
//! It remains meaningful at a common zero. A trace may be a componentwise
//! hull over many time panels, so equality of nonsingleton ranges never
//! implies equality of the underlying values.
use super::{Op, Program, Settings, I};

pub(super) struct Formula {
    pub code: Program,
    pub shared: Vec<bool>,
}

pub(super) fn valid(z: I) -> Option<I> {
    z.is_valid().then_some(z)
}
pub(super) fn nonnegative(z: I) -> Option<I> {
    (z.is_valid() && z.lower() >= 0.).then_some(z)
}
pub(super) fn direct(a: I, b: I) -> Option<I> {
    nonnegative(a)?;
    nonnegative(b)?;
    if a == b && a.lower() == a.upper() {
        return Some(I::ONE);
    }
    if a == I::ZERO && b.lower() == 0. {
        return Some(I::new(0., 1.));
    }
    nonnegative(a / b)
}
pub(super) fn combine(x: Option<I>, y: Option<I>) -> Option<I> {
    match (x, y) {
        (Some(a), Some(b)) => valid(I::new(a.lower().max(b.lower()), a.upper().min(b.upper()))),
        _ => x.or(y),
    }
}
pub(super) fn union(x: &mut Option<I>, y: I) -> Option<()> {
    *x = Some(valid(x.map_or(y, |a| a.hull(y)))?);
    Some(())
}
impl Formula {
    pub fn from(code: Program) -> Option<Self> {
        use Op::*;
        let mut shared: Vec<bool> = Vec::with_capacity(code.ops.len());
        for &op in &code.ops {
            shared.push(match op {
                Parameter(_) | Constant(_) => true,
                Time | Rate(_) | Covariate(_) | State(_) => false,
                Add(i, j)
                | Sub(i, j)
                | Mul(i, j)
                | Div(i, j)
                | PowLog(i, j)
                | Min(i, j)
                | Max(i, j) => shared[i] && shared[j],
                Square(i) | Exp(i) | Ln(i) | Sqrt(i) => shared[i],
                _ => return None,
            });
        }
        Some(Self { code, shared })
    }
    // Evaluate ALL operands, including discarded zero products and
    // denominators canceled later by a structural proof.
    pub fn evaluate(&self, p: &[I], at: &Settings, time: I) -> Option<Vec<I>> {
        self.on_box(p, at, time, None)
    }
    pub fn on_box(&self, p: &[I], at: &Settings, time: I, state: Option<I>) -> Option<Vec<I>> {
        use Op::*;
        let mut v: Vec<I> = Vec::with_capacity(self.code.ops.len());
        for &op in &self.code.ops {
            let z = match op {
                Parameter(j) => *p.get(j)?,
                Constant(a) => I::point(a),
                Time => time,
                State(_) => state?,
                Rate(j) => *at.rates.get(j)?,
                Covariate(j) => {
                    let &(a, b) = at.covariates.get(j)?;
                    a + b * time
                }
                Add(i, j) => v[i] + v[j],
                Sub(i, j) => v[i] - v[j],
                Mul(i, j) => v[i] * v[j],
                Div(i, j) => v[i] / v[j],
                Square(i) => v[i].square(),
                Sqrt(i) => v[i].sqrt(),
                Exp(i) => v[i].fast_exp(),
                Ln(i) | PowLog(i, _) => v[i].ln(),
                Min(i, j) => I::new(
                    v[i].lower().min(v[j].lower()),
                    v[i].upper().min(v[j].upper()),
                ),
                Max(i, j) => I::new(
                    v[i].lower().max(v[j].lower()),
                    v[i].upper().max(v[j].upper()),
                ),
                _ => return None,
            };
            v.push(valid(z)?);
        }
        Some(v)
    }
    pub fn relative(&self, root: usize, a: &[I], b: &[I]) -> Option<I> {
        self.scaled(root, a, b, None)
    }
    pub fn scaled(&self, root: usize, a: &[I], b: &[I], state: Option<I>) -> Option<I> {
        // A depth limit changes only the strength of the comparison.
        // Fall back to the independent enclosure at a difficult node.
        let mut budget = 256usize;
        self.visit(root, a, b, &mut budget, state)
    }
    fn visit(&self, k: usize, a: &[I], b: &[I], budget: &mut usize, state: Option<I>) -> Option<I> {
        use Op::*;
        let (x, y) = (nonnegative(a[k])?, nonnegative(b[k])?);
        if matches!(self.code.ops[k], State(_)) && state.is_some() {
            return state;
        }
        if self.shared[k] || (x == y && x.lower() == x.upper()) {
            return Some(I::ONE);
        }
        let mut raw = direct(x, y);
        if let Add(i, j) = self.code.ops[k] {
            // A common additive term (e.g. a half-saturation constant)
            // may have a wide range. For fixed values of the other terms
            // the ratio (u+x)/(u+y) is monotone in u. Compare at both
            // ends by inequalities, including a possible common zero.
            let (s, d) = if self.shared[i] { (i, j) } else { (j, i) };
            if self.shared[s] {
                let compare = |t| direct(I::point(t) + a[d], I::point(t) + b[d]);
                let u = a[s].hull(b[s]);
                let ends = compare(u.lower())
                    .zip(compare(u.upper()))
                    .map(|(x, y)| x.hull(y));
                raw = combine(raw, ends);
            }
        }
        if *budget == 0 {
            return raw;
        }
        *budget -= 1;
        let mut child = |i| self.visit(i, a, b, budget, state);
        let zero = |i: usize| a[i] == I::ZERO && b[i] == I::ZERO;
        let refined = (|| {
            Some(match self.code.ops[k] {
                Add(i, j) | Max(i, j) if zero(i) => child(j)?,
                Add(i, j) | Sub(i, j) | Max(i, j) if zero(j) => child(i)?,
                Add(i, j) | Min(i, j) | Max(i, j) => child(i)?.hull(child(j)?),
                Mul(i, j) => child(i)? * child(j)?,
                Div(i, j) => child(i)? / child(j)?,
                Square(i) => child(i)?.square(),
                Sqrt(i) => child(i)?.sqrt(),
                Exp(i) => {
                    // A shared exponent, possibly zero. The log arguments
                    // were already checked separately on every time panel.
                    let d = if let Mul(u, p) = self.code.ops[i] {
                        if matches!(self.code.ops[u],PowLog(_,e) if e==p) && self.shared[p] {
                            (a[u] - b[u]) * a[p]
                        } else {
                            a[i] - b[i]
                        }
                    } else {
                        a[i] - b[i]
                    };
                    d.fast_exp()
                }
                _ => return None,
            })
        })()
        .and_then(nonnegative);
        combine(raw, refined)
    }
}
