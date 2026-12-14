//! Relative enclosures with a *shared* parameter vector. An interval [l,h]
//! proves l |z_b| <= |z_a| <= h |z_b|, including when both vanish.
//! Ratios apply to magnitudes until nonnegativity follows from the
//! independent cascade proof. Subtractions are not treated as positive sums.
use super::{Op, Program, Table, I};

pub(super) fn positive(x: I) -> Option<I> {
    (x.is_valid() && x.lower() > 0.).then_some(x)
}

fn magnitude(x: I) -> Option<I> {
    if x.lower() >= 0. {
        Some(x)
    } else if x.upper() <= 0. {
        Some(-x)
    } else {
        None
    }
}

pub(super) struct Ratios<'a> {
    code: &'a Program,
    a: &'a Table<'a>,
    b: &'a Table<'a>,
    values: Vec<Option<I>>,
}
impl<'a> Ratios<'a> {
    pub fn new(code: &'a Program, a: &'a Table<'a>, b: &'a Table<'a>) -> Self {
        let mut r = Self {
            code,
            a,
            b,
            values: Vec::with_capacity(code.ops.len()),
        };
        for (j, &op) in code.ops.iter().enumerate() {
            let v = r
                .operation(op, None)
                .and_then(positive)
                .or_else(|| r.static_ratio(j));
            r.values.push(v);
        }
        r
    }

    // The source-free table is a proof independent of all state values.
    // Re-evaluate every non-static node when assigning a single state.
    // This also prevents reusing values from a previous pole or age.
    pub fn with_state(&self, state: (usize, I)) -> Self {
        let mut r = Self {
            code: self.code,
            a: self.a,
            b: self.b,
            values: self.values.clone(),
        };
        for (j, &op) in self.code.ops.iter().enumerate() {
            if !self.fixed(j) {
                r.values[j] = r.operation(op, Some(state)).and_then(positive);
            }
        }
        r
    }
    fn static_ratio(&self, j: usize) -> Option<I> {
        let a = self.a.fixed(j)?;
        let b = self.b.fixed(j)?;
        if a == b && a.lower() == a.upper() {
            return Some(I::ONE);
        }
        positive(magnitude(a)? / magnitude(b)?)
    }
    fn fixed(&self, j: usize) -> bool {
        self.a.fixed(j).is_some() && self.b.fixed(j).is_some()
    }
    fn zero(&self, j: usize) -> bool {
        self.a.fixed(j) == Some(I::ZERO) && self.b.fixed(j) == Some(I::ZERO)
    }
    fn nonnegative(&self, j: usize) -> bool {
        self.a.nonnegative(j) && self.b.nonnegative(j)
    }
    fn operation(&self, op: Op, state: Option<(usize, I)>) -> Option<I> {
        use Op::*;
        let get = |j: usize| self.values[j];
        Some(match op {
            Constant(_) | Parameter(_) | Rate(_) => I::ONE,
            State(i) => state.filter(|&(j, _)| i == j)?.1,
            Mul(a, b) => get(a)? * get(b)?,
            Div(a, b) => get(a)? / get(b)?,
            Sub(a, b) if self.zero(a) => get(b)?,
            Sub(a, b) if self.zero(b) => get(a)?,
            Add(a, b) | Min(a, b) | Max(a, b) if self.nonnegative(a) && self.nonnegative(b) => {
                if self.zero(a) || self.zero(b) {
                    if matches!(op, Min(..)) {
                        I::ONE
                    } else if self.zero(a) {
                        get(b)?
                    } else {
                        get(a)?
                    }
                } else {
                    get(a)?.hull(get(b)?)
                }
            }
            Square(a) => get(a)?.square(),
            Sqrt(a) => get(a)?.sqrt(),
            Exp(j) => {
                // A common positive exponent is essential. Distinct,
                // overlapping covariate ranges do not prove equality.
                let Mul(a, p) = self.code.ops[j] else {
                    return None;
                };
                let PowLog(x, y) = self.code.ops[a] else {
                    return None;
                };
                if y != p || get(p)? != I::ONE || !self.nonnegative(x) {
                    return None;
                }
                let exponent = positive(self.a.fixed(p)?)?;
                positive(self.b.fixed(p)?)?;
                (exponent * get(x)?.ln()).exp()
            }
            _ => return None,
        })
    }

    pub fn value(&self, slot: usize) -> Option<I> {
        self.values[self.code.results[slot]]
    }

    // Both traces and state indices have already passed the filter proof.
    // Require a strictly linear, positive input for the simplex argument.
    // Return the local coefficient only. The state already carries the
    // previous gains and must not enter the product a second time.
    pub fn linear_feed(&self, slot: usize, parent: usize) -> Option<I> {
        let (outer, node) = self.multiplier(self.code.results[slot])?;
        let Op::Sub(feed, _) = self.code.ops[node] else {
            return None;
        };
        let (factor, id) = self.multiplier(feed)?;
        positive(self.a.peel(feed)?.0)?;
        positive(self.b.peel(feed)?.0)?;
        if !matches!(self.code.ops[id], Op::State(i) if i == parent) {
            return None;
        }
        positive(outer * factor)
    }

    // At a proved equilibrium, a forcing N/(C+H) with H(0)=0 and
    // N,C>0 static is exactly 1/(1+H/C) after normalizing by baseline.
    // Return an enclosure for the relative H/C, including the case that
    // both signals vanish. The ordinary ratio proof checks shared powers.
    pub fn inhibition(&self, slot: usize) -> Option<I> {
        let (_, node) = self.multiplier(self.code.results[slot])?;
        let Op::Sub(feed, _) = self.code.ops[node] else {
            return None;
        };
        let (_, quotient) = self.multiplier(feed)?;
        let Op::Div(num, den) = self.code.ops[quotient] else {
            return None;
        };
        let (_, sum) = self.multiplier(den)?;
        let Op::Add(a, b) = self.code.ops[sum] else {
            return None;
        };
        let (c, h) = if self.fixed(a) { (a, b) } else { (b, a) };
        for side in [self.a, self.b] {
            positive(side.peel(feed)?.0)?;
            positive(side.peel(den)?.0)?;
            positive(side.fixed(num)?)?;
            positive(side.fixed(c)?)?;
            if !side.zero_at_origin(h) || !side.nonnegative(h) {
                return None;
            }
        }
        positive(self.values[h]? / self.values[c]?)
    }

    // Follow exactly the products, quotients and structural zeros peeled
    // by each side's filter proof. The two forms must agree.
    pub fn multiplier(&self, mut j: usize) -> Option<(I, usize)> {
        let (_, end) = self.a.peel(j)?;
        if self.b.peel(j)?.1 != end {
            return None;
        }
        let mut r = I::ONE;
        while j != end {
            j = match self.code.ops[j] {
                Op::Mul(a, b) if self.fixed(a) => {
                    r = r * self.values[a]?;
                    b
                }
                Op::Mul(a, b) if self.fixed(b) => {
                    r = r * self.values[b]?;
                    a
                }
                Op::Div(a, b) if self.fixed(b) => {
                    r = r / self.values[b]?;
                    a
                }
                Op::Add(a, b) if self.zero(a) => b,
                Op::Add(a, b) | Op::Sub(a, b) if self.zero(b) => a,
                _ => return None,
            };
        }
        Some((positive(r)?, end))
    }

    // z'=F-kz. Return ratios of k and, for a non-root, F.
    pub fn filter(&self, i: usize, root: bool) -> Option<(I, Option<I>)> {
        let (outer, node) = self.multiplier(self.code.results[i])?;
        match self.code.ops[node] {
            Op::State(j) if root && i == j => Some((outer, None)),
            Op::Sub(feed, loss) => {
                let (inner, id) = self.multiplier(loss)?;
                if !matches!(self.code.ops[id],Op::State(j) if j==i) {
                    return None;
                }
                let drive = if root {
                    None
                } else {
                    Some(positive(outer * self.values[feed]?)?)
                };
                Some((positive(outer * inner)?, drive))
            }
            _ => None,
        }
    }
}
