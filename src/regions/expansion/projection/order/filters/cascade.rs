//! A stricter structural proof than the single-turn check. For a positive
//! pulse and a linear cascade, the last input E is a positive multiple of
//! the convolution of m+1 exponentials. Its inhibition must be exactly
//! 1/(1+c E^h), for constants c,h>0 along the trajectory.
use super::{Filter, Op, Table, I};

#[derive(Clone, Copy)]
pub(in super::super) struct Cascade {
    /// Degree and log multiplier in the inhibition odds, excluding
    /// the size of the jump and the unit-gain convolution. A failed
    /// logarithm disables only the absolute-exposure restriction.
    pub degree: I,
    pub log_multiplier: I,
    /// Upper bound for the common Hill exponent.
    pub exponent: f64,
    /// Upper bound for h times the slowest decay rate.
    pub recovery: f64,
    /// Upper bound for m h.
    pub growth: f64,
}

impl Table<'_> {
    fn positive_core(&self, node: usize) -> Option<usize> {
        let (factor, core) = self.peel(node)?;
        (factor.lower() > 0.).then_some(core)
    }

    fn feed(&self, state: usize) -> Option<usize> {
        let node = self.positive_core(self.code.results[state])?;
        let Op::Sub(input, _) = self.code.ops[node] else {
            return None;
        };
        self.positive_core(input)
    }

    // Prove the entire nonconstant part of the denominator is c E^h.
    // The max with zero is the identity on the proved nonnegative input.
    // A clip above zero or an arbitrary increasing function is insufficient.
    fn power_of(&self, mut term: usize, state: usize) -> Option<(I, I)> {
        let mut h = I::ONE;
        let mut scale = I::ZERO;
        loop {
            let (factor, core) = self.peel(term)?;
            if factor.lower() <= 0. {
                return None;
            }
            // Peel from outside to inside. A multiplier encountered
            // inside a power is itself raised to that power.
            scale = scale + h * factor.ln();
            term = match self.code.ops[core] {
                Op::State(i) if i == state => return Some((h, scale)),
                Op::Max(a, b) if self.fixed(a) == Some(I::ZERO) => b,
                Op::Max(a, b) if self.fixed(b) == Some(I::ZERO) => a,
                Op::Square(a) => {
                    h = h * I::point(2.);
                    a
                }
                Op::Exp(j) => {
                    let Op::Mul(log, exp) = self.code.ops[j] else {
                        return None;
                    };
                    let Op::PowLog(base, power) = self.code.ops[log] else {
                        return None;
                    };
                    let exponent = self.fixed(exp)?;
                    if power != exp || exponent.lower() <= 0. {
                        return None;
                    }
                    h = h * exponent;
                    base
                }
                _ => return None,
            };
            if !h.is_valid() || h.lower() <= 0. {
                return None;
            }
        }
    }

    // Called after chain() proved the pulse source, the initial equilibria,
    // the signs of all losses, and absence of feedback or extra inputs.
    pub(in super::super) fn cascade(
        &self,
        target: usize,
        root: usize,
        rows: &[Option<Filter>],
    ) -> Option<Cascade> {
        let output = rows[target]?;
        if !output.trough || output.baseline.lower() <= 0. {
            return None;
        }
        let mut parent = output.parent?;
        let Op::Div(num, den) = self.code.ops[self.feed(target)?] else {
            return None;
        };
        if self.fixed(num)?.lower() <= 0. {
            return None;
        }
        let Op::Add(a, b) = self.code.ops[self.positive_core(den)?] else {
            return None;
        };
        let (power, constant) = if self.fixed(a).is_some_and(|x| x.lower() > 0.) {
            (b, a)
        } else if self.fixed(b).is_some_and(|x| x.lower() > 0.) {
            (a, b)
        } else {
            return None;
        };
        let (h, coefficient) = self.power_of(power, parent)?;
        let mut log_multiplier = coefficient - self.fixed(constant)?.ln();
        let mut slowest = f64::INFINITY;
        for m in 0..rows.len() {
            let pole = rows[parent]?;
            slowest = slowest.min(pole.rate.upper());
            if parent == root {
                let recovery = h * I::point(slowest);
                let growth = h * I::point(f64::from(u32::try_from(m).ok()?));
                return (recovery.is_valid() && growth.is_valid()).then_some(Cascade {
                    degree: h,
                    log_multiplier,
                    exponent: h.upper(),
                    recovery: recovery.upper(),
                    growth: growth.upper(),
                });
            }
            let Op::State(source) = self.code.ops[self.feed(parent)?] else {
                return None;
            };
            if pole.parent != Some(source) {
                return None;
            }
            // Each linear link contributes its actual feed coefficient,
            // including the multiplier outside the difference.
            let (outer, core) = self.peel(self.code.results[parent])?;
            let Op::Sub(input, _) = self.code.ops[core] else {
                return None;
            };
            let (inner, _) = self.peel(input)?;
            log_multiplier = log_multiplier + h * (outer * inner).ln();
            parent = source;
        }
        None
    }
}
