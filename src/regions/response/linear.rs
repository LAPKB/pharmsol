//! Exact response identity for scalar ODEs with fixed inputs. This is a
//! separate opt-in recognizer. Never substitute an evaluated point profile
//! for the response family on the full declared parameter domain.

use super::{
    op, Add, Div, Exp, Expr, Fixed, Infused, Mul, Op, Param, Program, ResponseRow, Responses, Sub,
    I,
};
use crate::regions::{
    compiler::Lag,
    rounding_supported,
    schedule::{Action, CertifiedDuration},
    Plan, RegionalModel,
};

// Pure parameter expression, or one copy of the amount times such an
// expression. Never cancel a state in a denominator or ignore a term,
// even when its coefficient happens to be zero at sampled locations.
fn factor(p: &Program, i: usize, fuel: &mut usize) -> Option<(bool, Expr)> {
    *fuel = fuel.checked_sub(1)?;
    let mut child = |i| factor(p, i, fuel);
    Some(match p.ops[i] {
        Op::Constant(c) => (false, Fixed(I::point(c))),
        Op::Parameter(j) => (false, Param(j)),
        Op::State(0) => (true, Fixed(I::ONE)),
        Op::Exp(j) => {
            let (s, v) = child(j)?;
            if s {
                return None;
            }
            (false, Exp(Box::new(v)))
        }
        Op::Add(l, r) | Op::Sub(l, r) | Op::Mul(l, r) | Op::Div(l, r) => {
            let (a, x) = child(l)?;
            let (b, y) = child(r)?;
            let kind = match p.ops[i] {
                Op::Mul(..) if !(a && b) => Mul,
                Op::Div(..) if !b => Div,
                Op::Add(..) | Op::Sub(..)
                    if a == b
                        || matches!(p.ops[l], Op::Constant(0.))
                        || matches!(p.ops[r], Op::Constant(0.)) =>
                {
                    if matches!(p.ops[i], Op::Add(..)) {
                        Add
                    } else {
                        Sub
                    }
                }
                _ => return None,
            };
            (a || b, op(kind, x, y))
        }
        _ => return None,
    })
}

// Parse already injected RHS instructions. This respects the compiler's
// distinction between a declared infusion and an explicit rate access.
fn field(
    p: &Program,
    i: usize,
    positive: bool,
    k: &mut Expr,
    feeds: &mut Vec<usize>,
    fuel: &mut usize,
) -> Option<()> {
    *fuel = fuel.checked_sub(1)?;
    match p.ops[i] {
        Op::Add(a, b) | Op::Sub(a, b) => {
            field(p, a, positive, k, feeds, fuel)?;
            field(
                p,
                b,
                positive ^ matches!(p.ops[i], Op::Sub(..)),
                k,
                feeds,
                fuel,
            )
        }
        Op::Constant(0.) => Some(()),
        Op::Rate(j) if positive => {
            feeds.push(j);
            Some(())
        }
        _ => {
            let (state, c) = factor(p, i, fuel)?;
            if !state {
                return None;
            }
            let old = std::mem::replace(k, Fixed(I::ZERO));
            *k = op(if positive { Sub } else { Add }, old, c);
            Some(())
        }
    }
}

// Numerical proposals only. Directed enclosures use physical::infusion.
pub(super) fn trial(h: f64, k: f64) -> (f64, f64) {
    let x = k * h;
    let (v, g) = if x.abs() < 1e-3 {
        (
            1. + x * (-0.5 + x * (1. / 6. + x * (-1. / 24. + x / 120.))),
            -0.5 + x * (1. / 3. + x * (-1. / 8. + x * (1. / 30. - x / 144.))),
        )
    } else {
        let v = -(-x).exp_m1() / x;
        (v, ((-x).exp() - v) / x)
    };
    (h * v, h * h * g)
}

// Each entry contributes an input at its current age. Infusion amounts
// already contain the integral over their own initial segment. A balanced
// sum avoids an expression tree as deep as the number of doses.
fn readout(history: &[(I, Expr)]) -> Expr {
    match history {
        [] => Fixed(I::ZERO),
        [(age, input)] => {
            if *age == I::ZERO {
                return input.clone();
            }
            let decay = Exp(Box::new(op(Mul, Expr::Axis, Fixed(-*age))));
            op(Mul, input.clone(), decay)
        }
        _ => {
            let (a, b) = history.split_at(history.len() / 2);
            op(Add, readout(a), readout(b))
        }
    }
}

impl RegionalModel {
    /// Recognize a single amount with `dx/dt = sum(input rates) - k*x`,
    /// fixed nonnegative initial amounts and boluses, and one measured
    /// output `c*x` or `ln(c*x)`. The scalar rate k and gain c must be
    /// parameter-only expressions shared by all observations. Infusion
    /// intervals, overlaps, resets and observation order come directly
    /// from the compiled fixed schedules. No schedules are inferred.
    ///
    /// Call [Responses::ranges] to check coefficient nonnegativity and
    /// validity on the intended domain. Log readouts also require strictly
    /// positive gain and exposure. Unsupported forms return `None` and do
    /// not affect [Self::responses] or the ODE integration and replay.
    /// Check `rounding_supported()` on each thread doing interval work.
    pub fn linear_responses(&self) -> Option<Responses> {
        let e = &self.equations;
        if !rounding_supported()
            || e.info.analytical.is_some()
            || !matches!(e.lag, Lag::Fixed(_))
            || e.bioavailability.is_some()
            || e.info.state_len != 1
            || e.outputs.results.len() != 1
        {
            return None;
        }
        let Op::Constant(start) = e.init.ops[e.init.results[0]] else {
            return None;
        };
        if !start.is_finite() || start < 0. {
            return None;
        }
        let mut k = Fixed(I::ZERO);
        let mut feeds = Vec::new();
        field(&e.rhs, e.rhs.results[0], true, &mut k, &mut feeds, &mut 256)?;
        let root = e.outputs.results[0];
        let (log, root) = match e.outputs.ops[root] {
            Op::Ln(i) => (true, i),
            _ => (false, root),
        };
        let (yes, gain) = factor(&e.outputs, root, &mut 256)?;
        if !yes {
            return None;
        }
        let mut result = Responses {
            components: vec![(gain, k)],
            designs: vec![],
            rows: vec![],
            log,
            dimension: self.parameters().len(),
        };
        // Cap the aggregate work of unrolling long infusion histories.
        let mut remaining = 262_144_usize;
        for (_, plans) in &self.subjects {
            let mut rows = Vec::new();
            for plan in plans {
                let Plan::Fixed(t) = plan else {
                    return None;
                };
                if !t.lag_clocks.is_empty() {
                    return None;
                }
                let mut history = Vec::new();
                // The latest entry can be extended only if no bolus has
                // intervened and its input rate is known exactly.
                let mut open = None;
                if start > 0. {
                    history.push((I::ZERO, Fixed(I::point(start))));
                }
                for action in &t.actions {
                    match action {
                        Action::Bolus {
                            state: 0, amount, ..
                        } if amount.is_finite() && *amount >= 0. => {
                            if *amount > 0. {
                                open = None;
                                history.push((I::ZERO, Fixed(I::point(*amount))));
                            }
                        }
                        Action::Advance(at, to) => {
                            let dt = match at.scalar_duration {
                                Some(CertifiedDuration::Fixed(h)) => h,
                                None if at.time.b.is_empty() && to.b.is_empty() => to.a - at.time.a,
                                _ => return None,
                            };
                            if !dt.is_valid() || dt.lower() <= 0. {
                                return None;
                            }
                            let mut rate = I::ZERO;
                            for &j in &feeds {
                                rate = rate + *at.rates.get(j)?;
                            }
                            if !rate.is_valid() || rate.lower() < 0. {
                                return None;
                            }
                            // For a constant rate, H(h,k)exp(-k dt) + H(dt,k)
                            // = H(h+dt,k). A reading splits the schedule but
                            // need not create a new term for every later row.
                            let mut duration = dt;
                            if let Some((previous, h)) = open.take() {
                                if previous == rate {
                                    history.pop()?;
                                    duration = duration + h;
                                    if !duration.is_valid() {
                                        return None;
                                    }
                                }
                            }
                            remaining = remaining.checked_sub(history.len())?;
                            for (age, _) in &mut history {
                                *age = *age + dt;
                                if !age.is_valid() {
                                    return None;
                                }
                            }
                            if rate != I::ZERO {
                                if rate.lower() == rate.upper() {
                                    open = Some((rate, duration));
                                }
                                history.push((I::ZERO, op(Mul, Fixed(rate), Infused(duration))));
                            }
                        }
                        Action::Score {
                            output: 0,
                            y,
                            inv_sd,
                            log_sd: Some(ld),
                            censor: crate::Censor::None,
                            ..
                        } => {
                            if log && history.is_empty() {
                                return None;
                            }
                            remaining = remaining.checked_sub(history.len() + 1)?;
                            rows.push(ResponseRow {
                                design: result.designs.len(),
                                observed: *y,
                                inv_sd: *inv_sd,
                                log_peak: -self.normalizer - *ld,
                            });
                            result.designs.push(readout(&history));
                        }
                        _ => return None,
                    }
                }
            }
            result.rows.push(rows);
        }
        (!result.designs.is_empty()).then_some(result)
    }
}
