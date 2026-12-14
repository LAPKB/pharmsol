//! Comparison of two scalar trajectories at a shared *state level*.
//! This is separate from the impulse spectrum: the full nonlinear
//! removal map, not the killing rate, must be nondecreasing.
use super::{valid, Formula, Key, OdeImpulseCone, OdeImpulseInput as Input, Op, I};

// If x and a*x are both in the certified tube and a>=1, prove
// a^l f(x) <= f(a*x) <= a^h f(x). Integer bounds avoid derivative
// tests at zeros or kinks. A lower degree >= -1 for q proves
// x -> x*q(x) nondecreasing, including the origin by positivity.
pub(super) fn monotone(tape: &Formula, v: &[I], loss: &[(usize, i32)]) -> bool {
    use Op::*;
    let mut dependent = Vec::<bool>::new();
    let mut powers = Vec::<Option<(i32, i32)>>::new();
    for (k, &op) in tape.code.ops.iter().enumerate() {
        let active = match op {
            State(_) => true,
            Parameter(_) | Constant(_) | Time | Covariate(_) | Rate(_) => false,
            Mul(i, j)
            | Div(i, j)
            | Add(i, j)
            | Sub(i, j)
            | Max(i, j)
            | Min(i, j)
            | PowLog(i, j) => dependent[i] || dependent[j],
            Square(i) | Ln(i) | Exp(i) | Sqrt(i) => dependent[i],
            _ => return false,
        };
        dependent.push(active);
        let power = (|| {
            if v[k].lower() < 0. {
                return None;
            }
            if !active || v[k] == I::ZERO {
                return Some((0, 0));
            }
            Some(match op {
                State(_) => (1, 1),
                Add(i, j) | Max(i, j) if v[i] == I::ZERO => powers[j]?,
                Add(i, j) | Sub(i, j) | Max(i, j) if v[j] == I::ZERO => powers[i]?,
                Add(i, j) | Max(i, j) | Min(i, j) => {
                    let ((l, h), (a, b)) = (powers[i]?, powers[j]?);
                    (l.min(a), h.max(b))
                }
                Mul(i, j) => {
                    let ((l, h), (a, b)) = (powers[i]?, powers[j]?);
                    (l.checked_add(a)?, h.checked_add(b)?)
                }
                Div(i, j) => {
                    let ((l, h), (a, b)) = (powers[i]?, powers[j]?);
                    (l.checked_sub(b)?, h.checked_sub(a)?)
                }
                Square(i) => {
                    let (l, h) = powers[i]?;
                    (l.checked_mul(2)?, h.checked_mul(2)?)
                }
                _ => return None,
            })
        })();
        powers.push(power);
    }
    loss.iter()
        .all(|&(i, c)| c > 0 && powers[i].is_some_and(|(lo, _)| lo >= -1))
}

// Upper on every signed difference of dose prefixes, in backwards age.
// Use younger and larger numerator inputs and older and smaller
// denominator inputs. Group coincident boluses before taking the right
// limit. Between endpoints the dominating prefix is piecewise linear.
fn prefixes(a: &[Input], b: &[Input], scale: f64, stretch: f64) -> Option<f64> {
    let s = I::point(scale);
    let r = I::point(stretch);
    let mut points = vec![];
    for (inputs, minus) in [(a, false), (b, true)] {
        for u in inputs {
            match *u {
                Input::Bolus { age, amount } => {
                    let (t, h) = if minus {
                        (valid(age * r)?.upper(), -valid(amount * s)?.lower())
                    } else {
                        (age.lower(), amount.upper())
                    };
                    points.push((t, h, 0.));
                }
                Input::Infusion { young, old, rate } => {
                    let (a, b, u) = if minus {
                        (
                            valid(young * r)?.upper(),
                            valid(old * r)?.lower(),
                            -valid(rate * s / r)?.lower(),
                        )
                    } else {
                        (young.lower(), old.upper(), rate.upper())
                    };
                    if b > a {
                        points.push((a, 0., u));
                        points.push((b, 0., -u));
                    }
                }
            }
        }
    }
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut t, mut amount, mut rate) = (0., I::ZERO, I::ZERO);
    let mut best = 0_f64;
    let mut i = 0;
    while i < points.len() {
        let next = points[i].0;
        amount = valid(amount + (I::point(next) - I::point(t)) * rate)?;
        best = best.max(amount.upper());
        t = next;
        while i < points.len() && points[i].0 == t {
            amount = valid(amount + I::point(points[i].1))?;
            rate = valid(rate + I::point(points[i].2))?;
            i += 1;
        }
        best = best.max(amount.upper());
    }
    Some(best)
}

impl OdeImpulseCone {
    /// For scalar systems only. Return (s,b) proving P_i <= s P_j + b
    /// at every eligible support point for any requested mass ratio A>0.
    /// The denominator clock is stretched by R such that
    /// q_j(y) <= R q_i(Ay) for all shared parameters and panel pairs.
    /// Wherever x >= Ay, monotonicity gives x q_i(x) >= Ay q_j(y)/R.
    /// On any positive excursion of x-Ay its rise is therefore bounded
    /// by the corresponding signed dose prefix, including jumps.
    pub fn scalar_contrast(&self, i: Key, j: Key, scale: f64) -> Option<(f64, f64)> {
        if !crate::regions::rounding_supported() || !scale.is_finite() || scale <= 0. {
            return None;
        }
        let (x, y) = self.pair(i, j)?;
        if !x.ordered {
            return None;
        }
        let ratio = valid(I::point(scale).reciprocal())?;
        let r = self.killing(j, i, Some(ratio))?.upper();
        let stretch = if r == 0. { 1. } else { r };
        if !stretch.is_finite() || stretch <= 0. {
            return None;
        }
        let cost = prefixes(&x.inputs, &y.inputs, scale, stretch)?;
        let slope = valid(self.gain_ratio(i, j)? * I::point(scale))?.upper();
        let intercept = valid(x.gain * I::point(cost))?.upper();
        Some((slope, intercept))
    }
}
