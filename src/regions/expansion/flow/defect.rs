//! Verified error transport along a candidate collocation polynomial.
//!
//! This is an optional shortcut at a point or on a parameter box. The
//! nonlinear solve is untrusted. We bound its continuous residual on the
//! entire slab and transport it with a positive comparison system.
use super::super::{algebra::Unary, precision::Dispatch};
use super::{Op, Segment, I, J};

mod comparison;
pub(super) mod parameters;
mod polynomial;
mod trial;

const N: usize = 4;
const M: usize = 12;
const TICKS: u64 = 1 << 52;
type Vector<T> = [T; N];
type Matrix<T> = [Vector<T>; N];
type Path = [[f64; M]; N];

#[derive(Clone, Copy)]
enum Input {
    Fixed(I),
    Clock(I, I),
    X(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Smooth(Unary, usize),
}

fn function(op: Op) -> Option<(Unary, usize)> {
    Some(match op {
        Op::Exp(i) => (Unary::Exp, i),
        Op::Ln(i) | Op::PowLog(i, _) => (Unary::Log, i),
        Op::Sqrt(i) => (Unary::Sqrt, i),
        Op::Sin(i, _) => (Unary::Sin, i),
        Op::Cos(i, _) => (Unary::Cos, i),
        _ => return None,
    })
}

fn eligible(ops: &[Op]) -> bool {
    ops.iter().any(|&op| {
        matches!(op, Op::Div(..) | Op::Mul(..) | Op::Square(_)) || function(op).is_some()
    })
}

fn numerical(f: Unary, x: f64) -> (f64, f64) {
    match f {
        Unary::Exp => {
            let y = x.exp();
            (y, y)
        }
        Unary::Log => (x.ln(), 1. / x),
        Unary::Sqrt => {
            let y = x.sqrt();
            (y, 0.5 / y)
        }
        Unary::Sin => (x.sin(), x.cos()),
        Unary::Cos => (x.cos(), -x.sin()),
    }
}

struct Equation<'a> {
    tape: Vec<Input>,
    outputs: &'a [usize],
}

impl<'a> Equation<'a> {
    // Retain every operation, even one whose coefficient may vanish.
    // State-independent powers have already been enclosed by Folded.
    fn new(segment: &'a Segment<'_>) -> Option<Self> {
        use Input::*;
        let n = segment.rhs.results.len();
        if !segment.v.is_empty() || !(1..=N).contains(&n) {
            return None;
        }
        let mut tape: Vec<Input> = Vec::with_capacity(segment.rhs.ops.len());
        let mut nonlinear = false;
        for &op in &segment.rhs.ops {
            let at = segment.at;
            let make = |i: usize,
                        j: usize,
                        code: fn(usize, usize) -> Input,
                        compose: fn(I, I) -> I| {
                match (tape[i], tape[j]) {
                    (Fixed(a), Fixed(b)) => Fixed(compose(a, b)),
                    _ => code(i, j),
                }
            };
            let row = match op {
                Op::State(i) if i < n => X(i),
                Op::Constant(c) => Fixed(I::point(c)),
                Op::Parameter(i) => Fixed(segment.params.get(i)?.value),
                Op::Rate(i) => Fixed(*at.rates.get(i)?),
                Op::Time => Clock(I::ZERO, I::ONE),
                Op::Covariate(i) => {
                    let &(a, b) = at.covariates.get(i)?;
                    if b == I::ZERO {
                        Fixed(a)
                    } else {
                        Clock(a, b)
                    }
                }
                Op::Add(i, j) => make(i, j, Add, |a, b| a + b),
                Op::Sub(i, j) => make(i, j, Sub, |a, b| a - b),
                Op::Mul(i, j) => {
                    nonlinear |= !matches!(tape[i], Fixed(_)) && !matches!(tape[j], Fixed(_));
                    make(i, j, Mul, |a, b| a * b)
                }
                Op::Square(i) => {
                    nonlinear |= !matches!(tape[i], Fixed(_));
                    make(i, i, Mul, |a, _| a.square())
                }
                Op::Div(i, j) => {
                    if let Fixed(den) = tape[j] {
                        if den.contains(0.) {
                            return None;
                        }
                    } else {
                        nonlinear = true;
                    }
                    make(i, j, Div, |a, b| a / b)
                }
                _ => {
                    let (f, i) = function(op)?;
                    if let Fixed(z) = tape[i] {
                        Fixed(f.value(z))
                    } else {
                        nonlinear = true;
                        Smooth(f, i)
                    }
                }
            };
            if matches!(row,Fixed(v) if !v.is_valid()) {
                return None;
            }
            tape.push(row);
        }
        nonlinear.then_some(Self {
            tape,
            outputs: &segment.rhs.results,
        })
    }
}

struct Accepted {
    end: Vector<I>,
    local: f64,
    tube: Vector<f64>,
    residual: polynomial::Residual,
}

impl Equation<'_> {
    #[cfg(test)]
    fn verify(&self, start: Vector<I>, t: I, h: I, coeff: &Path) -> Option<Accepted> {
        self.verify_step(start, t, h, coeff, &start.map(|x| x.magnitude().min(1.)))
    }

    fn verify_step(
        &self,
        start: Vector<I>,
        t: I,
        h: I,
        coeff: &Path,
        reference: &Vector<f64>,
    ) -> Option<Accepted> {
        let n = self.outputs.len();
        let data = self.residual(start, t, h, coeff)?;
        let mut incoming = [I::ZERO; N];
        let mut margin = [0.; N];
        for i in 0..n {
            let mismatch = start[i] - I::point(start[i].midpoint()) - data.input[i];
            if !mismatch.is_valid() {
                return None;
            }
            incoming[i] = I::point(mismatch.magnitude());
            // Only a first guess. A common absolute radius can cross a
            // pole in a second state measured in much smaller units.
            let seed = (1e-10 * data.range[i].magnitude()).max(f64::MIN_POSITIVE);
            margin[i] = (2. * incoming[i].upper()).max(seed);
        }
        let time = t + h * I::new(0., 1.);
        for _ in 0..3 {
            let mut domain = data.range;
            for i in 0..n {
                domain[i] = domain[i] + I::symmetric(margin[i]);
                if !domain[i].is_valid() {
                    return None;
                }
            }
            let jac = self.jacobian(time, &domain)?;
            let bound = comparison::transport(n, &jac, h, &incoming, &data.error)?;
            let mut local = 0_f64;
            let mut inside = true;
            let mut end = [I::ZERO; N];
            for i in 0..n {
                if bound.tube[i] >= margin[i] {
                    margin[i] = 1.25 * bound.tube[i];
                    inside = false;
                }
                end[i] = data.end[i] + I::symmetric(bound.end[i]);
                if !end[i].is_valid() {
                    return None;
                }
                // Keep the entire outward error in end. Only the step
                // controller uses this relative-to-amplitude target.
                let scale = data.range[i].magnitude().max(reference[i]);
                let scale = if scale > 0. { scale } else { 1. };
                local = local.max(bound.local[i] / scale);
            }
            if inside {
                return Some(Accepted {
                    end,
                    local,
                    tube: bound.tube,
                    residual: data,
                });
            }
        }
        None
    }

    fn integrate(
        &self,
        x: &[J],
        from: I,
        duration: I,
        goal: f64,
        limit: usize,
        attempts: &mut usize,
    ) -> Option<Vec<J>> {
        self.sweep(x, from, duration, goal, (limit, attempts), None)
    }

    fn sweep(
        &self,
        x: &[J],
        from: I,
        duration: I,
        goal: f64,
        (limit, attempts): (usize, &mut usize),
        mut family: Option<(
            &parameters::Family<'_>,
            &mut parameters::Carry,
            &mut Dispatch,
        )>,
    ) -> Option<Vec<J>> {
        let n = self.outputs.len();
        let mut jets = family.as_ref().map(|_| x.to_vec());
        if x.len() != n || !duration.is_valid() || !from.is_valid() || duration.lower() <= 0. {
            return None;
        }
        let mut start = [I::ZERO; N];
        for (z, y) in start.iter_mut().zip(x) {
            *z = y.value;
        }
        let derivatives = self.jacobian(from, &start)?;
        let rate = derivatives[..n]
            .iter()
            .flat_map(|r| &r[..n])
            .map(|v| v.magnitude())
            .fold(0., f64::max);
        let rigidity = duration.magnitude() * rate;
        if !rigidity.is_finite() {
            return None;
        }
        // A small value defect need not imply tight parameter curvature.
        // On a failed Taylor occasion a second pass may use the more
        // robust signed enclosure even for short transfers.
        match &mut family {
            Some((model, _, policy)) => {
                if !policy.defect(rigidity, model.derivative_probe()) {
                    return None;
                }
            }
            None if rigidity < 8. => return None,
            None => {}
        }
        // This only proposes the first step. A large one-way transfer
        // changes with the choice of state units. The diagonal and the
        // geometric means of reciprocal couplings do not.
        let mut intrinsic = 0_f64;
        for (i, row) in derivatives[..n].iter().enumerate() {
            intrinsic = intrinsic.max(row[i].magnitude());
            for (&forward, other) in row[..i].iter().zip(&derivatives) {
                let pair = forward.magnitude().sqrt() * other[i].magnitude().sqrt();
                intrinsic = intrinsic.max(pair);
            }
        }
        let estimate = if intrinsic > 0. && 8. * intrinsic < rate {
            duration.magnitude() * intrinsic
        } else {
            rigidity
        };
        let mut ticks = ((TICKS as f64 / estimate.max(1.)) as u64).clamp(1, TICKS);
        // Preserve the usual absolute floor for large states. For
        // smaller states, remember the largest accepted amplitude on
        // this segment so terminal decay need not resolve relative to zero.
        let mut reference = start.map(|x| x.magnitude().min(1.));
        let mut done = 0u64;
        let mut failed = 0;
        while done < TICKS {
            if *attempts >= limit {
                return None;
            }
            *attempts += 1;
            ticks = ticks.min(TICKS - done);
            let scaled = |u: u64| duration * I::point((u as f64) / (TICKS as f64));
            let t = from + scaled(done);
            let h = scaled(ticks);
            let verified = self
                .solve(start, t.midpoint(), h.midpoint())
                .and_then(|path| {
                    let step = self.verify_step(start, t, h, &path, &reference)?;
                    if step.local <= goal {
                        if let Some((model, carry, _)) = family.as_mut() {
                            jets = Some(model.step(jets.as_ref()?, t, h, &path, &step, carry)?);
                        }
                    }
                    Some(step)
                });
            let mut ratio = 0.25;
            let mut accepted = false;
            if let Some(step) = verified {
                if step.local <= goal {
                    start = step.end;
                    for i in 0..n {
                        reference[i] = reference[i].max(start[i].magnitude().min(1.));
                    }
                    done += ticks;
                    accepted = true;
                }
                ratio = (0.88 * (goal / step.local.max(f64::MIN_POSITIVE)).powf(1. / M as f64))
                    .clamp(0.125, 4.);
            }
            if !accepted {
                if ticks == 1 || failed >= 12 {
                    return None;
                }
                failed += 1;
                ratio = ratio.min(0.75);
            } else {
                failed = 0;
            }
            ticks = ((ratio * ticks as f64) as u64).clamp(1, TICKS);
        }
        Some(jets.unwrap_or_else(|| start[..n].iter().copied().map(J::constant).collect()))
    }
}

pub(super) fn integrate(
    segment: &Segment<'_>,
    x: &[J],
    from: I,
    duration: I,
    attempts: &mut usize,
) -> Option<Vec<J>> {
    if !segment.v.is_empty() || !eligible(&segment.rhs.ops) {
        return None;
    }
    let room = segment.config.max_attempts.checked_sub(*attempts)?;
    if room < 4 {
        return None;
    }
    let limit = *attempts + (room / 2).min(512);
    Equation::new(segment)?.integrate(
        x,
        from,
        duration,
        segment.config.remainder_target,
        limit,
        attempts,
    )
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod adversarial;

#[cfg(test)]
mod scaled;
