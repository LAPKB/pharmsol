//! Verified extension of a stiff smooth flow to a parameter box.
//!
//! The three layers are deliberately triangular. First bound a nominal
//! solution. Transport its first variations with the same signed Jacobian
//! comparison, including the error of evaluating on the nominal polynomial.
//! Finally transport second-order finite differences on the entire box.
//! No differentiation of a Newton iterate or a step controller is trusted.
use super::super::pairs;
use super::{comparison, Accepted, Equation, Input, Op, Path, Segment, Vector, I, J, N};
mod chart;
pub(super) type Carry = (Vec<I>, Vec<bool>);
mod remainder;
mod variation;

pub(super) struct Column {
    pub initial: Vector<I>,
    pub fixed: Vec<I>,
}

pub(super) struct Family<'a> {
    segment: &'a Segment<'a>,
    nominal: Equation<'a>,
    regional: Equation<'a>,
    columns: Vec<Column>,
    balance: Option<remainder::Plan>,
}
fn slope(x: &J, j: usize) -> I {
    x.gradient.get(j).copied().unwrap_or(I::ZERO)
}
fn constant_clock(u: &J) -> bool {
    u.value.is_valid() && u.gradient.iter().chain(&u.curvature).all(|&x| x == I::ZERO)
}

impl<'a> Family<'a> {
    // Singleton AD checks use a one-ulp neighborhood. Measure its
    // physical width after applying the parameter map.
    pub(super) fn derivative_probe(&self) -> bool {
        self.segment.params.iter().all(|p| {
            let span = p
                .gradient
                .iter()
                .zip(self.segment.v)
                .map(|(g, v)| g.magnitude() * v.magnitude())
                .sum::<f64>();
            span <= 4. * f64::EPSILON * p.value.magnitude().max(1.)
        })
    }

    // Fold parameter-only subexpressions once. Both tapes keep the same
    // state, clock and quotient nodes. Every use of a fixed coefficient
    // in the regional Jacobian must cover its FULL parameter range.
    fn new(segment: &'a Segment<'a>) -> Option<Self> {
        use Op::*;
        let n = segment.rhs.results.len();
        if !(1..=N).contains(&n) || !(1..=10).contains(&segment.v.len()) {
            return None;
        }
        let mut fixed = Vec::<bool>::with_capacity(segment.rhs.ops.len());
        let mut ids = Vec::new();
        let mut nonlinear = false;
        for (r, &op) in segment.rhs.ops.iter().enumerate() {
            let yes = match op {
                Parameter(_) | Constant(_) | Rate(_) => true,
                Time | State(_) => false,
                Covariate(i) => segment.at.covariates.get(i)?.1 == I::ZERO,
                Div(i, j) => {
                    nonlinear |= !fixed[j];
                    fixed[i] && fixed[j]
                }
                Mul(i, j) => {
                    nonlinear |= !fixed[i] && !fixed[j];
                    fixed[i] && fixed[j]
                }
                Add(i, j) | Sub(i, j) | PowLog(i, j) => fixed[i] && fixed[j],
                Square(i) | Exp(i) | Sqrt(i) | Ln(i) | Cos(i, _) | Sin(i, _) => fixed[i],
                _ => return None,
            };
            nonlinear |= !yes && (matches!(op, Square(_)) || super::function(op).is_some());
            fixed.push(yes);
            if yes {
                ids.push(r);
            }
        }
        if !nonlinear {
            return None;
        }
        let values = chart::chart(segment, &segment.rhs.slice(&ids), &[], I::ZERO, &[])?;
        if values.len() != ids.len() {
            return None;
        }
        let mut iter = values.into_iter();
        let mut center = Vec::with_capacity(fixed.len());
        let mut region = Vec::with_capacity(fixed.len());
        let mut columns = (0..segment.v.len())
            .map(|_| Column {
                initial: [I::ZERO; N],
                fixed: vec![I::ZERO; fixed.len()],
            })
            .collect::<Vec<_>>();
        for (j, (&op, is_fixed)) in segment.rhs.ops.iter().zip(fixed).enumerate() {
            if is_fixed {
                let (u, full) = iter.next()?;
                if !u.valid() || !full.is_valid() {
                    return None;
                }
                center.push(Input::Fixed(u.value));
                region.push(Input::Fixed(full));
                for (k, col) in columns.iter_mut().enumerate() {
                    col.fixed[j] = slope(&u, k);
                }
                continue;
            }
            let row = match op {
                State(i) if i < n => Input::X(i),
                Time => Input::Clock(I::ZERO, I::ONE),
                Covariate(i) => {
                    let &(a, b) = segment.at.covariates.get(i)?;
                    Input::Clock(a, b)
                }
                Add(i, k) => Input::Add(i, k),
                Sub(i, k) => Input::Sub(i, k),
                Mul(i, k) => Input::Mul(i, k),
                Square(i) => Input::Mul(i, i),
                Div(i, k) => Input::Div(i, k),
                _ => {
                    let (f, i) = super::function(op)?;
                    Input::Smooth(f, i)
                }
            };
            center.push(row);
            region.push(row);
        }
        let outputs = &segment.rhs.results;
        Some(Self {
            segment,
            nominal: Equation {
                tape: center,
                outputs,
            },
            regional: Equation {
                tape: region,
                outputs,
            },
            columns,
            balance: remainder::Plan::new(segment.rhs),
        })
    }
    pub(super) fn step(
        &self,
        x: &[J],
        t: I,
        h: I,
        coeff: &Path,
        point: &Accepted,
        carry: &mut Carry,
    ) -> Option<Vec<J>> {
        let n = x.len();
        let initial = std::array::from_fn(|i| x.get(i).map_or(I::ZERO, |z| z.value));
        let nominal = &point.residual;
        let mut columns = self
            .columns
            .iter()
            .map(|c| Column {
                initial: [I::ZERO; N],
                fixed: c.fixed.clone(),
            })
            .collect::<Vec<_>>();
        for (k, c) in columns.iter_mut().enumerate() {
            for (p, state) in c.initial.iter_mut().zip(x) {
                *p = slope(state, k);
            }
        }
        let mut tube = vec![J::zero(columns.len()); n];
        let mut end = tube.clone();
        let mut domain = nominal.range;
        for i in 0..n {
            domain[i] = domain[i] + I::symmetric(point.tube[i]);
            if !domain[i].is_valid() {
                return None;
            }
            tube[i].value = domain[i];
            end[i].value = point.end[i];
        }
        let time = t + h * I::new(0., 1.);
        let jac = self.nominal.jacobian(time, &domain)?;
        let paths = self.nominal.directions(
            t.midpoint(),
            h.midpoint(),
            initial.map(|r| r.midpoint()),
            coeff,
            &columns,
        )?;
        let linearization = self.nominal.linearization(nominal, h)?;
        for (k, (c, p)) in columns.iter().zip(paths).enumerate() {
            let col = linearization.sensitivity(c, &p)?;
            let shift = self
                .nominal
                .changed(time, nominal.range, point.tube, c, col.range)?;
            let mut defect = col.error;
            let mut incoming = [I::ZERO; N];
            for i in 0..n {
                let mismatch = c.initial[i] - I::point(c.initial[i].midpoint()) - col.input[i];
                let feed = h * shift[i];
                if !mismatch.is_valid() || !feed.is_valid() {
                    return None;
                }
                incoming[i] = I::point(mismatch.magnitude());
                defect[i] = defect[i] + I::point(feed.magnitude());
            }
            let b = comparison::transport(n, &jac, h, &incoming, &defect)?;
            for i in 0..n {
                end[i].gradient[k] = col.end[i] + I::symmetric(b.end[i]);
                tube[i].gradient[k] = col.range[i] + I::symmetric(b.tube[i]);
            }
        }
        if !end.iter().chain(&tube).all(J::valid) {
            return None;
        }
        let next = self.remainder(x, time, h, &tube, &mut end, carry)?;
        end.iter()
            .all(|u| u.valid() && u.range(self.segment.v).is_valid())
            .then_some(())?;
        *carry = next;
        Some(end)
    }
}

#[cfg(test)]
pub(in super::super) fn integrate(
    segment: &Segment<'_>,
    x: &[J],
    from: &J,
    duration: &J,
    attempts: &mut usize,
) -> Option<Vec<J>> {
    propagate(
        segment,
        x,
        from,
        duration,
        attempts,
        &mut (
            vec![],
            x.iter().map(|u| u.range(segment.v).lower() >= 0.).collect(),
        ),
        &mut super::Dispatch::Rescue,
    )
}
pub(in super::super) fn propagate(
    segment: &Segment<'_>,
    x: &[J],
    from: &J,
    duration: &J,
    attempts: &mut usize,
    carry: &mut Carry,
    dispatch: &mut super::Dispatch,
) -> Option<Vec<J>> {
    if segment.v.is_empty()
        || x.len() > N
        || !constant_clock(from)
        || !constant_clock(duration)
        || !super::eligible(&segment.rhs.ops)
    {
        return None;
    }
    let room = segment.config.max_attempts.checked_sub(*attempts)?;
    if room == 0 {
        return None;
    }
    let family = Family::new(segment)?;
    // A replay with exactly the measured work budget must be able to
    // use every previously accepted panel. Keep the per-segment cap.
    let limit = *attempts + room.min(512);
    family.nominal.sweep(
        x,
        from.value,
        duration.value,
        segment.config.remainder_target,
        (limit, attempts),
        Some((&family, carry, dispatch)),
    )
}

#[cfg(test)]
mod adversarial;
