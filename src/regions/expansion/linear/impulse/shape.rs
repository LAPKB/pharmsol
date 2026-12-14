//! Sufficient conditions for shape restrictions. All state, input and
//! output labels are inferred from the equations and compiled calendar.
//! A failed test only discards the additional constraints.
use super::{
    affine_field, affine_map, age, check_arithmetic, instant, nonlinear, nonnegative, remaining,
    representatives, valid, validate, Action, Detector, Formula, Op, Plan, Program, RegionalModel,
    Result, Settings, Timeline, I,
};

/// Ordered score indices and actual times for one fixed readout.
/// Before the optional depot dose, the signal is nonnegative, decreasing
/// and convex. Starting at the depot dose it can fall, rise and fall
/// again, with each part allowed to be empty. A boundary observation
/// may occur in both lists. The indexing is per patient's scored rows.
#[derive(Clone, Debug, PartialEq)]
pub struct OdePulseShape {
    pub decay: Vec<(usize, f64)>,
    pub redose: Vec<(usize, f64)>,
}

// The same exact covariate levels must apply throughout the occasion.
// Equal nonsingleton enclosures do not certify equal inputs.
fn freeze(src: &Program, t: &Timeline) -> Option<Program> {
    let mut dst = src.clone();
    for op in &mut dst.ops {
        match *op {
            Op::Time => return None,
            Op::Covariate(j) => {
                let fixed = |at: &Settings| {
                    let &(a, b) = at.covariates.get(j)?;
                    (a.is_valid() && a.lower() == a.upper() && b == I::ZERO).then_some(a.lower())
                };
                let z = fixed(&t.initial)?;
                for event in &t.actions {
                    let at = match event {
                        Action::Advance(a, _)
                        | Action::Bolus { at: a, .. }
                        | Action::Score { at: a, .. } => a,
                        Action::Analytical(..) => return None,
                    };
                    if fixed(at)? != z {
                        return None;
                    }
                }
                *op = Op::Constant(z);
            }
            _ => {}
        }
    }
    Some(dst)
}

// The reduced loss g(x) must be increasing, concave, and vanish at
// zero. Recognize nonnegative sums of constant*x and c*x/(d+e*x)
// with d>0, e>=0. A shared denominator coefficient may be uncertain.
fn concave(field: &Formula, values: &[I], root: usize, terms: &[(usize, i32)]) -> bool {
    let mut affine: Vec<Option<(I, I)>> = Vec::new();
    for (j, &op) in field.code.ops.iter().enumerate() {
        use Op::*;
        let item = (|| {
            if field.shared[j] {
                return Some((values[j], I::ZERO));
            }
            Some(match op {
                State(k) if k == root => (I::ZERO, I::ONE),
                Add(i, k) | Sub(i, k) => {
                    let ((a, b), (x, y)) = (affine[i]?, affine[k]?);
                    if matches!(op, Add(..)) {
                        (a + x, b + y)
                    } else {
                        (a - x, b - y)
                    }
                }
                Mul(i, k) if field.shared[i] => {
                    let (a, b) = affine[k]?;
                    (a * values[i], b * values[i])
                }
                Mul(i, k) if field.shared[k] => {
                    let (a, b) = affine[i]?;
                    (a * values[k], b * values[k])
                }
                Div(i, k) if field.shared[k] => {
                    let (a, b) = affine[i]?;
                    (a / values[k], b / values[k])
                }
                _ => return None,
            })
        })();
        affine.push(item.filter(|(a, b)| a.is_valid() && b.is_valid()));
    }
    terms.iter().all(|&(i, c)| {
        if field.shared[i] {
            return nonnegative(I::point(f64::from(c)) * values[i]).is_some();
        }
        let Op::Div(j, k) = field.code.ops[i] else {
            return false;
        };
        field.shared[j]
            && nonnegative(I::point(f64::from(c)) * values[j]).is_some()
            && affine[k].is_some_and(|(a, b)| a.lower() > 0. && b.lower() >= 0.)
    })
}

impl Detector<'_> {
    fn pulse(&self, t: &Timeline) -> Option<OdePulseShape> {
        if !t.lag_clocks.is_empty() || self.output.shared.iter().any(|b| !*b) {
            return None;
        }
        let mut time = instant(&t.initial)?;
        let initial = self
            .initial
            .evaluate(self.params, &t.initial, I::point(time))?;
        let mut pulse = false;
        let mut mass = I::ZERO;
        for (i, &j) in self.initial.code.results.iter().enumerate() {
            let value = nonnegative(initial[j])?;
            if value != I::ZERO {
                if i != self.root {
                    return None;
                }
                mass = value;
                pulse = true;
            }
        }
        let mut depot = None;
        let mut output_index = None;
        let mut out = OdePulseShape {
            decay: Vec::new(),
            redose: Vec::new(),
        };
        let mut row_number = 0;
        let n = self.n;
        let mut advanced = false;
        for action in &t.actions {
            match action {
                Action::Analytical(..) => return None,
                Action::Advance(at, next) => {
                    if at.scalar_duration.is_some() || instant(at)? != time {
                        return None;
                    }
                    let stop = valid(next.range())?;
                    if stop.lower() != stop.upper() {
                        return None;
                    }
                    let end = stop.lower();
                    let span = valid(I::new(time, end))?;
                    let offset = self.field.code.results[self.root * (n + 1) + n];
                    let origin = self.field.on_box(self.params, at, span, Some(I::ZERO))?;
                    let rate = nonnegative(origin[offset])?;
                    if rate != I::ZERO {
                        if pulse || depot.is_some() {
                            return None;
                        }
                        mass = valid(mass + rate * age(end, time)?)?;
                        pulse = true;
                    }
                    // Use the entire delivered amount, including this
                    // piece, to check the original domains and signs.
                    let v =
                        self.field
                            .on_box(self.params, at, span, Some(I::new(0., mass.upper())))?;
                    self.slab(&v)?;
                    if !concave(self.field, &v, self.root, &self.losses[self.root]) {
                        return None;
                    }
                    time = end;
                    advanced = true;
                }
                Action::Bolus {
                    state,
                    amount,
                    at,
                    input,
                } => {
                    if instant(at)? != time {
                        return None;
                    }
                    let mut dose = I::point(*amount);
                    if let Some(b) = self.bio {
                        let values = b.evaluate(self.params, at, I::point(time))?;
                        dose = dose * values[*b.code.results.get(*input)?];
                    }
                    if nonnegative(dose)? == I::ZERO {
                        continue;
                    }
                    if depot.is_some() {
                        return None;
                    }
                    if *state == self.root {
                        if pulse {
                            return None;
                        }
                        pulse = true;
                    } else {
                        depot = Some(*state);
                        if let Some(&last) = out.decay.last().filter(|z| z.1 == time) {
                            out.redose.push(last);
                        }
                    }
                    mass = valid(mass + dose)?;
                }
                Action::Score { at, output, .. } => {
                    if instant(at)? != time || output_index.is_some_and(|k| k != *output) {
                        return None;
                    }
                    output_index = Some(*output);
                    let obs = self.output.evaluate(self.params, at, I::point(time))?;
                    let row = self.output.code.results.chunks_exact(n + 1).nth(*output)?;
                    nonnegative(obs[row[self.root]])?;
                    if row
                        .iter()
                        .enumerate()
                        .any(|(i, &j)| i != self.root && obs[j] != I::ZERO)
                    {
                        return None;
                    }
                    if depot.is_some() {
                        out.redose.push((row_number, time));
                    } else if pulse {
                        out.decay.push((row_number, time));
                    }
                    row_number += 1;
                }
            }
        }
        if !advanced || n > 2 + usize::from(depot.is_some()) {
            return None;
        }
        if let Some(z) = depot {
            // The one-way source is exponential. Its loss can be larger
            // than the rate into the central state, including a sink.
            let field = &self.field.code;
            for (i, row) in field.results.chunks_exact(n + 1).enumerate() {
                for (j, &k) in row[..n].iter().enumerate() {
                    if (i == z && j != z) || (j == z && i != z && i != self.root) {
                        if !self.field.shared[k] {
                            return None;
                        }
                        let v = self.field.on_box(
                            self.params,
                            &t.initial,
                            I::point(time),
                            Some(I::ZERO),
                        )?;
                        if v[k] != I::ZERO {
                            return None;
                        }
                    }
                }
            }
        }
        (out.decay.len() >= 2 || out.redose.len() >= 3).then_some(out)
    }
}

impl RegionalModel {
    /// Infer a shared nonnegative response with passive redistribution,
    /// monotone concave removal and at most one later exponential input.
    /// No assumptions about the observed values are used. Returns None
    /// on any unrecognized structure, including varying rates or gains.
    pub fn ode_pulse_shape(
        &self,
        patient: usize,
        bounds: &[(f64, f64)],
    ) -> Result<Option<OdePulseShape>> {
        check_arithmetic()?;
        validate(bounds, self.parameters().len())?;
        Ok(self.pulse_shape(patient, bounds))
    }
    fn pulse_shape(&self, patient: usize, bounds: &[(f64, f64)]) -> Option<OdePulseShape> {
        let eq = &self.equations;
        let n = eq.info.state_len;
        if eq.info.analytical.is_some() || !(1..=3).contains(&n) {
            return None;
        }
        let [Plan::Fixed(t)] = self.subjects.get(patient)?.1.as_slice() else {
            return None;
        };
        let rhs = freeze(&eq.rhs, t)?;
        let program = affine_field(&rhs).or_else(|| nonlinear::factor(&rhs))?;
        let field = Formula::from(program)?;
        let readout = affine_map(&freeze(&eq.outputs, t)?, n)?;
        let keep = &readout.results;
        let output = Formula::from(readout.slice(keep))?;
        let initial = Formula::from(eq.init.clone())?;
        let bio = eq.bioavailability.clone().map(Formula::from);
        let params = bounds
            .iter()
            .map(|&(a, b)| I::new(a, b))
            .collect::<Vec<_>>();
        let ids = representatives(&field.code);
        let losses = (0..n)
            .map(|j| remaining(&field.code, n, j, &ids))
            .collect::<Option<Vec<_>>>()?;
        let bio = if let Some(value) = bio {
            Some(value?)
        } else {
            None
        };
        for root in 0..n {
            let d = Detector {
                root,
                n,
                nonlinear: true,
                params: &params,
                field: &field,
                output: &output,
                initial: &initial,
                bio: bio.as_ref(),
                losses: &losses,
            };
            if let Some(shape) = d.pulse(t) {
                return Some(shape);
            }
        }
        None
    }
}
