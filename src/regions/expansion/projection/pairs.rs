//! Two patients share a single candidate parameter vector. For an
//! autonomous positive cascade at equal elapsed times, propagate both
//! patients together. There is no assumption of proportional doses.
//! A pair cost bounds a sum at ONE support location. It is not a penalty
//! that can be added directly to a fitted mixture log likelihood.
use super::{
    order::{
        self,
        filters::{Filter, Table},
    },
    Action, Invalid, Op, Plan, Program, RegionalModel, Result, I,
};
use crate::regions::compiler::Equations;
mod group;
mod hill;
mod linked;
mod poles;
mod ratios;
mod response;
mod shifted;
use ratios::{positive, Ratios};

#[derive(Clone, Copy, PartialEq)]
enum Age {
    Baseline,
    // FastTwoSum retains the exact elapsed time. The rounded difference
    // alone may spuriously match two unequal observation times.
    After(f64, f64),
}
impl Age {
    fn at(time: f64, start: f64) -> Option<Self> {
        if time <= start {
            return Some(Self::Baseline);
        }
        let (a, b) = if time.abs() >= start.abs() {
            (time, -start)
        } else {
            (-start, time)
        };
        let hi = a + b;
        let lo = (a - hi) + b;
        (hi.is_finite() && lo.is_finite()).then_some(Self::After(hi, lo))
    }
}
#[derive(Clone, Copy)]
struct Sample {
    age: Age,
    time: f64,
    y: I,
    variance: I,
}
struct Subject<'a> {
    root: usize,
    start: f64,
    dose: I,
    input: usize,
    init: Table<'a>,
    rhs: Table<'a>,
    outputs: Table<'a>,
    bio: Option<Table<'a>>,
    rows: Vec<Option<Filter>>,
    samples: Vec<Vec<Sample>>,
}
impl<'a> Subject<'a> {
    fn new(eq: &'a Equations, plans: &[Plan], omit: &[bool], params: &[I]) -> Option<Self> {
        let [Plan::Fixed(t)] = plans else {
            return None;
        };
        let (root, start) = order::pulse(t, eq, params)?;
        let (dose, input) = t.actions.iter().find_map(|action| {
            if let Action::Bolus { amount, input, .. } = action {
                Some((I::point(*amount), *input))
            } else {
                None
            }
        })?;
        let cov = &t.initial.covariates;
        let init = Table::new(&eq.init, params, cov);
        let rhs = Table::new(&eq.rhs, params, cov);
        let outputs = Table::new(&eq.outputs, params, cov);
        let bio = eq
            .bioavailability
            .as_ref()
            .map(|b| Table::new(b, params, cov));
        let rows = (0..eq.info.state_len).map(|i| rhs.row(i, &init)).collect();
        let mut samples = (0..omit.len()).map(|_| vec![]).collect::<Vec<_>>();
        for action in &t.actions {
            if let Action::Score {
                output,
                y,
                inv_sd,
                log_sd: Some(_),
                at,
                ..
            } = action
            {
                if omit[*output] {
                    let variance = positive(inv_sd.reciprocal().square())?;
                    samples[*output].push(Sample {
                        age: Age::at(order::time(at)?, start)?,
                        time: order::time(at)?,
                        y: I::point(*y),
                        variance,
                    });
                }
            }
        }
        Some(Self {
            root,
            start,
            dose,
            input,
            init,
            rhs,
            outputs,
            bio,
            rows,
            samples,
        })
    }
}

// For z'=F-kz, the initial term and each nonnegative forcing term in
// variation of constants acquire a relative factor exp((k_b-k_a)*s),
// 0 <= s <= elapsed. Bound the difference two ways, one retaining
// cancellations between common parameters via k_b*(1-k_a/k_b).
fn difference(a: I, b: I, ratio: I) -> Option<I> {
    let direct = b - a;
    let relative = b * (I::ONE - ratio);
    if !direct.is_valid() || !relative.is_valid() {
        return None;
    }
    let delta = I::new(
        direct.lower().max(relative.lower()),
        direct.upper().min(relative.upper()),
    );
    delta.is_valid().then_some(delta)
}

fn attenuation(delta: I, elapsed: f64) -> Option<I> {
    let exponent = delta * I::point(elapsed);
    if !exponent.is_valid() {
        return None;
    }
    positive(exponent.hull(I::ZERO).exp())
}

struct Pair<'a> {
    eq: &'a Equations,
    a: &'a Subject<'a>,
    b: &'a Subject<'a>,
    initial: Ratios<'a>,
    output: Ratios<'a>,
    rhs: Ratios<'a>,
}
impl<'a> Pair<'a> {
    fn new(eq: &'a Equations, a: &'a Subject<'a>, b: &'a Subject<'a>) -> Self {
        Self {
            eq,
            a,
            b,
            initial: Ratios::new(&eq.init, &a.init, &b.init),
            output: Ratios::new(&eq.outputs, &a.outputs, &b.outputs),
            rhs: Ratios::new(&eq.rhs, &a.rhs, &b.rhs),
        }
    }
    fn dose_ratio(&self) -> Option<I> {
        let (a, b) = (self.a, self.b);
        if a.input != b.input {
            return None;
        }
        let availability = if let Some(program) = &self.eq.bioavailability {
            let r = Ratios::new(program, a.bio.as_ref()?, b.bio.as_ref()?);
            r.value(a.input)?
        } else {
            I::ONE
        };
        let amount = if a.dose == b.dose {
            I::ONE
        } else {
            a.dose / b.dose
        };
        positive(amount * availability)
    }
    fn ratio(&self, slot: usize, age: Age) -> Option<(I, Option<hill::Proof>)> {
        let (ratio, proof, _) = self.trace(slot, age, false)?;
        Some((ratio, proof))
    }
    fn trace(
        &self,
        slot: usize,
        age: Age,
        fixed: bool,
    ) -> Option<(I, Option<hill::Proof>, Option<I>)> {
        let (a, b) = (self.a, self.b);
        if a.root != b.root {
            return None;
        }
        let (output, node) = self.output.multiplier(self.eq.outputs.results[slot])?;
        let Op::State(state) = self.eq.outputs.ops[node] else {
            return None;
        };
        // Relative arithmetic is on magnitudes. Convert the result to
        // inequalities on actual predictions only for positive readouts.
        if a.outputs.output(slot)?.0 != state || b.outputs.output(slot)?.0 != state {
            return None;
        }
        order::chain(&a.rows, state, a.root)?;
        order::chain(&b.rows, state, b.root)?;
        let time = match age {
            Age::Baseline => {
                return Some((positive(output * self.initial.value(state)?)?, None, None))
            }
            Age::After(hi, lo) => positive(I::point(hi) + I::point(lo))?,
        };
        let elapsed = time.upper();
        let mut path = vec![];
        let mut j = state;
        loop {
            let first = a.rows[j]?;
            let second = b.rows[j]?;
            if first.parent != second.parent {
                return None;
            }
            path.push((j, first, second));
            if j == a.root {
                break;
            }
            j = first.parent?;
        }
        let mut previous = None;
        let mut linear = Some(poles::Linear::new());
        let mut hill = None;
        let mut odds = None;
        for (i, u, v) in path.into_iter().rev() {
            let extended = previous.map(|p| self.rhs.with_state(p));
            let r = extended.as_ref().unwrap_or(&self.rhs);
            let (k, drive) = r.filter(i, i == a.root)?;
            let mix = match drive {
                None => self.dose_ratio()?,
                // A zero initial state contributes nothing, so imposing
                // an artificial ratio one would weaken the comparison.
                Some(input) if u.baseline == I::ZERO && v.baseline == I::ZERO => input,
                Some(input) => input.hull(self.initial.value(i)?),
            };
            let delta = difference(u.rate, v.rate, k)?;
            let relative = positive(mix * attenuation(delta, elapsed)?)?;
            if i != state {
                linear = linear.and_then(|mut chain| {
                    let gain = if i == a.root {
                        mix
                    } else {
                        r.linear_feed(i, u.parent?)?
                    };
                    chain.push(gain, u.rate, v.rate, delta)?;
                    Some(chain)
                });
            } else if u.trough && v.trough && k == I::ONE {
                // A shared terminal rate gives the same probability
                // kernel. Every intermediate relative enclosure holds
                // at all times up to this reading, as required by Jensen.
                hill = (|| {
                    let (p, prior) = previous?;
                    let sharper = linear.as_ref().and_then(|c| c.ratio(elapsed, prior));
                    let tight = sharper
                        .filter(|&s| s != prior)
                        .map(|s| self.rhs.with_state((p, s)));
                    let input = tight.as_ref().unwrap_or(r).inhibition(i)?;
                    if fixed {
                        // Keep this separate from 'input': the latter
                        // must enclose all earlier ages for Jensen.
                        odds = Some(
                            linear
                                .as_ref()
                                .and_then(|c| c.fixed_ratio(time, sharper.unwrap_or(prior)))
                                .and_then(|s| self.rhs.with_state((p, s)).inhibition(i))
                                .unwrap_or(input),
                        );
                    }
                    let scale = positive(output * self.initial.value(i)?)?;
                    let baseline = positive(v.baseline * b.outputs.output(slot)?.1)?;
                    hill::Proof::new(input, scale, baseline)
                })();
            }
            previous = Some((i, relative));
        }
        Some((positive(output * previous?.1)?, hill, odds))
    }
    fn cost(&self, first: f64, second: f64) -> f64 {
        let mut sum = I::ZERO;
        for (slot, (a, b)) in self.a.samples.iter().zip(&self.b.samples).enumerate() {
            if a.is_empty() || b.is_empty() {
                continue;
            }
            // Reweight only the variances in the loss inequality, never
            // the fitted likelihood, data or assay normalizer.
            let weighted = |z: &[Sample], w: f64| -> Option<Vec<Sample>> {
                if w == 1. {
                    return None;
                }
                z.iter()
                    .map(|&s| {
                        positive(s.variance / I::point(w)).map(|variance| Sample { variance, ..s })
                    })
                    .collect()
            };
            let left = weighted(a, first);
            let right = weighted(b, second);
            if (first != 1. && left.is_none()) || (second != 1. && right.is_none()) {
                continue;
            }
            let a = left.as_deref().unwrap_or(a);
            let b = right.as_deref().unwrap_or(b);
            let mut candidates = vec![];
            let mut nonlinear = vec![];
            for (i, x) in a.iter().enumerate() {
                if !b.iter().any(|y| y.age == x.age) {
                    continue;
                }
                let Some((r, proof)) = self.ratio(slot, x.age) else {
                    continue;
                };
                for (j, y) in b.iter().enumerate() {
                    if x.age != y.age {
                        continue;
                    }
                    if let Some(proof) = proof {
                        nonlinear.push((i, j, r, proof));
                    }
                    // Both inequalities use the same two residuals.
                    let gain = distance(x, y, I::ONE, I::point(r.upper())).max(distance(
                        y,
                        x,
                        I::point(r.lower()),
                        I::ONE,
                    ));
                    if gain > 0. {
                        candidates.push((gain, i, j));
                    }
                }
            }
            // A greedy disjoint matching suffices for a lower bound.
            candidates.sort_by(|x, y| y.0.total_cmp(&x.0));
            let before = sum;
            let (mut left, mut right) = (vec![false; a.len()], vec![false; b.len()]);
            for (g, i, j) in candidates {
                if !left[i] && !right[j] {
                    let next = sum + I::point(g);
                    if next.is_valid() {
                        sum = next;
                    }
                    left[i] = true;
                    right[j] = true;
                }
            }
            // Recompute the whole slot including its baseline. Different
            // matches and relaxations reuse readings, so never add them.
            if let Some(gain) = hill::gain(a, b, &nonlinear) {
                let stronger = before + I::point(gain);
                if stronger.is_valid() && stronger.lower() > sum.lower() {
                    sum = stronger;
                }
            }
        }
        sum.lower().max(0.)
    }
}

// Projection onto the half-space h*mu_a <= k*mu_b in Gaussian units.
// Only use the favorable endpoint after the entire directed evaluation.
fn distance(a: &Sample, b: &Sample, h: I, k: I) -> f64 {
    let excess = h * a.y - k * b.y;
    if !excess.is_valid() || excess.lower() <= 0. {
        return 0.;
    }
    let cost =
        I::point(0.5) * excess.square() / (h.square() * a.variance + k.square() * b.variance);
    if cost.is_valid() {
        cost.lower().max(0.)
    } else {
        0.
    }
}

impl RegionalModel {
    /// For every single parameter point in the full supplied domain,
    /// entry (i,j) bounds C_i+C_j from below. C_i is the half sum of
    /// squared standardized residuals for measured readings omitted by
    /// the specified output projection. Both indices follow patient order.
    /// No observations or patient identifiers are returned. The diagonal
    /// and unproved comparisons are zero.
    /// Where the terminal filter rates agree, a normalized inhibition
    /// constraint can use the unknown baseline across several matched
    /// ages. A linear input chain also restricts how the elapsed time
    /// is shared among its poles. Both refinements are optional proofs.
    ///
    /// These constraints overlap each other and the single-patient order
    /// bounds. They are simultaneous inequalities, never independent costs
    /// to add. The matrix applies to support-point pricing before mixing.
    pub fn ode_pair_costs(&self, keep: &[usize], domain: &[(f64, f64)]) -> Result<Vec<Vec<f64>>> {
        self.ode_weighted_pair_costs(keep, domain, 1.)
    }

    /// Directed lower bounds on `weight * C_i + C_j`, with the original
    /// omitted losses. The matrix need not be symmetric. These additional
    /// half-spaces help when one patient is fitted much better than another.
    pub fn ode_weighted_pair_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        weight: f64,
    ) -> Result<Vec<Vec<f64>>> {
        if !weight.is_finite() || weight <= 0. {
            return Err(Invalid("invalid patient loss multiplier".into()));
        }
        super::super::validate(domain, self.parameters().len())?;
        let mut omit = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= omit.len() || !std::mem::replace(&mut omit[idx], false) {
                return Err(Invalid("invalid or duplicate ODE output index".into()));
            }
        }
        let n = self.subjects.len();
        let mut result = vec![vec![0.; n]; n];
        if !omit.contains(&true) || self.equations.info.analytical.is_some() {
            return Ok(result);
        }
        let params = domain
            .iter()
            .map(|&(x, y)| I::new(x, y))
            .collect::<Vec<_>>();
        let subjects = self
            .subjects
            .iter()
            .map(|(_, plans)| Subject::new(&self.equations, plans, &omit, &params))
            .collect::<Vec<_>>();
        for (i, a) in subjects.iter().enumerate() {
            let Some(a) = a else {
                continue;
            };
            for (j, b) in subjects[..i].iter().enumerate() {
                let Some(b) = b else {
                    continue;
                };
                // Rounding and ties in greedy matching can differ when a
                // ratio is inverted. Both costs are valid, so use the
                // stronger one without depending on patient ordering.
                let f = Pair::new(&self.equations, a, b);
                let r = Pair::new(&self.equations, b, a);
                result[i][j] = f.cost(weight, 1.).max(r.cost(1., weight));
                result[j][i] = if weight == 1. {
                    result[i][j]
                } else {
                    r.cost(weight, 1.).max(f.cost(1., weight))
                };
            }
        }
        Ok(result)
    }
}
