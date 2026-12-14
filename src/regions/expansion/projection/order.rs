//! Prove a one-peak or one-trough order restriction on omitted outputs.
//! We only accept a fixed, autonomous calendar with one nonnegative bolus
//! into a decaying source. All descendant states start at their equilibrium
//! for input zero. An increasing nonnegative map of a peak has a peak,
//! a decreasing nonnegative map of a peak has a trough.
//!
//! For z'=k(u-z), k>0 constant, z(0)=u(0), z<=u on a rising limb.
//! On a falling limb exp(kt)(z-u) is nondecreasing. This follows by the
//! integrating factor formula and monotonicity of u. It needs no derivative
//! of the input, including at a fractional-power endpoint. The filtered
//! state therefore turns at most once. Reverse signs for a trough. The
//! first bolus is a jump only in the source, which is never itself scored
//! by this proof.
use super::{indices, Action, OdeProjection, Op, Plan, Program, RegionalModel, Result, I};
use crate::regions::{
    compiler::Equations,
    schedule::{Settings, Timeline},
};
mod convolution;
pub(super) use convolution::{Linked, Normal, Translations};
mod dual;
pub(super) use dual::group_shift;
pub(super) mod filters;
use filters::{Filter, Table};

struct Sample {
    time: f64,
    y: f64,
    variance: I,
}

pub(super) fn time(s: &Settings) -> Option<f64> {
    let t = s.time.a;
    (s.time.b.is_empty() && t.is_valid() && t.lower() == t.upper()).then_some(t.lower())
}

pub(super) fn pulse(t: &Timeline, eq: &Equations, params: &[I]) -> Option<(usize, f64)> {
    let cov = &t.initial.covariates;
    let valid = |s: &Settings| {
        s.covariates == *cov
            && s.rates.iter().all(|v| *v == I::ZERO)
            && s.scalar_duration.is_none()
            && time(s).is_some()
    };
    if !t.lag_clocks.is_empty()
        || cov.iter().any(|&(a, b)| !a.is_valid() || b != I::ZERO)
        || !valid(&t.initial)
    {
        return None;
    }
    let mut pulse = None;
    for action in &t.actions {
        match action {
            Action::Bolus {
                state,
                amount,
                at,
                input,
            } => {
                if pulse.is_some() || !valid(at) || !amount.is_finite() || *amount < 0. {
                    return None;
                }
                if let Some(b) = &eq.bioavailability {
                    if Table::new(b, params, cov).constant(*input)?.lower() < 0. {
                        return None;
                    }
                }
                pulse = Some((*state, time(at)?));
            }
            Action::Advance(at, _) | Action::Score { at, .. } if valid(at) => {}
            _ => return None,
        }
    }
    pulse
}

pub(super) fn chain(rows: &[Option<Filter>], mut state: usize, root: usize) -> Option<Filter> {
    if root == state {
        return None;
    }
    let target = rows[state]?;
    // A repeated state or a different root cannot establish this chain.
    for depth in 0..rows.len() {
        let row = rows[state]?;
        if depth > 0 && row.trough {
            return None;
        }
        if state == root {
            return row.parent.is_none().then_some(target);
        }
        state = row.parent?;
    }
    None
}

// Called only after the fixed pulse, one-root chain and positive
// cascade have been checked for this output.
fn prefix(rows: &[Option<Filter>], filter: Filter) -> Option<Vec<I>> {
    let mut poles = vec![];
    let mut j = filter.parent;
    while let Some(index) = j {
        let pole = rows[index]?;
        poles.push(pole.rate);
        j = pole.parent;
    }
    Some(poles)
}

pub(super) fn shifted_loss(
    rhs: &Table<'_>,
    rows: &[Option<Filter>],
    input: (usize, f64, I),
    output: (usize, I),
    data: &[(f64, f64, I)],
    options: (usize, Option<[usize; 2]>, Option<&mut Translations>),
) -> Option<(f64, Option<Linked>)> {
    let (root, start, jump) = input;
    let (state, factor) = output;
    let mut filter = chain(rows, state, root)?;
    filter.baseline = filter.baseline * factor;
    if !filter.baseline.is_valid() || filter.baseline.lower() <= 0. {
        return None;
    }
    let c = rhs.cascade(state, root, rows)?;
    let poles = prefix(rows, filter)?;
    let samples = data
        .iter()
        .map(|&(time, y, variance)| Sample { time, y, variance })
        .collect::<Vec<_>>();
    convolution::profiled(&samples, start, filter, c, &poles, jump, options)
}

#[derive(Clone, Copy)]
enum Method {
    Order,
    Inverse(usize, bool),
    Convolution(usize),
}

fn patient(
    eq: &Equations,
    plans: &[Plan],
    omitted: &[usize],
    params: &[I],
    method: Method,
) -> Option<f64> {
    let [Plan::Fixed(t)] = plans else {
        return None;
    };
    let (root, start) = pulse(t, eq, params)?;
    let cov = &t.initial.covariates;
    let init = Table::new(&eq.init, params, cov);
    let dynamics = Table::new(&eq.rhs, params, cov);
    let outputs = Table::new(&eq.outputs, params, cov);
    let rows = (0..eq.info.state_len)
        .map(|i| dynamics.row(i, &init))
        .collect::<Vec<_>>();
    let mut sum = I::ZERO;
    for &slot in omitted {
        let Some((state, factor)) = outputs.output(slot) else {
            continue;
        };
        let Some(mut filter) = chain(&rows, state, root) else {
            continue;
        };
        filter.baseline = filter.baseline * factor;
        if !filter.baseline.is_valid() || filter.baseline.lower() < 0. {
            continue;
        }
        let cascade = dynamics.cascade(state, root, &rows);
        // The cascade proof has checked a single linear prefix ending
        // at the root. Collect its actual rate intervals once per output.
        let mut poles = vec![];
        if cascade.is_some() && matches!(method, Method::Inverse(_, true) | Method::Convolution(_))
        {
            poles = prefix(&rows, filter)?;
        }
        let mut samples = vec![];
        for action in &t.actions {
            // Fixed-error measured readings only. Censored tails already
            // have their unit probability ceiling in the base projection.
            if let Action::Score {
                output,
                y,
                inv_sd,
                log_sd: Some(_),
                at,
                ..
            } = action
            {
                if *output == slot {
                    let variance = inv_sd.reciprocal().square();
                    if !variance.is_valid() || variance.lower() <= 0. {
                        return None;
                    }
                    samples.push(Sample {
                        time: time(at)?,
                        y: *y,
                        variance,
                    });
                }
            }
        }
        // A restriction of a one-turn sequence still has at most one
        // turn. Separate blocks may use different turns and baselines.
        // This only relaxes the constraints and keeps work bounded per row.
        for block in samples.chunks(64) {
            let lower = match method {
                Method::Order => dual::gain(block, start, filter, cascade),
                Method::Inverse(slabs, _) => {
                    cascade.and_then(|c| dual::recover(block, start, filter, c, slabs, &poles))
                }
                Method::Convolution(nodes) => cascade.and_then(|c| {
                    let jump = convolution::jump(t, eq, params)?;
                    convolution::cost(block, start, filter, c, &poles, jump, nodes)
                }),
            };
            if let Some(g) = lower {
                sum = sum + I::point(g);
            }
        }
    }
    sum.is_valid().then_some(sum.lower().max(0.))
}

impl RegionalModel {
    /// As [Self::ode_projection], with a further directed lower bound on
    /// the omitted half squared residual cost. Single-pulse filter chains
    /// admit order and rate constraints. A proved linear prefix followed
    /// by power-law inhibition also constrains response growth and recovery
    /// via Jensen's inequality. Supply bounds on every source parameter in
    /// source order. The lifted upper applies only on that domain. Unsupported
    /// trajectories retain the assay envelope with zero improvement.
    pub fn ode_ordered_projection(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
    ) -> Result<OdeProjection> {
        super::super::validate(domain, self.parameters().len())?;
        let mut projection = self.ode_projection(keep)?;
        projection.domain = Some(domain.to_vec());
        let params = domain
            .iter()
            .map(|&(a, b)| I::new(a, b))
            .collect::<Vec<_>>();
        let mut omit = vec![true; self.equations.info.output_len];
        for &i in keep {
            omit[i] = false;
        }
        let omitted = indices(&omit);
        if omitted.is_empty() {
            return Ok(projection);
        }
        for (i, (_, plans)) in self.subjects.iter().enumerate() {
            let Some(gain) = patient(&self.equations, plans, &omitted, &params, Method::Order)
            else {
                continue;
            };
            if gain <= 0. {
                continue;
            }
            let next = projection.offset - I::point(gain);
            if next.is_valid() && next.upper() <= projection.offset.upper() {
                projection.offset = next;
                projection.order_gain[i] = gain;
            }
        }
        Ok(projection)
    }
}

impl RegionalModel {
    /// Lower bound on the omitted measured loss by inverting the last
    /// constant-rate filter in a recognized one-pulse cascade. The
    /// parent input may not be observed. All rates in the domain and
    /// all possible turning positions are retained. The bound is
    /// independent of the order test, so take a maximum, never a sum.
    pub fn ode_filter_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        slabs: usize,
    ) -> Result<Vec<f64>> {
        self.filter_costs(keep, domain, Method::Inverse(slabs, false), None)
    }

    /// As [Self::ode_filter_costs], retaining the common terminal rate in
    /// each comparison of consecutive forcing means. Intended for domain
    /// slices on which the upstream rates are already well localized.
    pub fn ode_shape_filter_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        slabs: usize,
    ) -> Result<Vec<f64>> {
        self.filter_costs(keep, domain, Method::Inverse(slabs, true), None)
    }

    /// Directed lower bounds on omitted measured losses for a single
    /// pulse, positive linear cascade and inhibitory turnover response.
    /// Each subject's work limit counts binary subdivisions of the
    /// nuisance domain per block. Zero requests no extra bound for that
    /// subject. Every remaining leaf contributes to the final minimum.
    /// As with the order bounds, combine overlapping losses by maximum.
    pub fn ode_convolution_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        splits: &[usize],
    ) -> Result<Vec<f64>> {
        if splits.len() != self.subject_count() || splits.iter().any(|&v| v > 65_535) {
            return Err(crate::regions::RegionError::Invalid(
                "expected one subdivision budget in [0,65535] per subject".into(),
            ));
        }
        self.filter_costs(keep, domain, Method::Convolution(0), Some(splits))
    }

    fn filter_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        method: Method,
        work: Option<&[usize]>,
    ) -> Result<Vec<f64>> {
        super::super::validate(domain, self.parameters().len())?;
        match method {
            Method::Inverse(slabs, _) if !(1..=64).contains(&slabs) => {
                return Err(crate::regions::RegionError::Invalid(
                    "filter subdivisions outside [1,64]".into(),
                ))
            }
            _ => {}
        }
        let mut mask = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= mask.len() || !std::mem::replace(&mut mask[idx], false) {
                return Err(crate::regions::RegionError::Invalid(
                    "invalid or duplicate output index".into(),
                ));
            }
        }
        let omitted = indices(&mask);
        if omitted.is_empty() || self.equations.info.analytical.is_some() {
            return Ok(vec![0.; self.subject_count()]);
        }
        let params = domain
            .iter()
            .map(|&(l, h)| I::new(l, h))
            .collect::<Vec<_>>();
        Ok(self
            .subjects
            .iter()
            .enumerate()
            .map(|(i, (_, plans))| {
                let method = match work {
                    Some(w) if w[i] == 0 => return 0.,
                    Some(w) => Method::Convolution(w[i]),
                    None => method,
                };
                patient(&self.equations, plans, &omitted, &params, method).unwrap_or(0.)
            })
            .collect())
    }
}
