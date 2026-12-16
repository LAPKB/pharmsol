//! Resolve a lag that cannot be ordered from rounded absolute times.
//!
//! The mathematical timestamp is the sum of two recorded binary64 inputs.
//! Keep that sum as (rounded value, exact residual). It is possible for a dose
//! and sample to round to the same value and still have different real times.
//! No epsilon, artificial ordering or shift of the model's clock is used.
use super::super::{
    affine::A,
    compiler::{Equations, Lag},
    schedule::{
        covariate_pieces, Action, CertifiedDuration, EventList, FrozenAssays, Settings, Timeline,
    },
    Interval as I,
    RegionError::{Invalid, Unresolved},
    Result,
};
use super::J;
use crate::{
    model_info::RuntimeModelInfo,
    simulator::equation::{
        model::{finish_schedule, Step},
        ode::validate_resolved_ode_schedule,
    },
    Event, Occasion,
};
use std::cmp::Ordering;

mod order;

#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
struct Time {
    hi: f64,
    lo: f64,
}

impl Time {
    fn fixed(hi: f64) -> Self {
        Self { hi, lo: 0. }
    }

    /// FastTwoSum in the checked round-to-nearest environment. Monotonicity
    /// of rounding implies that lexicographic comparison is exact. Use IEEE
    /// equality for signed zero. Infinite or unordered results fail closed.
    fn sum(mut x: f64, mut y: f64) -> Result<Self> {
        if x.abs() < y.abs() {
            std::mem::swap(&mut x, &mut y);
        }
        let hi = x + y;
        let lo = y - (hi - x);
        if !hi.is_finite() || !lo.is_finite() {
            return Err(Unresolved("nonfinite compensated clock".into()));
        }
        Ok(Self { hi, lo })
    }

    fn interval(self) -> Result<I> {
        let lo = if self.lo < 0. {
            self.hi.next_down()
        } else {
            self.hi
        };
        let hi = if self.lo > 0. {
            self.hi.next_up()
        } else {
            self.hi
        };
        let i = I::new(lo, hi);
        if !i.is_valid() {
            return Err(Unresolved("scalar clock range overflow".into()));
        }
        Ok(i)
    }

    /// Compute the exact four-term difference before enclosing its sum. A
    /// subtraction of the full interval timestamps would discard the sign.
    fn elapsed(self, earlier: Self) -> Result<I> {
        let mut expansion = [0.; 4];
        let mut n = 0;
        for mut carry in [self.hi, -earlier.hi, self.lo, -earlier.lo] {
            let mut used = 0;
            for j in 0..n {
                let part = Self::sum(carry, expansion[j])?;
                if part.lo != 0. {
                    expansion[used] = part.lo;
                    used += 1;
                }
                carry = part.hi;
            }
            if carry != 0. {
                expansion[used] = carry;
                used += 1;
            }
            n = used;
        }
        let dt = expansion[..n].iter().fold(I::ZERO, |s, &x| s + I::point(x));
        if !dt.is_valid() || dt.lower() <= 0. {
            return Err(Unresolved("nonpositive compensated interval".into()));
        }
        Ok(dt)
    }
}

fn priority(step: Step<'_>) -> u8 {
    match step {
        Step::Observation { .. } => 0,
        Step::Bolus { .. } => 1,
        Step::Infusion(_) => 2,
    }
}

/// A closed order cell can have a zero duration at one endpoint. Its
/// derivative there still contributes to the solution of dx/du = dt*f.
pub(super) fn duration(at: &Settings, params: &[J], v: &[I], from: &J, to: &J) -> Result<J> {
    let dt = match at.scalar_duration {
        None => {
            let mut duration = to.clone();
            duration.axpy(-I::ONE, from);
            duration
        }
        Some(CertifiedDuration::Scalar(h)) => {
            if !v.is_empty() {
                return Err(Unresolved("scalar duration in AD patch".into()));
            }
            J::constant(h)
        }
        Some(CertifiedDuration::Fixed(h)) => J::constant(h),
        Some(CertifiedDuration::Ordered { index, start, end }) => {
            let source = params
                .get(index)
                .ok_or_else(|| Invalid("missing direct lag".into()))?;
            let x = source.value;
            if source.gradient.len() != v.len() || !x.is_valid() || x.lower() != x.upper() {
                return Err(Invalid("invalid direct lag anchor".into()));
            }
            let time = |(offset, moving)| Time::sum(offset, if moving { x.lower() } else { 0. });
            let (a, b) = (time(start)?, time(end)?);
            if b < a {
                return Err(Unresolved("reversed event order at anchor".into()));
            }
            // Input positions are always in DSL order. The AD basis may
            // omit a proven fixed normalization coordinate before this lag.
            let sign = i8::from(end.1) - i8::from(start.1);
            let mut dt = if sign == 0 {
                J::constant(I::ZERO)
            } else {
                source.scale(I::point(sign as f64))
            };
            dt.value = if a == b { I::ZERO } else { b.elapsed(a)? };
            // The exact endpoint order proof in order.rs is stronger than
            // testing a padded interval difference against zero. Keep the
            // entire padded range for the normalized time integrator.
            let width = dt.range(v);
            if !width.is_valid() || width.upper() < 0. {
                return Err(Unresolved("invalid ordered duration".into()));
            }
            return Ok(dt);
        }
    };
    let width = dt.range(v);
    if !width.is_valid() || width.lower() <= 0. {
        return Err(Unresolved("uncertain integration interval".into()));
    }
    Ok(dt)
}

/// Keep the usual timeline whenever it succeeds. In particular, never infer
/// a derivative or a common event order for a patch from scalar comparisons.
pub(super) fn prepare(
    eq: &Equations,
    params: &[A],
    occasion: &Occasion,
    errors: &FrozenAssays,
    regional: bool,
    bounds: &[(f64, f64)],
) -> Result<Timeline> {
    let (info, lag) = (&eq.info, &eq.lag);
    let ordinary = Timeline::prepare(info, lag, params, occasion, errors);
    if info.analytical.is_some()
        || !matches!(lag, Lag::Dynamic(_))
        || !matches!(ordinary, Err(Unresolved(_)))
    {
        return ordinary;
    }
    if regional {
        return order::timeline(eq, params, occasion, errors, bounds)?.map_or(ordinary, Ok);
    }
    if params
        .iter()
        .any(|a| !a.b.is_empty() || a.a.lower() != a.a.upper())
    {
        return ordinary;
    }

    let events = EventList::resolve(info, lag, params, occasion)?;
    if events
        .lag_clocks
        .iter()
        .any(|c| !c.delay.is_valid() || c.delay.lower() != c.delay.upper())
    {
        // A parameter point alone does not establish an exact clock for a
        // nonlinear lag expression. Preserve the refusal in that case.
        return ordinary;
    }
    compensated(info, occasion, errors, events, None)
}

/// Sort the exact real sums, without changing any recorded event times.
/// Literal delays give one reusable, parameter-independent timeline. A
/// dynamic delay reaching this path has only a point-value guarantee.
pub(in super::super) fn compensated(
    info: &RuntimeModelInfo,
    occasion: &Occasion,
    errors: &FrozenAssays,
    events: EventList<'_>,
    fixed: Option<&[f64]>,
) -> Result<Timeline> {
    let mut clocks = events.lag_clocks.iter();
    let mut ordered = Vec::with_capacity(events.steps.len());
    for (i, mut step) in events.steps.into_iter().enumerate() {
        let stamp = if let Step::Bolus {
            ref mut time,
            input,
            ..
        } = step
        {
            let (start, delay) = if let Some(delays) = fixed {
                // EventList preserves the input order until finish_schedule.
                // The rounded step time cannot recover the original addends.
                let Some(Event::Bolus(b)) = occasion.events().get(i) else {
                    return Err(Invalid("missing original bolus".into()));
                };
                (b.time(), delays[input])
            } else {
                let c = clocks
                    .next()
                    .ok_or_else(|| Invalid("missing lag clock".into()))?;
                (c.source.time.a.lower(), c.delay.lower())
            };
            let time_exact = Time::sum(start, delay)?;
            *time = time_exact.hi;
            time_exact
        } else {
            Time::fixed(step.time())
        };
        ordered.push((stamp, step));
    }
    if clocks.next().is_some() {
        return Err(Invalid("extra lag clock".into()));
    }
    // Validate the same doses and frozen infusion endpoints as the normal
    // schedule. Its rounded sort order is not used to evolve the state.
    let native = finish_schedule(
        ordered.iter().map(|(_, step)| *step).collect(),
        events.infusions,
    )
    .map_err(|e| Invalid(e.to_string()))?;
    validate_resolved_ode_schedule(&native.steps).map_err(|e| Invalid(e.to_string()))?;
    ordered.sort_by(|(a, x), (b, y)| {
        a.partial_cmp(b)
            .expect("validated finite timestamps")
            .then_with(|| priority(*x).cmp(&priority(*y)))
    });

    let mut boundaries = occasion
        .covariates()
        .ode_breakpoint_times()
        .map_err(|e| Invalid(e.to_string()))?;
    boundaries.extend(native.infusions.iter().map(|d| d.end()));
    boundaries.sort_by(f64::total_cmp);
    boundaries.dedup();
    let settings = |time: Time, output: bool| -> Result<Settings> {
        let absolute = time.interval()?;
        // Every covariate boundary is a binary64 number. Its comparison with
        // the real clock is identical to comparison with the downward endpoint.
        // Only the piece lookup uses this key. All formulas see the full interval.
        let covariates = covariate_pieces(info, occasion, absolute.lower())?;
        let mut rates = vec![0.; info.route_len];
        for d in &native.infusions {
            let stop = Time::fixed(d.end());
            if time >= Time::fixed(d.time) && (time < stop || output && time == stop) {
                rates[d.input] += d.rate();
            }
        }
        if rates.iter().any(|r| !r.is_finite()) {
            return Err(Invalid("non-finite rate".into()));
        }
        Ok(Settings {
            time: A::constant(absolute),
            scalar_duration: None,
            rates: rates.into_iter().map(I::point).collect(),
            covariates,
        })
    };
    let advance = |from: Time, to: Time| -> Result<Action> {
        let mut at = settings(from, false)?;
        let dt = to.elapsed(from)?;
        at.scalar_duration = Some(if fixed.is_some() {
            CertifiedDuration::Fixed(dt)
        } else {
            CertifiedDuration::Scalar(dt)
        });
        Ok(Action::Advance(at, A::constant(to.interval()?)))
    };
    let mut time = ordered.first().map_or(Time::fixed(0.), |(t, _)| *t);
    let mut initial = settings(time, false)?;
    initial.rates.fill(I::ZERO);
    let mut actions = Vec::new();
    let mut cuts = boundaries.into_iter().map(Time::fixed).peekable();
    for (next, step) in ordered {
        while let Some(cut) = cuts.next_if(|&v| v <= next) {
            if cut > time {
                actions.push(advance(time, cut)?);
                time = cut;
            }
        }
        match next.partial_cmp(&time) {
            Some(Ordering::Greater) => {
                actions.push(advance(time, next)?);
                time = next;
            }
            Some(Ordering::Equal) => (),
            _ => return Err(Unresolved("ambiguous compensated clock order".into())),
        }
        if let Some(action) = Action::at_step(info, step, errors, |output| settings(time, output))?
        {
            actions.push(action);
        }
    }
    Ok(Timeline {
        initial,
        actions,
        lag_clocks: Vec::new(),
    })
}
