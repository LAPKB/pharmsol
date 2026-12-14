//! Fixed schedules are prepared once. Moving boluses are ordered anew on
//! each parameter box, retaining their dependence on the shared coordinates.
use super::{
    affine::A,
    compiler::Lag,
    Interval as I,
    RegionError::{Invalid, Unresolved},
    Result,
};
use crate::{
    model_info::RuntimeModelInfo,
    simulator::equation::{
        model::{finish_schedule, InfusionDose, Step},
        ode::validate_resolved_ode_schedule,
    },
    AssayErrorModel, AssayErrorModels, Censor, Event, Occasion,
};
use pharmsol_dsl::RouteKind;
use std::collections::HashMap;

// Check the fixed binary64 input schedule once, including models with
// moving boluses. The ordinary driver rounds start + duration and
// amount / duration independently. A large absolute timestamp can lose
// most of the intended duration even when end > start. Reject inputs
// that do not retain half the significand bits. Never change time origin
// automatically, since a model can use absolute time as a covariate.
pub(super) fn check_infusions(occasion: &Occasion) -> std::result::Result<(), &'static str> {
    let agrees = |actual: I, nominal: f64| {
        let error = actual - I::point(nominal);
        let tolerance = I::point(nominal.abs()) * I::point(f64::EPSILON.sqrt());
        error.is_valid() && tolerance.is_valid() && error.magnitude() <= tolerance.lower().max(0.)
    };
    for event in occasion.events() {
        let Event::Infusion(d) = event else { continue };
        let duration = d.duration();
        let end = d.time() + duration;
        let span = I::point(end) - I::point(d.time());
        if !(duration > 0. && end > d.time() && agrees(span, duration)) {
            return Err("infusion duration cannot be represented accurately at this time origin");
        }
        let delivered = span * I::point(d.amount() / duration);
        if !agrees(delivered, d.amount()) {
            return Err("infusion amount cannot be represented accurately at this rate");
        }
    }
    Ok(())
}

/// Time-order changes never change the observed assay. The schedule still
/// checks every resolved SD, including observation-specific overrides.
/// Only the directed logarithm of its exact binary64 value is reused.
#[derive(Clone)]
pub(super) struct FrozenAssays {
    models: AssayErrorModels,
    logs: HashMap<u64, I>,
}

impl FrozenAssays {
    pub fn new(models: &AssayErrorModels) -> Self {
        Self {
            models: models.clone(),
            logs: HashMap::new(),
        }
    }

    pub fn prepare_moving(&mut self, occ: &Occasion) {
        for event in occ.events() {
            let Event::Observation(o) = event else {
                continue;
            };
            if o.value().is_none() || o.censoring() != Censor::None {
                continue;
            }
            if let Ok(sd) = self.models.sigma(&o.to_prediction(0., vec![])) {
                if sd.is_finite() && sd > 0. {
                    self.logs
                        .entry(sd.to_bits())
                        .or_insert_with(|| I::point(sd).ln());
                }
            }
        }
    }

    fn log_sd(&self, sd: f64) -> I {
        self.logs
            .get(&sd.to_bits())
            .copied()
            .unwrap_or_else(|| I::point(sd).ln())
    }

    // Both the full schedule and a projected calendar use exactly these
    // scoring decisions and the same frozen observation-specific SD.
    pub(super) fn reading(&self, o: &crate::Observation) -> Result<Option<(f64, I, Option<I>)>> {
        let Some(y) = o.value() else { return Ok(None) };
        if matches!(self.models.get(o.outeq()), Some(AssayErrorModel::None)) {
            return Ok(None);
        }
        let sd = self
            .models
            .sigma(&o.to_prediction(0., vec![]))
            .map_err(|e| Invalid(e.to_string()))?;
        if !y.is_finite() || !(sd.is_finite() && sd > 0.) {
            return Err(Invalid("invalid observation or fixed SD".into()));
        }
        Ok(Some((
            y,
            I::point(sd).reciprocal(),
            (o.censoring() == Censor::None).then(|| self.log_sd(sd)),
        )))
    }
}

/// A point difference, or an affine difference with a certified order.
/// Each endpoint of the latter is (nominal time, add the common lag).
#[derive(Clone, Copy)]
pub(super) enum CertifiedDuration {
    /// Point evaluation only. The lag might depend on a parameter.
    Scalar(I),
    /// A literal, parameter-independent lag. Even with AD the elapsed
    /// time is a constant, including a sub-ulp sample/dose separation.
    Fixed(I),
    Ordered {
        index: usize,
        start: (f64, bool),
        end: (f64, bool),
    },
}

#[derive(Clone)]
pub(super) struct Settings {
    pub scalar_duration: Option<CertifiedDuration>,
    pub time: A,
    pub rates: Vec<I>,
    pub covariates: Vec<(I, I)>,
}
#[derive(Clone)]
pub(super) enum Action {
    Bolus {
        state: usize,
        input: usize,
        amount: f64,
        at: Settings,
    },
    Advance(Settings, A),
    Analytical(Settings, A),
    Score {
        at: Settings,
        output: usize,
        y: f64,
        inv_sd: I,
        log_sd: Option<I>,
        censor: Censor,
    },
}
#[derive(Clone)]
pub(super) struct LagClock {
    pub delay: I,
    pub input: usize,
    pub source: Settings,
    pub position: A,
    pub tied: bool,
}
#[derive(Clone)]
pub(super) struct Timeline {
    pub lag_clocks: Vec<LagClock>,
    pub initial: Settings,
    pub actions: Vec<Action>,
}

/// Both schedule paths use the same event resolution, right-hand covariate
/// pieces, assay calculation and readout semantics.
pub(super) fn covariate_pieces(
    info: &RuntimeModelInfo,
    occasion: &Occasion,
    time: f64,
) -> Result<Vec<(I, I)>> {
    let cov = occasion.covariates();
    let mut pieces = vec![(I::ZERO, I::ZERO); info.covariates.len()];
    for label in &info.covariates {
        let (a, b) = cov
            .get_covariate(&label.name)
            .and_then(|c| c.regional_piece(time))
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .ok_or_else(|| Invalid(format!("missing or invalid covariate {}", label.name)))?;
        pieces[label.index] = (I::point(a), I::point(b));
    }
    Ok(pieces)
}

pub(super) struct EventList<'a> {
    pub steps: Vec<Step<'a>>,
    pub infusions: Vec<InfusionDose>,
    pub lag_clocks: Vec<LagClock>,
    fixed: Vec<f64>,
    moving: Vec<(f64, A)>,
    inexact_fixed_clock: bool,
}

// FastTwoSum under checked round-to-nearest. An exact rounded timestamp
// may be used for ordering. Otherwise it is only a provisional key.
fn exact_time(x: f64, y: f64, sum: f64) -> bool {
    let (a, b) = if x.abs() >= y.abs() { (x, y) } else { (y, x) };
    sum.is_finite() && sum - a == b
}

impl<'a> EventList<'a> {
    pub fn resolve(
        info: &RuntimeModelInfo,
        lag: &Lag,
        params: &[A],
        occasion: &'a Occasion,
    ) -> Result<Self> {
        let cov = occasion.covariates();
        cov.validate_for_ode().map_err(|e| Invalid(e.to_string()))?;
        let route = |label: &str, kind| {
            info.routes
                .iter()
                .find(|r| r.name == label && r.kind.is_none_or(|k| k == kind))
                .ok_or_else(|| Invalid(format!("unresolved {kind:?} route {label}")))
        };
        let mut fixed = vec![];
        let mut moving = vec![];
        let mut lag_clocks = vec![];
        let mut steps = Vec::new();
        let mut infusions = Vec::new();
        let mut inexact_fixed_clock = false;
        for event in occasion.events() {
            steps.push(match event {
                Event::Bolus(b) => {
                    let input = route(b.input().as_str(), RouteKind::Bolus)?.index;
                    let position = match lag {
                        Lag::Fixed(delays) => {
                            let delay = delays[input];
                            let sum = b.time() + delay;
                            if info.analytical.is_none() && !exact_time(b.time(), delay, sum) {
                                inexact_fixed_clock = true;
                            }
                            A::value(sum)
                        }
                        Lag::Dynamic(code) => {
                            // pharmsol evaluates lag at the original dose time,
                            // before sorting and before bioavailability.
                            let context = Settings {
                                scalar_duration: None,
                                time: A::value(b.time()),
                                rates: vec![I::ZERO; info.route_len],
                                covariates: covariate_pieces(info, occasion, b.time())?,
                            };
                            let delays = code
                                .evaluate(&vec![A::zero(); info.state_len], &context.inputs(params))
                                .ok_or_else(|| Unresolved("bolus lag".into()))?;
                            let mut position = A::value(b.time()).add(&delays[input]);
                            let delay = delays[input].range();
                            if delay.lower() == delay.upper() {
                                let sum = b.time() + delay.lower();
                                if exact_time(b.time(), delay.lower(), sum) {
                                    position = A::value(sum);
                                }
                            }
                            lag_clocks.push(LagClock {
                                delay,
                                input,
                                source: context,
                                position: position.clone(),
                                tied: false,
                            });
                            position
                        }
                    };
                    let r = position.range();
                    if !r.is_valid() {
                        return Err(Unresolved("nonfinite bolus clock".into()));
                    }
                    let time = r.midpoint();
                    if r.lower() == r.upper() {
                        fixed.push(time);
                    } else {
                        moving.push((time, position));
                    }
                    Step::Bolus {
                        time,
                        amount: b.amount(),
                        input,
                    }
                }
                Event::Infusion(d) => {
                    let dose = InfusionDose {
                        time: d.time(),
                        amount: d.amount(),
                        duration: d.duration(),
                        input: route(d.input().as_str(), RouteKind::Infusion)?.index,
                    };
                    fixed.push(dose.time);
                    infusions.push(dose);
                    Step::Infusion(dose)
                }
                Event::Observation(o) => {
                    fixed.push(o.time());
                    let output = info
                        .outputs
                        .iter()
                        .find(|x| x.name == o.outeq().as_str())
                        .ok_or_else(|| {
                            Invalid(format!("unresolved observation label {}", o.outeq()))
                        })?;
                    Step::Observation {
                        observation: o,
                        outeq: output.index,
                    }
                }
            });
        }
        Ok(Self {
            steps,
            infusions,
            lag_clocks,
            fixed,
            moving,
            inexact_fixed_clock,
        })
    }
}

impl Action {
    pub fn at_step(
        info: &RuntimeModelInfo,
        step: Step<'_>,
        errors: &FrozenAssays,
        settings: impl FnOnce(bool) -> Result<Settings>,
    ) -> Result<Option<Self>> {
        match step {
            Step::Bolus { input, amount, .. } => {
                let state = info
                    .routes
                    .iter()
                    .find(|r| r.index == input && r.kind != Some(RouteKind::Infusion))
                    .ok_or_else(|| Invalid("no bolus destination".into()))?
                    .destination_offset;
                let mut at = settings(false)?;
                at.rates.fill(I::ZERO);
                Ok(Some(Action::Bolus {
                    state,
                    input,
                    amount,
                    at,
                }))
            }
            Step::Infusion(_) => Ok(None),
            Step::Observation {
                observation: o,
                outeq,
            } => {
                let Some((y, inv_sd, log_sd)) = errors.reading(o)? else {
                    return Ok(None);
                };
                Ok(Some(Action::Score {
                    at: settings(true)?,
                    output: outeq,
                    y,
                    inv_sd,
                    log_sd,
                    censor: o.censoring(),
                }))
            }
        }
    }
}

impl Timeline {
    pub fn prepare(
        info: &RuntimeModelInfo,
        lag: &Lag,
        params: &[A],
        occasion: &Occasion,
        errors: &FrozenAssays,
    ) -> Result<Self> {
        let cov = occasion.covariates();
        let events = EventList::resolve(info, lag, params, occasion)?;
        if events.inexact_fixed_clock {
            let Lag::Fixed(delays) = lag else {
                return Err(Invalid("inconsistent fixed lag schedule".into()));
            };
            // A rounded tie can conceal an entire bolus. Build this fixed
            // timeline once, with exact comparisons and directed durations.
            return super::expansion::clock::compensated(
                info,
                occasion,
                errors,
                events,
                Some(delays),
            );
        }
        let EventList {
            steps,
            infusions,
            mut lag_clocks,
            mut fixed,
            mut moving,
            ..
        } = events;
        let schedule = finish_schedule(steps, infusions).map_err(|e| Invalid(e.to_string()))?;
        let first =
            validate_resolved_ode_schedule(&schedule.steps).map_err(|e| Invalid(e.to_string()))?;
        let mut boundaries = cov
            .ode_breakpoint_times()
            .map_err(|e| Invalid(e.to_string()))?;
        for clock in &mut lag_clocks {
            let r = clock.position.range();
            let t = r.lower();
            if t == r.upper() {
                clock.tied = fixed.iter().filter(|&&s| s == t).count() > 1
                    || boundaries.contains(&t)
                    || schedule.infusions.iter().any(|d| d.end() == t);
            }
        }
        if !moving.is_empty() {
            // No moving bolus may cross a sample, dose, infusion boundary
            // or covariate knot anywhere in this closed box. Midpoints are
            // only sort keys. The range comparison is the actual guard.
            fixed.extend_from_slice(&boundaries);
            fixed.extend(schedule.infusions.iter().map(InfusionDose::end));
            fixed.sort_by(f64::total_cmp);
            moving.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut last = f64::NEG_INFINITY;
            for (time, instant) in &moving {
                let r = instant.range();
                let j = fixed.partition_point(|v| *v < r.lower());
                if last >= r.lower() || fixed.get(j).is_some_and(|v| *v <= r.upper()) {
                    return Err(Unresolved(format!(
                        "moving bolus may change event order near t={time}"
                    )));
                }
                last = r.upper();
            }
        }
        let clock = |time: f64| {
            moving
                .iter()
                .find(|(t, _)| *t == time)
                .map_or_else(|| A::value(time), |(_, a)| a.clone())
        };

        if info.analytical.is_some() {
            if schedule.infusions.iter().any(|d| d.input != 0) {
                return Err(Invalid(
                    "analytical infusion must use the first rate channel".into(),
                ));
            }
            // Analytical drivers refresh derived inputs only at events
            // and infusion boundaries, not at every covariate knot.
            boundaries.clear();
        }
        boundaries.extend(schedule.infusions.iter().map(InfusionDose::end));
        boundaries.sort_by(f64::total_cmp);
        boundaries.dedup();
        let settings = |time: f64, at_output: bool| -> Result<Settings> {
            let pieces = covariate_pieces(info, occasion, time)?;
            // The native driver supplies a closed interval for the
            // instantaneous output. The ODE uses each smooth open piece.
            let mut rates = vec![0.; info.route_len];
            for dose in &schedule.infusions {
                if time >= dose.time && (time < dose.end() || (at_output && time == dose.end())) {
                    rates[dose.input] += dose.rate();
                }
            }
            if rates.iter().any(|r| !r.is_finite()) {
                return Err(Invalid("non-finite rate".into()));
            }
            Ok(Settings {
                scalar_duration: None,
                time: clock(time),
                rates: rates.into_iter().map(I::point).collect(),
                covariates: pieces,
            })
        };
        let advance = |from: f64, to: f64| -> Result<Action> {
            let start = settings(from, false)?;
            if info.analytical.is_some() {
                if to - from < 1e-12 {
                    return Err(Invalid("ambiguous analytical breakpoint spacing".into()));
                }
                let mut end = settings(to, false)?;
                end.rates = start.rates;
                Ok(Action::Analytical(end, clock(from)))
            } else {
                Ok(Action::Advance(start, clock(to)))
            }
        };
        let mut initial = settings(if info.analytical.is_some() { 0. } else { first }, false)?;
        if info.analytical.is_some() {
            initial.time = A::zero();
        }
        initial.rates.fill(I::ZERO);
        let mut actions = Vec::new();
        let mut t = first;
        let mut cuts = boundaries.into_iter().peekable();
        for step in &schedule.steps {
            let next = step.time();
            while let Some(cut) = cuts.next_if(|&v| v <= next) {
                if cut > t {
                    actions.push(advance(t, cut)?);
                    t = cut;
                }
            }
            if next > t {
                actions.push(advance(t, next)?);
                t = next;
            }
            if let Some(action) =
                Action::at_step(info, *step, errors, |output| settings(t, output))?
            {
                actions.push(action);
            }
        }
        Ok(Self {
            initial,
            actions,
            lag_clocks,
        })
    }
}
