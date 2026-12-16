//! Closed cells for a common directly parameterized delay.
//!
//! A dose clock is b + d and a sample clock is t. Each pairwise difference
//! is affine in d, so weak order at both endpoints proves weak order on the
//! whole slab. If a dose is ordered first up to a sample at the upper face,
//! the readout must be invariant to its jump. The two event orders then give
//! identical scores and identical subsequent states at the true tie. This is
//! a value statement. Gradients from adjacent cells may differ at that face.
use super::super::super::{compiler::Op, Plan, RegionalModel};
use super::{
    covariate_pieces, finish_schedule, priority, validate_resolved_ode_schedule, Action,
    CertifiedDuration, Equations, EventList, FrozenAssays, Invalid, Lag, Occasion, Ordering,
    Result, Settings, Step, Time, Timeline, Unresolved, A, I,
};
use pharmsol_dsl::RouteKind;

/// This deliberately excludes simultaneous changes to coefficients, infusion
/// rates, or prehistory. They require their own commutation proof.
fn coordinate(eq: &Equations, events: &EventList<'_>, occasion: &Occasion) -> Option<usize> {
    let Lag::Dynamic(code) = &eq.lag else {
        return None;
    };
    if !events.infusions.is_empty() || eq.info.analytical.is_some() {
        return None;
    }
    for label in &eq.info.covariates {
        let c = occasion.covariates().get_covariate(&label.name)?;
        let obs = c.observations();
        let (_, first) = *obs.first()?;
        if obs.iter().any(|&(_, x)| x != first) {
            return None;
        }
    }
    for prog in std::iter::once(&eq.init).chain(eq.bioavailability.iter()) {
        if prog.ops.iter().any(|op| {
            matches!(
                op,
                Op::Time
                    | Op::State(_)
                    | Op::Rate(_)
                    | Op::Select(..)
                    | Op::Compare(..)
                    | Op::Integral(..)
            )
        }) {
            return None;
        }
    }
    let mut index = None;
    for c in &events.lag_clocks {
        let Op::Parameter(j) = code.ops[code.results[c.input]] else {
            return None;
        };
        if index.is_some_and(|k| k != j) {
            return None;
        }
        index = Some(j);
    }
    index
}

impl RegionalModel {
    /// Suggest sorted interior split coordinates for a direct, shared bolus lag.
    ///
    /// These are hints, not certificates. Both closed children must still be
    /// checked by [Self::ode_patch]. An unrepresentable transition is bracketed
    /// by its adjacent floats, leaving the intervening closed sliver to check.
    /// Unsupported schedules can return no hints. No branch is discarded.
    pub fn ode_breaks(&self, domain: &[(f64, f64)]) -> Result<Vec<(usize, f64)>> {
        super::super::validate(domain, self.parameters().len())?;
        let eq = &self.equations;
        let affine = domain
            .iter()
            .enumerate()
            .map(|(i, &(l, h))| A::coordinate(l, h, i))
            .collect::<Vec<_>>();
        let mut cuts = Vec::new();
        for (_, plans) in &self.subjects {
            for plan in plans {
                let Plan::Moving(occ) = plan else { continue };
                let events = match EventList::resolve(&eq.info, &eq.lag, &affine, occ) {
                    Ok(events) => events,
                    Err(Unresolved(_)) => continue,
                    Err(e) => return Err(e),
                };
                let Some(j) = coordinate(eq, &events, occ) else {
                    continue;
                };
                let (l, h) = domain[j];
                for step in &events.steps {
                    let Step::Observation { .. } = step else {
                        continue;
                    };
                    for c in &events.lag_clocks {
                        let cut = Time::sum(step.time(), -c.source.time.a.lower())?;
                        if Time::fixed(l) < cut && cut < Time::fixed(h) {
                            let b = cut.interval()?;
                            for x in [b.lower(), b.upper()] {
                                if l < x && x < h {
                                    cuts.push((j, x));
                                }
                            }
                        }
                    }
                }
            }
        }
        cuts.sort_by(|(i, x), (j, y)| i.cmp(j).then_with(|| x.total_cmp(y)));
        cuts.dedup();
        Ok(cuts)
    }
}

struct Event<'a> {
    step: Step<'a>,
    position: A,
    line: (f64, bool),
    lo: Time,
    hi: Time,
}

fn jump_invisible(eq: &Equations, input: usize) -> bool {
    let Some(route) = eq
        .info
        .routes
        .iter()
        .find(|r| r.index == input && r.kind != Some(RouteKind::Infusion))
    else {
        return false;
    };
    // Check *all* live outputs, since the compiled program evaluates them
    // together. A derived read of the affected state counts as a dependency.
    !eq.outputs
        .ops
        .iter()
        .any(|op| matches!(op,Op::State(j) if *j == route.destination_offset))
}

/// Return None unless the actual closed parameter slab is covered by this
/// order. The caller preserves the original unresolved result in that case.
pub(super) fn timeline(
    eq: &Equations,
    params: &[A],
    occ: &Occasion,
    errors: &FrozenAssays,
    bounds: &[(f64, f64)],
) -> Result<Option<Timeline>> {
    let events = EventList::resolve(&eq.info, &eq.lag, params, occ)?;
    let Some(j) = coordinate(eq, &events, occ) else {
        return Ok(None);
    };
    let (lo, hi) = bounds[j];
    if lo >= hi {
        return Ok(None);
    }
    let native = finish_schedule(events.steps.clone(), events.infusions)
        .map_err(|e| Invalid(e.to_string()))?;
    validate_resolved_ode_schedule(&native.steps).map_err(|e| Invalid(e.to_string()))?;
    let mut ordered = Vec::with_capacity(events.steps.len());
    let mut clocks = events.lag_clocks.iter();
    for step in events.steps {
        let event = match step {
            Step::Bolus { input, .. } => {
                let c = clocks
                    .next()
                    .ok_or_else(|| Invalid("missing direct clock".into()))?;
                let t = c.source.time.a.lower();
                if c.position.b.is_empty()
                    || c.input != input
                    || c.source.time.a.upper() != t
                    || c.position.range().lower() == c.position.range().upper()
                {
                    return Ok(None);
                }
                // Distinct original clocks must not alias in the affine
                // identifier used to retrieve the time jet.
                if events.lag_clocks.iter().any(|p| {
                    p.source.time.a != c.source.time.a
                        && p.position.a == c.position.a
                        && p.position.b == c.position.b
                }) {
                    return Ok(None);
                }
                Event {
                    step,
                    position: c.position.clone(),
                    line: (t, true),
                    lo: Time::sum(t, lo)?,
                    hi: Time::sum(t, hi)?,
                }
            }
            Step::Observation { .. } => {
                let t = step.time();
                Event {
                    step,
                    position: A::value(t),
                    line: (t, false),
                    lo: Time::fixed(t),
                    hi: Time::fixed(t),
                }
            }
            Step::Infusion(_) => return Ok(None),
        };
        ordered.push(event);
    }
    if clocks.next().is_some() {
        return Err(Invalid("extra direct clock".into()));
    }
    ordered.sort_by(|x, y| {
        x.lo.partial_cmp(&y.lo)
            .expect("finite clocks")
            .then_with(|| x.hi.partial_cmp(&y.hi).expect("finite clocks"))
            .then_with(|| priority(x.step).cmp(&priority(y.step)))
    });
    if ordered.windows(2).any(|p| p[0].hi > p[1].hi) {
        // A genuine interior crossing requires a split. No midpoint choice.
        return Ok(None);
    }
    for (i, event) in ordered.iter().enumerate() {
        let Step::Bolus { input, .. } = event.step else {
            continue;
        };
        if ordered[i + 1..]
            .iter()
            .take_while(|y| y.hi == event.hi)
            .any(|y| matches!(y.step, Step::Observation { .. }))
            && !jump_invisible(eq, input)
        {
            // Observation-first is mandatory at a true tie. The left limit
            // would score a different state, so this extension is unsafe.
            return Ok(None);
        }
    }

    let Some(mut current) = ordered.first() else {
        return Ok(None);
    };
    let pieces = covariate_pieces(&eq.info, occ, current.lo.interval()?.lower())?;
    if pieces.iter().any(|(_, slope)| *slope != I::ZERO) {
        return Ok(None);
    }
    let settings = |e: &Event<'_>| Settings {
        time: e.position.clone(),
        scalar_duration: None,
        rates: vec![I::ZERO; eq.info.route_len],
        covariates: pieces.clone(),
    };
    let initial = settings(current);
    let mut actions = Vec::new();
    for next in &ordered {
        match (
            current.lo.partial_cmp(&next.lo),
            current.hi.partial_cmp(&next.hi),
        ) {
            (Some(Ordering::Equal), Some(Ordering::Equal)) => (),
            (Some(Ordering::Less | Ordering::Equal), Some(Ordering::Less | Ordering::Equal)) => {
                let mut start = settings(current);
                start.scalar_duration = Some(CertifiedDuration::Ordered {
                    index: j,
                    start: current.line,
                    end: next.line,
                });
                actions.push(Action::Advance(start, next.position.clone()));
            }
            _ => return Ok(None),
        }
        if let Some(action) = Action::at_step(&eq.info, next.step, errors, |_| Ok(settings(next)))?
        {
            actions.push(action);
        }
        current = next;
    }
    Ok(Some(Timeline {
        initial,
        actions,
        lag_clocks: events.lag_clocks,
    }))
}
