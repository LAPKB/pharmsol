//! Event-to-event integration on top of diffsol.
//!
//! [`advance_solver_to_event`] moves a solver from the current event to the
//! next one while respecting infusion and covariate discontinuities and
//! keeping diffsol's local clock representable. Every ODE model, native or
//! compiled, goes through it.

use super::closure::PMProblem;
use super::*;
use crate::simulator::equation::model::Step;

fn checked_local_time(
    time_origin: f64,
    absolute_time: f64,
    context: &str,
) -> Result<f64, PharmsolError> {
    let local_time = absolute_time - time_origin;
    let round_trip = time_origin + local_time;
    if !time_origin.is_finite()
        || !absolute_time.is_finite()
        || !local_time.is_finite()
        || !round_trip.is_finite()
        || round_trip != absolute_time
    {
        return Err(PharmsolError::OtherError(format!(
            "{context}: absolute time {absolute_time:?} cannot be represented relative to origin {time_origin:?} (local = {local_time:?}, round trip = {round_trip:?})"
        )));
    }
    Ok(local_time)
}

/// Validate a resolved ODE schedule and return its absolute-time origin.
///
/// Validation happens after route resolution, lag, bioavailability, and event
/// reordering so the solver never has to interpret an invalid schedule. The
/// solver starts at local `t = 0` at the first resolved event. Schedule
/// validation is absolute-time validation; a later time may need a coordinate
/// shift before it is passed to diffsol.
pub(crate) fn validate_resolved_ode_schedule(steps: &[Step]) -> Result<f64, PharmsolError> {
    let first_event_time = steps.first().map(Step::time).unwrap_or(0.0);
    if !first_event_time.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "invalid event schedule: first resolved event time {first_event_time:?} is not finite"
        )));
    }
    let time_origin = first_event_time;

    let mut required_times = Vec::with_capacity(steps.len() * 2);
    let mut previous_event_time = None;

    for (index, step) in steps.iter().enumerate() {
        let time = step.time();
        if !time.is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "invalid event schedule: resolved event {index} has non-finite time {time:?}"
            )));
        }
        if let Some(previous) = previous_event_time {
            if time < previous {
                return Err(PharmsolError::OtherError(format!(
                    "invalid event schedule: resolved event times are not nondecreasing; event {index} at t = {time:.16e} follows t = {previous:.16e}"
                )));
            }
            let gap = time - previous;
            if !gap.is_finite() || (time > previous && gap <= 0.0) {
                return Err(PharmsolError::OtherError(format!(
                    "invalid event schedule: gap from t = {previous:.16e} to t = {time:.16e} is not representable"
                )));
            }
        }
        previous_event_time = Some(time);
        required_times.push(time);

        match step {
            Step::Bolus { amount, .. } => {
                if !amount.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: bolus at t = {time:.16e} has non-finite amount {amount:?}"
                    )));
                }
            }
            Step::Infusion(infusion) => {
                let amount = infusion.amount;
                if !amount.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion at t = {time:.16e} has non-finite amount {amount:?}"
                    )));
                }

                let duration = infusion.duration;
                if !duration.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion at t = {time:.16e} has non-finite duration {duration:?}"
                    )));
                }
                if duration <= 0.0 {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion at t = {time:.16e} must have positive duration, got {duration:.16e}"
                    )));
                }
                let rate = amount / duration;
                if !rate.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion at t = {time:.16e} has non-finite rate from amount {amount:.16e} and duration {duration:.16e}"
                    )));
                }
                if amount != 0.0 && rate == 0.0 {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion at t = {time:.16e} with amount {amount:.16e} and duration {duration:.16e} has a zero rate, which would silently lose nonzero infusion material"
                    )));
                }
                let endpoint = time + duration;
                if !endpoint.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion endpoint {time:.16e} + {duration:.16e} is not finite"
                    )));
                }
                let endpoint_gap = endpoint - time;
                if !endpoint_gap.is_finite() || endpoint_gap <= 0.0 {
                    return Err(PharmsolError::OtherError(format!(
                        "invalid event schedule: infusion endpoint {endpoint:.16e} is not representably after start t = {time:.16e}"
                    )));
                }
                required_times.push(endpoint);
            }
            Step::Observation { .. } => {}
        }
    }

    let mut previous_time: Option<f64> = None;
    required_times.sort_by(f64::total_cmp);
    for time in required_times {
        if let Some(previous_time) = previous_time.filter(|previous_time| time > *previous_time) {
            let gap = time - previous_time;
            if !gap.is_finite() || gap <= 0.0 {
                return Err(PharmsolError::OtherError(format!(
                    "invalid event schedule: required positive gap from t = {previous_time:.16e} to t = {time:.16e} is not representable"
                )));
            }
        }
        previous_time = Some(time);
    }

    Ok(time_origin)
}

/// Restart the solver after a state or RHS discontinuity.
///
/// The multi-step history and the internal Jacobian were built for the
/// pre-discontinuity state/RHS, so the first step into the new segment must not reuse
/// them as-is:
/// - `set_state` forces diffsol to recompute its BDF coefficients and
///   reinitialize the internal Jacobian for the current state;
/// - the stored derivative is refreshed against the post-boundary
///   (right-continuous) RHS so a first-order restart predicts with the new
///   dynamics instead of the pre-boundary ones;
/// - `state_mut` marks the state as modified so the next step restarts the
///   multi-step method at first order.
///
/// Every [`ODE`] model, native or compiled, goes through this, so all of them
/// apply the same discontinuity semantics.
pub(crate) fn reinitialize_at_boundary<'a, F, S>(solver: &mut S, dy_scratch: &mut V)
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let state = solver.state_clone();
    solver.set_state(state);

    let t = solver.state().t;
    {
        let y = solver.state().y;
        solver
            .problem()
            .eqn
            .refresh_state_derivative(t, y, dy_scratch);
    }
    solver.state_mut().dy.copy_from(dy_scratch);
}

/// When [`estimate_first_step`] replaces the solver's step size.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum StepEstimate {
    /// Keep the configured `h0` and the carried step (SDIRK, tests).
    #[default]
    Never,
    /// Only for the first segment (TSIT45): a restart keeps the method's
    /// order, and the carried step is a better guess than an estimate.
    AtStart,
    /// For the first segment and after every restart (BDF). A restart drops
    /// BDF to first order, for which the step carried from a higher order is
    /// far too long: diffsol would halve it, refactorizing each time, until
    /// the error test passes.
    AtRestarts,
}

/// How the solver enters the next segment.
#[derive(Default)]
pub(crate) struct Restart {
    /// The previous event changed the state, or the previous stop was a
    /// discontinuity: restart the solver before the first step. Deferred until
    /// `set_stop_time` succeeds, so a stop that is already reached does not
    /// trigger a restart for a zero-length segment.
    pub(crate) pending: bool,
    started: bool,
    estimate: StepEstimate,
}

impl Restart {
    pub(crate) fn new(estimate: StepEstimate) -> Self {
        Self {
            pending: false,
            started: false,
            estimate,
        }
    }

    /// Order to estimate the next segment's first step for, if it needs one.
    fn estimate_order(&self, solver_order: usize) -> Option<usize> {
        match self.estimate {
            StepEstimate::AtStart if !self.started => Some(solver_order),
            StepEstimate::AtRestarts if !self.started || self.pending => Some(1),
            _ => None,
        }
    }
}

/// Local error, in units of the tolerance, aimed for by the first step.
const FIRST_STEP_ERROR: f64 = 0.5;
/// Error constant of diffsol's first-order BDF: the local error of a step is
/// `0.315 h^2 |y''|`.
const FIRST_ORDER_ERROR_CONSTANT: f64 = 0.315;
/// Size of the finite-difference probe for `y''`, relative to the state.
const PROBE_FRACTION: f64 = 1e-3;
/// Longest first step an estimate may set, as a fraction of the segment: the
/// curvature at its start says nothing about a change far into it.
const MAX_FIRST_STEP_FRACTION: f64 = 0.1;

/// Estimate the first step after a start or restart from the curvature of the
/// solution, `y'' ~= (f(y + d f, t + d) - f(y, t)) / d` (Hairer, Norsett and
/// Wanner, Solving Ordinary Differential Equations I, II.4), for one RHS call.
///
/// Returns `None` when the state is at rest or the estimate is not finite; the
/// solver then keeps its current step. Error control still checks the step.
fn estimate_first_step<'a, F, S>(
    solver: &S,
    order: usize,
    gap: f64,
    rtol: f64,
    atol: f64,
    probe_dy: &mut V,
) -> Option<f64>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let state = solver.state();
    let y = state.y.batch_as_slice(0);
    let dy = state.dy.batch_as_slice(0);
    // The weighted RMS norm of the solver's error test.
    let norm = |value: &dyn Fn(usize) -> f64| {
        let sum: f64 = (0..y.len())
            .map(|i| (value(i) / (rtol * y[i].abs() + atol)).powi(2))
            .sum();
        (sum / y.len() as f64).sqrt()
    };

    let slope = norm(&|i| dy[i]);
    let probe = (PROBE_FRACTION * norm(&|i| y[i]).max(1.0) / slope).min(0.5 * gap);
    if !(slope.is_finite() && probe > 0.0) {
        return None;
    }
    let mut probe_y = state.y.clone();
    probe_y.axpy(probe, state.dy, 1.0);
    solver
        .problem()
        .eqn
        .refresh_state_derivative(state.t + probe, &probe_y, probe_dy);
    let probe_dy = probe_dy.batch_as_slice(0);
    let curvature = norm(&|i| probe_dy[i] - dy[i]) / probe;

    let step = if order == 1 {
        (FIRST_STEP_ERROR / (FIRST_ORDER_ERROR_CONSTANT * curvature)).sqrt()
    } else {
        (FIRST_STEP_ERROR / slope.max(curvature)).powf(1.0 / (order as f64 + 1.0))
    };
    let longest = state.h.abs().max(MAX_FIRST_STEP_FRACTION * gap).min(gap);
    // Long enough to advance the clock.
    let shortest = MINIMUM_TIMESTEP_HEADROOM * f64::EPSILON * state.t.abs().max(1.0);
    (step.is_finite() && step > 0.0).then(|| step.max(shortest).min(longest))
}

/// Keep an exact-stop alignment step from poisoning the next segment. This
/// changes only the next-step proposal after the current segment succeeded;
/// the accepted state and time remain unchanged.
fn restore_timestep_after_successful_stop<'a, F, S>(solver: &mut S)
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let minimum_timestep = *solver.config().as_base_ref().minimum_timestep;
    let restart_timestep = MINIMUM_TIMESTEP_HEADROOM * minimum_timestep;
    let step = solver.state().h;
    if minimum_timestep > 0.0 && step.abs() < restart_timestep {
        *solver.state_mut().h = restart_timestep.copysign(step);
    }
}

/// Shift diffsol's independent variable without changing the accepted state
/// or either absolute endpoint. The selected origin and both local times must
/// round-trip exactly; this helper never approximates model time. It also
/// discards solver history/Jacobian assumptions and refreshes the RHS at the
/// accepted absolute state.
fn shift_solver_coordinate<'a, F, S>(
    solver: &mut S,
    new_origin: f64,
    target_time: f64,
    dy_scratch: &mut V,
) -> Result<(), PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let state_time = solver.state().t;
    let old_origin = solver.problem().eqn.time_origin();
    let current_time = old_origin + state_time;
    if !state_time.is_finite()
        || !old_origin.is_finite()
        || !current_time.is_finite()
        || !target_time.is_finite()
    {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver coordinate shift requires finite times: origin = {old_origin:?}, local state = {state_time:?}, current = {current_time:?}, target = {target_time:?}"
        )));
    }
    if target_time <= current_time {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver cannot shift to a non-positive residual interval from t = {current_time:.16e} to t = {target_time:.16e}"
        )));
    }

    let new_state_time = checked_local_time(
        new_origin,
        current_time,
        "ODE solver coordinate-shift current conversion",
    )?;
    let new_target_time = checked_local_time(
        new_origin,
        target_time,
        "ODE solver coordinate-shift target conversion",
    )?;
    let remaining = new_target_time - new_state_time;
    if !remaining.is_finite() || remaining <= 0.0 {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver coordinate shift cannot preserve the positive interval from absolute t = {current_time:.16e} to t = {target_time:.16e} with origin {new_origin:.16e} (local state = {new_state_time:?}, local target = {new_target_time:?})"
        )));
    }

    let current_step = solver.state().h.abs();
    if !current_step.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver coordinate shift cannot retain a non-finite accepted step at absolute t = {current_time:.16e}: h = {:?}",
            solver.state().h
        )));
    }
    let bounded_step = if current_step == 0.0 {
        remaining
    } else {
        current_step.min(remaining)
    };

    solver.problem().eqn.rebase_time_origin(new_origin);
    {
        let state = solver.state_mut();
        *state.t = new_state_time;
        *state.h = bounded_step;
    }
    let state = solver.state_clone();
    solver.set_state(state);

    let y = solver.state().y;
    solver
        .problem()
        .eqn
        .refresh_state_derivative(new_state_time, y, dy_scratch);
    solver.state_mut().dy.copy_from(dy_scratch);
    Ok(())
}

/// Pick a deterministic origin that represents the accepted absolute state
/// and the next absolute stop exactly. Zero is preferred because every finite
/// f64 absolute time round-trips relative to it; the accepted current time is
/// the deterministic fallback and is accepted only when both conversions and
/// the positive local gap are exact.
fn coordinate_shift_origin(current_time: f64, target_time: f64) -> Result<f64, PharmsolError> {
    if !current_time.is_finite() || !target_time.is_finite() || target_time <= current_time {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver cannot choose a coordinate origin for current t = {current_time:?} and target t = {target_time:?}; expected finite target after current time"
        )));
    }

    for new_origin in [0.0, current_time] {
        let Ok(local_current) = checked_local_time(
            new_origin,
            current_time,
            "ODE solver coordinate-shift current conversion",
        ) else {
            continue;
        };
        let Ok(local_target) = checked_local_time(
            new_origin,
            target_time,
            "ODE solver coordinate-shift target conversion",
        ) else {
            continue;
        };
        let local_gap = local_target - local_current;
        if local_gap.is_finite() && local_gap > 0.0 {
            return Ok(new_origin);
        }
    }

    Err(PharmsolError::OtherError(format!(
        "ODE solver cannot preserve exact absolute coordinates for current t = {current_time:.16e} and target t = {target_time:.16e}; tried deterministic origins 0 and the current absolute time, but no finite positive local interval round-tripped exactly. No model-time approximation was attempted"
    )))
}

/// Ensure the accepted current state and an absolute stop can both be passed
/// to diffsol under the active origin. A coordinate shift is performed once
/// when the active origin loses either round trip, and native callback errors
/// are drained immediately after the refresh.
fn ensure_solver_stop_coordinates<'a, F, S, H>(
    solver: &mut S,
    absolute_stop_time: f64,
    dy_scratch: &mut V,
    after_step: &mut H,
) -> Result<f64, PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
    H: FnMut() -> Result<(), PharmsolError>,
{
    let state_time = solver.state().t;
    let time_origin = solver.problem().eqn.time_origin();
    let current_time = time_origin + state_time;
    if !state_time.is_finite()
        || !time_origin.is_finite()
        || !current_time.is_finite()
        || !absolute_stop_time.is_finite()
    {
        return Err(PharmsolError::OtherError(format!(
            "ODE event coordinate normalization requires finite times: origin = {time_origin:?}, local state = {state_time:?}, current = {current_time:?}, target = {absolute_stop_time:?}"
        )));
    }
    if absolute_stop_time < current_time {
        return Err(stop_time_before_current_time(
            absolute_stop_time,
            current_time,
        ));
    }
    if absolute_stop_time == current_time {
        return checked_local_time(
            time_origin,
            absolute_stop_time,
            "ODE event equal-target conversion",
        );
    }

    let active_state_time = checked_local_time(
        time_origin,
        current_time,
        "ODE event current-state conversion",
    );
    let active_stop_time =
        checked_local_time(time_origin, absolute_stop_time, "ODE event stop conversion");
    if let (Ok(active_state_time), Ok(active_stop_time)) = (active_state_time, active_stop_time) {
        let local_gap = active_stop_time - active_state_time;
        if active_state_time == state_time && local_gap.is_finite() && local_gap > 0.0 {
            return Ok(active_stop_time);
        }
    }

    let new_origin = coordinate_shift_origin(current_time, absolute_stop_time)?;
    shift_solver_coordinate::<F, S>(solver, new_origin, absolute_stop_time, dy_scratch)?;
    after_step()?;

    let shifted_stop_time = checked_local_time(
        solver.problem().eqn.time_origin(),
        absolute_stop_time,
        "ODE event shifted stop conversion",
    )?;
    let shifted_state_time = solver.state().t;
    let shifted_gap = shifted_stop_time - shifted_state_time;
    if !shifted_gap.is_finite() || shifted_gap <= 0.0 {
        return Err(PharmsolError::OtherError(format!(
            "ODE event coordinate shift did not preserve a positive local interval: current absolute t = {current_time:.16e}, target = {absolute_stop_time:.16e}, local state = {shifted_state_time:?}, local target = {shifted_stop_time:?}"
        )));
    }
    Ok(shifted_stop_time)
}

/// Rebase a close accepted stop at its absolute current time. Unlike the
/// general coordinate normalization, this intentionally sets local state time
/// to zero and permits one residual integration attempt.
fn rebase_solver_time<'a, F, S>(
    solver: &mut S,
    absolute_time: f64,
    target_time: f64,
    dy_scratch: &mut V,
) -> Result<(), PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    shift_solver_coordinate::<F, S>(solver, absolute_time, target_time, dy_scratch)
}

/// Largest fraction of a segment that diffsol's stop snapping may relabel
/// before the segment is first moved to a local time origin at its start.
const MAX_STOP_SNAP_FRACTION_OF_SEGMENT: f64 = 1e-9;

/// Whether diffsol's stop tolerance from `state_time` with step `step` is
/// large enough, against the gap to `stop_time`, to skip material dynamics.
///
/// diffsol's `handle_tstop` (BDF and Runge-Kutta) treats a stop within
/// `100 ε (|t| + |h|)` of the state time as reached. Since diffsol 0.19 it
/// then snaps the state time onto the stop, both in `set_stop_time` and after
/// an accepted step, without integrating the difference. In local time far
/// from the origin this tolerance can be a large part of a short segment: a
/// whole ULP-short infusion could be skipped, or part of a microsecond-long
/// infusion lost.
///
/// When the tolerance exceeds [`MAX_STOP_SNAP_FRACTION_OF_SEGMENT`] of the
/// gap, which happens when `|t| + |h|` is more than about 45,000 times the
/// gap, the caller treats the stop as `StopTimeAtCurrentTime`, leaving the
/// state untouched, so the segment is rebased and integrated from local
/// `t = 0`. The rebase also leaves `h <= gap`, so for the rest of the segment
/// the tolerance stays within `100 ε` times a few gap lengths (the last step
/// may grow before the final check), far below that fraction.
///
/// The comparison is strict so that a subnormal gap, for which both sides
/// underflow to zero after the rebase, does not fire a second time.
fn stop_snap_could_skip_dynamics(state_time: f64, step: f64, stop_time: f64) -> bool {
    let troundoff = 100.0 * f64::EPSILON * (state_time.abs() + step.abs());
    troundoff > MAX_STOP_SNAP_FRACTION_OF_SEGMENT * (stop_time - state_time).abs()
}

fn ensure_no_material_infusion_is_skipped<'a, F, S>(
    solver: &S,
    start_time: f64,
    stop_time: f64,
    rtol: f64,
    atol: f64,
) -> Result<(), PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let skipped_infusion = solver
        .problem()
        .eqn
        .infusion_amount_between(start_time, stop_time);
    if !skipped_infusion.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver cannot safely resolve the infusion boundary from t = {start_time:.16e} to t = {stop_time:.16e}: the scheduled infusion amount is non-finite. Check infusion amounts, durations, and time units"
        )));
    }
    let state_scale = solver
        .state()
        .y
        .batch_as_slice(0)
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    let material_tolerance = atol.abs() + rtol.abs() * state_scale;
    if skipped_infusion > material_tolerance {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver cannot safely resolve the infusion boundary from t = \
             {start_time:.16e} to t = {stop_time:.16e}: advancing without another solver \
             step would skip infusion amount {skipped_infusion:.6e}, above tolerance \
             {material_tolerance:.6e}. No dose was skipped. Check the infusion duration, \
             rate, and model time units"
        )));
    }
    Ok(())
}

fn stop_time_before_current_time(stop_time: f64, state_time: f64) -> PharmsolError {
    PharmsolError::from_solver_error(
        diffsol::error::DiffsolError::OdeSolverError(OdeSolverError::StopTimeBeforeCurrentTime {
            stop_time,
            state_time,
        }),
        stop_time,
    )
}

fn solver_error_at_absolute_time<'a, F, S>(
    solver: &S,
    error: diffsol::error::DiffsolError,
    absolute_target_time: f64,
) -> PharmsolError
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    use diffsol::error::DiffsolError;

    let error = match error {
        DiffsolError::OdeSolverError(error) => {
            let error = match error {
                OdeSolverError::StopTimeBeforeCurrentTime {
                    stop_time,
                    state_time,
                } => OdeSolverError::StopTimeBeforeCurrentTime {
                    stop_time: solver.problem().eqn.absolute_time(stop_time),
                    state_time: solver.problem().eqn.absolute_time(state_time),
                },
                OdeSolverError::TooManyNonlinearSolverFailures { time, num_failures } => {
                    OdeSolverError::TooManyNonlinearSolverFailures {
                        time: solver.problem().eqn.absolute_time(time),
                        num_failures,
                    }
                }
                OdeSolverError::TooManyErrorTestFailures { time, num_failures } => {
                    OdeSolverError::TooManyErrorTestFailures {
                        time: solver.problem().eqn.absolute_time(time),
                        num_failures,
                    }
                }
                OdeSolverError::StepSizeTooSmall { time } => OdeSolverError::StepSizeTooSmall {
                    time: solver.problem().eqn.absolute_time(time),
                },
                OdeSolverError::TooManyTimesteps { time, num_steps } => {
                    OdeSolverError::TooManyTimesteps {
                        time: solver.problem().eqn.absolute_time(time),
                        num_steps,
                    }
                }
                other => other,
            };
            DiffsolError::OdeSolverError(error)
        }
        other => other,
    };
    PharmsolError::from_solver_error(error, absolute_target_time)
}

fn cannot_integrate_distinct_stop(
    start_time: f64,
    stop_time: f64,
    last_accepted_time: f64,
) -> PharmsolError {
    let interval = stop_time - start_time;
    PharmsolError::OtherError(format!(
        "ODE solver cannot integrate distinct stop from t = {start_time:.16e} to \
         t = {stop_time:.16e} (gap {interval:.6e}); the last accepted solver time was \
         t = {last_accepted_time:.16e}. No state dynamics were skipped. Check the event \
         schedule: use identical times only for truly simultaneous records; otherwise \
         rescale the model's time unit so this interval is numerically resolvable"
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReachedStop {
    Exact,
    Interpolated,
    Rebased,
}

/// Reconcile the accepted state after diffsol reports `TstopReached`.
///
/// Since diffsol 0.19, `handle_tstop` snaps the state time onto the stop
/// before reporting `TstopReached`, so the state arrives here at the stop
/// exactly and this returns [`ReachedStop::Exact`]. The relabel the snap hides
/// is kept below [`MAX_STOP_SNAP_FRACTION_OF_SEGMENT`] of the segment by
/// [`stop_snap_could_skip_dynamics`].
///
/// The other paths handle a state that still arrives short of or past the
/// stop, as diffsol 0.18 reported it. A state short of the stop must not be
/// relabeled: it is rebased once at its accepted absolute time so the
/// residual interval can be integrated. A state past the stop is
/// interpolated with diffsol's `state_mut_back` contract.
#[allow(clippy::too_many_arguments)]
fn normalize_reached_stop<'a, F, S>(
    solver: &mut S,
    stop_time: f64,
    absolute_stop_time: f64,
    segment_start_time: f64,
    allow_rebase: bool,
    dy_scratch: &mut V,
    rtol: f64,
    atol: f64,
) -> Result<ReachedStop, PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
{
    let state_time = solver.state().t;
    if !stop_time.is_finite() || !absolute_stop_time.is_finite() || !state_time.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver reached a stop with non-finite time coordinates: state = {state_time:?}, stop = {stop_time:?}, absolute stop = {absolute_stop_time:?}"
        )));
    }
    let absolute_state_time = solver.problem().eqn.absolute_time(state_time);
    if !absolute_state_time.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver reached a stop whose absolute state time is not finite: local state = {state_time:?}, absolute state = {absolute_state_time:?}"
        )));
    }
    // Absolute model time is authoritative. A local state that maps exactly to
    // the requested event through the time origin has no absolute residual,
    // and no dynamics, to integrate, even if the local times differ.
    if absolute_state_time == absolute_stop_time {
        return Ok(ReachedStop::Exact);
    }
    if absolute_state_time > absolute_stop_time {
        if let Err(error) = solver.state_mut_back(stop_time) {
            return Err(solver_error_at_absolute_time(
                solver,
                error,
                absolute_stop_time,
            ));
        }
        return Ok(ReachedStop::Interpolated);
    }

    let step = solver.state().h;
    if !step.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE solver reached a stop with a non-finite accepted step h = {step:?}"
        )));
    }
    let passed_stop =
        (step >= 0.0 && state_time > stop_time) || (step < 0.0 && state_time < stop_time);
    if passed_stop {
        if let Err(error) = solver.state_mut_back(stop_time) {
            return Err(solver_error_at_absolute_time(
                solver,
                error,
                absolute_stop_time,
            ));
        }
        return Ok(ReachedStop::Interpolated);
    }

    let residual = absolute_stop_time - absolute_state_time;
    if !residual.is_finite() || residual <= 0.0 {
        ensure_no_material_infusion_is_skipped(
            solver,
            absolute_state_time,
            absolute_stop_time,
            rtol,
            atol,
        )?;
        return Err(cannot_integrate_distinct_stop(
            segment_start_time,
            absolute_stop_time,
            absolute_state_time,
        ));
    }
    if !allow_rebase {
        ensure_no_material_infusion_is_skipped(
            solver,
            absolute_state_time,
            absolute_stop_time,
            rtol,
            atol,
        )?;
        return Err(cannot_integrate_distinct_stop(
            segment_start_time,
            absolute_stop_time,
            absolute_state_time,
        ));
    }

    rebase_solver_time(solver, absolute_state_time, absolute_stop_time, dy_scratch)?;
    Ok(ReachedStop::Rebased)
}

/// Advance the solver to `next_event_time`, stopping at every scheduled
/// integration boundary in between.
///
/// This is the single implementation of the event-to-event integration loop
/// for every [`ODE`] model: stop selection at integration boundaries,
/// left-continuity handling at covariate and infusion knots, exact restarts
/// for true RHS discontinuities, and safe normalization of stops that diffsol
/// has already reached.
///
/// `after_step` runs after every step; the driver uses it to surface
/// model-function errors raised inside the RHS callback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_solver_to_event<'a, F, S, H>(
    solver: &mut S,
    next_event_time: f64,
    integration_boundary_cursor: &mut usize,
    restart: &mut Restart,
    dy_scratch: &mut V,
    rtol: f64,
    atol: f64,
    after_step: &mut H,
) -> Result<(), PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
    H: FnMut() -> Result<(), PharmsolError>,
{
    let initial_state_time = solver.state().t;
    if !next_event_time.is_finite() || !initial_state_time.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE event advance requires finite target and solver state times: target = {next_event_time:?}, state = {initial_state_time:?}"
        )));
    }
    let initial_current_time = solver.problem().eqn.absolute_time(initial_state_time);
    if !initial_current_time.is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE event advance produced a non-finite absolute current time from solver state {initial_state_time:?}"
        )));
    }
    if next_event_time < initial_current_time {
        return Err(stop_time_before_current_time(
            next_event_time,
            initial_current_time,
        ));
    }
    if next_event_time == initial_current_time {
        return Ok(());
    }
    if !(next_event_time - initial_current_time).is_finite() {
        return Err(PharmsolError::OtherError(format!(
            "ODE event advance gap from t = {initial_current_time:.16e} to t = {next_event_time:.16e} is not representable"
        )));
    }

    loop {
        let state_time = solver.state().t;
        if !state_time.is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "ODE event advance encountered a non-finite solver state time {state_time:?}"
            )));
        }
        let current_time = solver.problem().eqn.absolute_time(state_time);
        if !current_time.is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "ODE event advance encountered a non-finite absolute current time from solver state {state_time:?}"
            )));
        }
        if next_event_time < current_time {
            return Err(stop_time_before_current_time(next_event_time, current_time));
        }
        if next_event_time == current_time {
            return Ok(());
        }
        if !(next_event_time - current_time).is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "ODE event advance gap from t = {current_time:.16e} to t = {next_event_time:.16e} is not representable"
            )));
        }

        let integration_boundary_times = solver.problem().eqn.integration_boundary_times();
        while *integration_boundary_cursor < integration_boundary_times.len()
            && integration_boundary_times[*integration_boundary_cursor] <= current_time
        {
            *integration_boundary_cursor += 1;
        }

        let (absolute_stop_time, is_integration_boundary) =
            match integration_boundary_times.get(*integration_boundary_cursor) {
                Some(&boundary_time) if boundary_time <= next_event_time => {
                    *integration_boundary_cursor += 1;
                    (boundary_time, true)
                }
                _ => (next_event_time, false),
            };
        let is_discontinuity_boundary = is_integration_boundary
            && solver
                .problem()
                .eqn
                .is_discontinuity_time(absolute_stop_time);
        if !absolute_stop_time.is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "ODE event advance selected a non-finite stop time {absolute_stop_time:?}"
            )));
        }
        if absolute_stop_time <= current_time {
            return Err(stop_time_before_current_time(
                absolute_stop_time,
                current_time,
            ));
        }
        if !(absolute_stop_time - current_time).is_finite() {
            return Err(PharmsolError::OtherError(format!(
                "ODE event segment gap from t = {current_time:.16e} to t = {absolute_stop_time:.16e} is not representable"
            )));
        }

        solver
            .problem()
            .eqn
            .set_left_continuity_time(if is_integration_boundary {
                Some(absolute_stop_time)
            } else {
                None
            });

        let segment_start_time = current_time;
        let configured_minimum_timestep = *solver.config().as_base_ref().minimum_timestep;
        let short_segment = absolute_stop_time - segment_start_time
            <= MINIMUM_TIMESTEP_HEADROOM * configured_minimum_timestep;
        if short_segment {
            *solver.config_mut().as_base_mut().minimum_timestep = 0.0;
        }

        let segment_result = (|| -> Result<(), PharmsolError> {
            let mut rebased = false;
            loop {
                let stop_time = ensure_solver_stop_coordinates::<F, S, H>(
                    solver,
                    absolute_stop_time,
                    dy_scratch,
                    after_step,
                )?;
                let state_time = solver.state().t;
                let local_gap = stop_time - state_time;
                if !stop_time.is_finite() || !state_time.is_finite() || !local_gap.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "ODE event coordinate conversion is not finite: current local t = {state_time:?}, absolute stop = {absolute_stop_time:?}, local stop = {stop_time:?}, gap = {local_gap:?}"
                    )));
                }
                let set_stop_result =
                    if stop_snap_could_skip_dynamics(state_time, solver.state().h, stop_time) {
                        Err(diffsol::error::DiffsolError::OdeSolverError(
                            OdeSolverError::StopTimeAtCurrentTime,
                        ))
                    } else {
                        solver.set_stop_time(stop_time)
                    };
                match set_stop_result {
                    Ok(()) => {
                        let estimate_order = restart.estimate_order(solver.order());
                        restart.started = true;
                        if restart.pending {
                            reinitialize_at_boundary(solver, dy_scratch);
                            after_step()?;
                            restart.pending = false;
                        }
                        if let Some(order) = estimate_order {
                            // Surface a model error parked before the probe,
                            // so that only the probe's own is dropped below.
                            after_step()?;
                            let gap = stop_time - solver.state().t;
                            let step =
                                estimate_first_step(solver, order, gap, rtol, atol, dy_scratch);
                            // The probe is not part of the solution: a model
                            // error it raises keeps the current step size.
                            if let (Ok(()), Some(step)) = (after_step(), step) {
                                *solver.state_mut().h = step;
                            }
                        }
                        integrate_to_stop(
                            solver,
                            stop_time,
                            absolute_stop_time,
                            segment_start_time,
                            is_discontinuity_boundary,
                            restart,
                            !rebased,
                            dy_scratch,
                            rtol,
                            atol,
                            after_step,
                        )?;
                        return Ok(());
                    }
                    Err(diffsol::error::DiffsolError::OdeSolverError(
                        OdeSolverError::StopTimeAtCurrentTime,
                    )) => {
                        let state_time = solver.state().t;
                        let absolute_state_time = solver.problem().eqn.absolute_time(state_time);
                        if !state_time.is_finite() || !absolute_state_time.is_finite() {
                            return Err(PharmsolError::OtherError(format!(
                                "ODE event advance encountered a non-finite state after set_stop_time: local = {state_time:?}, absolute = {absolute_state_time:?}"
                            )));
                        }
                        if absolute_state_time > absolute_stop_time {
                            return Err(stop_time_before_current_time(
                                absolute_stop_time,
                                absolute_state_time,
                            ));
                        }
                        if absolute_state_time == absolute_stop_time {
                            if is_discontinuity_boundary {
                                restart.pending = true;
                            }
                            return Ok(());
                        }
                        if rebased {
                            ensure_no_material_infusion_is_skipped(
                                solver,
                                absolute_state_time,
                                absolute_stop_time,
                                rtol,
                                atol,
                            )?;
                            return Err(cannot_integrate_distinct_stop(
                                segment_start_time,
                                absolute_stop_time,
                                absolute_state_time,
                            ));
                        }
                        rebase_solver_time(
                            solver,
                            absolute_state_time,
                            absolute_stop_time,
                            dy_scratch,
                        )?;
                        after_step()?;
                        restart.pending = false;
                        rebased = true;
                    }
                    Err(err) => {
                        after_step()?;
                        return Err(solver_error_at_absolute_time(
                            solver,
                            err,
                            absolute_stop_time,
                        ));
                    }
                }
            }
        })();

        if short_segment {
            *solver.config_mut().as_base_mut().minimum_timestep = configured_minimum_timestep;
        }
        // The marker armed above is segment-scoped; this is its only clear.
        solver.problem().eqn.set_left_continuity_time(None);
        if segment_result.is_ok() {
            restore_timestep_after_successful_stop(solver);
        }
        segment_result?;
    }
}

/// Step the solver until the stop set by `set_stop_time`.
///
/// Solver failures are returned directly. Retrying every nonlinear or linear
/// algebra failure can hide structural model errors and has no generally safe,
/// unit-independent restart step.
///
/// The left-continuity marker is owned by [`advance_solver_to_event`], which
/// clears it after every segment; no exit path here manages it.
#[allow(clippy::too_many_arguments)]
fn integrate_to_stop<'a, F, S, H>(
    solver: &mut S,
    stop_time: f64,
    absolute_stop_time: f64,
    segment_start_time: f64,
    is_discontinuity_boundary: bool,
    restart: &mut Restart,
    allow_close_rebase: bool,
    dy_scratch: &mut V,
    rtol: f64,
    atol: f64,
    after_step: &mut H,
) -> Result<(), PharmsolError>
where
    F: Fn(&V, &V, f64, &mut V, &V, &V, &Covariates) + 'a,
    S: OdeSolverMethod<'a, PMProblem<'a, F>>,
    H: FnMut() -> Result<(), PharmsolError>,
{
    loop {
        match solver.step() {
            Ok(OdeSolverStopReason::InternalTimestep) => {
                after_step()?;
            }
            Ok(OdeSolverStopReason::TstopReached) => {
                // Keep left-continuity active while reconciling the accepted
                // state. In particular, a residual close segment ending at a
                // covariate or infusion boundary must use the segment on the
                // left until the exact boundary is reached.
                after_step()?;
                let reached = normalize_reached_stop(
                    solver,
                    stop_time,
                    absolute_stop_time,
                    segment_start_time,
                    allow_close_rebase,
                    dy_scratch,
                    rtol,
                    atol,
                )?;

                match reached {
                    ReachedStop::Exact | ReachedStop::Interpolated => {
                        if matches!(reached, ReachedStop::Interpolated) {
                            restart.pending = true;
                        }
                        if is_discontinuity_boundary {
                            restart.pending = true;
                        }
                        return Ok(());
                    }
                    ReachedStop::Rebased => {
                        // `rebase_solver_time` refreshes the RHS and Jacobian;
                        // native callbacks may report an error during that
                        // refresh. Surface it before asking diffsol to accept
                        // another stop time.
                        let configured_minimum_timestep =
                            *solver.config().as_base_ref().minimum_timestep;
                        after_step()?;
                        *solver.config_mut().as_base_mut().minimum_timestep = 0.0;
                        let residual_result = (|| -> Result<(), PharmsolError> {
                            let residual_stop = ensure_solver_stop_coordinates::<F, S, H>(
                                solver,
                                absolute_stop_time,
                                dy_scratch,
                                after_step,
                            )?;
                            let residual_state = solver.state().t;
                            let residual_gap = residual_stop - residual_state;
                            if !residual_stop.is_finite()
                                || !residual_state.is_finite()
                                || !residual_gap.is_finite()
                                || residual_gap <= 0.0
                            {
                                let absolute_state_time =
                                    solver.problem().eqn.absolute_time(residual_state);
                                ensure_no_material_infusion_is_skipped(
                                    solver,
                                    absolute_state_time,
                                    absolute_stop_time,
                                    rtol,
                                    atol,
                                )?;
                                return Err(cannot_integrate_distinct_stop(
                                    segment_start_time,
                                    absolute_stop_time,
                                    absolute_state_time,
                                ));
                            }

                            match solver.set_stop_time(residual_stop) {
                                Ok(()) => integrate_to_stop(
                                    solver,
                                    residual_stop,
                                    absolute_stop_time,
                                    segment_start_time,
                                    is_discontinuity_boundary,
                                    restart,
                                    false,
                                    dy_scratch,
                                    rtol,
                                    atol,
                                    after_step,
                                ),
                                Err(diffsol::error::DiffsolError::OdeSolverError(
                                    OdeSolverError::StopTimeAtCurrentTime,
                                )) => {
                                    let absolute_state_time =
                                        solver.problem().eqn.absolute_time(solver.state().t);
                                    ensure_no_material_infusion_is_skipped(
                                        solver,
                                        absolute_state_time,
                                        absolute_stop_time,
                                        rtol,
                                        atol,
                                    )?;
                                    Err(cannot_integrate_distinct_stop(
                                        segment_start_time,
                                        absolute_stop_time,
                                        absolute_state_time,
                                    ))
                                }
                                Err(error) => {
                                    after_step()?;
                                    Err(solver_error_at_absolute_time(
                                        solver,
                                        error,
                                        absolute_stop_time,
                                    ))
                                }
                            }
                        })();
                        *solver.config_mut().as_base_mut().minimum_timestep =
                            configured_minimum_timestep;
                        residual_result?;
                        return Ok(());
                    }
                }
            }
            Ok(OdeSolverStopReason::RootFound(root_time, _)) => {
                after_step()?;
                let absolute_root_time = solver.problem().eqn.absolute_time(root_time);
                return Err(PharmsolError::OtherError(format!(
                    "solver stopped at an unexpected root at t = {:.4} \
                     (root finding is not configured)",
                    absolute_root_time
                )));
            }
            Err(diffsol::error::DiffsolError::OdeSolverError(
                OdeSolverError::StopTimeAtCurrentTime,
            )) => {
                after_step()?;
                let state_time = solver.state().t;
                let absolute_state_time = solver.problem().eqn.absolute_time(state_time);
                if !state_time.is_finite() || !absolute_state_time.is_finite() {
                    return Err(PharmsolError::OtherError(format!(
                        "ODE solver reached a stop with non-finite state time: local = {state_time:?}, absolute = {absolute_state_time:?}"
                    )));
                }
                if absolute_state_time > absolute_stop_time {
                    if let Err(error) = solver.state_mut_back(stop_time) {
                        return Err(solver_error_at_absolute_time(
                            solver,
                            error,
                            absolute_stop_time,
                        ));
                    }
                    restart.pending = true;
                    return Ok(());
                }
                if absolute_state_time < absolute_stop_time {
                    ensure_no_material_infusion_is_skipped(
                        solver,
                        absolute_state_time,
                        absolute_stop_time,
                        rtol,
                        atol,
                    )?;
                    return Err(cannot_integrate_distinct_stop(
                        segment_start_time,
                        absolute_stop_time,
                        absolute_state_time,
                    ));
                }
                if is_discontinuity_boundary {
                    restart.pending = true;
                }
                return Ok(());
            }
            Err(err) => {
                // A model-function error raised inside the RHS is the root
                // cause when present; surface it over the solver error.
                after_step()?;
                return Err(solver_error_at_absolute_time(
                    solver,
                    err,
                    absolute_stop_time,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulator::equation::model::InfusionDose;
    use crate::simulator::M;
    use crate::Covariates;

    fn infusion_step(amount: f64) -> Step<'static> {
        Step::Infusion(InfusionDose {
            time: 1.5,
            duration: 2.0,
            amount,
            input: 0,
        })
    }
    use diffsol::{NalgebraContext, OdeBuilder};

    type TestRhs = fn(&V, &V, f64, &mut V, &V, &V, &Covariates);

    fn unit_rhs(
        _x: &V,
        _p: &V,
        _t: f64,
        dx: &mut V,
        _bolus: &V,
        _rateiv: &V,
        _covariates: &Covariates,
    ) {
        dx[0] = 1.0;
    }

    macro_rules! build_test_problem {
        ($h0:expr) => {{
            let covariates = Covariates::default();
            OdeBuilder::<M>::new()
                .atol(vec![1e-4])
                .rtol(1e-4)
                .t0(0.0)
                .h0($h0)
                .p(Vec::<f64>::new())
                .build_from_eqn(
                    PMProblem::with_params_v(
                        unit_rhs as TestRhs,
                        1,
                        0,
                        V::zeros(0, NalgebraContext::new()),
                        &covariates,
                        &[],
                        V::zeros(1, NalgebraContext::new()),
                        0.0,
                    )
                    .expect("finite test ODE problem"),
                )
                .expect("test ODE builder should succeed")
        }};
    }

    #[test]
    fn stop_snap_check_fires_above_a_billionth_of_the_segment() {
        // At local t = 1e4, diffsol's tolerance 100 eps |t| is about 2.2e-10,
        // a billionth of a 0.22 h segment.
        assert!(stop_snap_could_skip_dynamics(1.0e4, 0.0, 1.0e4 + 0.2));
        assert!(!stop_snap_could_skip_dynamics(1.0e4, 0.0, 1.0e4 + 0.25));
        // A large step proposal counts too.
        assert!(stop_snap_could_skip_dynamics(0.0, 1.0e4, 0.2));
        // Stops already within the tolerance still fire.
        assert!(stop_snap_could_skip_dynamics(
            10.0,
            1e-3,
            10.0_f64.next_up()
        ));
        // After a rebase (local t = 0, h = gap) it never fires again, even
        // for a subnormal gap where both sides underflow to zero.
        assert!(!stop_snap_could_skip_dynamics(0.0, 3e-14, 3e-14));
        let subnormal = f64::from_bits(1);
        assert!(!stop_snap_could_skip_dynamics(0.0, subnormal, subnormal));
    }

    #[test]
    fn diffsol_step_cap_error_reports_absolute_time() {
        let covariates = Covariates::default();
        let mut problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    unit_rhs as TestRhs,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    100.0,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        problem.ode_options.max_number_timesteps = 3;
        let mut solver = problem
            .bdf::<NalgebraLU<f64>>()
            .expect("test BDF solver should build");

        let error = loop {
            if let Err(error) = solver.step() {
                break error;
            }
        };
        assert!(matches!(
            error,
            diffsol::error::DiffsolError::OdeSolverError(OdeSolverError::TooManyTimesteps {
                num_steps: 3,
                ..
            })
        ));
        let local_time = solver.state().t;
        assert!(local_time > 0.0 && local_time < 1.0);

        let message = solver_error_at_absolute_time(&solver, error, 150.0).to_string();
        assert!(message.contains("limit of 3 solver steps"), "{message}");
        assert!(
            message.contains(&format!("at t = {:.4}", 100.0 + local_time)),
            "{message}"
        );
    }

    #[test]
    fn rebase_does_not_reset_the_occasion_step_count() {
        // diffsol counts accepted steps from construction; pharmsol's
        // coordinate rebase goes through `set_state`, which must not reset
        // that count, or the per-occasion cap would restart at every rebase.
        let mut problem = build_test_problem!(1e-5);
        problem.ode_options.max_number_timesteps = 1;
        let mut solver = problem.tsit45().expect("test TSIT45 solver should build");
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());
        solver.step().expect("the first step is within the cap");
        let state_time = solver.state().t;
        rebase_solver_time(&mut solver, state_time, state_time + 1.0, &mut dy_scratch)
            .expect("the test rebase should succeed");
        assert_eq!(solver.state().t, 0.0);

        let error = solver
            .step()
            .expect_err("the rebase must not reset the count");
        assert!(matches!(
            error,
            diffsol::error::DiffsolError::OdeSolverError(OdeSolverError::TooManyTimesteps {
                num_steps: 1,
                ..
            })
        ));
    }

    #[test]
    fn occasion_step_count_carries_across_segments() {
        let mut problem = build_test_problem!(1.0);
        problem.ode_options.max_number_timesteps = 2;
        let mut solver = problem.tsit45().expect("test TSIT45 solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());
        let first_target = 1.0e-4_f64.next_down();

        advance_solver_to_event(
            &mut solver,
            first_target,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect("the first segment is within the cap");

        let current_time = solver.state().t;
        let next_target = current_time + solver.state().h;
        assert!(next_target > current_time);
        advance_solver_to_event(
            &mut solver,
            next_target,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect("the second segment is within the cap");

        let state_before_third = solver.state().t;
        let third_target = state_before_third + solver.state().h;
        assert!(third_target > state_before_third);
        let error = advance_solver_to_event(
            &mut solver,
            third_target,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect_err("the occasion step cap must block the next segment");
        let message = error.to_string();
        assert!(message.contains("limit of 2 solver steps"), "{message}");
        assert_eq!(solver.state().t, state_before_third);
    }

    #[test]
    fn step_cap_accepts_exact_completion_on_final_permitted_step() {
        let mut problem = build_test_problem!(1.0);
        problem.ode_options.max_number_timesteps = 1;
        let final_target = 1.0e-4_f64.next_down();
        let mut solver = problem.tsit45().expect("test TSIT45 solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());

        advance_solver_to_event(
            &mut solver,
            final_target,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect("a final permitted step that reaches the target is complete");
        assert_eq!(solver.state().t, final_target);
    }

    #[test]
    fn callback_error_precedes_set_stop_time_error() {
        let problem = build_test_problem!(1.0);
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        *solver.state_mut().h = -1.0;
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());

        let error = advance_solver_to_event(
            &mut solver,
            1.0,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Err(PharmsolError::OtherError("native callback error".into())),
        )
        .expect_err("callback failure must precede the set_stop_time error");
        assert!(error.to_string().contains("native callback error"));
    }

    #[test]
    fn callback_error_precedes_step_cap_error() {
        let mut problem = build_test_problem!(1.0);
        problem.ode_options.max_number_timesteps = 0;
        let mut solver = problem.tsit45().expect("test TSIT45 solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());

        let error = advance_solver_to_event(
            &mut solver,
            1.0,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Err(PharmsolError::OtherError("native callback error".into())),
        )
        .expect_err("callback failure must retain precedence");
        assert!(error.to_string().contains("native callback error"));
        // The cap refused the first step, so the callback error came from
        // the solver-error path, not from a successful step.
        assert_eq!(solver.state().t, 0.0);
    }

    #[test]
    fn resolved_schedule_rejects_positive_nonzero_infusion_rate_underflow() {
        let amount = f64::from_bits(1);
        let events = [infusion_step(amount)];
        let error = validate_resolved_ode_schedule(&events)
            .expect_err("positive nonzero infusion underflow must be rejected");
        let message = error.to_string();
        assert!(message.contains("t = 1.5000000000000000e0"));
        assert!(message.contains("amount"));
        assert!(message.contains("duration"));
        assert!(message.contains("silently lose nonzero infusion material"));
    }

    #[test]
    fn resolved_schedule_rejects_negative_nonzero_infusion_rate_underflow() {
        let amount = -f64::from_bits(1);
        let events = [infusion_step(amount)];
        let error = validate_resolved_ode_schedule(&events)
            .expect_err("negative nonzero infusion underflow must be rejected");
        let message = error.to_string();
        assert!(message.contains("t = 1.5000000000000000e0"));
        assert!(message.contains("amount"));
        assert!(message.contains("duration"));
        assert!(message.contains("silently lose nonzero infusion material"));
    }

    #[test]
    fn resolved_schedule_accepts_zero_amount_infusion_with_zero_rate() {
        let events = [infusion_step(0.0)];
        assert_eq!(
            validate_resolved_ode_schedule(&events).expect("zero amount is material-free"),
            1.5
        );
    }

    #[test]
    fn shared_advance_helper_rejects_backward_targets() {
        let covariates = Covariates::default();
        let problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    |_x, _p, _t, dx, _bolus, _rateiv, _cov| dx[0] = 0.0,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    0.0,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());
        let error = advance_solver_to_event(
            &mut solver,
            -1.0,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect_err("backward event target must be rejected");

        assert!(error.to_string().contains("before current time"));
        assert_eq!(solver.state().t, 0.0);

        let mut callback_called = false;
        advance_solver_to_event(
            &mut solver,
            0.0,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || {
                callback_called = true;
                Ok(())
            },
        )
        .expect("equal target should be a zero-length no-op");
        assert!(!callback_called);
        assert_eq!(solver.state().t, 0.0);
    }

    #[test]
    fn shared_advance_helper_normalizes_unrepresentable_local_targets() {
        let covariates = Covariates::default();
        let problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    |_x, _p, _t, dx, _bolus, _rateiv, _cov| dx[0] = 0.0,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    -192.0,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());
        advance_solver_to_event(
            &mut solver,
            0.35,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect("finite cancellation should be normalized before set_stop_time");

        let absolute_time = solver.problem().eqn.absolute_time(solver.state().t);
        assert_eq!(
            absolute_time,
            0.35,
            "origin = {}, local state = {}",
            solver.problem().eqn.time_origin(),
            solver.state().t
        );
    }

    #[test]
    fn normalize_reached_stop_does_not_relabel_local_time_equality() {
        let covariates = Covariates::default();
        let problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    |_x, _p, _t, dx, _bolus, _rateiv, _cov| dx[0] = 0.0,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    -1.0e16,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        *solver.state_mut().t = 1.0e16;
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());

        let reached = normalize_reached_stop(
            &mut solver,
            1.0e16,
            1.0,
            0.0,
            true,
            &mut dy_scratch,
            1e-4,
            1e-4,
        )
        .expect("mismatched local equality should use the checked rebase");

        assert_eq!(reached, ReachedStop::Rebased);
        assert_eq!(solver.problem().eqn.time_origin(), 0.0);
        assert_eq!(solver.state().t, 0.0);
    }

    #[test]
    fn normalize_reached_stop_accepts_exact_absolute_time_with_local_roundoff() {
        let origin = f64::from_bits(0x3ff8_4444_4444_439d);
        let local_state = f64::from_bits(0x3ff8_0000_0000_00b6);
        let local_stop = f64::from_bits(0x3ff8_0000_0000_00b7);
        let absolute_stop = f64::from_bits(0x4008_2222_2222_222a);
        assert_ne!(local_state, local_stop);
        assert_eq!(origin + local_state, absolute_stop);

        let covariates = Covariates::default();
        let problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    |_x, _p, _t, dx, _bolus, _rateiv, _cov| dx[0] = 0.0,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    origin,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        *solver.state_mut().t = local_state;
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());

        let reached = normalize_reached_stop(
            &mut solver,
            local_stop,
            absolute_stop,
            origin,
            true,
            &mut dy_scratch,
            1e-4,
            1e-4,
        )
        .expect("exact absolute time should not require a residual integration");

        assert_eq!(reached, ReachedStop::Exact);
        assert_eq!(solver.state().t, local_state);
        assert_eq!(
            solver.problem().eqn.absolute_time(local_state),
            absolute_stop
        );
    }

    #[test]
    fn rebase_callback_error_precedes_followup_solver_error() {
        let covariates = Covariates::default();
        let problem = OdeBuilder::<M>::new()
            .atol(vec![1e-4])
            .rtol(1e-4)
            .t0(0.0)
            .h0(1e-3)
            .p(Vec::<f64>::new())
            .build_from_eqn(
                PMProblem::with_params_v(
                    |_x, _p, _t, dx, _bolus, _rateiv, _cov| dx[0] = 0.0,
                    1,
                    0,
                    V::zeros(0, NalgebraContext::new()),
                    &covariates,
                    &[],
                    V::zeros(1, NalgebraContext::new()),
                    0.0,
                )
                .expect("finite test ODE problem"),
            )
            .expect("test ODE builder should succeed");
        let mut solver = problem
            .bdf::<diffsol::NalgebraLU<f64>>()
            .expect("test BDF solver should build");
        let mut integration_boundary_cursor = 0;
        let mut restart = Restart::default();
        let mut dy_scratch = V::zeros(1, NalgebraContext::new());
        let large_time = 1.0e6_f64;
        advance_solver_to_event(
            &mut solver,
            large_time,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || Ok(()),
        )
        .expect("the solver should reach the large event before the close target");

        let close_target = large_time.next_up();
        let error = advance_solver_to_event(
            &mut solver,
            close_target,
            &mut integration_boundary_cursor,
            &mut restart,
            &mut dy_scratch,
            1e-4,
            1e-4,
            &mut || {
                Err(PharmsolError::OtherError(
                    "callback error during rebase".into(),
                ))
            },
        )
        .expect_err("the callback error must be returned");

        assert!(error.to_string().contains("callback error during rebase"));
        assert_eq!(solver.problem().eqn.time_origin(), large_time);
        assert_eq!(solver.state().t, 0.0);
    }
}
