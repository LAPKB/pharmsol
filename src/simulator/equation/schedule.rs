//! Events after resolving output and input labels.
use crate::{data::event::SameTimeOrder, Observation, PharmsolError};

/// An infusion with its input resolved to a dense index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfusionDose {
    pub time: f64,
    pub duration: f64,
    pub amount: f64,
    pub input: usize,
}

impl InfusionDose {
    pub fn end(&self) -> f64 {
        self.time + self.duration
    }

    pub fn rate(&self) -> f64 {
        self.amount / self.duration
    }
}

/// One event of an occasion with its labels resolved, ready to simulate.
#[derive(Debug, Clone, Copy)]
pub enum Step<'a> {
    Bolus {
        time: f64,
        input: usize,
        amount: f64,
    },
    Infusion(InfusionDose),
    Observation {
        observation: &'a Observation,
        outeq: usize,
    },
}

impl Step<'_> {
    pub fn time(&self) -> f64 {
        match self {
            Step::Bolus { time, .. } => *time,
            Step::Infusion(infusion) => infusion.time,
            Step::Observation { observation, .. } => observation.time(),
        }
    }

    fn same_time_order(&self) -> SameTimeOrder {
        match self {
            Step::Observation { .. } => SameTimeOrder::Observation,
            Step::Bolus { .. } => SameTimeOrder::Bolus,
            Step::Infusion(_) => SameTimeOrder::Infusion,
        }
    }
}

/// The steps of one occasion, plus its infusions for rate lookups.
pub struct Schedule<'a> {
    pub steps: Vec<Step<'a>>,
    pub infusions: Vec<InfusionDose>,
}

/// Check resolved events and put observations before simultaneous doses.
pub fn finish_schedule<'a>(
    mut steps: Vec<Step<'a>>,
    infusions: Vec<InfusionDose>,
) -> Result<Schedule<'a>, PharmsolError> {
    for step in &steps {
        check_step(step)?;
    }
    // A signed zero is still a tie. Use the event priority before
    // applying any dose, regardless of the sign bit on the timestamp.
    steps.sort_by(|a, b| {
        a.time()
            .partial_cmp(&b.time())
            .expect("validated finite event times")
            .then(a.same_time_order().cmp(&b.same_time_order()))
    });
    Ok(Schedule { steps, infusions })
}

/// Reject a dose no family can simulate: a non-finite time or amount, or
/// an infusion without a positive, finite duration.
fn check_step(step: &Step) -> Result<(), PharmsolError> {
    let invalid = |detail: String| {
        Err(PharmsolError::OtherError(format!(
            "invalid event schedule: {detail}"
        )))
    };
    let time = step.time();
    if !time.is_finite() {
        return invalid(format!("event time {time:?} is not finite"));
    }
    match *step {
        Step::Bolus { amount, .. } if !amount.is_finite() => invalid(format!(
            "bolus at t = {time} has non-finite amount {amount:?}"
        )),
        Step::Infusion(infusion) if !infusion.amount.is_finite() => invalid(format!(
            "infusion at t = {time} has non-finite amount {:?}",
            infusion.amount
        )),
        Step::Infusion(infusion) if !(infusion.duration > 0.0 && infusion.duration.is_finite()) => {
            invalid(format!(
                "infusion at t = {time} must have a positive, finite duration, got {:?}",
                infusion.duration
            ))
        }
        Step::Infusion(infusion) => {
            let (amount, duration) = (infusion.amount, infusion.duration);
            let rate = infusion.rate();
            let end = infusion.end();
            if !rate.is_finite() || (amount != 0.0 && rate == 0.0) {
                invalid(format!(
                    "infusion at t = {time} with amount {amount:?} and duration {duration:?} has an unrepresentable rate {rate:?}"
                ))
            } else if !end.is_finite() || end <= time {
                invalid(format!(
                    "infusion at t = {time} with duration {duration:?} has an end time {end:?} that is not finite or not after its start"
                ))
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}
