//! Directed signed convolution for a one-pulse cascade.
use super::{filters::Cascade, Action, Equations, Filter, Sample, Table, Timeline, I};
mod grid;
mod panel;
mod search;
mod witness;
pub(super) use search::profiled;
pub(crate) use search::Linked;
pub(crate) use witness::{Normal, Translations};

pub(super) fn jump(t: &Timeline, eq: &Equations, params: &[I]) -> Option<I> {
    for action in &t.actions {
        if let Action::Bolus { input, amount, .. } = action {
            let avail = if let Some(b) = &eq.bioavailability {
                Table::new(b, params, &t.initial.covariates).constant(*input)?
            } else {
                I::ONE
            };
            let v = avail * I::point(*amount);
            return (v.is_valid() && v.lower() > 0.).then_some(v);
        }
    }
    None
}

pub(super) fn cost(
    samples: &[Sample],
    start: f64,
    filter: Filter,
    c: Cascade,
    poles: &[I],
    jump: I,
    splits: usize,
) -> Option<f64> {
    search::cost(samples, start, filter, c, poles, jump, splits)
}
