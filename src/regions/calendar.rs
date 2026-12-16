//! Share raw ODE trajectories within one evaluation of a fixed cohort.
//! The compiled schedule is the complete input to the initial conditions,
//! flows, jumps and output maps. Only the score operation reads an assay.
//! Thus identical schedules have identical raw outputs by induction over
//! the actions, even when residuals or censoring differ at every sample.

use super::{
    schedule::CertifiedDuration, Action, Equations, Invalid, Lag, Plan, Result, Settings, Timeline,
    Unresolved, A, I,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

// Prefix lengths, variant tags and all endpoint bits, including signed
// zeros. The hash table checks the whole key on collisions. No key or
// reusable prediction survives here after the grouping pass.
#[derive(PartialEq, Eq, Hash)]
struct Key(Vec<u64>);

impl Key {
    fn interval(&mut self, x: I) -> Option<()> {
        x.is_valid().then_some(())?;
        self.0.extend([x.lower().to_bits(), x.upper().to_bits()]);
        Some(())
    }
    fn clock(&mut self, A { a, b }: &A) -> Option<()> {
        b.is_empty().then_some(())?;
        self.interval(*a)
    }
    fn settings(&mut self, s: &Settings) -> Option<()> {
        let Settings {
            scalar_duration,
            time,
            rates,
            covariates,
        } = s;
        self.clock(time)?;
        match scalar_duration {
            None => self.0.push(0),
            Some(CertifiedDuration::Fixed(h)) => {
                self.0.push(1);
                self.interval(*h)?;
            }
            Some(CertifiedDuration::Scalar(_) | CertifiedDuration::Ordered { .. }) => return None,
        }
        self.0.push(rates.len() as u64);
        for &r in rates {
            self.interval(r)?;
        }
        self.0.push(covariates.len() as u64);
        for &(intercept, slope) in covariates {
            self.interval(intercept)?;
            self.interval(slope)?;
        }
        Some(())
    }
    fn of(plans: &[Plan]) -> Option<Self> {
        let mut key = Self(vec![plans.len() as u64]);
        for plan in plans {
            let Plan::Fixed(Timeline {
                lag_clocks,
                initial,
                actions,
            }) = plan
            else {
                return None;
            };
            lag_clocks.is_empty().then_some(())?;
            key.settings(initial)?;
            key.0.push(actions.len() as u64);
            for action in actions {
                match action {
                    Action::Advance(at, end) => {
                        key.0.push(0);
                        key.settings(at)?;
                        key.clock(end)?;
                    }
                    Action::Bolus {
                        state,
                        input,
                        amount,
                        at,
                    } => {
                        amount.is_finite().then_some(())?;
                        key.0
                            .extend([1, *state as u64, *input as u64, amount.to_bits()]);
                        key.settings(at)?;
                    }
                    Action::Score {
                        at,
                        output,
                        y: _,
                        inv_sd: _,
                        log_sd: _,
                        censor: _,
                    } => {
                        key.0.extend([2, *output as u64]);
                        key.settings(at)?;
                    }
                    Action::Analytical(..) => return None,
                }
            }
        }
        Some(key)
    }
}

// A proposal output tape with no state instruction sees only its site
// and the explicit settings. Assign slots to repeated settings only,
// counting a group that already shares a complete calendar just once.
pub(super) struct Readouts {
    pub rows: Vec<Vec<usize>>,
    pub count: usize,
}

impl Readouts {
    pub(super) fn compile(model: &super::RegionalModel) -> Option<Self> {
        use super::compiler::Op;
        let ops = &model.equations.outputs.ops;
        let groups = model.calendars.as_ref();
        if ops.iter().any(|op| matches!(op, Op::State(_))) {
            return None;
        }
        let mut first = HashMap::<Key, (usize, usize)>::new();
        let mut rows = vec![vec![]; model.subjects.len()];
        let mut count = 0;
        for (i, (index, plans)) in model.subjects.iter().enumerate() {
            if i != *index {
                return None;
            }
            if groups.is_some_and(|c| c.groups[c.class[i]][0] != i) {
                continue;
            }
            for plan in plans {
                let Plan::Fixed(t) = plan else {
                    return None;
                };
                for action in &t.actions {
                    let Action::Score { at, output, .. } = action else {
                        continue;
                    };
                    let mut key = Key(vec![*output as u64]);
                    key.settings(at)?;
                    let slot = if let Some(&(r, j)) = first.get(&key) {
                        if rows[r][j] == usize::MAX {
                            rows[r][j] = count;
                            count += 1;
                        }
                        rows[r][j]
                    } else {
                        first.insert(key, (i, rows[i].len()));
                        usize::MAX
                    };
                    rows[i].push(slot);
                }
            }
        }
        (count > 0).then_some(Self { rows, count })
    }
}

pub(super) struct Calendars {
    class: Vec<usize>,
    groups: Vec<Vec<usize>>,
}

impl Calendars {
    pub(super) fn compile(eq: &Equations, subjects: &[(usize, Vec<Plan>)]) -> Option<Self> {
        if subjects.len() < 2 || eq.info.analytical.is_some() || !matches!(eq.lag, Lag::Fixed(_)) {
            return None;
        }
        let mut labels = HashMap::new();
        let mut groups = Vec::new();
        let mut class = Vec::with_capacity(subjects.len());
        for (i, (_, plans)) in subjects.iter().enumerate() {
            let g = *labels.entry(Key::of(plans)?).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            class.push(g);
            groups[g].push(i);
        }
        (groups.len() < subjects.len()).then_some(Self { class, groups })
    }

    // Positions refer to the caller's row order. Never solve or score a
    // patient outside the selection, even if it is the full cohort leader.
    fn groups(&self, selected: Option<&[usize]>) -> Cow<'_, [Vec<usize>]> {
        let Some(ids) = selected else {
            return Cow::Borrowed(&self.groups);
        };
        let mut groups = Vec::new();
        let mut labels = HashMap::new();
        for (i, &id) in ids.iter().enumerate() {
            let g = *labels.entry(self.class[id]).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
        }
        Cow::Owned(groups)
    }

    // Every group runs on a single worker. Repeated raw readouts are local
    // to this call, site/box, coordinate map, derivative order and group.
    // The full ordered plans match, so the representative also checks the
    // same work limit across all occasions as each patient would alone.
    pub(super) fn evaluate<W: Clone + Send + Sync, R: Send, T>(
        &self,
        selected: Option<&[usize]>,
        mut worker: W,
        integrate: impl Fn(&mut W, usize, Option<&mut Vec<T>>) -> Result<R> + Sync,
        replay: impl Fn(usize, &[T]) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        let groups = self.groups(selected);
        let n = selected.map_or(self.class.len(), <[usize]>::len);
        let id = |i: usize| selected.map_or(i, |ids| ids[i]);
        let failed = AtomicUsize::new(n);
        let run = |worker: &mut W, group: &Vec<usize>| {
            let mut raw = Vec::new();
            let mut rows = Vec::with_capacity(group.len());
            for (j, &i) in group.iter().enumerate() {
                if i > failed.load(Ordering::Relaxed) {
                    break;
                }
                let row = if j == 0 {
                    integrate(worker, id(i), (group.len() > 1).then_some(&mut raw))
                } else {
                    replay(id(i), &raw)
                };
                if row.is_err() {
                    failed.fetch_min(i, Ordering::Relaxed);
                }
                rows.push((i, row));
            }
            rows
        };
        let batches = if groups.len() == 1 || rayon::current_num_threads() == 1 {
            groups
                .iter()
                .map(|g| run(&mut worker, g))
                .collect::<Vec<_>>()
        } else {
            groups
                .par_iter()
                .map_init(|| worker.clone(), run)
                .collect::<Vec<_>>()
        };
        // Classes can interleave. A later member of the first class can
        // fail after an earlier patient in another class. As in the
        // ungrouped path, only omit rows preceded by a returned failure.
        let mut rows = (0..n).map(|_| None).collect::<Vec<_>>();
        for (i, row) in batches.into_iter().flatten() {
            rows[i] = Some(row);
        }
        rows.into_iter()
            .map(|r| r.ok_or_else(|| Unresolved("incomplete ODE calendar".into()))?)
            .collect()
    }
}

// Read the follower's own observation and error model on every score.
// A missing or extra predicted response is an error, never a truncated zip.
pub(super) fn replay<T>(
    plans: &[Plan],
    mut raw: impl Iterator<Item = T>,
    mut score: impl FnMut(usize, &Action, T) -> Result<()>,
) -> Result<()> {
    let mismatch = || Invalid("inconsistent ODE calendar readouts".into());
    for (j, plan) in plans.iter().enumerate() {
        let Plan::Fixed(t) = plan else {
            return Err(mismatch());
        };
        for action in &t.actions {
            if matches!(action, Action::Score { .. }) {
                score(j, action, raw.next().ok_or_else(mismatch)?)?;
            }
        }
    }
    if raw.next().is_some() {
        return Err(mismatch());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
