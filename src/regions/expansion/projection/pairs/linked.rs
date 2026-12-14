//! Cross-subject compatibility of the nuisance cells already covered by
//! each signed convolution. A local cost table is valid on its own
//! parameter box. A pair of them applies on the intersection only.
use super::{order, Age, Invalid, Pair, RegionalModel, Result, Sample, Subject, I};
use std::collections::BTreeMap;
mod compress;
mod translated;

type Domain = Vec<(f64, f64)>;
type Conditioned = (Vec<f64>, Vec<(usize, usize, [f64; 5])>);

type JointCosts = Vec<(usize, usize, [f64; 3])>;
type Profiles = Vec<(usize, Vec<Vec<f64>>)>;

pub(super) fn common<'a>(rows: impl Iterator<Item = &'a [Sample]>) -> Option<[Age; 2]> {
    // Choice of two widely spaced, frequent positive ages is a heuristic.
    // The pair and the table must use the very same exact elapsed times.
    let mut ages = Vec::<(Age, usize)>::new();
    for samples in rows {
        if samples.len() > 64 {
            continue;
        }
        for (i, sample) in samples.iter().enumerate() {
            let age = sample.age;
            if age == Age::Baseline || samples[..i].iter().any(|a| a.age == age) {
                continue;
            }
            if let Some((_, count)) = ages.iter_mut().find(|x| x.0 == age) {
                *count += 1;
            } else {
                ages.push((age, 1));
            }
        }
    }
    let peak = ages.iter().map(|x| x.1).max()?;
    ages.retain(|&(_, count)| count >= 2 && count * 4 >= 3 * peak);
    let elapsed = |age: Age| match age {
        Age::After(t, _) => t,
        Age::Baseline => 0.,
    };
    ages.sort_by(|x, y| elapsed(x.0).total_cmp(&elapsed(y.0)));
    Some([ages.first()?.0, ages.last()?.0])
}

pub(super) fn indices(source: &[Sample], ages: Option<[Age; 2]>) -> Option<[usize; 2]> {
    let index = |age| source.iter().position(|v| v.age == age);
    let [x, y] = ages.filter(|_| source.len() <= 64)?;
    Some([index(x)?, index(y)?])
}

fn profile(
    subject: &Subject<'_>,
    slot: usize,
    splits: usize,
    ages: Option<[Age; 2]>,
    mut normals: Option<&mut order::Translations>,
) -> (f64, Option<order::Linked>) {
    let source = &subject.samples[slot];
    let at = indices(source, ages);
    let mut table = None;
    let mut total = I::ZERO;
    for block in source.chunks(64) {
        let data = block
            .iter()
            .map(|s| (s.time, s.y.lower(), s.variance))
            .collect::<Vec<_>>();
        let Some((gain, linked)) =
            subject.shifted_loss(slot, &data, splits, at, normals.as_deref_mut())
        else {
            continue;
        };
        let next = total + I::point(gain);
        if next.is_valid() {
            total = next;
        }
        if linked.is_some() {
            table = linked;
        }
    }
    (total.lower().max(0.), table)
}

impl Pair<'_> {
    pub(super) fn compatible(
        &self,
        slot: usize,
        ages: [Age; 2],
        a: &order::Linked,
        b: &order::Linked,
    ) -> Option<[f64; 3]> {
        self.compatible_marks(slot, ages, a, b, None)
    }

    fn compatible_marks(
        &self,
        slot: usize,
        ages: [Age; 2],
        a: &order::Linked,
        b: &order::Linked,
        conditional: Option<&mut Vec<f64>>,
    ) -> Option<[f64; 3]> {
        // A Hill proof exists only for a common terminal rate. The
        // ratio here is for the *input odds* before that common filter.
        let ratio = |age| {
            let (_, proof, odds) = self.trace(slot, age, true)?;
            proof?;
            Some(odds?.ln())
        };
        // A common terminal rate alone does not force the baseline.
        // Require an independent expression-graph proof of its ratio.
        let shared = self
            .ratio(slot, Age::Baseline)
            .is_some_and(|(r, _)| r == I::ONE);
        a.compare_marks(b, [ratio(ages[0])?, ratio(ages[1])?], shared, conditional)
    }
}

impl RegionalModel {
    /// Single-subject convolution lower bounds on the supplied per-subject
    /// domains, plus compatible pair costs for the intersections of those
    /// domains. Each `(i,j,[a,b,c])` bounds `C_i+C_j`, `3 C_i+C_j` and `C_i+3 C_j`
    /// respectively. These lower bounds overlap the ordinary costs.
    /// A pricing calculation must restore each subject's contribution
    /// outside its own domain before using these local restrictions.
    pub fn ode_linked_convolution_costs(
        &self,
        keep: &[usize],
        domains: &[Vec<(f64, f64)>],
        splits: &[usize],
    ) -> Result<(Vec<f64>, JointCosts)> {
        let (individual, pairs, _) = self.linked_costs(keep, domains, splits, false, None)?;
        Ok((individual, pairs))
    }

    /// As [Self::ode_linked_convolution_costs], plus conditional rows.
    /// For an anchor i and any site in its local domain, some returned
    /// row for i lower-bounds the losses of **all** subjects at that
    /// site who are in their own local domains. A positive infinity
    /// excludes that column only on this row. Missing anchors provide
    /// no restriction. Each used subject must have its full off-domain
    /// price restored. These rows overlap the single and pair costs.
    pub fn ode_linked_convolution_profiles(
        &self,
        keep: &[usize],
        domains: &[Vec<(f64, f64)>],
        splits: &[usize],
    ) -> Result<(Vec<f64>, JointCosts, Profiles)> {
        self.linked_costs(keep, domains, splits, true, None)
    }

    /// As [Self::ode_linked_convolution_profiles], with optional
    /// translated residual bounds on additional shared parameter cells.
    /// The fourth result contains one entry for each cell in order.
    /// For that cell (g, pairs) bounds C_i >= g_i and each (i,j,w)
    /// bounds respectively C_i+C_j, 3C_i+C_j, C_i+3C_j, 15C_i+C_j,
    /// C_i+15C_j from below. Each bound applies only on the intersection
    /// of that cell and *every named subject's own local domain*. These
    /// costs overlap the preceding bounds. The caller must establish
    /// coverage of the cells and restore all off-domain contributions.
    /// Zero gains and empty pair lists impose no additional restrictions.
    pub fn ode_conditioned_convolution_profiles(
        &self,
        keep: &[usize],
        domains: &[Domain],
        splits: &[usize],
        cells: &[Domain],
    ) -> Result<(Vec<f64>, JointCosts, Profiles, Vec<Conditioned>)> {
        if cells.len() > 64 {
            return Err(Invalid("too many conditional convolution cells".into()));
        }
        for d in cells {
            super::super::super::validate(d, self.parameters().len())?;
        }
        let mut out = vec![];
        let (g, p, a) = self.linked_costs(keep, domains, splits, true, Some((cells, &mut out)))?;
        if out.is_empty() {
            out.resize_with(cells.len(), || (vec![0.; self.subject_count()], vec![]));
        }
        Ok((g, p, a, out))
    }

    fn linked_costs(
        &self,
        keep: &[usize],
        domains: &[Vec<(f64, f64)>],
        splits: &[usize],
        collect: bool,
        mut conditioned: Option<(&[Domain], &mut Vec<Conditioned>)>,
    ) -> Result<(Vec<f64>, JointCosts, Profiles)> {
        let n = self.subject_count();
        if splits.len() != n || domains.len() != n || splits.iter().any(|&v| v > 65_535) {
            return Err(Invalid("invalid linked convolution request".into()));
        }
        for d in domains {
            super::super::super::validate(d, self.parameters().len())?;
        }
        let mut omit = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= omit.len() || !std::mem::replace(&mut omit[idx], false) {
                return Err(Invalid("invalid or duplicate output index".into()));
            }
        }
        if !omit.contains(&true) || self.equations.info.analytical.is_some() {
            return Ok((vec![0.; n], vec![], vec![]));
        }
        let subjects = self
            .subjects
            .iter()
            .enumerate()
            .map(|(i, (_, plans))| {
                if splits[i] == 0 {
                    return None;
                }
                let params = domains[i]
                    .iter()
                    .map(|&(x, y)| I::new(x, y))
                    .collect::<Vec<_>>();
                Subject::new(&self.equations, plans, &omit, &params)
            })
            .collect::<Vec<_>>();
        let mut individual = vec![I::ZERO; n];
        let mut pairs = BTreeMap::new();
        let mut anchors = vec![];
        for (slot, &active) in omit.iter().enumerate() {
            if !active {
                continue;
            }
            let ages = common(
                subjects
                    .iter()
                    .flatten()
                    .map(|s| s.samples[slot].as_slice()),
            );
            let mut profiles = vec![];
            let record_translations = conditioned
                .as_ref()
                .is_some_and(|(cells, out)| !cells.is_empty() && out.is_empty() && n <= 64);
            let selected = if record_translations {
                translated::selected(&subjects, splits, slot)
            } else {
                vec![false; n]
            };
            let mut normals = vec![translated::Family::default(); n];
            for (i, s) in subjects.iter().enumerate() {
                let Some(s) = s else {
                    continue;
                };
                let mut leaves = order::Translations::new();
                let (gain, linked) =
                    profile(s, slot, splits[i], ages, selected[i].then_some(&mut leaves));
                if !leaves.is_empty() {
                    normals[i] = translated::Family::from_leaves(leaves);
                }
                let next = individual[i] + I::point(gain);
                if next.is_valid() {
                    individual[i] = next;
                }
                if let Some(table) = linked {
                    profiles.push((i, s, table));
                }
            }
            if let Some((cells, out)) = conditioned.as_mut().filter(|_| record_translations) {
                if normals.iter().any(|v| !v.is_empty()) {
                    for cell in *cells {
                        out.push(translated::bounds(
                            self, &omit, slot, cell, &subjects, &normals,
                        ));
                    }
                }
            }
            let Some(ages) = ages else {
                continue;
            };
            // Use one complete omitted output for the conditional
            // constraints. The omitted losses on all others are
            // nonnegative. Process one anchor at a time to keep memory
            // linear in the number of subject tables.
            let record = collect && anchors.is_empty() && profiles.len() >= 2 && n <= 64;
            for (idx, (i, a, x)) in profiles.iter().enumerate() {
                let mut columns = if record {
                    vec![(*i, x.marks())]
                } else {
                    vec![]
                };
                let peers = if record {
                    profiles.as_slice()
                } else {
                    &profiles[..idx]
                };
                for (j, b, y) in peers {
                    if i == j {
                        continue;
                    }
                    let pair = Pair::new(&self.equations, a, b);
                    let mut conditional = vec![];
                    let Some(v) =
                        pair.compatible_marks(slot, ages, x, y, record.then_some(&mut conditional))
                    else {
                        continue;
                    };
                    if record {
                        columns.push((*j, conditional));
                    }
                    if i < j {
                        continue;
                    }
                    // Slots are disjoint sets of measured residuals.
                    let sum = pairs.entry((*i, *j)).or_insert([I::ZERO; 3]);
                    for (s, g) in sum.iter_mut().zip(v) {
                        let next = *s + I::point(g);
                        if next.is_valid() {
                            *s = next;
                        }
                    }
                }
                if columns.len() > 1 {
                    let cover = compress::compress(n, &columns);
                    if !cover.is_empty() {
                        anchors.push((*i, cover));
                    }
                }
            }
        }
        Ok((
            individual.into_iter().map(|v| v.lower().max(0.)).collect(),
            pairs
                .into_iter()
                .map(|((i, j), v)| (i, j, v.map(|x| x.lower().max(0.))))
                .collect(),
            anchors,
        ))
    }
}
