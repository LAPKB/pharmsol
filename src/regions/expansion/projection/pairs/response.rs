//! Label a shared site by one subject's filtered response
//! at an exact elapsed age. The subject is evaluated on the whole
//! parameter hull, so the label exists even when its own likelihood
//! contribution has been localized to a smaller neighborhood.
use super::{
    linked, order, positive, Age, Invalid, Pair, RegionalModel, Result, Sample, Subject, I,
};

const BINS: usize = 128;
type Domain = Vec<(f64, f64)>;
type Cover = Vec<Vec<f64>>;

#[derive(Clone, Copy)]
struct Limits {
    forward: I,
    reverse: I,
    units: I,
}
impl Limits {
    const SAME: Self = Self {
        forward: I::ONE,
        reverse: I::ONE,
        units: I::ONE,
    };

    // The Hill proof acts on normalized signals, before multiplying
    // by each subject's own positive baseline and output gain.
    // Equal baseline values are not required here.
    fn transfer(self, u: I) -> Option<I> {
        let x = I::point(u.lower());
        let y = I::point(u.upper());
        let a = self.forward * x;
        let lo = a / positive((I::ONE - x) + a)?;
        let hi = y / positive(y + self.reverse * (I::ONE - y))?;
        let image = I::new(lo.lower().max(0.), hi.upper().min(1.));
        (lo.is_valid() && hi.is_valid() && image.is_valid()).then_some(image)
    }
    // Only the choice of reference uses this estimate.
    fn quality(self) -> f64 {
        let gap = |v: I| {
            let a = v.lower().sqrt();
            (1. - a) / (1. + a)
        };
        2. - gap(self.forward) - gap(self.reverse)
    }
}

struct Plan {
    age: Age,
    slot: usize,
    curves: Vec<(usize, I, Vec<I>)>,
}
impl Plan {
    fn new(model: &RegionalModel, omit: &[bool], params: &[I]) -> Option<Self> {
        let eq = &model.equations;
        let rows = model
            .subjects
            .iter()
            .map(|(_, plans)| Subject::new(eq, plans, omit, params))
            .collect::<Vec<_>>();
        let mut best = 0.;
        let mut selected = None;
        for (slot, &use_output) in omit.iter().enumerate() {
            if !use_output {
                continue;
            }
            let Some([_, age]) =
                linked::common(rows.iter().flatten().map(|p| p.samples[slot].as_slice()))
            else {
                continue;
            };
            let ids = rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    let p = row.as_ref()?;
                    p.samples[slot]
                        .iter()
                        .any(|x| x.age == age)
                        .then_some((i, p))
                })
                .collect::<Vec<_>>();
            let shape = |p: &Subject<'_>, q: &Subject<'_>| {
                let (_, hill) = Pair::new(eq, p, q).ratio(slot, age)?;
                Some(hill?.group_shape())
            };
            for &(i, a) in &ids {
                let mut limits = vec![(i, Limits::SAME)];
                let mut quality = 0.;
                for &(j, b) in &ids {
                    if i == j {
                        continue;
                    }
                    let (Some((forward, units, _)), Some((reverse, _, _))) =
                        (shape(b, a), shape(a, b))
                    else {
                        continue;
                    };
                    let link = Limits {
                        forward,
                        reverse,
                        units,
                    };
                    quality += link.quality();
                    limits.push((j, link));
                }
                // At least one successful comparison is required to
                // prove the normalized response model on both sides.
                if limits.len() >= 2 && quality > best {
                    best = quality;
                    selected = Some((slot, age, limits));
                }
            }
        }
        let (slot, age, limits) = selected?;
        let mut curves = vec![];
        // The dyadic endpoints are exactly representable. Touching
        // closed intervals cover every possible normalized response.
        for (j, link) in limits {
            let ranges = (0..BINS)
                .map(|k| {
                    let point = |i: usize| i as f64 / BINS as f64;
                    link.transfer(I::new(point(k), point(k + 1)))
                })
                .collect::<Option<Vec<_>>>()?;
            curves.push((j, link.units, ranges));
        }
        Some(Self { slot, age, curves })
    }

    fn cover(&self, model: &RegionalModel, omit: &[bool], cell: &[(f64, f64)]) -> Cover {
        let params = cell.iter().map(|&(l, h)| I::new(l, h)).collect::<Vec<_>>();
        let mut out = vec![vec![0.; model.subject_count()]; BINS];
        // Label the absolute filtered signal X_* divided by a fixed
        // upper U on B_*. Put u=X_*/U and t=X_*/B_* >=u. The lower
        // transfer is R B_* h_p(t)=R U u p/(1-(1-p)t) >= R U h_p(u)
        // for R=B_i/B_*. The opposite transfer has denominator
        // q+(1-q)t and gives the reverse inequality. The two sides
        // use the SAME upper U, even when B_* varies over the cell.
        let mut unit = None;
        for (j, ratio, row) in &self.curves {
            let Some(p) = Subject::new(&model.equations, &model.subjects[*j].1, omit, &params)
            else {
                continue;
            };
            let Some((state, factor)) = p.outputs.output(self.slot) else {
                continue;
            };
            let Some(f) = order::chain(&p.rows, state, p.root).filter(|x| x.trough) else {
                continue;
            };
            let Some(base) = positive(f.baseline * factor) else {
                continue;
            };
            let first = self.curves.first().map(|x| x.0);
            if Some(*j) == first {
                unit = Some(I::point(base.upper()));
            }
            let Some(u) = unit else {
                continue;
            };
            let Some(multiplier) = positive(u * *ratio) else {
                continue;
            };
            let samples = &p.samples[self.slot];
            let common = cost(samples, Age::Baseline, base);
            for (bounds, &fraction) in out.iter_mut().zip(row) {
                let scaled = multiplier * fraction;
                let signal = I::new(
                    scaled.lower().max((base * fraction).lower()),
                    scaled.upper().min(base.upper()),
                );
                if !scaled.is_valid() || !signal.is_valid() {
                    continue;
                }
                let extra = cost(samples, self.age, signal);
                let sum = common + extra;
                if sum.is_valid() {
                    bounds[*j] = sum.lower().max(0.);
                }
            }
        }
        out
    }
}
fn cost(samples: &[Sample], age: Age, prediction: I) -> I {
    let mut total = I::ZERO;
    for s in samples.iter().filter(|s| s.age == age) {
        let sum = total + I::point(0.5) * (s.y - prediction).square() / s.variance;
        if sum.is_valid() {
            total = sum;
        }
    }
    total
}

impl RegionalModel {
    /// For each supplied parameter cell return a table of loss lower
    /// bounds on omitted Gaussian observations. At each common parameter
    /// site in that cell, some single row is valid for every subject.
    /// No row is required to apply everywhere, and an empty table means
    /// no restriction. These costs overlap other projection bounds.
    /// A price upper must maximize over all rows of the applicable cell.
    pub fn ode_shared_response_costs(
        &self,
        keep: &[usize],
        cells: &[Domain],
    ) -> Result<Vec<Cover>> {
        let n = self.parameters().len();
        if cells.len() > 64 || self.subject_count() > 64 {
            return Err(Invalid("shared response table too large".into()));
        }
        let mut omit = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= omit.len() || !std::mem::replace(&mut omit[idx], false) {
                return Err(Invalid("invalid or duplicate output index".into()));
            }
        }
        let mut params = vec![];
        for cell in cells {
            super::super::super::validate(cell, n)?;
            if params.is_empty() {
                params = cell.iter().map(|&(l, h)| I::new(l, h)).collect();
            }
            for (p, &(l, h)) in params.iter_mut().zip(cell) {
                *p = p.hull(I::new(l, h));
            }
        }
        let plan = if cells.is_empty() || self.equations.info.analytical.is_some() {
            None
        } else {
            Plan::new(self, &omit, &params)
        };
        Ok(cells
            .iter()
            .map(|c| {
                plan.as_ref()
                    .map_or_else(Vec::new, |p| p.cover(self, &omit, c))
            })
            .collect())
    }
}
