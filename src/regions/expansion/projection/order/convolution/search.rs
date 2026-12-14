//! Best-first subdivision of a relaxed nuisance box. Coordinates are
//! the log odds at one observed age, Hill degree, turnover and individual
//! poles. They may vary independently after the initial enclosure. A
//! subdivision is used only when both closed children are covered.
use super::{
    grid::{Grid, Profile},
    panel::Panel,
    witness::{Margin, Normal, Translations, Witness},
    Cascade, Filter, Sample, I,
};
use std::{cmp::Ordering, collections::BinaryHeap, rc::Rc};
mod linked;
pub(crate) use linked::Linked;

#[derive(Clone)]
struct Leaf {
    range: [I; 3],
    poles: Vec<I>,
    profile: Rc<Profile>,
    margin: Option<Rc<Margin>>,
    translation: Option<Rc<Normal>>,
    gain: f64,
    id: usize,
}
impl PartialEq for Leaf {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for Leaf {}
impl Ord for Leaf {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .gain
            .total_cmp(&self.gain)
            .then(other.id.cmp(&self.id))
    }
}
impl PartialOrd for Leaf {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Leaf {
    fn bound(&mut self, grid: &Grid, samples: &[Sample], base: I) -> Option<f64> {
        let mut panels = Vec::with_capacity(grid.knots.len());
        for (i, knot) in grid.knots.iter().enumerate() {
            let p = Panel::new(knot, &self.profile, i, self.range, panels.last())?;
            panels.push(p);
        }
        let witness = Witness {
            samples,
            grid,
            profile: &self.profile,
            panels: &panels,
            base,
            range: self.range,
        };
        let (cost, mut margin) = witness.cost();
        if cost >= self.gain {
            self.translation = margin.translation.take();
        } else {
            // The inherited normal is valid on every child.
            margin.translation = None;
        }
        if grid.all_poles {
            self.margin = Some(Rc::new(margin));
        }
        Some(cost)
    }

    fn split(&self, grid: &mut Grid) -> Option<[Leaf; 2]> {
        let mut best = None;
        let mut score = 0.;
        let age = grid
            .knots
            .iter()
            .take(grid.reference)
            .map(|p| p.dt.midpoint())
            .sum::<f64>();
        for (j, &v) in self.range.iter().chain(&self.poles).enumerate() {
            let (l, u) = (v.lower(), v.upper());
            if l >= u {
                continue;
            }
            let mut cut = if j == 0 {
                l.midpoint(u)
            } else {
                l.sqrt() * u.sqrt()
            };
            let width = if j == 0 {
                // Isolate near-saturated tails without spending multiple
                // bisections crossing an enormous log odds interval.
                if l < -4. && u > -4. {
                    cut = -4.;
                } else if l < 4. && u > 4. {
                    cut = 4.;
                }
                (u - l).min(12.)
            } else {
                (u.ln() - l.ln())
                    * match j {
                        1 => 1.35,
                        2 => 1.6,
                        _ => 1.25 / (1. + age * l * 0.25),
                    }
            };
            if width > score && l < cut && cut < u {
                score = width;
                best = Some((j, [I::new(l, cut), I::new(cut, u)]));
            }
        }
        let (j, halves) = best?;
        let mut children = [self.clone(), self.clone()];
        for (child, half) in children.iter_mut().zip(halves) {
            if j < 3 {
                child.range[j] = half;
            } else {
                child.poles[j - 3] = half;
                let i = j - 3;
                // Only sorted pole tuples are needed. Intersect both
                // halves with the corresponding order restrictions.
                for p in &mut child.poles[..i] {
                    *p = I::new(p.lower(), p.upper().min(half.upper()));
                }
                for p in &mut child.poles[i + 1..] {
                    *p = I::new(p.lower().max(half.lower()), p.upper());
                }
                child.profile = grid.profile(&child.poles)?;
            }
        }
        Some(children)
    }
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
    profiled(samples, start, filter, c, poles, jump, (splits, None, None)).map(|x| x.0)
}

pub(in super::super) fn profiled(
    samples: &[Sample],
    start: f64,
    filter: Filter,
    c: Cascade,
    poles: &[I],
    jump: I,
    (splits, at, translations): (usize, Option<[usize; 2]>, Option<&mut Translations>),
) -> Option<(f64, Option<Linked>)> {
    let mut grid = Grid::new(samples, start, poles.len())?;
    grid.all_poles = at.is_some();
    grid.translate = translations.is_some();
    let profile = grid.profile(poles)?;
    let z = c.log_multiplier + c.degree * (jump.ln() + profile.origin);
    if !z.is_valid() || filter.baseline.lower() <= 0. {
        return None;
    }
    // The convolution and every exposure ratio are symmetric in the
    // poles. Sorting the lower and upper faces separately bounds every
    // order statistic. The physical gain was enclosed before this step.
    let mut lo = poles.iter().map(|x| x.lower()).collect::<Vec<_>>();
    let mut hi = poles.iter().map(|x| x.upper()).collect::<Vec<_>>();
    lo.sort_by(f64::total_cmp);
    hi.sort_by(f64::total_cmp);
    let mut root = Leaf {
        range: [z, c.degree, filter.rate],
        poles: lo.into_iter().zip(hi).map(|(l, h)| I::new(l, h)).collect(),
        profile,
        margin: None,
        translation: None,
        gain: 0.,
        id: 0,
    };
    root.gain = root.bound(&grid, samples, filter.baseline)?;
    let initial = at.map(|_| root.clone());
    let mut queue = BinaryHeap::new();
    if at.is_some() {
        let ranges = Linked::initial(filter.rate, splits);
        for (i, k) in ranges.into_iter().enumerate() {
            let mut section = root.clone();
            section.id = i;
            if k != filter.rate {
                section.range[2] = k;
                if let Some(g) = section.bound(&grid, samples, filter.baseline) {
                    section.gain = section.gain.max(g);
                }
            }
            queue.push(section);
        }
    } else {
        queue.push(root);
    }
    let spent = queue.len() - 1;
    for step in spent..splits {
        let leaf = queue.pop()?;
        let Some(children) = leaf.split(&mut grid) else {
            queue.push(leaf);
            break;
        };
        for (side, mut child) in children.into_iter().enumerate() {
            child.id = 2 * step + side + 1;
            if let Some(g) = child.bound(&grid, samples, filter.baseline) {
                child.gain = child.gain.max(g);
            }
            queue.push(child);
        }
    }
    if let Some(output) = translations {
        // Every leaf must contribute. A failed normal contributes
        // the zero shift. Siblings inheriting the very same normal
        // impose identical inequalities and are recorded only once.
        let zero = Rc::new(Normal {
            gain: I::ZERO,
            vector: vec![I::ZERO; samples.len()],
        });
        let mut seen = std::collections::BTreeSet::new();
        for leaf in queue.iter() {
            let v = leaf.translation.as_ref().unwrap_or(&zero);
            if seen.insert(Rc::as_ptr(v)) {
                output.push(v.clone());
            }
        }
        output.sort_by(|x, y| x.gain.lower().total_cmp(&y.gain.lower()));
    }
    let profile = at.zip(initial).and_then(|(idx, root)| {
        Linked::new(
            &grid,
            queue.iter(),
            filter.rate,
            idx,
            filter.baseline,
            &root,
            samples,
        )
    });
    let gain = profile
        .as_ref()
        .and_then(Linked::minimum)
        .unwrap_or(0.)
        .max(queue.peek()?.gain);
    Some((gain, profile))
}
