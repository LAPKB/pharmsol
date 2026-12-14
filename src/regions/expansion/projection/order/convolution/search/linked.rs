//! Retain a projection of every nuisance leaf. We mark the cells touched
//! by its terminal rate and its two log inhibition odds, taking the minimum
//! loss over all leaves touching each cell. Thus every physical trajectory
//! has a marked cell with no larger loss, even on a subdivision boundary.
use super::{Grid, Leaf, I};
mod forcing;
use std::ops::RangeInclusive;

const RATES: usize = 16;
const ODDS: usize = 24;
const BASES: usize = 8;
const STEP: f64 = 0.375;
type Window = RangeInclusive<usize>;

pub(crate) struct Linked {
    rate_domain: I,
    base_domain: I,
    rates: Vec<f64>,
    cells: Vec<[f64; BASES]>,
}

// Floating breakpoints define a partition. Equality is always assigned
// to the same (right) cell. Both tails are unbounded.
fn edge(j: usize) -> f64 {
    (j as f64 - (ODDS / 2) as f64) * STEP
}

fn bin(x: f64) -> usize {
    class(x, true)
}

fn class(x: f64, inclusive: bool) -> usize {
    let (mut lo, mut hi) = (0, ODDS);
    while hi - lo > 1 {
        let j = (lo + hi) / 2;
        if x < edge(j) || (!inclusive && x == edge(j)) {
            hi = j;
        } else {
            lo = j;
        }
    }
    lo
}

fn bounds(x: I) -> Option<Window> {
    x.is_valid().then(|| bin(x.lower())..=bin(x.upper()))
}

// A failed additional enclosure can only disable its own tightening.
// An empty intersection of two valid intervals proves incompatibility.
fn narrow(parent: I, restriction: I) -> Option<I> {
    if !restriction.is_valid() {
        return Some(parent);
    }
    let v = I::new(
        parent.lower().max(restriction.lower()),
        parent.upper().min(restriction.upper()),
    );
    v.is_valid().then_some(v)
}

fn odds(q: I, index: usize) -> I {
    let lo = if index == 0 {
        q.lower()
    } else {
        q.lower().max(edge(index))
    };
    let hi = if index + 1 == ODDS {
        q.upper()
    } else {
        q.upper().min(edge(index + 1))
    };
    I::new(lo, hi)
}

// For fixed reference odds z and degree h, the logits are
// x=z+h f(a), y=z+h f(b), hence y-x=h (f(b)-f(a)).
// Use only directed intersections of necessary conditions. Even if
// the same cell is hit by many leaves, every trajectory retains its
// own leaf's margin, evaluated at this restricted range.
fn condition([z, h, k]: [I; 3], f: I, g: I, delta: I, x: I, y: I) -> Option<[I; 3]> {
    let mut h = h;
    for (n, d) in [(y - x, delta), (x - z, f), (y - z, g)] {
        if !n.is_valid() || !d.is_valid() {
            continue;
        }
        if d.lower() > 0. || d.upper() < 0. {
            h = narrow(h, n / d)?;
        } else if narrow(n, d * h).is_none() {
            return None;
        }
    }
    let z = narrow(narrow(z, x - h * f)?, y - h * g)?;
    Some([z, h, k])
}

fn peer(i: usize, delta: I) -> Option<Window> {
    // At a common parameter point logit(a)-logit(b) lies in delta.
    let lo = if i == 0 {
        0
    } else {
        *bounds(I::point(edge(i)) - delta)?.start()
    };
    let hi = if i + 1 == ODDS {
        ODDS - 1
    } else {
        let upper = I::point(edge(i + 1)) - delta;
        if !upper.is_valid() {
            return None;
        }
        // The right edge of the source cell is excluded. Its directed
        // upper difference is still a strict upper for the second logit.
        class(upper.upper(), false)
    };
    (lo <= hi).then_some(lo..=hi)
}

impl Linked {
    fn cuts(rate: I, count: usize) -> Vec<f64> {
        let (l, h) = (rate.lower().ln(), rate.upper().ln());
        let mut rates = vec![];
        for j in 1..count {
            let f = j as f64 / count as f64;
            let v = ((1. - f) * l + f * h).exp();
            if rate.lower() < v && v < rate.upper() && rates.last().is_none_or(|&x| x < v) {
                rates.push(v);
            }
        }
        rates
    }

    // A best-first queue aiming at the single-subject minimum need
    // never return to a remote rate box. Start with a few rate slices
    // so that such a leaf cannot set the cost across unrelated bins.
    // Charge every interior cut against the same subdivision budget.
    pub(super) fn initial(rate: I, splits: usize) -> Vec<I> {
        let count = ((splits + 1) / 32).next_power_of_two().clamp(1, RATES);
        let mut lo = rate.lower();
        let cuts = Self::cuts(rate, count);
        cuts.into_iter()
            .chain([rate.upper()])
            .map(|hi| {
                let cell = I::new(lo, hi);
                lo = hi;
                cell
            })
            .collect()
    }

    fn rate(&self, x: f64) -> usize {
        self.rates.partition_point(|&e| e <= x)
    }

    fn line(&self, k: usize, j: usize) -> &[[f64; BASES]] {
        let begin = (k * ODDS + j) * ODDS;
        &self.cells[begin..begin + ODDS]
    }

    pub(super) fn new<'a>(
        grid: &Grid,
        leaves: impl Iterator<Item = &'a Leaf>,
        rate: I,
        at: [usize; 2],
        base: I,
        root: &Leaf,
        samples: &[super::Sample],
    ) -> Option<Self> {
        let [a, b] = at.map(|idx| grid.ends.get(idx).copied().unwrap_or(0));
        if a == 0 || b == 0 || !rate.is_valid() || rate.lower() <= 0. {
            return None;
        }
        let rates = Self::cuts(rate, RATES);
        let mut last = base.lower();
        let bands: [I; BASES] = std::array::from_fn(|j| {
            let lo = last;
            let hi = if j + 1 == BASES {
                base.upper()
            } else {
                (base.lower() + (base.upper() - base.lower()) * ((j + 1) as f64 / BASES as f64))
                    .clamp(last, base.upper())
            };
            last = hi;
            I::new(lo, hi)
        });
        let mut table = Self {
            rate_domain: rate,
            base_domain: base,
            cells: vec![[f64::INFINITY; BASES]; (rates.len() + 1) * ODDS * ODDS],
            rates,
        };
        for leaf in leaves {
            let [z, degree, k] = leaf.range;
            let f = leaf.profile.value[a];
            let g = leaf.profile.value[b];
            let qx = z + degree * f;
            let qy = z + degree * g;
            let x = bounds(qx)?;
            let y = bounds(qy)?;
            if !k.is_valid() || !leaf.gain.is_finite() {
                return None;
            }
            // At every turnover split a parameter exactly on the cut
            // belongs to the right child. Keeping the right end open
            // for all other children avoids assigning their entire
            // lower bound to the neighboring cell at a single face.
            // The final physical endpoint (also a point domain) stays.
            let last = if k.upper() == rate.upper() {
                table.rate(k.upper())
            } else {
                table.rates.partition_point(|&e| e < k.upper())
            };
            let first = table.rate(k.lower());
            let single = first == last && x.start() == x.end() && y.start() == y.end();
            let delta = if single {
                I::ZERO
            } else {
                let d = (a.min(b) + 1..=a.max(b)).fold(I::ZERO, |s, t| s + leaf.profile.change[t]);
                if a <= b {
                    d
                } else {
                    -d
                }
            };
            for i in first..=last {
                let left = if i == 0 {
                    rate.lower()
                } else {
                    table.rates[i - 1]
                };
                let right = table.rates.get(i).copied().unwrap_or(rate.upper());
                let Some(k) = narrow(k, I::new(left, right)) else {
                    continue;
                };
                for j in x.clone() {
                    let begin = (i * ODDS + j) * ODDS;
                    for m in y.clone() {
                        let v = &mut table.cells[begin + m];
                        if v.iter().all(|&s| leaf.gain >= s) {
                            continue;
                        }
                        let r = if single {
                            leaf.range
                        } else {
                            let Some(r) =
                                condition([z, degree, k], f, g, delta, odds(qx, j), odds(qy, m))
                            else {
                                continue;
                            };
                            r
                        };
                        let (cost, curve) = leaf
                            .margin
                            .as_ref()
                            .map_or((0., None), |v| v.conditioned(r));
                        let cost = leaf.gain.max(cost);
                        for (s, &b) in v.iter_mut().zip(&bands) {
                            if *s > cost {
                                let candidate =
                                    curve.as_ref().map_or(cost, |v| cost.max(v.cost(b)));
                                *s = s.min(candidate);
                            }
                        }
                    }
                }
            }
        }
        table.tighten(grid, root, samples, [a, b], bands);
        Some(table)
    }
    pub(super) fn minimum(&self) -> Option<f64> {
        self.cells
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .min_by(f64::total_cmp)
    }

    // Only used after proving a common terminal rate and both odds
    // ratios on the complete parameter domain. For each marked row of
    // the first table find the smallest cost in all compatible rows of
    // the second. Positive loss weights permit the same inner minimum.
    pub(crate) fn marks(&self) -> Vec<f64> {
        self.cells.iter().flatten().copied().collect()
    }

    #[cfg(test)]
    fn compare(&self, other: &Self, log_ratios: [I; 2], shared_baseline: bool) -> Option<[f64; 3]> {
        self.compare_marks(other, log_ratios, shared_baseline, None)
    }

    pub(crate) fn compare_marks(
        &self,
        other: &Self,
        log_ratios: [I; 2],
        shared_baseline: bool,
        mut conditional: Option<&mut Vec<f64>>,
    ) -> Option<[f64; 3]> {
        let [a, b] = log_ratios;
        if !a.is_valid() || !b.is_valid() {
            return None;
        }
        let rows = (0..ODDS).map(|j| peer(j, a)).collect::<Option<Vec<_>>>()?;
        let cols = (0..ODDS).map(|j| peer(j, b)).collect::<Option<Vec<_>>>()?;
        let mut best = [f64::INFINITY; 3];
        if let Some(ref mut c) = conditional {
            c.clear();
            c.resize(self.cells.len() * BASES, f64::INFINITY);
        }
        for i in 0..=self.rates.len() {
            let left = if i == 0 {
                self.rate_domain.lower()
            } else {
                self.rates[i - 1]
            };
            if left > other.rate_domain.upper() {
                continue;
            }
            let lo = other.rate(left);
            let hi = if let Some(&right) = self.rates.get(i) {
                if right <= other.rate_domain.lower() {
                    continue;
                }
                other.rates.partition_point(|&e| e < right)
            } else {
                if self.rate_domain.upper() < other.rate_domain.lower() {
                    continue;
                }
                other.rate(self.rate_domain.upper())
            };
            for (j, row) in rows.iter().enumerate() {
                for (idx, (col, &values)) in cols.iter().zip(self.line(i, j)).enumerate() {
                    if !values[0].is_finite() {
                        continue;
                    }
                    let mut peer = [f64::INFINITY; BASES];
                    for k in lo..=hi {
                        for m in row.clone() {
                            for v in &other.line(k, m)[col.clone()] {
                                for (t, &g) in peer.iter_mut().zip(v) {
                                    *t = t.min(g);
                                }
                            }
                        }
                    }
                    // Identical intervals alone prove no equality. The
                    // expression graph must prove identical responses
                    // at baseline and the partitions must also align.
                    if !shared_baseline || self.base_domain != other.base_domain {
                        let least = peer.iter().copied().fold(f64::INFINITY, f64::min);
                        peer.fill(least);
                    }
                    for (b, (x, y)) in values.into_iter().zip(peer).enumerate() {
                        if !y.is_finite() {
                            continue;
                        }
                        if let Some(ref mut c) = conditional {
                            // Keep the source mark fixed for the entire
                            // row of peers. An untouched mark has no
                            // compatible peer in the peer's local box.
                            c[((i * ODDS + j) * ODDS + idx) * BASES + b] = y;
                        }
                        let (x, y, w) = (I::point(x), I::point(y), I::point(3.));
                        for (g, r) in best.iter_mut().zip([x + y, w * x + y, x + w * y]) {
                            if !r.is_valid() {
                                return None;
                            }
                            *g = g.min(r.lower());
                        }
                    }
                }
            }
        }
        best.iter().all(|v| v.is_finite()).then_some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_baseline_bins_need_a_common_expression_and_aligned_partitions() {
        let mut a = Linked {
            rate_domain: I::ONE,
            base_domain: I::new(1., 9.),
            rates: vec![],
            cells: vec![[f64::INFINITY; BASES]; ODDS * ODDS],
        };
        let mut b = Linked {
            rate_domain: a.rate_domain,
            base_domain: a.base_domain,
            rates: vec![],
            cells: a.cells.clone(),
        };
        a.cells[0] = [4.; BASES];
        b.cells[0] = [5.; BASES];
        a.cells[0][0] = 0.;
        b.cells[0][BASES - 1] = 0.;
        let delta = [I::ZERO; 2];
        assert!(a.compare(&b, delta, true).unwrap()[0] > 3.99);
        assert!(a.compare(&b, delta, false).unwrap()[0] <= 0.);
        b.base_domain = I::new(2., 10.);
        assert!(a.compare(&b, delta, true).unwrap()[0] <= 0.);
    }

    #[test]
    fn conditioning_rejects_impossible_shapes_and_preserves_every_boundary() {
        let kg = I::point(1.);
        let domain = [I::new(-8., 8.), I::new(0.5, 4.), kg];
        let fixed = I::point(1.);
        assert!(condition(domain, fixed, fixed, I::ZERO, I::point(-1.), I::point(1.)).is_none());
        let c = condition(
            domain,
            -fixed,
            fixed,
            I::point(2.),
            I::point(0.),
            I::point(2.),
        )
        .unwrap();
        assert!(c[0].lower() <= 1. && c[0].upper() >= 1. && c[0].lower() > 0.99);
        assert!(c[1].lower() <= 1. && c[1].upper() >= 1. && c[1].upper() < 1.01);
        for i in 1..ODDS {
            for z in [edge(i).next_down(), edge(i), edge(i).next_up()] {
                for h in [0.5, 1., 2., 4.] {
                    for f in [-3., -0.75, 0., 1.] {
                        for g in [-4., -0.75, 0., 0.75, 5.] {
                            // h*f and h*g are exact. Use TwoSum so
                            // rounding onto a breakpoint from below
                            // still selects the true physical bin.
                            let physical = |v: f64| {
                                let product = h * v;
                                let sum = z + product;
                                let t = sum - z;
                                let tail = (z - (sum - t)) + (product - t);
                                class(sum, tail >= 0.)
                            };
                            let a = I::new(f, f + 0.125);
                            let b = I::new(g - 0.5, g);
                            let qx = domain[0] + domain[1] * a;
                            let qy = domain[0] + domain[1] * b;
                            let both = condition(
                                domain,
                                a,
                                b,
                                I::point(g - f),
                                odds(qx, physical(f)),
                                odds(qy, physical(g)),
                            )
                            .unwrap();
                            assert!(both[0].lower() <= z && z <= both[0].upper());
                            assert!(both[1].lower() <= h && h <= both[1].upper());
                            assert_eq!(both[2], kg);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn seeded_turnover_slices_cover_both_faces_within_the_original_budget() {
        for rate in [
            I::point(1.),
            I::new(0.5, 0.5_f64.next_up()),
            I::new(1e-8, 1e2),
        ] {
            for budget in [0, 1, 16, 63, 127, 255, 1_023, 65_535] {
                let cells = Linked::initial(rate, budget);
                assert!(cells.len() <= budget + 1 && cells.len() <= RATES);
                assert_eq!(cells.first().unwrap().lower(), rate.lower());
                assert_eq!(cells.last().unwrap().upper(), rate.upper());
                assert!(cells.iter().all(|v| v.is_valid()));
                assert!(cells.windows(2).all(|c| c[0].upper() == c[1].lower()));
            }
        }
    }

    #[test]
    fn both_sides_of_every_odds_edge_and_both_open_tails_are_covered() {
        let mut probes = vec![-1e5, -63., 0., 72., 1e5];
        for i in 1..ODDS {
            let x = edge(i);
            probes.extend([x.next_down(), x, x.next_up()]);
            assert_eq!(peer(i, I::ZERO).unwrap(), i..=i);
        }
        for &a in &probes {
            for &b in &probes {
                let delta = I::point(a) - I::point(b);
                for d in [delta, delta + I::new(-0.3, 1.4)] {
                    let compatible = peer(bin(a), d).unwrap();
                    assert!(compatible.contains(&bin(b)), "{a} {b} {compatible:?}");
                }
            }
        }
    }

    #[test]
    fn unequal_rate_grids_preserve_actual_common_rate_with_two_odds_differences() {
        let point = |rates: Vec<f64>, k: f64, z: [f64; 2], loss: f64| {
            let n = (rates.len() + 1) * ODDS * ODDS;
            let mut table = Linked {
                rate_domain: I::new(0.0625, 4.),
                base_domain: I::ONE,
                rates,
                cells: vec![[f64::INFINITY; BASES]; n],
            };
            let idx = (table.rate(k) * ODDS + bin(z[0])) * ODDS + bin(z[1]);
            table.cells[idx] = [loss; BASES];
            table
        };
        for k in [0.125_f64, 0.5, 0.75, 1., 2., 3.] {
            for t in [k.next_down(), k, k.next_up()] {
                let a = point(vec![0.125, 0.5, 1., 2.], t, [0., -2.25], 0.5);
                let b = point(vec![0.125, 0.75, 1., 3.], t, [1.5, -4.5], 1.25);
                let v = a
                    .compare(&b, [I::point(-1.5), I::point(2.25)], true)
                    .unwrap();
                for (gain, exact) in v.into_iter().zip([1.75, 2.75, 4.25]) {
                    assert!(gain <= exact && gain >= exact - 1e-13);
                }
                assert!(a.compare(&b, [I::point(-1.5), I::ZERO], true).is_none());
            }
        }
    }
}
