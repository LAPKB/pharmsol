//! Independent lower cost on a linked mark. Given two actual values of
//! log inhibition odds, restrict the entire intervening and extrapolated
//! forcing curve before applying the common terminal filter. This also
//! controls leaves never revisited by a single-subject search.
use super::super::super::panel::average;
#[cfg(test)]
mod tests;
use super::super::{Profile, Sample};
use super::{condition, narrow, odds, Grid, Leaf, Linked, BASES, I, ODDS};

struct Bridge {
    first: I,
    second: I,
    chord: Option<(I, I)>,
}

fn sign(from: usize, to: usize, k: usize) -> I {
    if from < k && k <= to {
        I::ONE
    } else if to < k && k <= from {
        -I::ONE
    } else {
        I::ZERO
    }
}

impl Bridge {
    // Δf_k is the log flow increment from k-1 to k. The coefficient
    // of Δf_k in f_j - f_a - θ(f_b - f_a) is exact given θ. Reuse
    // the common offsets from the signed support before widening the
    // pole intervals. Concavity fixes the sign including extrapolation.
    fn new(grid: &Grid, p: &Profile, a: usize, b: usize, j: usize) -> Self {
        let delta = |r: usize| {
            let d = (r.min(j) + 1..=r.max(j)).fold(I::ZERO, |s, k| s + p.change[k]);
            if r <= j {
                d
            } else {
                -d
            }
        };
        let chord = (|| {
            if a >= b {
                return None;
            }
            let time = |to: usize| {
                let d = (a.min(to) + 1..=a.max(to)).fold(I::ZERO, |s, k| s + grid.knots[k - 1].dt);
                if a <= to {
                    d
                } else {
                    -d
                }
            };
            let theta = time(j) / time(b);
            if !theta.is_valid() {
                return None;
            }
            let mut sum = I::ZERO;
            let mut common = [I::ZERO; 9];
            for k in 2..p.change.len() {
                let w = sign(a, j, k) - theta * sign(a, b, k);
                if w == I::ZERO {
                    continue;
                }
                sum = sum + w * p.translated[k];
                for (v, c) in common.iter_mut().zip(&p.offsets) {
                    *v = *v + w * c.coeff[k];
                }
            }
            for (v, c) in common.iter().zip(&p.offsets) {
                sum = sum - *v * c.delta;
            }
            if !sum.is_valid() {
                return None;
            }
            let allowed = if (a..=b).contains(&j) {
                I::new(0., f64::MAX)
            } else {
                I::new(-f64::MAX, 0.)
            };
            Some((theta, narrow(sum, allowed)?))
        })();
        Self {
            first: delta(a),
            second: delta(b),
            chord,
        }
    }
    fn value(&self, x: I, y: I, z: I, h: I, own: I) -> Option<I> {
        let mut v = z + h * own;
        if !v.is_valid() {
            return None;
        }
        v = narrow(v, x + h * self.first)?;
        v = narrow(v, y + h * self.second)?;
        if let Some((theta, bend)) = self.chord {
            v = narrow(v, (I::ONE - theta) * x + theta * y + h * bend)?;
        }
        Some(v)
    }
}

// Choose a normal to the reachable rectangle with a common baseline.
// This is only a trial. The actual margin uses interval arithmetic.
fn rectangle(samples: &[Sample], ends: &[usize], responses: &[I], base: I) -> f64 {
    let (mut lo, mut hi) = (base.lower(), base.upper());
    for _ in 0..8 {
        let b = lo.midpoint(hi);
        let mut slope = 0.;
        for (s, &j) in samples.iter().zip(ends) {
            let t = responses[j];
            let u = (s.y / b).clamp(t.lower(), t.upper());
            slope += (s.y - b * u) * u / s.variance.midpoint();
        }
        if slope > 0. {
            lo = b;
        } else {
            hi = b;
        }
    }
    let b = lo.midpoint(hi);
    let mut support = I::ZERO;
    let mut observed = I::ZERO;
    let mut variance = I::ZERO;
    let mut total = I::ZERO;
    for (s, &j) in samples.iter().zip(ends) {
        let t = responses[j];
        let u = (s.y / b).clamp(t.lower(), t.upper());
        let d = I::point((s.y - b * u) / s.variance.midpoint());
        support = support + d * t;
        observed = observed + d * I::point(s.y);
        variance = variance + d.square() * s.variance;
        total = total + (I::point(s.y) - base * t).square() / s.variance;
    }
    let mut gain = if total.is_valid() {
        (I::point(0.5) * total).lower().max(0.)
    } else {
        0.
    };
    let m = observed - base * support;
    if m.is_valid() && m.lower() > 0. && variance.is_valid() && variance.upper() > 0. {
        let v = I::point(0.5) * I::point(m.lower()).square() / I::point(variance.upper());
        if v.is_valid() {
            gain = gain.max(v.lower());
        }
    }
    gain
}

fn predict(q: &[I], c: &[I], out: &mut [I]) -> Option<()> {
    let mut deficiency = I::ZERO;
    out[0] = I::ONE;
    for ((&q, &c), v) in q.iter().zip(c).zip(&mut out[1..]) {
        if !q.is_valid() || !c.is_valid() {
            return None;
        }
        let step = |a: f64| I::point(a) * deficiency + (I::ONE - I::point(a)) * q;
        let next = step(c.lower()).hull(step(c.upper()));
        if !next.is_valid() {
            return None;
        }
        deficiency = narrow(I::new(0., 1.), next)?;
        *v = I::ONE - deficiency;
    }
    Some(())
}

impl Linked {
    pub(super) fn tighten(
        &mut self,
        grid: &Grid,
        root: &Leaf,
        samples: &[Sample],
        [a, b]: [usize; 2],
        bands: [I; BASES],
    ) {
        let p = &root.profile;
        let n = grid.knots.len();
        let bridges = (1..=n)
            .map(|j| Bridge::new(grid, p, a, b, j))
            .collect::<Vec<_>>();
        let mut rates = vec![];
        let mut left = self.rate_domain.lower();
        for right in self.rates.iter().copied().chain([self.rate_domain.upper()]) {
            let k = I::new(left, right);
            rates.push(
                grid.knots
                    .iter()
                    .map(|t| (-t.dt * k).fast_exp())
                    .collect::<Vec<_>>(),
            );
            left = right;
        }
        let [z, h, _] = root.range;
        let qa = z + h * p.value[a];
        let qb = z + h * p.value[b];
        let mut responses = vec![I::ONE; n + 1];
        for i in 0..ODDS {
            'odds: for j in 0..ODDS {
                let idx = |k: usize| (k * ODDS + i) * ODDS + j;
                if !(0..rates.len()).any(|k| self.cells[idx(k)][0].is_finite()) {
                    continue;
                }
                let x = odds(qa, i);
                let y = odds(qb, j);
                if !x.is_valid() || !y.is_valid() {
                    continue;
                }
                let Some([z, h, _]) = condition(
                    root.range,
                    p.value[a],
                    p.value[b],
                    bridges[b - 1].first,
                    x,
                    y,
                ) else {
                    continue;
                };
                let mut q = Vec::with_capacity(n);
                let mut last = I::ZERO;
                for (s, (t, bridge)) in grid.knots.iter().zip(&bridges).enumerate() {
                    let Some(v) = bridge.value(x, y, z, h, p.value[s + 1]) else {
                        continue 'odds;
                    };
                    let avg = if s == 0 {
                        I::new(0., 1.)
                    } else {
                        let Some(r) = average(last, v, t.dt, t.bend * h, self.rate_domain) else {
                            continue 'odds;
                        };
                        r
                    };
                    q.push(avg);
                    last = v;
                }
                for (k, c) in rates.iter().enumerate() {
                    let v = &mut self.cells[idx(k)];
                    if !v[0].is_finite() || predict(&q, c, &mut responses).is_none() {
                        continue;
                    }
                    for (g, &base) in v.iter_mut().zip(&bands) {
                        *g = g.max(rectangle(samples, &grid.ends, &responses, base));
                    }
                }
            }
        }
    }
}
