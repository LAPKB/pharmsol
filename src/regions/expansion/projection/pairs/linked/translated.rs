//! Intersect an individual convolution witness with the residual
//! contrasts at the same parameter site. The common baseline is
//! retained as a physical interval. Neither the winning normal nor
//! the best witness multiplier has to be common to different leaves.
use super::super::{group::residual_difference, positive};
use super::{
    order::{self, Normal, Translations},
    Age, Conditioned, Domain, Pair, RegionalModel, Sample, Subject, I,
};

const WEIGHTS: [(f64, f64); 5] = [(1., 1.), (3., 1.), (1., 3.), (15., 1.), (1., 15.)];
// Any nonnegative choices give valid lower bounds. The products
// t(2-t) here are exact binary fractions.
const TRIALS: [(f64, f64); 6] = [
    (1., 1.),
    (0., 0.),
    (0.5, 0.75),
    (1.5, 0.75),
    (2., 0.),
    (4., -8.),
];

pub(super) fn eligible(samples: &[Sample]) -> bool {
    (2..=64).contains(&samples.len())
        && samples[0].age == Age::Baseline
        && samples.iter().any(|s| s.age != Age::Baseline)
}

mod compact;
pub(super) use compact::Family;

// Limit table work without discarding an entire crowded slab.
// Pack each eligible subject before moving on to the next one.
pub(super) fn selected(
    subjects: &[Option<Subject<'_>>],
    splits: &[usize],
    slot: usize,
) -> Vec<bool> {
    let mut ids = subjects
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref().filter(|s| eligible(&s.samples[slot])).map(|_| i))
        .collect::<Vec<_>>();
    ids.sort_by_key(|&i| std::cmp::Reverse(splits[i]));
    let mut keep = vec![false; subjects.len()];
    for i in ids.into_iter().take(32) {
        keep[i] = true;
    }
    keep
}

fn lower(v: I) -> f64 {
    if v.is_valid() {
        v.lower().max(0.)
    } else {
        0.
    }
}

struct Data<'a> {
    index: usize,
    subject: Subject<'a>,
    base: I,
    first: Sample,
    normals: &'a Translations,
    gain: f64,
}

// Every retained sample must be the same observation on the local
// search box and on the extra common cell. No cross-block indexing.
fn compatible(a: &[Sample], b: &[Sample]) -> bool {
    eligible(a)
        && a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.time == y.time && x.age == y.age && x.y == y.y && x.variance == y.variance
        })
}

fn single(first: Sample, base: I, shifts: &[(I, I)]) -> f64 {
    let mut min = f64::INFINITY;
    let residual = (first.y - base) / first.variance.sqrt();
    for &(gain, a) in shifts {
        let mut cost = lower(gain);
        // Sorted gains are unconditional lower bounds on their leaves.
        if cost >= min {
            break;
        }
        for (t, w) in TRIALS {
            let error = residual - I::point(t) * a;
            cost = cost.max(lower(I::point(w) * gain + I::point(0.5) * error.square()));
        }
        min = min.min(cost);
    }
    if min.is_finite() {
        min
    } else {
        0.
    }
}

struct Contrast {
    index: usize,
    range: I,
}

fn contrasts(
    forward: &Pair<'_>,
    reverse: &Pair<'_>,
    slot: usize,
    left: I,
    right: I,
) -> Vec<Contrast> {
    let x = &forward.a.samples[slot];
    let y = &forward.b.samples[slot];
    let mut out = vec![];
    for (i, p) in x.iter().enumerate() {
        if p.age == Age::Baseline {
            continue;
        }
        // Match by exact age and occurrence. Reusing the same peer
        // reading twice would spend its squared residual twice.
        let occurrence = x[..i].iter().filter(|r| r.age == p.age).count();
        let Some(q) = y.iter().filter(|r| r.age == p.age).nth(occurrence) else {
            continue;
        };
        let Some(l) = residual_difference(reverse, slot, q, p, left) else {
            continue;
        };
        let Some(h) = residual_difference(forward, slot, p, q, right) else {
            continue;
        };
        let range = I::new(l, -h);
        if range.is_valid() {
            out.push(Contrast { index: i, range });
        }
    }
    out
}

fn distance(shift: &Normal, axis: &[Contrast], t: I) -> I {
    let mut d = I::ZERO;
    for c in axis {
        let next = d + (c.range - t * shift.vector[c.index]).square();
        if next.is_valid() {
            d = next;
        }
    }
    I::point(0.5) * d
}

// u C_i + v C_j, with one common baseline B, translated reading y_i'
// and unshifted y_j. Complete the joint square in B. The post-baseline
// contrast gets weight uv/(u+v) by weighted Cauchy-Schwarz.
struct Quadratic {
    u: I,
    v: I,
    post: I,
    fraction: I,
    gap: I,
    precision: I,
    a: I,
    b: I,
}
impl Quadratic {
    fn new((u, v): (f64, f64), x: Sample, y: Sample) -> Self {
        let (u, v) = (I::point(u), I::point(v));
        let a = u / x.variance;
        let b = v / y.variance;
        let s = a + b;
        Self {
            u,
            v,
            post: u * v / (u + v),
            fraction: a / s,
            gap: I::point(0.5) * a * b / s,
            precision: I::point(0.5) * s,
            a,
            b,
        }
    }
    fn score(&self, base: I, y: I, delta: I, translated: I, dist: I) -> f64 {
        let center = y + self.fraction * delta;
        let rest = self.u * translated + self.post * dist;
        let old =
            lower(rest + self.gap * delta.square() + self.precision * (base - center).square());
        // For a cluster, x-y lies in the interval delta. Put z=B-y.
        // Over this box the baseline cost is a dist(z,delta)^2+b z^2
        // divided by two. Project the unconstrained minimizer onto
        // the interval of z and evaluate both terms there.
        let z = base - y;
        if !delta.is_valid() || !z.is_valid() {
            return old;
        }
        let free = self.fraction * I::point(0f64.clamp(delta.lower(), delta.upper()));
        if !free.is_valid() {
            return old;
        }
        let clip = |v: f64| v.clamp(z.lower(), z.upper());
        let at = I::new(clip(free.lower()), clip(free.upper()));
        old.max(lower(
            rest + I::point(0.5) * (self.a * (at - delta).square() + self.b * at.square()),
        ))
    }
}

// For each actual site some retained normal a with scalar g covers
// r_i, the standardized residual. For t >= 0,
// C_i >= t(2-t)g + ||r_i-t a||²/2. For every matched post-baseline
// coordinate r_i-r_j lies in its contrast interval, so the two
// remaining squared norms dominate the distance of t a to the
// interval, times uv/(2(u+v)). Other coordinates are dropped.
// Maximize over t on EACH leaf, then minimize over the closed cover.
fn directed(a: &Data<'_>, b: &Data<'_>, base: I, axis: &[Contrast]) -> [f64; 5] {
    let (x, y) = (a.first, b.first);
    let delta = x.y - y.y;
    let sd = x.variance.sqrt();
    let weights = WEIGHTS.map(|w| Quadratic::new(w, x, y));
    let mut minimum = [f64::INFINITY; 5];
    for shift in a.normals {
        let g = I::point(lower(shift.gain).max(a.gain));
        let mut best = weights
            .each_ref()
            .map(|q| lower(q.u * g + q.v * I::point(b.gain)));
        if best.iter().zip(minimum).all(|(&x, y)| x >= y) {
            break;
        }
        let offset = sd * shift.vector[0];
        for (t, w) in TRIALS {
            let t = I::point(t);
            let translated = I::point(w) * shift.gain;
            let difference = delta - t * offset;
            let dist = distance(shift, axis, t);
            for (i, q) in weights.iter().enumerate() {
                if best[i] < minimum[i] {
                    best[i] = best[i].max(q.score(base, y.y, difference, translated, dist));
                }
            }
        }
        for (v, c) in minimum.iter_mut().zip(best) {
            *v = v.min(c);
        }
    }
    minimum.map(|x| if x.is_finite() { x } else { 0. })
}

pub(super) fn bounds(
    model: &RegionalModel,
    omit: &[bool],
    slot: usize,
    cell: &Domain,
    local: &[Option<Subject<'_>>],
    normals: &[Family],
) -> Conditioned {
    let n = local.len();
    let params = cell.iter().map(|&(l, h)| I::new(l, h)).collect::<Vec<_>>();
    let mut gains = vec![0.; n];
    let mut pairs = vec![];
    let eq = &model.equations;
    let mut rows = vec![];
    for (i, shifts) in normals.iter().enumerate() {
        if shifts.is_empty() {
            continue;
        }
        let Some(subject) = Subject::new(eq, &model.subjects[i].1, omit, &params) else {
            continue;
        };
        let samples = &subject.samples[slot];
        let Some(source) = &local[i] else {
            continue;
        };
        if !compatible(samples, &source.samples[slot])
            || shifts.pairs.iter().any(|r| r.vector.len() != samples.len())
        {
            continue;
        }
        let Some((state, factor)) = subject.outputs.output(slot) else {
            continue;
        };
        let Some(filter) = order::chain(&subject.rows, state, subject.root).filter(|f| f.trough)
        else {
            continue;
        };
        let Some(base) = positive(filter.baseline * factor) else {
            continue;
        };
        let first = samples[0];
        gains[i] = single(first, base, &shifts.singles);
        rows.push(Data {
            index: i,
            subject,
            base,
            first,
            normals: &shifts.pairs,
            gain: gains[i],
        });
    }
    for (k, a) in rows.iter().enumerate() {
        for b in &rows[..k] {
            let forward = Pair::new(eq, &a.subject, &b.subject);
            let reverse = Pair::new(eq, &b.subject, &a.subject);
            if !forward
                .ratio(slot, Age::Baseline)
                .is_some_and(|(r, _)| r == I::ONE)
            {
                continue;
            }
            let base = I::new(
                a.base.lower().max(b.base.lower()),
                a.base.upper().min(b.base.upper()),
            );
            if !base.is_valid() {
                continue;
            }
            let ab = contrasts(&forward, &reverse, slot, a.base, b.base);
            let ba = contrasts(&reverse, &forward, slot, b.base, a.base);
            let mut floors = directed(a, b, base, &ab);
            let [s, t, u, v, w] = directed(b, a, base, &ba);
            for (x, y) in floors.iter_mut().zip([s, u, t, w, v]) {
                *x = x.max(y);
            }
            pairs.push((a.index, b.index, floors));
        }
    }
    (gains, pairs)
}
