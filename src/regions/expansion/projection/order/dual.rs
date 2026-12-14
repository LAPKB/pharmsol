//! Dual lower bound for weighted squared error under shape constraints.
//! Floating-point coordinate ascent only chooses nonnegative multipliers.
//! Any such choice is valid after re-evaluation in interval arithmetic.
use super::{filters::Cascade, Filter, Sample, I};
mod curvature;
mod inverse;
pub(super) use inverse::recover;
mod jensen;
mod witness;
pub(in super::super) use witness::shift as group_shift;

struct Row {
    terms: Vec<(usize, I)>,
    rhs: I,
}
fn add(rows: &mut Vec<Row>, terms: &[(usize, I)], rhs: I) {
    let mut row = Row { terms: vec![], rhs };
    for &(j, c) in terms {
        if let Some((_, w)) = row.terms.iter_mut().find(|(i, _)| *i == j) {
            *w = *w + c;
        } else {
            row.terms.push((j, c));
        }
    }
    rows.push(row);
}

// Cx <= b, z=C^T lambda. Completing the square in
// 1/2 ||x-y||^2_{Sigma^{-1}} + z^T x - lambda^T b
// gives y^T z - 1/2 z^T Sigma z - lambda^T b.
fn lower(samples: &[Sample], rows: &[Row], extra: &[Row], shape: &[Row], best: f64) -> Option<f64> {
    let all = || rows.iter().chain(extra).chain(shape);
    let mut lambda = vec![0.; rows.len() + extra.len() + shape.len()];
    let mut x = samples.iter().map(|r| r.y).collect::<Vec<_>>();
    let curvature = all()
        .map(|row| {
            row.terms
                .iter()
                .map(|&(i, c)| c.midpoint().powi(2) * samples[i].variance.midpoint())
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    let mut sweep = |n: usize, steps: usize, lambda: &mut [f64]| {
        for _ in 0..steps {
            let mut largest = 0_f64;
            for ((r, l), &a) in all().take(n).zip(lambda.iter_mut()).zip(&curvature) {
                if a <= 0. || !a.is_finite() {
                    continue;
                }
                let residual = r
                    .terms
                    .iter()
                    .map(|&(i, c)| c.midpoint() * x[i])
                    .sum::<f64>()
                    - r.rhs.midpoint();
                let next = (*l + residual / a).max(0.);
                let step = next - *l;
                if step == 0. || !step.is_finite() {
                    continue;
                }
                *l = next;
                largest = largest.max(step.abs() * a.sqrt());
                for &(i, c) in &r.terms {
                    x[i] -= step * c.midpoint() * samples[i].variance.midpoint();
                }
            }
            if largest < 1e-10 {
                break;
            }
        }
    };
    // Keep the original certificate even when a new cut is ill-conditioned
    // or a short warm-started solve misses the optimum. If this turn already
    // cannot lower the running minimum no further work on it is needed.
    sweep(rows.len(), 96, &mut lambda);
    let mut bound = verify(samples, rows.iter(), &lambda)?;
    let mut n = rows.len();
    for cuts in [extra, shape] {
        if !cuts.is_empty() && bound < best {
            n += cuts.len();
            sweep(n, 32, &mut lambda);
            bound = bound.max(verify(samples, all().take(n), &lambda).unwrap_or(0.));
        }
    }
    Some(bound)
}

fn verify<'a>(
    samples: &[Sample],
    rows: impl Iterator<Item = &'a Row>,
    lambda: &[f64],
) -> Option<f64> {
    let mut z = vec![I::ZERO; samples.len()];
    let mut bound = I::ZERO;
    for (r, &value) in rows.zip(lambda) {
        if !value.is_finite() || value < 0. {
            return None;
        }
        let l = I::point(value);
        for &(i, c) in &r.terms {
            z[i] = z[i] + l * c;
        }
        bound = bound - l * r.rhs;
    }
    for (s, w) in samples.iter().zip(z) {
        bound = bound + I::point(s.y) * w - I::point(0.5) * s.variance * w.square();
    }
    bound.is_valid().then_some(bound.lower().max(0.))
}

pub(super) fn gain(
    samples: &[Sample],
    start: f64,
    filter: Filter,
    cascade: Option<Cascade>,
) -> Option<f64> {
    if samples.is_empty() || samples.windows(2).any(|p| p[1].time < p[0].time) {
        return None;
    }
    let one = I::ONE;
    let zero = I::ZERO;
    let baseline = filter.baseline;
    let mut rows = vec![];
    let mut extra = vec![];
    let observed_start = samples[0].time <= start;
    for (i, s) in samples.iter().enumerate() {
        add(&mut rows, &[(i, -one)], zero);
        // Initial predictions up to and including the impulse are the
        // same unknown baseline. It is the first *prediction*, never y_0.
        if s.time <= start {
            add(&mut rows, &[(i, one)], I::point(baseline.upper()));
            add(&mut rows, &[(i, -one)], -I::point(baseline.lower()));
        } else if filter.trough {
            if observed_start {
                add(&mut rows, &[(i, one), (0, -one)], zero);
            } else {
                add(&mut rows, &[(i, one)], I::point(baseline.upper()));
            }
        }
        let from = if i == 0 {
            start
        } else {
            samples[i - 1].time.max(start)
        };
        let dt = I::point(s.time.max(start)) - I::point(from);
        let attenuation = (-filter.rate * dt).exp();
        if !attenuation.is_valid() {
            return None;
        }
        let l = I::point(attenuation.lower().clamp(0., 1.));
        if i == 0 {
            if !observed_start && filter.trough {
                add(&mut rows, &[(0, -one)], -l * I::point(baseline.lower()));
            }
            continue;
        }
        if dt == zero {
            add(&mut rows, &[(i, one), (i - 1, -one)], zero);
            add(&mut rows, &[(i, -one), (i - 1, one)], zero);
            continue;
        }
        // Nonnegative driving input gives x_i >= l*x_{i-1}. For a
        // trough the input is also <= B. Apply the same inequality to
        // B-x, retaining the very same B when observed at baseline.
        add(&mut rows, &[(i - 1, l), (i, -one)], zero);
        if filter.trough {
            if let Some(shape) = cascade {
                jensen::append(&mut extra, samples, i, start, filter, shape);
            }
            if observed_start {
                add(&mut rows, &[(i, one), (i - 1, -l), (0, l - one)], zero);
            } else {
                add(
                    &mut rows,
                    &[(i, one), (i - 1, -l)],
                    (one - l) * I::point(baseline.upper()),
                );
            }
        }
    }
    // A continuous single extremum gives a discrete turn on one of the
    // sampled indices, including the first and last. Every turn is needed.
    let base = rows.len();
    let mut shape = vec![];
    let triples = cascade
        .map(|c| curvature::prepare(&mut shape, samples, start, filter, c))
        .unwrap_or_default();
    let fixed = shape.len();
    let mut best = f64::INFINITY;
    for turn in 0..samples.len() {
        rows.truncate(base);
        for j in 1..samples.len() {
            let descending = (j <= turn) == filter.trough;
            let sign = if descending { one } else { -one };
            add(&mut rows, &[(j, sign), (j - 1, -sign)], zero);
        }
        shape.truncate(fixed);
        for triple in &triples {
            triple.append(&mut shape, turn);
        }
        best = best.min(lower(samples, &rows, &extra, &shape, best)?);
        if best == 0. {
            break;
        }
    }
    best.is_finite().then_some(best)
}
