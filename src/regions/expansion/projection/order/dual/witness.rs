//! A single dual witness across all possible turns, for group distances.
//! The minimum of several turn-specific cost bounds would not identify
//! a single shifted measurement vector valid at every parameter point.
use super::super::{chain, Filter, Table};
use super::{add, curvature, jensen, Row, Sample, I};

pub(in super::super::super) fn shift(
    rhs: &Table<'_>,
    filters: &[Option<Filter>],
    root: usize,
    output: (usize, I),
    start: f64,
    data: &[(f64, f64, I)],
) -> Option<(f64, Vec<I>)> {
    let (state, factor) = output;
    let mut filter = chain(filters, state, root)?;
    filter.baseline = filter.baseline * factor;
    let baseline = filter.baseline;
    if data.is_empty()
        || !baseline.is_valid()
        || baseline.lower() < 0.
        || data.windows(2).any(|s| s[1].0 < s[0].0)
    {
        return None;
    }
    let samples = data
        .iter()
        .map(|&(time, y, variance)| Sample { time, y, variance })
        .collect::<Vec<_>>();
    let cascade = rhs.cascade(state, root, filters);
    let mut rows = vec![];
    let observed = samples[0].time <= start;
    let (one, zero) = (I::ONE, I::ZERO);
    for (i, s) in samples.iter().enumerate() {
        add(&mut rows, &[(i, -one)], zero);
        if s.time <= start {
            add(&mut rows, &[(i, one)], I::point(baseline.upper()));
            add(&mut rows, &[(i, -one)], -I::point(baseline.lower()));
        } else if filter.trough {
            if observed {
                add(&mut rows, &[(i, one), (0, -one)], zero);
            } else {
                add(&mut rows, &[(i, one)], I::point(baseline.upper()));
            }
        }
        let t = if i == 0 {
            start
        } else {
            samples[i - 1].time.max(start)
        };
        let dt = I::point(s.time.max(start)) - I::point(t);
        if !dt.is_valid() {
            return None;
        }
        if i > 0 && dt == zero {
            add(&mut rows, &[(i, one), (i - 1, -one)], zero);
            add(&mut rows, &[(i, -one), (i - 1, one)], zero);
            continue;
        }
        let atten = (-filter.rate * dt).fast_exp();
        if !atten.is_valid() {
            return None;
        }
        let l = I::point(atten.lower().clamp(0., 1.));
        if i == 0 {
            if !observed && filter.trough {
                add(&mut rows, &[(0, -one)], -l * I::point(baseline.lower()));
            }
            continue;
        }
        add(&mut rows, &[(i - 1, l), (i, -one)], zero);
        if filter.trough {
            if observed {
                add(&mut rows, &[(i, one), (i - 1, -l), (0, l - one)], zero);
            } else {
                add(
                    &mut rows,
                    &[(i, one), (i - 1, -l)],
                    (one - l) * I::point(baseline.upper()),
                );
            }
            if let Some(shape) = cascade {
                jensen::append(&mut rows, &samples, i, start, filter, shape);
            }
        }
    }
    if let Some(shape) = cascade {
        // Only unconditional curvature rows. Drop all returned triples:
        // their lower chords require an assumed turn.
        let _ = curvature::prepare(&mut rows, &samples, start, filter, shape);
    }
    witness(&samples, &rows)
}

fn witness(s: &[Sample], rows: &[Row]) -> Option<(f64, Vec<I>)> {
    // Floating point only selects nonnegative multipliers.
    let mut lambda = vec![0.; rows.len()];
    let mut x = s.iter().map(|v| v.y).collect::<Vec<_>>();
    let norm = rows
        .iter()
        .map(|r| {
            r.terms
                .iter()
                .map(|&(i, c)| c.midpoint().powi(2) * s[i].variance.midpoint())
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    for _ in 0..64 {
        let mut largest = 0_f64;
        for ((r, l), &a) in rows.iter().zip(&mut lambda).zip(&norm) {
            if a <= 0. || !a.is_finite() {
                continue;
            }
            let residual = r
                .terms
                .iter()
                .map(|&(i, c)| c.midpoint() * x[i])
                .sum::<f64>()
                - r.rhs.midpoint();
            let candidate = (*l + residual / a).max(0.);
            let d = candidate - *l;
            if !d.is_finite() || d == 0. {
                continue;
            }
            *l = candidate;
            largest = largest.max(d.abs() * a.sqrt());
            for &(i, c) in &r.terms {
                x[i] -= d * c.midpoint() * s[i].variance.midpoint();
            }
        }
        if largest < 1e-10 {
            break;
        }
    }
    // For C μ <= b and z=C^T lambda, complete the square to obtain
    // 1/2 ||y-μ||²_{Σ^-1} >= g + 1/2 ||y-Σz-μ||²_{Σ^-1},
    // g = y^T z - z^T Σ z/2 - lambda^T b. Every entry below is
    // outward. If g cannot be proved positive, drop the entire shift.
    let mut z = vec![I::ZERO; s.len()];
    let mut g = I::ZERO;
    for (r, value) in rows.iter().zip(lambda) {
        if !value.is_finite() || value < 0. {
            return None;
        }
        let l = I::point(value);
        g = g - l * r.rhs;
        for &(i, c) in &r.terms {
            z[i] = z[i] + l * c;
        }
    }
    let mut shifted = Vec::with_capacity(s.len());
    for (x, p) in s.iter().zip(z) {
        let y = I::point(x.y);
        g = g + y * p - I::point(0.5) * x.variance * p.square();
        let target = y - x.variance * p;
        if !target.is_valid() {
            return None;
        }
        shifted.push(target);
    }
    (g.is_valid() && g.lower() > 0.).then_some((g.lower(), shifted))
}
