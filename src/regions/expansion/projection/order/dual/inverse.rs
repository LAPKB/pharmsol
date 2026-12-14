//! If X'=k(U-X) and c=exp(-k Δ), then
//! Z_i=(X_i-c X_{i-1})/(1-c) is an average of U on the sampling interval.
//! The means are attained at ordered ages so inherit a single trough.
//! Their logit slope bounds also follow by matching quantiles of
//! the truncated exponential kernels. No differences of noisy readings
//! are treated as exact, independent observations.
use super::{add, jensen, lower, Cascade, Filter, Row, Sample, I};
mod slopes;

// Each linear form is written in the unobserved residuals e = X-y.
// Keeping its observed component separate avoids multiplying a wide
// interval coefficient by the entire baseline on every dual sweep.
struct Form {
    intercept: I,
    centered: Option<(I, I)>,
    terms: Vec<(usize, I)>,
}
impl Form {
    fn sample(j: usize, y: f64) -> Self {
        Self {
            intercept: I::point(y),
            centered: None,
            terms: vec![(j, I::ONE)],
        }
    }
    // Return k*Z rather than Z. As k tends to zero this is a divided
    // difference, with bounded coefficients. Both k/(1-exp(-k dt)) and
    // -k/(exp(k dt)-1) increase with k, by exp(t) >= 1+t. Evaluate at
    // the two slab endpoints, also for the intercept if both y>=0.
    fn mean(i: usize, k: I, dt: I, data: &[Sample], refine: bool) -> Option<Self> {
        let end = |rate: f64| {
            let r = I::point(rate);
            let c = (-r * dt).exp();
            if !c.is_valid() || c.upper() >= 1. {
                return None;
            }
            let w = r * c / (I::ONE - c);
            let y = I::point(data[i].y);
            let base = r * y + w * (y - I::point(data[i - 1].y));
            (w.is_valid() && base.is_valid()).then_some((r + w, -w, base))
        };
        let l = end(k.lower())?;
        let r = end(k.upper())?;
        let a = l.0.hull(r.0);
        let b = l.1.hull(r.1);
        let intercept = if data[i].y >= 0. && data[i - 1].y >= 0. {
            l.2.hull(r.2)
        } else {
            a * I::point(data[i].y) + b * I::point(data[i - 1].y)
        };
        // For w=k/(exp(k dt)-1), -1/2 <= w' <= 0 by sinh(x)>=x and
        // exp(-x)>=1-x. Keep the *same* k-midpoint in every mean. The
        // point and derivative intervals also work for mixed signs.
        let centered = if refine {
            let y = I::point(data[i].y);
            let slope = y + I::new(-0.5, 0.) * (y - I::point(data[i - 1].y));
            end(k.midpoint()).map(|x| (x.2, slope))
        } else {
            None
        };
        Some(Self {
            intercept,
            centered,
            terms: vec![(i, a), (i - 1, b)],
        })
    }
}
fn inequality(rows: &mut Vec<Row>, terms: &[(&Form, I)], rhs: I, step: Option<I>) {
    let mut list = vec![];
    let mut level = rhs;
    for &(z, a) in terms {
        level = level - a * z.intercept;
        for &(i, c) in &z.terms {
            list.push((i, a * c));
        }
    }
    if let Some(step) = step {
        let (mut center, mut slope) = (rhs, I::ZERO);
        for &(z, a) in terms {
            let (m, d) = z.centered.unwrap_or((z.intercept, I::ZERO));
            center = center - a * m;
            slope = slope - a * d;
        }
        let tight = center + step * slope;
        if tight.is_valid() && level.is_valid() {
            let overlap = I::new(
                tight.lower().max(level.lower()),
                tight.upper().min(level.upper()),
            );
            if overlap.is_valid() {
                level = overlap;
            }
        }
    }
    if level.is_valid() && list.iter().all(|(_, v)| v.is_valid()) {
        add(rows, &list, level)
    }
}

fn one_slab(
    data: &[Sample],
    errors: &[Sample],
    age: &[I],
    baseline: I,
    k: I,
    (limits, refine): (&[[f64; 2]], bool),
    best: f64,
) -> Option<f64> {
    let one = I::ONE;
    let zero = I::ZERO;
    let n = data.len();
    let b = Form::sample(0, data[0].y);
    let mut rows = vec![];
    inequality(&mut rows, &[(&b, one)], I::point(baseline.upper()), None);
    inequality(&mut rows, &[(&b, -one)], -I::point(baseline.lower()), None);
    let mid = I::point(k.midpoint());
    let step = refine.then(|| k - mid);
    let b = Form {
        intercept: k * b.intercept,
        centered: Some((mid * b.intercept, b.intercept)),
        terms: vec![(0, k)],
    };
    let mut means = vec![];
    let mut extra = vec![];
    for i in 1..n {
        let dt = age[i] - age[i - 1];
        if !dt.is_valid() || dt.lower() <= 0. {
            return None;
        }
        let z = Form::mean(i, k, dt, data, refine)?;
        inequality(&mut rows, &[(&z, -one)], zero, step);
        inequality(&mut rows, &[(&z, one), (&b, -one)], zero, step);
        if i >= 2 {
            let [recovery, growth] = limits[i];
            let prev: &Form = means.last()?;
            let base = k.midpoint() * data[0].y.clamp(baseline.lower(), baseline.upper());
            let xi = (prev.intercept.midpoint() / base).clamp(0., 1.);
            if let Some((m, l)) = jensen::tangent(recovery, 1., xi) {
                // U_later/B <= F_a(U_earlier/B).
                inequality(&mut extra, &[(&z, one), (prev, -m), (&b, -l)], zero, step);
            }
            if let Some((m, l)) = jensen::tangent(growth, 1., 1. - xi) {
                // 1-U_later/B <= F_a(1-U_earlier/B).
                inequality(
                    &mut extra,
                    &[(&z, -one), (prev, m), (&b, one - m - l)],
                    zero,
                    step,
                );
            }
        }
        means.push(z);
    }
    let base = rows.len();
    let mut result = f64::INFINITY;
    // Search all possible sample turns of the *input averages*. The
    // response need not attain its own minimum on the same interval.
    for turn in 0..means.len() {
        rows.truncate(base);
        for i in 1..means.len() {
            let a = if i <= turn { one } else { -one };
            inequality(
                &mut rows,
                &[(&means[i], a), (&means[i - 1], -a)],
                zero,
                step,
            );
        }
        let value = lower(errors, &rows, &extra, &[], result.min(best))?;
        result = result.min(value);
        if result == 0. {
            break;
        }
    }
    result.is_finite().then_some(result)
}
pub(in super::super) fn recover(
    data: &[Sample],
    start: f64,
    filter: Filter,
    shape: Cascade,
    slabs: usize,
    poles: &[I],
) -> Option<f64> {
    if data.len() < 3
        || !filter.trough
        || data[0].time > start
        || data[1].time <= start
        || filter.baseline.lower() <= 0.
        || filter.rate.lower() <= 0.
    {
        return None;
    }
    let errors = data
        .iter()
        .map(|r| Sample {
            time: r.time,
            y: 0.,
            variance: r.variance,
        })
        .collect::<Vec<_>>();
    let mut age = data
        .iter()
        .map(|x| I::point(x.time) - I::point(start))
        .collect::<Vec<_>>();
    age[0] = I::ZERO;
    if age.iter().any(|t| !t.is_valid()) {
        return None;
    }
    let limits = slopes::prepare(&age, shape, poles);
    let (a, b) = (filter.rate.lower(), filter.rate.upper());
    let mut left = a;
    let mut best = f64::INFINITY;
    for i in 1..=slabs {
        let right = if i == slabs {
            b
        } else {
            let cut = (a.ln() + (b.ln() - a.ln()) * i as f64 / slabs as f64).exp();
            if !cut.is_finite() {
                return None;
            }
            cut.clamp(left, b)
        };
        let single = one_slab(
            data,
            &errors,
            &age,
            filter.baseline,
            I::new(left, right),
            (&limits, !poles.is_empty()),
            best,
        )?;
        best = best.min(single);
        if best == 0. || right == b {
            break;
        }
        left = right;
    }
    best.is_finite().then_some(best)
}
