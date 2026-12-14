//! Additional necessary conditions on a normalized inhibition trajectory.
//! Times here are elapsed since the impulse. Let E be the last state in a
//! linear cascade with m+1 poles and q=c E^h/(1+c E^h). For a scaled
//! readout X with pre-dose level B, d=1-X/B is the convolution of q
//! (extended by zero at negative times) with the probability kernel
//! k exp(-ks), s>=0. The conditions below apply on BOTH sides of the
//! extremum, without guessing when either the input or the output turns.
use super::{add, Cascade, Filter, Row, Sample, I};

// For 0<a<=1, w>0, the increasing concave function
// F(z)=w z/(a w+(1-a)z) has a global upper tangent M z + N at z0>=0.
// The choice of z0 is entirely heuristic. The coefficients are enclosed.
pub(super) fn tangent(a: f64, w: f64, z0: f64) -> Option<(I, I)> {
    if !(a > 0. && a <= 1. && w > 0. && w <= 1. && z0 >= 0.) {
        return None;
    }
    let (a, w, z) = (I::point(a), I::point(w), I::point(z0));
    let b = I::ONE - a;
    let d2 = (a * w + b * z).square();
    let slope = a * w.square() / d2;
    let offset = b * w * z.square() / d2;
    (slope.is_valid() && offset.is_valid()).then_some((slope, offset))
}

pub(super) fn append(
    rows: &mut Vec<Row>,
    samples: &[Sample],
    i: usize,
    start: f64,
    filter: Filter,
    shape: Cascade,
) {
    let prev = &samples[i - 1];
    let curr = &samples[i];
    if prev.time <= start || curr.time <= prev.time || filter.baseline.lower() <= 0. {
        return;
    }
    let baseline = filter.baseline;
    let observed = samples[0].time <= start;
    let guess = if observed {
        samples[0].y.clamp(baseline.lower(), baseline.upper())
    } else {
        baseline.midpoint()
    };
    let u = (prev.y / guess).clamp(0., 1.);
    // sign * (X_i - M X_{i-1} - N B) <= 0. An unobserved B is relaxed
    // over its entire interval. The sign of N is not assumed.
    let mut cut = |sign: I, m: I, n: I| {
        if !m.is_valid() || !n.is_valid() {
            return;
        }
        let terms = [(i, sign), (i - 1, -sign * m), (0, -sign * n)];
        if observed {
            add(rows, &terms, I::ZERO);
        } else {
            let rhs = sign * n * baseline;
            if rhs.is_valid() {
                add(rows, &terms[..2], I::point(rhs.upper()));
            }
        }
    };
    // The convolution factors commute. Taking any pole last leaves a
    // nonnegative input, so E(t+delta)>=exp(-lambda_min delta) E(t).
    // Consequently 1-q(t+delta)<=F(1-q(t)) for w=1 and
    // a<=exp(-h lambda_min delta). This also holds before the pulse.
    // Jensen over kernel ages gives X_i/B <= F(X_{i-1}/B).
    let dt = I::point(curr.time) - I::point(prev.time);
    let a = (-I::point(shape.recovery) * dt).exp();
    if let Some((m, n)) = tangent(a.lower(), 1., u) {
        cut(I::ONE, m, n);
    }

    // E(t) is a constant times t^m times the integral of
    // exp(-t lambda.u) over the unit m-simplex. Thus E(Rs)<=R^m E(s)
    // for R>=1. Let t be the earlier time and R the ratio of times.
    // With b<=R^(-mh), q(Rs)<=q(s)/(b+(1-b)q(s)). Substitute Rs in
    // d(Rt) and bound exp(-k R(t-s)) by exp(-k(t-s)). The earlier
    // kernel has mass <=w on [0,t]. Pad the difference with q=0 and
    // apply Jensen to get d(Rt)<=R F(d(t)) for a=b. Both using an upper
    // R in front and decreasing b loosen this inequality.
    let t = I::point(prev.time) - I::point(start);
    let ratio = (I::point(curr.time) - I::point(start)) / t;
    if t.lower() <= 0. || !ratio.is_valid() || ratio.upper() < 1. {
        return;
    }
    let r = I::point(ratio.upper());
    let b = (-I::point(shape.growth) * r.ln()).exp();
    let mass = I::ONE - (-I::point(filter.rate.upper()) * t).exp();
    if !mass.is_valid() {
        return;
    }
    let w = mass.upper().min(1.);
    if let Some((slope, offset)) = tangent(b.lower(), w, (1. - u).min(w)) {
        let m = r * slope;
        cut(-I::ONE, m, I::ONE - m - r * offset);
    }
}
