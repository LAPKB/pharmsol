//! For E a convolution of positive exponentials, E(t+d)/E(t) decreases
//! with t by log concavity. It also decreases in every individual pole.
//! To see the latter, write E(t)=integral exp(-lambda*s) G(t-s) ds with
//! G the convolution of the other poles. For fixed t, increasing t to
//! t+d tilts the density of s by G(t+d-s)/G(t-s), increasing in s by
//! log concavity of G, and adds a right tail. Thus the mean of s does
//! not decrease. Since d log E / d lambda = -mean(s), the claim follows,
//! also at coinciding rates. A single pole is immediate.
//!
//! The gain cancels. A zero pulse gives zero deficiency everywhere and
//! obeys all the same homogeneous inequalities without taking a logarithm.
use super::{Cascade, I};
use crate::regions::expansion::linear::moment;

fn log_flow(poles: &[I], t: I, fast: bool) -> Option<I> {
    if poles.is_empty() || poles.len() > 9 || !t.is_valid() || t.lower() <= 0. {
        return None;
    }
    let nodes = poles
        .iter()
        .map(|&r| {
            let rate = if fast { r.upper() } else { r.lower() };
            -t * I::point(rate)
        })
        .collect::<Vec<_>>();
    let j = moment(&nodes)?;
    if j.lower() <= 0. {
        return None;
    }
    let value = j.ln() + I::point((poles.len() - 1) as f64) * t.ln();
    value.is_valid().then_some(value)
}

fn factor(log_ratio: I, exponent: f64) -> Option<f64> {
    if !log_ratio.is_valid() {
        return None;
    }
    let v = (I::point(exponent) * I::point(log_ratio.lower().min(0.))).fast_exp();
    v.is_valid().then_some(v.lower().clamp(0., 1.))
}

// For t in [x,y], shift d in [a,b], use the latest t and the fastest
// poles to minimize the log exposure ratio. Concavity in d places its
// minimum on an endpoint. This direction bounds U(t+d)/B from above.
fn recovery(poles: &[I], h: f64, y: I, a: I, b: I) -> Option<f64> {
    let base = log_flow(poles, y, true)?;
    let p = log_flow(poles, y + a, true)? - base;
    let q = log_flow(poles, y + b, true)? - base;
    factor(p.hull(q), h)
}

// At the earliest t and slowest poles an interior peak in d must be
// covered too. From a use E(s)/s^m nonincreasing. From b use the slowest
// pole last, giving E(x+d) <= E(x+b) exp(lambda_min (b-a)).
fn growth(poles: &[I], h: f64, x: I, a: I, b: I) -> Option<f64> {
    let base = log_flow(poles, x, false)?;
    let m = I::point((poles.len() - 1) as f64);
    let slow = I::point(
        poles
            .iter()
            .map(|v| v.lower())
            .fold(f64::INFINITY, f64::min),
    );
    let left = log_flow(poles, x + a, false)? + m * ((x + b) / (x + a)).ln();
    let right = log_flow(poles, x + b, false)? + slow * (b - a);
    if !left.is_valid() || !right.is_valid() {
        return None;
    }
    factor(base - I::point(left.upper().min(right.upper())), h)
}

pub(super) fn prepare(age: &[I], shape: Cascade, poles: &[I]) -> Vec<[f64; 2]> {
    let mut limits = vec![[0.; 2]; age.len()];
    for i in 2..age.len() {
        let first = age[i - 1] - age[i - 2];
        let next = age[i] - age[i - 1];
        if !first.is_valid() || !next.is_valid() || first.lower() <= 0. || next.lower() <= 0. {
            continue;
        }
        // The derivative of the truncated-exponential quantile in the
        // window length lies in [0,1]. Consequently all matched ages
        // differ by an amount between the two window lengths.
        let a = I::point(first.lower().min(next.lower()));
        let b = I::point(first.upper().max(next.upper()));
        let x = I::point(age[i - 2].lower());
        let y = I::point(age[i - 1].upper());
        let coarse = (-I::point(shape.recovery) * b).fast_exp();
        if coarse.is_valid() {
            limits[i][0] = coarse.lower().clamp(0., 1.);
        }
        if x.lower() > 0. {
            let coarse = (-I::point(shape.growth) * (I::ONE + b / age[i - 2]).ln()).fast_exp();
            if coarse.is_valid() {
                limits[i][1] = coarse.lower().clamp(0., 1.);
            }
        }
        if !poles.is_empty() {
            if let Some(v) = recovery(poles, shape.exponent, y, a, b) {
                limits[i][0] = limits[i][0].max(v);
            }
            if let Some(v) = growth(poles, shape.exponent, x, a, b) {
                limits[i][1] = limits[i][1].max(v);
            }
        }
    }
    limits
}
