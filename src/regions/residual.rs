//! Use one displacement for every measurement and occasion of a patient.
//! A short residual fit selects a tangent. Only the interval evaluation of
//! that tangent enters the bound, so convergence of this fit is immaterial.
use super::{affine::A, Interval as I, LogPlane};

pub(super) struct Row {
    /// Standardized observation minus prediction, reversed for ALOQ.
    pub z: A,
    /// Uncensored rows use the normal density. Others use log Phi(z).
    pub log_sd: Option<I>,
}

pub(super) fn enclose(rows: &[Row], d: usize, normalizer: I) -> Option<LogPlane> {
    let mut total = A::zero();
    let mut interval = I::ZERO;
    for row in rows {
        if let Some(log_sd) = row.log_sd {
            let c = normalizer + log_sd;
            total = total.add(&row.z.square().scale(I::point(-0.5)).sub(&A::constant(c)));
            interval = interval + I::point(-0.5) * row.z.range().square() - c;
        } else {
            total = total.add(&row.z.log_phi(normalizer));
            interval = interval + row.z.range().log_phi();
        }
    }
    let mut result = total.plane(d)?;
    if interval.is_valid() {
        result.upper = result.upper.min(interval.upper());
    }
    if !result.upper.is_finite() {
        return None;
    }
    if rows.iter().all(|r| r.z.b.is_empty()) {
        return Some(result);
    }
    let planes = rows
        .iter()
        .map(|r| r.z.plane(d))
        .collect::<Option<Vec<_>>>()?;
    let Some(u) = project(rows, &planes, d) else {
        return Some(result);
    };
    let mut support = A::zero();
    for (row, p) in rows.iter().zip(&planes) {
        let t = I::point(target(row, p, &u));
        // For each concave log density f, f(z) <= f(t)+f'(t)(z-t).
        // Recompute values and derivatives with outward rounding. The
        // numerical gradient used in project() is never trusted here.
        let (f, derivative) = if let Some(log_sd) = row.log_sd {
            (I::point(-0.5) * t.square() - normalizer - log_sd, -t)
        } else {
            let c = t.log_phi();
            (c, (I::point(-0.5) * t.square() - normalizer - c).exp())
        };
        let term = row
            .z
            .sub(&A::constant(t))
            .scale(derivative)
            .add(&A::constant(f));
        support = support.add(&term);
    }
    // Sum slopes *before* maximizing. Opposing directions can cancel.
    let bound = support.range();
    if bound.is_valid() {
        result.upper = result.upper.min(bound.upper());
        if let Some(t) = support.plane(d) {
            let intercept = (I::point(t.center) + I::point(t.error)).upper();
            if intercept.is_finite() {
                result.tangent = Some(super::LogTangent {
                    intercept,
                    slopes: t.slopes,
                });
            }
        }
    }
    result.proposal = Some(u);
    Some(result)
}

fn target(row: &Row, p: &LogPlane, u: &[f64]) -> f64 {
    let c = p.center + p.slopes.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
    relaxed_residual(row, c, p.error)
}

fn relaxed_residual(row: &Row, c: f64, error: f64) -> f64 {
    if row.log_sd.is_some() {
        // Closest feasible residual to zero in the affine relaxation.
        c.signum() * (c.abs() - error).max(0.)
    } else {
        c + error
    }
}

fn derivative(row: &Row, c: f64, error: f64) -> f64 {
    let t = relaxed_residual(row, c, error);
    if row.log_sd.is_some() {
        -t
    } else if t < -8. {
        -t - 1. / t
    } else {
        use std::f64::consts::{FRAC_1_SQRT_2, TAU};
        2. * (-0.5 * t * t).exp() / (TAU.sqrt() * statrs::function::erf::erfc(-t * FRAC_1_SQRT_2))
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// The relaxed log density has curvature in [-1,0] in standardized
// residual coordinates. A lower quadratic model at the center is
// g.(B u) - ||B u||^2/2. Solve ||B u - g|| by column-scaled CGLS,
// stopping at the first face. No normal matrix, inverse or full-rank
// assumption is needed. The subsequent sweeps handle the box constraints.
fn joint_step(rows: &[Row], planes: &[LogPlane], diag: &[f64]) -> Option<Vec<f64>> {
    let d = diag.len();
    if d < 2
        || rows.len() < 2
        || !planes
            .iter()
            .any(|p| p.slopes.iter().filter(|&&b| b != 0.).nth(1).is_some())
    {
        return None;
    }
    let inv = diag
        .iter()
        .map(|&v| {
            if v > 0. && v.is_finite() {
                1. / v.sqrt()
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    let mut residual = rows
        .iter()
        .zip(planes)
        .map(|(r, p)| derivative(r, p.center, p.error))
        .collect::<Vec<_>>();
    let transpose = |x: &[f64], out: &mut [f64]| {
        out.fill(0.);
        for (p, &y) in planes.iter().zip(x) {
            for (s, &b) in out.iter_mut().zip(&p.slopes) {
                *s += y * b;
            }
        }
        for (s, v) in out.iter_mut().zip(&inv) {
            *s *= v;
        }
    };
    let mut u = vec![0.; d];
    let mut gradient = vec![0.; d];
    transpose(&residual, &mut gradient);
    let mut direction = gradient.clone();
    let mut delta = vec![0.; d];
    let mut response = vec![0.; planes.len()];
    let mut norm = dot(&gradient, &gradient);
    if !(norm > 0. && norm.is_finite()) {
        return None;
    }
    let threshold = norm * 1e-26;
    for _ in 0..d.min(planes.len()).min(12) {
        for j in 0..d {
            delta[j] = direction[j] * inv[j];
        }
        for (v, p) in response.iter_mut().zip(planes) {
            *v = dot(&p.slopes, &delta);
        }
        let length = dot(&response, &response);
        if !(length > 0. && length.is_finite()) {
            break;
        }
        let alpha = norm / length;
        let edge = delta
            .iter()
            .zip(&u)
            .filter(|(v, _)| **v != 0.)
            .map(|(&v, &x)| (v.signum() - x) / v)
            .fold(f64::INFINITY, f64::min);
        let step = alpha.min(edge);
        if !(step > 0. && step.is_finite()) {
            break;
        }
        for j in 0..d {
            u[j] = (u[j] + step * delta[j]).clamp(-1., 1.);
        }
        if step >= edge {
            break;
        }
        for (e, v) in residual.iter_mut().zip(&response) {
            *e -= step * v;
        }
        transpose(&residual, &mut gradient);
        let next = dot(&gradient, &gradient);
        if !next.is_finite() || next <= threshold {
            break;
        }
        for j in 0..d {
            direction[j] = gradient[j] + (next / norm) * direction[j];
        }
        norm = next;
    }
    u.iter().all(|v| v.is_finite()).then_some(u)
}

fn project(rows: &[Row], planes: &[LogPlane], d: usize) -> Option<Vec<f64>> {
    // One diagonal curvature bound per coordinate. A large response to
    // one parameter must not make steps in unrelated parameters tiny.
    // These are search scales, never assumptions used in verification.
    let diag = (0..d)
        .map(|j| planes.iter().map(|p| p.slopes[j].powi(2)).sum::<f64>())
        .collect::<Vec<_>>();
    if !diag.iter().any(|&v| v > 0. && v.is_finite()) {
        return None;
    }
    let mut u = joint_step(rows, planes, &diag).unwrap_or_else(|| vec![0.; d]);
    let mut fitted = planes
        .iter()
        .map(|p| p.center + dot(&p.slopes, &u))
        .collect::<Vec<_>>();
    for sweep in 0..12 {
        let mut step = 0_f64;
        for i in 0..d {
            let j = if sweep % 2 == 0 { i } else { d - i - 1 };
            if !(diag[j] > 0. && diag[j].is_finite()) {
                continue;
            }
            let mut gradient = 0.;
            for ((row, p), &c) in rows.iter().zip(planes).zip(&fitted) {
                if p.slopes[j] == 0. {
                    continue;
                }
                gradient += derivative(row, c, p.error) * p.slopes[j];
            }
            let next = (u[j] + gradient / diag[j]).clamp(-1., 1.);
            if !next.is_finite() {
                return None;
            }
            let change = next - u[j];
            step = step.max(change.abs());
            u[j] = next;
            for (p, c) in planes.iter().zip(&mut fitted) {
                *c += change * p.slopes[j];
            }
        }
        if step <= 1e-10 {
            break;
        }
    }
    Some(u)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_deficiency_and_an_uninformed_axis_do_not_break_projection() {
        let v = A::coordinate(-1., 1., 0).add(&A::coordinate(-1., 1., 1));
        let y = 0.625;
        let rows = [1., 2., 3.].map(|k| Row {
            z: A::value(y).sub(&v).scale(I::point(k)),
            log_sd: Some(I::ZERO),
        });
        let result = enclose(&rows, 3, I::ZERO).unwrap();
        let u = result.proposal.unwrap();
        assert!((u[0] + u[1] - y).abs() < 1e-10);
        assert!(u[0].abs() <= 1. && u[1].abs() <= 1.);
        assert_eq!(u[2], 0.);
        assert!(result.upper >= 0.);
    }
    #[test]
    fn one_patient_cannot_take_two_different_values() {
        let x = A::coordinate(0., 1., 0);
        let rows = [0.1, 0.5].map(|y| Row {
            z: A::value(y).sub(&x),
            log_sd: Some(I::ZERO),
        });
        let normalizer = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let p = enclose(&rows, 1, normalizer).unwrap();
        let actual = -(std::f64::consts::TAU).ln() - 0.04;
        assert!(p.upper >= actual && p.upper - actual < 2e-14);
        assert!(p.upper < -std::f64::consts::TAU.ln() - 0.039);
        assert!((p.proposal.unwrap()[0] + 0.4).abs() < 1e-12);
    }
}
