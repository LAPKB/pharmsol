//! Negative controls and independent integral identities for ODE bounds.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::TAU;

fn compile(source: &str, subject: Subject) -> RegionalModel {
    let assay = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let config = Integration {
        remainder_target: 2e-10,
        order: 10,
        max_attempts: 8192,
    };
    RegionalModel::new(source, &Data::new(vec![subject]), &assay, config).unwrap()
}
fn measured() -> Subject {
    Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1., 1., "cp")
        .build()
}
fn log_at(x: f64) -> f64 {
    -0.5 * ((1. - x).powi(2) + TAU.ln())
}
fn check(i: I, v: f64) {
    // All oracle values are independent binary64 closed forms.
    assert!(
        i.is_valid() && i.lower() - 2e-13 <= v && v <= i.upper() + 2e-13,
        "{v} excluded by {i:?}"
    );
}
const POST: &str = r#"
name = dose_lag
kind = ode
params = lag_time, p
states = speed, signal, response
outputs = cp
lag(oral) = lag_time
dx(speed) = bolus(oral)
dx(signal) = speed
dx(response) = pow(max(signal, 0.0), p)
out(cp) = response
"#;
#[test]
fn continuous_onset_need_not_have_bounded_second_derivatives() {
    // A unit load at t=d gives signal=(t-d)_+, so the unit-time
    // response is (1-d)_+^(1+p)/(1+p). The predose sample commutes
    // with the bolus. At d=1 the LL has a divergent left second
    // derivative for 0<p<1. No finite patch at that face can work.
    let m = compile(
        POST,
        Subject::builder("0")
            .bolus(0., 1., "oral")
            .observation(1., 1., "cp")
            .build(),
    );
    let p = 0.75;
    let at = [1., p];
    assert!(m.ode_patch(&[(0.875, 1.), (0.74, 0.76)], &at).is_err());
    check(m.ode_values(&at).unwrap().0[0], log_at(0.));
    let regular = [0.75, p];
    let row = m
        .ode_patch(&[(0.74, 0.76), (0.74, 0.76)], &regular)
        .unwrap();
    let x = 0.25_f64.powf(p + 1.) / (p + 1.);
    let dx = -0.25_f64.powf(p);
    let z = &row.scores(row.bounds()).unwrap()[0].log;
    check(z.value, log_at(x));
    check(z.gradient[0], (1. - x) * dx);
    check(
        z.gradient[1],
        (1. - x) * x * (0.25_f64.ln() - 1. / (p + 1.)),
    );
    for d in [0.74, 0.75, 0.76] {
        for p in [0.74, 0.75, 0.76] {
            let exact = log_at((1_f64 - d).powf(1. + p) / (1. + p));
            let cell = [(d, d), (p, p)];
            check(row.scores(&cell).unwrap()[0].bound, exact);
            check(row.centered_scores(&cell).unwrap().0[0].bound, exact);
        }
    }
}

fn variable_power(p: f64, q: f64) -> [f64; 6] {
    // Expand exp(q*t*log(t)) for 0<=t<=1.
    // int_0^1 t^(p+q*t) dt = sum_m (-q)^m / (p+m+1)^(m+1).
    // For |q|<=1/4 and p>1/2, summing to m=31 leaves <1e-40
    // including the first two derivatives. The f64 arithmetic is
    // the dominant uncertainty in these numerical controls.
    let mut x = [0.; 6];
    for m in 0i32..32 {
        let d = p + 1. + m as f64;
        let z = (-q).powi(m) / d.powi(m + 1);
        let a = (m + 1) as f64 / d;
        let b = m as f64 / q;
        for (u, r) in x
            .iter_mut()
            .zip([1., -a, b, a * (a + 1. / d), -a * b, b * (b - 1. / q)])
        {
            *u += z * r;
        }
    }
    let [y, yp, yq, ypp, ypq, yqq] = x;
    let z = 1. - y;
    [
        log_at(y),
        z * yp,
        z * yq,
        0.5 * (z * ypp - yp * yp),
        0.5 * (z * ypq - yp * yq),
        0.5 * (z * yqq - yq * yq),
    ]
}

#[test]
fn drifting_exponent_acts_during_the_fractional_startup_step() {
    let m = compile(
        r#"
name = changing_power
kind = ode
params = p, q
states = amount, response
outputs = cp
dx(amount) = 1.0
dx(response) = pow(amount, p + q * time)
out(cp) = response
"#,
        measured(),
    );
    for q in [0.125, -0.125] {
        let point = [0.75, q];
        let exact = variable_power(point[0], q);
        check(m.ode_values(&point).unwrap().0[0], exact[0]);
        let at = point.map(|x| (x, x));
        let patch = m.ode_patch(&at, &point).unwrap();
        let z = &patch.scores(&at).unwrap()[0].log;
        for (r, truth) in std::iter::once(&z.value)
            .chain(&z.gradient)
            .chain(&z.curvature)
            .zip(exact)
        {
            check(*r, truth);
            assert!(r.upper() - r.lower() < 1e-5, "loose {r:?}");
        }
        let area = [(0.74, 0.76), (q - 0.0125, q + 0.0125)];
        let patch = m.ode_patch(&area, &point).unwrap();
        for p in [0.74, 0.75, 0.76] {
            for b in [q - 0.0125, q, q + 0.0125] {
                let v = variable_power(p, b)[0];
                let row = [(p, p), (b, b)];
                check(patch.scores(&row).unwrap()[0].bound, v);
                check(patch.centered_scores(&row).unwrap().0[0].bound, v);
            }
        }
    }
}
#[test]
fn feedback_power_does_not_integrate_through_a_finite_escape() {
    // At t=1, x'=a*x^p and x(0)=1 give x=(1+a*(1-p))^(1/(1-p)).
    // a=0.5, p=3 is a finite escape exactly at the observation.
    let m = compile(
        r#"
name = edge
kind = ode
params = a, p
states = amount
outputs = cp
init(amount) = 1.0
dx(amount) = a * pow(amount, p)
out(cp) = amount
"#,
        measured(),
    );
    assert!(m.ode_values(&[0.5, 3.]).is_err());
    assert!(m
        .ode_patch(&[(0.48, 0.5), (2.8, 3.)], &[0.48, 2.8])
        .is_err());
    for a in [-0.125, 0.125] {
        let center = [a, 1.];
        let narrow = center.map(|x| (x, x));
        let near = m.ode_patch(&narrow, &center).unwrap();
        let z = &near.scores(&narrow).unwrap()[0].log;
        // The apparent p=1 singularity is removable.
        // log x = a + (p-1)*a^2/2 + (p-1)^2*a^3/3 + ...
        let x = a.exp();
        let g = (1. - x) * x;
        let h = (1. - 2. * x) * x;
        check(z.value, log_at(x));
        check(z.gradient[0], g);
        check(z.gradient[1], g * a * a * 0.5);
        check(z.curvature[0], 0.5 * h);
        check(z.curvature[1], 0.5 * (g * a + h * a * a * 0.5));
        check(z.curvature[2], g * a.powi(3) / 3. + h * a.powi(4) / 8.);
        let patch = m
            .ode_patch(&[(a - 0.01, a + 0.01), (0.85, 1.15)], &center)
            .unwrap();
        for j in -5..=5 {
            for k in -5..=5 {
                let b = a + j as f64 / 512.;
                let r = k as f64 / 40.;
                let y = if r == 0. {
                    b.exp()
                } else {
                    (-(-r * b).ln_1p() / r).exp()
                };
                let pt = [b, 1. + r];
                let child = pt.map(|x| (x, x));
                let ll = log_at(y);
                check(m.ode_values(&pt).unwrap().0[0], ll);
                check(patch.scores(&child).unwrap()[0].bound, ll);
                check(patch.centered_scores(&child).unwrap().0[0].bound, ll);
            }
        }
    }
}

#[test]
fn domain_is_checked_before_constant_folding_and_scaling() {
    // Neither zero gain nor the outer zero power regularizes a pole.
    for masked in ["0.0 * (1.0 / (time - a))", "pow(1.0 / (time - a), 0.0)"] {
        let m = compile(
            &format!(
                r#"
name = masked
kind = ode
params = a, v
states = amount
outputs = cp
init(amount) = 1.0
dx(amount) = 1.0 - amount + {masked}
out(cp) = amount / v
"#
            ),
            measured(),
        );
        let pole = [(0.35, 0.5), (1., 1.5)];
        let at = [0.35, 1.];
        assert!(m.ode_patch(&pole, &at).is_err());
        assert!(m.ode_contracted_patch(&pole, &at).is_err());
        assert!(m.ode_bands(&pole).unwrap().is_none());
        assert!(m.ode_values(&at).is_err());
        for map in m.ode_scales(&pole).unwrap() {
            let shape = map.transform(&pole).unwrap();
            let x = map.forward(&at).unwrap();
            assert!(m.ode_scaled_patch(map, &shape, &x).is_err());
        }
        if let Some(c) = m.ode_circuit().unwrap() {
            assert!(c.bands(&pole).is_err());
            assert!(c.patch(&pole, &at).is_err());
        }
        assert!(m.ode_values(&[1.5, 1.]).is_ok());
    }
}

#[test]
fn scalar_time_change_handles_the_exactly_constant_field() {
    // The autonomous field reduces to k for c>0. c has zero influence,
    // but no simplification can authorize c=0 at the zero initial state.
    let m = compile(
        r#"
name = collapsed
kind = ode
params = c, k
states = amount
outputs = cp
dx(amount) = (k*c + k*amount)/(c+amount)
out(cp) = amount
"#,
        measured(),
    );
    assert!(m.ode_values(&[0., 0.25]).is_err());
    assert!(m.ode_bands(&[(0., 0.5), (0.15, 0.25)]).unwrap().is_none());
    for c in [0.0625, 0.625, 6.25] {
        let at = [c, 0.25];
        let cell = at.map(|x| (x, x));
        let patch = m.ode_patch(&cell, &at).unwrap();
        let z = &patch.scores(&cell).unwrap()[0].log;
        check(z.value, log_at(0.25));
        check(z.gradient[0], 0.);
        check(z.gradient[1], 0.75);
        check(z.curvature[0], 0.);
        check(z.curvature[1], 0.);
        check(z.curvature[2], -0.5);
        let domain = [(c * 0.9, c * 1.1), (0.24, 0.26)];
        let screen = m.ode_screen(&domain).unwrap().unwrap()[0];
        let wide = m.ode_patch(&domain, &at).unwrap();
        for k in [0.24, 0.25, 0.26] {
            check(screen, log_at(k));
            let small = [domain[0], (k, k)];
            check(wide.centered_scores(&small).unwrap().0[0].bound, log_at(k));
        }
    }
}
