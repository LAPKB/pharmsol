//! Exercise the nonlinear proposal solver without relying on its step
//! controller as a reference. These tests are numerical, not proofs.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(source: &str, patient: Subject, limit: usize) -> RegionalModel {
    let assay = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![patient]),
        &assay,
        Integration {
            order: 10,
            remainder_target: 1e-10,
            max_attempts: limit,
        },
    )
    .unwrap()
}

fn close(x: f64, y: f64, tol: f64) {
    assert!(
        x.is_finite() && (x - y).abs() <= tol * (1. + y.abs()),
        "{x:?}, expected {y:?}, limit {tol}"
    );
}

#[test]
fn product_of_two_states_has_all_the_mixed_channels() {
    // x rapidly approaches p. y rapidly approaches x*x/a. Observe y*b.
    // The speed parameter occupies the last physical coordinate.
    let m = model(
        r#"
name = fast_state_cascade
kind = ode
params = p, a, b, speed
states = x, y
outputs = cp
dx(x) = speed * (exp(p) - exp(x))
dx(y) = speed * (x * x / a - y)
out(cp) = b * y
"#,
        Subject::builder("p")
            .missing_observation(0., "cp")
            .observation(1., 0.75, "cp")
            .build(),
        256,
    );
    for p in [0.03125, 0.25, 0.875] {
        for rate in [2048., 65536., 1048576.] {
            for order in 0..=2 {
                let (a, b) = (0.8, 1.3);
                let r = m.ode_proposal(&[p, a, b, rate], order).unwrap();
                assert!(r.attempts < 96, "{:?}", r.attempts);
                let y = b * p * p / a;
                let residual = 0.75 - y;
                close(
                    r.logs[0],
                    -0.5 * (std::f64::consts::TAU.ln() + residual * residual),
                    1e-8,
                );
                let first = [2. * b * p / a, -y / a, p * p / a, 0.];
                let second = [
                    2. * b / a,
                    -2. * b * p / (a * a),
                    2. * p / a,
                    0.,
                    2. * y / (a * a),
                    -p * p / (a * a),
                    0.,
                    0.,
                    0.,
                    0.,
                ];
                assert_eq!(r.gradients[0].len(), if order > 0 { 4 } else { 0 });
                if order > 0 {
                    for (&got, u) in r.gradients[0].iter().zip(first) {
                        close(got, residual * u, 1e-7);
                    }
                }
                if order > 1 {
                    let mut k = 0;
                    for i in 0..4 {
                        for j in i..4 {
                            close(
                                r.hessians[0][k],
                                residual * second[k] - first[i] * first[j],
                                1e-6,
                            );
                            k += 1;
                        }
                    }
                } else {
                    assert!(r.hessians[0].is_empty());
                }
            }
        }
    }
}

#[test]
fn nonzero_initial_derivatives_survive_clock_segments_and_resets() {
    // u=x+y is conserved. x rapidly tends to p after each discontinuity,
    // leaving y=a^2 + b + dose - p. The sensitivity of the hidden x is
    // essential in computing the derivative with respect to p.
    let m = model(
        r#"
name = stiff_conserved_pair
kind = ode
params = a, b, p
states = x, y
outputs = cp
init(x) = a * a
init(y) = b
flux = 65536.0 * (1.0 + time) * (exp(x) - exp(p))
dx(x) = bolus(iv) - flux
dx(y) = flux
out(cp) = y
"#,
        Subject::builder("p")
            .missing_observation(0., "cp")
            .bolus(0.75, 0.125, "iv")
            .observation(1., 1.5, "cp")
            .build(),
        512,
    );
    for a in [0.25, 0.5, 0.75] {
        let r = m.ode_proposal(&[a, 0.5, 0.25], 2).unwrap();
        let d = 1.5 - (a * a + 0.5 + 0.125 - 0.25);
        close(r.logs[0], -0.5 * (std::f64::consts::TAU.ln() + d * d), 3e-8);
        for (&x, y) in r.gradients[0].iter().zip([2. * a * d, d, -d]) {
            close(x, y, 1e-7);
        }
        for (&x, y) in
            r.hessians[0]
                .iter()
                .zip([2. * d - 4. * a * a, -2. * a, 2. * a, -1., 1., -1.])
        {
            close(x, y, 1e-6);
        }
    }
}

#[test]
fn smooth_transients_match_the_independently_validated_log_likelihood() {
    let source = r#"
name = mixed_scales
kind = ode
params = k, r, a
states = x, y
outputs = cp
dx(x) = infusion(iv) * 1024.0 - 1024.0 * k * (1.0 - exp(-x / r))
dx(y) = a * (x / r - y)
out(cp) = y
"#;
    let m = model(
        source,
        Subject::builder("x")
            .infusion(0., 2., "iv", 2.)
            .observation(0.375, 0.23, "cp")
            .observation(1.25, 1.1, "cp")
            .build(),
        1024,
    );
    for site in [[2.55, 0.9, 1.1], [2.5, 1.27, 0.67], [3.32, 1.2, 0.9]] {
        let r = m.ode_proposal(&site, 2).unwrap();
        let domain = site.map(|p| (p, p));
        let p = m.ode_patch(&domain, &site).unwrap();
        let score = &p.scores(&domain).unwrap()[0].log;
        close(r.logs[0], score.value.midpoint(), 2e-8);
        for (&a, b) in r.gradients[0].iter().zip(&score.gradient) {
            close(a, b.midpoint(), 2e-7);
        }
        // Curvature intervals can be wide. A narrow, independent
        // finite-difference check uses score gradients from five points.
        let mut idx = 0;
        for i in 0..3 {
            for j in i..3 {
                let g = |d: f64| {
                    let mut v = site;
                    v[j] += d;
                    let a = v.map(|u| (u, u));
                    m.ode_patch(&a, &v).unwrap().scores(&a).unwrap()[0]
                        .log
                        .gradient[i]
                        .midpoint()
                };
                let h = 0.001;
                let ref_ = (g(-2. * h) - 8. * g(-h) + 8. * g(h) - g(2. * h)) / (12. * h);
                close(r.hessians[0][idx], ref_, 2e-6);
                idx += 1;
            }
        }
    }
}

#[test]
fn absolute_tolerance_cannot_freeze_a_small_fast_state() {
    // The analytical relation is log x + x = log x0 + x0 - kt.
    // Small unscaled corrections must still move the implicit stages.
    let m = model(
        r#"
name = fast_tail
kind = ode
params = dose, k
states = x
outputs = cp
init(x) = dose * 1.0e-14
dx(x) = -k * x / (1.0 + x)
out(cp) = x * 1.0e14
"#,
        Subject::builder("p")
            .missing_observation(0., "cp")
            .observation(1., 1., "cp")
            .build(),
        256,
    );
    for order in 0..=2 {
        let r = m.ode_proposal(&[1., 1024.], order).unwrap();
        close(r.logs[0], -0.5 * (std::f64::consts::TAU.ln() + 1.), 1e-8);
        for &v in r.gradients[0].iter().chain(&r.hessians[0]) {
            close(v, 0., 1e-8);
        }
    }
}

fn scaled_tail(rhs: &str) {
    // When the state unit changes by 10^14 the response and its first
    // two derivatives must stay close. Exact trajectories below are
    // d*exp(-k*t) or d*exp(-k*t)/(1+d*(1-exp(-k*t))) before scaling.
    let m = model(
        &format!(
            r#"
name = small_transient
kind = ode
params = dose, k
states = x
outputs = cp
init(x) = dose * 1.0e-14
dx(x) = {rhs}
out(cp) = x * 1.0e14
"#
        ),
        Subject::builder("p")
            .missing_observation(0., "cp")
            .observation(1., 1., "cp")
            .build(),
        4096,
    );
    for order in 0..=2 {
        for rate in [1., 4., 8., 12., 32., 80., 256., 512.] {
            let r = m.ode_proposal(&[1., rate], order).unwrap();
            let y = (-rate).exp();
            let residual = 1. - y;
            // Relative correction from the second equation is <2e-14.
            close(
                r.logs[0],
                -0.5 * (std::f64::consts::TAU.ln() + residual * residual),
                1e-8,
            );
            for (&v, u) in r.gradients[0].iter().zip([residual * y, -residual * y]) {
                close(v, u, 3e-8);
            }
            for (&v, u) in
                r.hessians[0]
                    .iter()
                    .zip([-y * y, y * y - residual * y, residual * y - y * y])
            {
                close(v, u, 6e-8);
            }
        }
    }
}

#[test]
fn small_affine_state_observed_in_other_units() {
    scaled_tail("-k*x");
}

#[test]
fn small_nonlinear_state_observed_in_other_units() {
    scaled_tail("-k*x*(1.0+x)");
}
