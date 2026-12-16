//! Synthetic checks of the floating-point search engine. Agreement here
//! exercises the implementation and does not provide a bound for a fit.
use pharmsol::{
    regions::{Integration, OdeProposal, RegionError, RegionalModel},
    Censor, Data, Subject, SubjectBuilderExt,
};
use std::f64::consts::TAU;

fn model_with(source: &str, data: Vec<Subject>, cfg: Integration) -> RegionalModel {
    let assay = crate::assay("cp", 1.);
    RegionalModel::new(source, &Data::new(data), &assay, cfg).unwrap()
}
fn model(source: &str, data: Vec<Subject>) -> RegionalModel {
    model_with(source, data, Integration::default())
}
fn close(x: f64, y: f64, tol: f64) {
    assert!(
        (x - y).abs() <= tol * (1. + y.abs()),
        "{x:.14e} vs {y:.14e}, tolerance {tol:e}"
    );
}
fn repeated_outputs(observe_state: bool, n: usize) -> (String, Vec<Subject>) {
    // Same clock but distinct covariates, and repeated covariates
    // with different states. No two entire calendars are identical.
    let source = format!("name = repeats\nkind = ode\nparams = a,b\ncovariates = driver\nstates = x\noutputs = cp\ndx(x) = bolus(iv)\nout(cp) = a*driver + b*time{}\n", if observe_state { " + x" } else {""});
    let patients = (0..n)
        .map(|i| {
            let d = 1. + (i % 2) as f64;
            let amount = 1. + i as f64;
            Subject::builder(i.to_string())
                .covariate("driver", 0., d)
                .bolus(0., amount, "iv")
                .observation(1., amount * 0.1, "cp")
                .censored_observation(
                    2.,
                    2.,
                    "cp",
                    if i % 3 == 0 {
                        Censor::BLOQ
                    } else {
                        Censor::ALOQ
                    },
                )
                .missing_observation(2.5, "cp")
                .observation(3. + amount / 512., 2., "cp")
                .reset()
                .covariate("driver", 0., 3. - d)
                .bolus(0., amount + 1., "iv")
                .observation(1., 2., "cp")
                .build()
        })
        .collect();
    (source, patients)
}

#[test]
fn debug_omits_readings_and_individual_scores() {
    let (source, patients) = repeated_outputs(true, 1);
    let m = model(&source, patients);
    let (trial, rows) = m.ode_trial_readings(&[1., 2.], 2).unwrap();
    let metric = m.ode_patient_metric(0, &[1., 2.]).unwrap();
    assert_eq!(format!("{:?}", rows[0][0]), "OdeTrialReading { .. }");
    assert_eq!(
        format!("{trial:?}"),
        format!(
            "OdeProposal {{ patients: 1, attempts: {}, .. }}",
            trial.attempts
        )
    );
    assert_eq!(
        format!("{metric:?}"),
        format!(
            "OdeMetric {{ parameters: 2, attempts: {}, .. }}",
            metric.attempts
        )
    );
}

#[test]
fn exact_settings_never_override_states_covariates_or_scores() {
    for stateful in [false, true] {
        let (source, patients) = repeated_outputs(stateful, 6);
        let m = model(&source, patients.clone());
        let independent = patients
            .into_iter()
            .map(|p| model(&source, vec![p]))
            .collect::<Vec<_>>();
        for site in [[1., 2.], [0.125, -0.75]] {
            for order in 0..=2 {
                let (all, raw) = m.ode_trial_readings(&site, order).unwrap();
                let mut steps = 0;
                for (i, single) in independent.iter().enumerate() {
                    let (p, r) = single.ode_trial_readings(&site, order).unwrap();
                    steps += p.attempts;
                    assert_eq!(all.logs[i].to_bits(), p.logs[0].to_bits());
                    assert_eq!(all.gradients[i], p.gradients[0]);
                    assert_eq!(all.hessians[i], p.hessians[0]);
                    assert_eq!(raw[i].len(), r[0].len());
                    for (left, right) in raw[i].iter().zip(&r[0]) {
                        assert_eq!(left.predicted.to_bits(), right.predicted.to_bits());
                    }
                    let expected = site[0] * (1. + (i % 2) as f64)
                        + site[1]
                        + if stateful { 1. + i as f64 } else { 0. };
                    close(raw[i][0].predicted, expected, 1e-10);
                }
                assert_eq!(all.attempts, steps);
            }
        }
    }
}

fn against_patch(m: &RegionalModel, site: &[f64], tol: f64) -> OdeProposal {
    let fast = m.ode_proposal(site, 2).unwrap();
    let cell = site.iter().map(|&x| (x, x)).collect::<Vec<_>>();
    let patch = m.ode_patch(&cell, site).unwrap();
    let scores = patch.scores(&cell).unwrap();
    assert_eq!(fast.logs.len(), scores.len());
    for (i, s) in scores.iter().enumerate() {
        close(fast.logs[i], s.log.value.midpoint(), tol);
        assert_eq!(fast.gradients[i].len(), site.len());
        assert_eq!(fast.hessians[i].len(), site.len() * (site.len() + 1) / 2);
        for (&d, r) in fast.gradients[i].iter().zip(&s.log.gradient) {
            close(d, r.midpoint(), tol);
        }
        for (&h, r) in fast.hessians[i].iter().zip(&s.log.curvature) {
            close(h, 2. * r.midpoint(), tol);
        }
    }
    fast
}

const DECAY: &str = r#"
name = simple
kind = ode
params = k, v
states = amount
outputs = cp
dx(amount) = bolus(iv) - k * amount
out(cp) = amount / v
"#;

#[test]
fn all_orders_match_single_exponential_in_patient_order() {
    let rows = [(6., 1., 2.), (13., 2., 4.), (2., 0.25, 1.)];
    let data = rows
        .iter()
        .enumerate()
        .map(|(i, &(dose, t, y))| {
            Subject::builder(format!("p{i}"))
                .bolus(0., dose, "iv")
                .observation(t, y, "cp")
                .build()
        })
        .collect();
    let m = model(DECAY, data);
    let (k, v) = (0.4_f64, 2.);
    for order in 0..=2 {
        let out = m.ode_proposal(&[k, v], order).unwrap();
        assert_eq!(out.logs.len(), rows.len());
        assert!(out.attempts >= rows.len());
        let mut attempts = 0;
        for (i, &(dose, t, y)) in rows.iter().enumerate() {
            let selected = m.ode_patient_proposal(i, &[k, v], order).unwrap();
            assert_eq!(selected.logs, out.logs[i..=i]);
            assert_eq!(selected.gradients, out.gradients[i..=i]);
            assert_eq!(selected.hessians, out.hessians[i..=i]);
            attempts += selected.attempts;
            let a = dose * (-k * t).exp() / v;
            let r = y - a;
            close(out.logs[i], -0.5 * (TAU.ln() + r * r), 1e-7);
            if order > 0 {
                close(out.gradients[i][0], -r * t * a, 1e-7);
                close(out.gradients[i][1], -r * a / v, 1e-7);
            } else {
                assert!(out.gradients[i].is_empty());
            }
            if order == 2 {
                close(out.hessians[i][0], t * t * a * (r - a), 1e-7);
                close(out.hessians[i][1], t * a * (r - a) / v, 1e-7);
                close(out.hessians[i][2], a * (2. * r - a) / (v * v), 1e-7);
            } else {
                assert!(out.hessians[i].is_empty());
            }
        }
        assert_eq!(attempts, out.attempts);
        assert!(matches!(
            m.ode_patient_proposal(rows.len(), &[k, v], order),
            Err(RegionError::Invalid(_))
        ));
    }
    against_patch(&m, &[k, v], 1e-7);
}

#[test]
fn selected_patient_isolated_from_invalid_other_trajectory() {
    let bad = Subject::builder("p0").observation(0., 2., "cp").build();
    let good = Subject::builder("p1")
        .bolus(0., 4., "iv")
        .observation(1., 2., "cp")
        .build();
    let source = DECAY.replace("amount / v", "ln(amount / v)");
    let m = model(&source, vec![bad, good]);
    let at = [0.5, 2.];
    assert!(m.ode_proposal(&at, 2).is_err());
    assert!(m.ode_patient_proposal(0, &at, 2).is_err());
    let row = m.ode_patient_proposal(1, &at, 2).unwrap();
    close(
        row.logs[0],
        -0.5 * (TAU.ln() + (2.5 - 2_f64.ln()).powi(2)),
        1e-8,
    );
}

#[test]
fn overlapping_infusions_covariate_knots_and_occasion_resets() {
    let source = r#"
name = mixed
kind = ode
params = a, b
covariates = driver
states = pool
outputs = cp
init(pool) = a * a
dx(pool) = infusion(iv) + b * driver
out(cp) = pool
"#;
    let p = Subject::builder("p")
        .covariate("driver", 0., 1.)
        .covariate("driver", 1., 3.)
        .covariate("driver", 3., 2.)
        .infusion(0., 2., "iv", 2.)
        .infusion(1., 3., "iv", 2.)
        .observation(1.5, 2., "cp")
        .observation(3., 5., "cp")
        .reset()
        .covariate("driver", 0., 4.)
        .missing_observation(0., "cp")
        .observation(1., 3., "cp")
        .build();
    let m = model(source, vec![p]);
    let out = against_patch(&m, &[0.5, 0.25], 1e-9);
    // At 1.5 the two rates contribute 2.25 and the covariate integral
    // is 2 + (3+2.75)/4. At 3 those terms are 5 and 7.
    let residuals = [
        2. - 0.25 - 2.25 - 0.25 * 3.4375,
        5. - 0.25 - 5. - 0.25 * 7.,
        3. - 0.25 - 0.25 * 4.,
    ];
    close(
        out.logs[0],
        -0.5 * (3. * TAU.ln() + residuals.iter().map(|r| r * r).sum::<f64>()),
        1e-10,
    );
    close(out.hessians[0][1], -3.4375 - 7. - 4., 1e-10);
}

#[test]
fn coupled_nonlinear_field_and_time_dependent_input() {
    let source = r#"
name = coupled
kind = ode
params = a, b, c
states = x, y
outputs = cp
init(x) = exp(-a)
init(y) = sqrt(b)
dx(x) = b * y / (a + y) - x * y + sin(c * time)
dx(y) = x * x - b * y
out(cp) = ln(1.0 + x + y) + cos(a*c)
"#;
    let p = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(0.75, 1., "cp")
        .censored_observation(1., 0.5, "cp", Censor::BLOQ)
        .build();
    against_patch(&model(source, vec![p]), &[0.5, 1.25, 0.75], 3e-7);
}

const CASCADE: &str = r#"
name = chain
kind = ode
params = a, p
states = x, signal, y
outputs = cp
dx(x) = a
dx(signal) = x
dx(y) = pow(max(signal, 0.0), p)
out(cp) = y
"#;
fn one() -> Subject {
    Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(1., 1.4, "cp")
        .build()
}

#[test]
fn variable_fractional_power_at_zero_is_checked_against_an_exact_integral() {
    let m = model(CASCADE, vec![one()]);
    // y(T)=(a/2)^p * T^(2p+1)/(2p+1).
    let out = against_patch(&m, &[2., 0.75], 1e-7);
    close(out.logs[0], -0.5 * (1. + TAU.ln()), 1e-8);
    close(out.gradients[0][0], 0.15, 1e-8);
    close(out.gradients[0][1], -0.32, 1e-8);
    close(out.hessians[0][0], -0.04125, 1e-8);
    close(out.hessians[0][1], 0.128, 1e-8);
    close(out.hessians[0][2], 0.4096, 1e-8);
    let root = CASCADE.replace("pow(max(signal, 0.0), p)", "sqrt(signal / p)");
    against_patch(&model(&root, vec![one()]), &[2., 1.], 1e-7);
}

#[test]
fn structural_zero_before_a_bolus_survives_occasion_resets() {
    let source = CASCADE.replace("dx(x) = a", "dx(x) = a * bolus(oral)");
    let mut subject = Subject::builder("p");
    for i in 0..2 {
        if i == 1 {
            subject = subject.reset();
        }
        subject = subject
            .observation(0., 0., "cp")
            .bolus(1., 1., "oral")
            .observation(2., 1.4, "cp");
    }
    let m = model(&source, vec![subject.build()]);
    let out = against_patch(&m, &[2., 0.75], 1e-7);
    // The bolus sets x = a. On the following unit interval signal = a*t
    // and y(1) = a^p/(1+p). Each occasion contributes two readings.
    let response = 2_f64.powf(0.75) / 1.75;
    let residual = 1.4 - response;
    let slope = 2_f64.ln() - 1. / 1.75;
    let g = response * slope;
    let h = response * (slope * slope + 1. / 1.75_f64.powi(2));
    close(out.logs[0], -2. * TAU.ln() - residual * residual, 1e-8);
    close(out.gradients[0][1], 2. * residual * g, 1e-8);
    close(out.hessians[0][2], 2. * (residual * h - g * g), 1e-8);
}

#[test]
fn both_censor_directions_stay_finite_without_cdf_underflow() {
    let source = r#"
name = tails
kind = ode
params = p
states = x
outputs = cp
dx(x) = 0.0
out(cp) = p
"#;
    let a = Subject::builder("A")
        .censored_observation(0., 0., "cp", Censor::BLOQ)
        .build();
    let b = Subject::builder("B")
        .censored_observation(0., 2000., "cp", Censor::ALOQ)
        .build();
    let c = Subject::builder("C")
        .censored_observation(0., 1000., "cp", Censor::BLOQ)
        .censored_observation(0., 1000., "cp", Censor::ALOQ)
        .build();
    let m = model(source, vec![a, b, c]);
    let out = m.ode_proposal(&[1000.], 2).unwrap();
    // Independent large-x expansion Φ(-x)/φ(x) = 1/x−1/x³+3/x⁵−...
    // evaluated with 60 decimal digits at x=1000.
    for (i, sign) in [(0, -1.), (1, 1.)] {
        close(out.logs[i], -500_007.826_694_812_16, 1e-15);
        close(out.gradients[i][0], sign * 1_000.000_999_998, 1e-14);
        close(out.hessians[i][0], -0.999_999_000_006, 1e-14);
    }
    close(out.logs[2], -2. * 2_f64.ln(), 1e-14);
    close(out.gradients[2][0], 0., 1e-14);
    close(out.hessians[2][0], -8. / TAU, 1e-14);
}

#[test]
fn no_proposals_for_moving_clocks_singularities_or_undefined_derivatives() {
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 1., "cp")
        .build();
    let delayed = DECAY.replace("dx(amount)", "lag(iv) = k\ndx(amount)");
    let m = model(&delayed, vec![s.clone()]);
    assert!(matches!(
        m.ode_proposal(&[0.25, 1.], 1),
        Err(RegionError::Unsupported(_))
    ));
    let m = model(DECAY, vec![s.clone()]);
    assert!(m.ode_proposal(&[1., 0.], 0).is_err());
    assert!(m.ode_proposal(&[1., 1.], 3).is_err());
    assert!(m.ode_proposal(&[1.], 1).is_err());
    assert!(m.ode_proposal(&[f64::NAN, 1.], 1).is_err());
    let limited = model_with(
        DECAY,
        vec![s],
        Integration {
            max_attempts: 1,
            ..Default::default()
        },
    );
    assert!(limited.ode_proposal(&[2., 1.], 2).is_err());
    for bad in [
        CASCADE.replace("max(signal, 0.0)", "max(y, 0.0)"),
        CASCADE.replace("dx(x) = a", "dx(x) = y + a * 0.0"),
        CASCADE.replace("pow(max(signal, 0.0), p)", "exp(p * ln(signal))"),
    ] {
        let m = model(&bad, vec![one()]);
        assert!(m.ode_proposal(&[1., 0.5], 2).is_err(), "{bad}");
    }
    let flat = CASCADE.replace("dx(x) = a", "dx(x) = a^4");
    assert!(model(&flat, vec![one()])
        .ode_proposal(&[0., 0.5], 2)
        .is_err());
}

const TURNOVER: &str = r#"
name = synthetic_turnover
kind = ode
params = uptake, loss, space, transit, half, exponent, turnover, baseline
covariates = size
states = input_pool, amount, signal, activity
outputs = cp
compartment = space * size / 80.0
drive = pow(max(signal, 0.0) / half, exponent)
init(activity) = baseline
dx(input_pool) = bolus(oral) - uptake * input_pool
dx(amount) = uptake * input_pool - loss * pow(size / 80.0, 0.75) * amount / compartment
dx(signal) = transit * (amount / compartment - signal)
dx(activity) = turnover * (baseline / (1.0 + drive) - activity)
out(cp) = activity + 0.25 * amount / compartment
"#;

const PARAMETERS: [f64; 8] = [0.8, 0.4, 1.25, 0.3, 1.5, 0.75, 0.2, 4.];

#[test]
fn eight_parameters_match_the_validated_point_patch_and_independent_differences() {
    let subject = Subject::builder("p")
        .covariate("size", 0., 72.)
        .bolus(0., 6., "oral")
        .observation(0.5, 3.8, "cp")
        .observation(1., 4.6, "cp")
        .build();
    let m = model(TURNOVER, vec![subject]);
    let out = against_patch(&m, &PARAMETERS, 4e-7);
    // Differentiate the first-order solver, which has an independent
    // adaptive mesh and no Hessian channels, in each physical coordinate.
    let mut k = 0;
    for (i, &v) in PARAMETERS.iter().enumerate() {
        let h = 2e-4 * v;
        let derivative = |delta: f64| {
            let mut x = PARAMETERS;
            x[i] += delta;
            m.ode_proposal(&x, 1).unwrap()
        };
        let (lo, hi) = (derivative(-h), derivative(h));
        close(
            out.gradients[0][i],
            (hi.logs[0] - lo.logs[0]) / (2. * h),
            5e-6,
        );
        for j in i..PARAMETERS.len() {
            let diff = (hi.gradients[0][j] - lo.gradients[0][j]) / (2. * h);
            close(out.hessians[0][k], diff, 5e-6);
            k += 1;
        }
    }
}

#[test]
fn each_derivative_order_produces_a_complete_cohort() {
    let subjects = (0..32)
        .map(|i| {
            let mut s = Subject::builder(format!("p{i}"))
                .covariate("size", 0., 60. + i as f64)
                .bolus(0., 6. + i as f64 / 8., "oral");
            for t in [0.25, 0.5, 1., 2., 4., 8., 12., 24., 48.] {
                s = s.observation(t, 3.5, "cp");
            }
            s.build()
        })
        .collect();
    let m = model(TURNOVER, subjects);
    for order in 0..=2 {
        let trial = m.ode_proposal(&PARAMETERS, order).unwrap();
        assert_eq!(trial.logs.len(), 32);
        assert!(trial.logs.iter().all(|v| v.is_finite()));
        assert!(trial
            .gradients
            .iter()
            .all(|g| g.len() == if order > 0 { 8 } else { 0 }));
        assert!(trial
            .hessians
            .iter()
            .all(|h| h.len() == if order > 1 { 36 } else { 0 }));
    }
}

#[test]
fn stiff_transfer_with_moving_rate_preserves_mass_and_jet() {
    // At k=100000 the time scale of the fast compartment is 1e-5.
    // The sample at t=5 must not require order 500000 explicit steps.
    let source = r#"
name = stiff_pair
kind = ode
params = k, nu
states = first, second
outputs = cp
transfer = k + nu * time
dx(first) = bolus(iv) - transfer*first
dx(second) = transfer*first
out(cp) = first + 0.25*second
"#;
    let m = model(
        source,
        vec![Subject::builder("p")
            .bolus(0., 2., "iv")
            .observation(0.00001, 0.65, "cp")
            .observation(5., 1.32, "cp")
            .build()],
    );
    for k in [0.5_f64, 100000.] {
        let nu = 0.1;
        let mut ll = 0.;
        let mut g = [0.; 2];
        let mut h = [0.; 3];
        for (t, y) in [(0.00001, 0.65), (5., 1.32)] {
            let u = 1.5 * (-k * t - nu * t * t / 2.).exp();
            let r = y - 0.5 - u;
            let v = [t, t * t / 2.];
            ll -= 0.5 * (TAU.ln() + r * r);
            let mut j = 0;
            for i in 0..2 {
                g[i] -= r * u * v[i];
                for b in i..2 {
                    h[j] += (r - u) * u * v[i] * v[b];
                    j += 1;
                }
            }
        }
        for order in 0..=2 {
            let s = m.ode_proposal(&[k, nu], order).unwrap();
            assert!(s.attempts < 1024);
            close(s.logs[0], ll, 1e-7);
            for (&t, u) in s.gradients[0].iter().zip(g) {
                close(t, u, 1e-7);
            }
            for (&t, u) in s.hessians[0].iter().zip(h) {
                close(t, u, 1e-7);
            }
        }
    }
}

#[test]
fn implicit_sensitivity_includes_derivatives_of_forcing_and_both_off_diagonals() {
    let source = r#"
name = coupled_stages
kind = ode
params = a,b,c
covariates = z
states = x,y,w
outputs = cp
init(x) = exp(-a*b)
dx(x) = (a*b + c*c*time)*y - (a+1)*x + exp(a*c)*z
dx(y) = b*x - a*z*y + c*w
dx(w) = infusion(iv) + b*b*y - c*w
out(cp) = x + a*w
"#;
    let p = Subject::builder("p")
        .covariate("z", 0., 1.1)
        .covariate("z", 2., 0.4)
        .infusion(0., 2., "iv", 0.7)
        .observation(0.5, 1.4, "cp")
        .observation(1.6, 2.1, "cp")
        .build();
    let m = model(source, vec![p]);
    against_patch(&m, &[0.4, 0.7, 0.2], 2e-7);
}

#[test]
fn no_steps_after_last_scored_sample_but_interpolation_uses_next_knot() {
    let source = r#"
name = causal
kind = ode
params = a
covariates = cov
states = amount
outputs = cp
dx(amount) = a * cov
out(cp) = amount
"#;
    let subject = Subject::builder("p")
        .covariate("cov", 0., 1.)
        .covariate("cov", 2., 3.)
        .missing_observation(0., "cp")
        .observation(1., 2., "cp")
        .missing_observation(10000., "cp")
        .reset()
        .covariate("cov", 0., 10.)
        .missing_observation(0., "cp")
        .missing_observation(10000., "cp")
        .build();
    let m = model_with(
        source,
        vec![subject],
        Integration {
            max_attempts: 1,
            ..Default::default()
        },
    );
    // The second knot is after the sample, but fixes the integral at 1.5.
    let p = m.ode_proposal(&[0.5], 2).unwrap();
    assert_eq!(p.attempts, 1);
    close(p.logs[0], -0.5 * (TAU.ln() + 1.25 * 1.25), 1e-12);
    close(p.gradients[0][0], 1.25 * 1.5, 1e-12);
    close(p.hessians[0][0], -2.25, 1e-12);
}

#[test]
fn switching_active_axes_retain_incoming_curvature_and_a_zero_trial_rate() {
    let source = r#"
name = axis_switch
kind = ode
params = a, b, c, d, e, v, h
covariates = gate, driver
states = amount
outputs = cp
init(amount) = 1.0 + e + h*h
dx(amount) = -(a * (1.0 - gate) + b * gate + c * driver + d * time) * amount
out(cp) = amount / v
"#;
    let subject = Subject::builder("p")
        .covariate("gate", 0., 0.)
        .covariate("gate", 1., 0.)
        .covariate("gate", 2., 1.)
        .covariate("gate", 3., 1.)
        .covariate("driver", 0., 0.4)
        .covariate("driver", 1., 0.6)
        .covariate("driver", 2., 0.6)
        .covariate("driver", 3., 0.8)
        .missing_observation(0., "cp")
        .observation(3., 1.4, "cp")
        .build();
    let m = model(source, vec![subject]);
    for h in [0_f64, 0.3] {
        let p = [0_f64, 0.2, 0.15, 0.04, 0.6, 1.3, h];
        let s = 1. + p[4] + h * h;
        let v = p[5];
        let y = s * (-1.5 * p[0] - 1.5 * p[1] - 1.8 * p[2] - 4.5 * p[3]).exp() / v;
        let r = 1.4 - y;
        let g = [-1.5, -1.5, -1.8, -4.5, s.recip(), -v.recip(), 2. * h / s];
        for order in 0..=2 {
            let z = m.ode_proposal(&p, order).unwrap();
            close(z.logs[0], -0.5 * (TAU.ln() + r * r), 2e-7);
            if order > 0 {
                for (&a, b) in z.gradients[0].iter().zip(g) {
                    close(a, r * y * b, 2e-7);
                }
            }
            if order == 2 {
                let mut k = 0;
                for i in 0..g.len() {
                    for j in i..g.len() {
                        let curv = match (i, j) {
                            (4, 4) => -1. / (s * s),
                            (4, 6) => -2. * h / (s * s),
                            (5, 5) => 1. / (v * v),
                            (6, 6) => 2. / s - 4. * h * h / (s * s),
                            _ => 0.,
                        };
                        close(
                            z.hessians[0][k],
                            (r - y) * y * g[i] * g[j] + r * y * curv,
                            2e-7,
                        );
                        k += 1;
                    }
                }
            }
        }
    }
}

#[test]
fn no_dynamic_axes_still_differentiate_the_readout() {
    let source = r#"
name = readout_only
kind = ode
params = a, b, c, d
states = x
outputs = cp
dx(x) = infusion(iv) + 1.0
out(cp) = a*x + b + c*d
"#;
    let s = Subject::builder("s")
        .infusion(0., 2., "iv", 0.5)
        .observation(1., 1., "cp")
        .build();
    against_patch(&model(source, vec![s]), &[0.3, 1., 2., 0.], 1e-10);
}

#[test]
fn ten_axes_variable_nonintegral_power_and_cycles_match_a_verified_point() {
    let source = r#"
name = moving_clearance
kind = ode
params = a,b,c,d,p,q,r,s,f,u
states = one,two,three
covariates = gate, driver
outputs = cp
loss = (a * (1.0 - gate) * pow(driver, u) + b * gate) / (c * (1.0 - gate) + d * gate)
dx(one) = infusion(iv) - (loss+p+q)*one + r*two + s*three
dx(two) = p*one - r*two
dx(three) = q*one - s*three
out(cp) = one + f*three
"#;
    let subjects = [0., 1., 0.4]
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            Subject::builder(format!("s{i}"))
                .covariate("gate", 0., g)
                .covariate("driver", 0., 0.9)
                .covariate("driver", 0.25, 1.3)
                .covariate("driver", 0.5, 1.3)
                .infusion(0., 1.2, "iv", 0.2)
                .observation(0.25, 0.7, "cp")
                .observation(0.5, 0.9, "cp")
                .build()
        })
        .collect();
    let p = [0.6, 0.3, 1.6, 2., 0., 0.3, 0.25, 0.15, 1.1, 0.7];
    let m = model(source, subjects);
    let joint = against_patch(&m, &p, 2e-7);
    for i in 0..3 {
        let row = m.ode_patient_proposal(i, &p, 2).unwrap();
        assert_eq!(row.logs, joint.logs[i..=i]);
        assert_eq!(row.gradients, joint.gradients[i..=i]);
        assert_eq!(row.hessians, joint.hessians[i..=i]);
    }
}

#[test]
fn four_state_channel_cache_overflow_matches_uncached_rows_and_analytic_hessians() {
    let source = r#"
name = separate_decay
kind = ode
params = p,q,r,s,f
states = one,two,three,four
covariates = a,b,c,d
outputs = cp
init(one) = 1.0
init(two) = 2.0
init(three) = 3.0
init(four) = 4.0
dx(one) = -p*a*one
dx(two) = -q*b*two
dx(three) = -r*c*three
dx(four) = -s*d*four
out(cp) = f*(one+two+three+four)
"#;
    let flags = |mask: usize| std::array::from_fn::<_, 4, _>(|j| ((mask >> j) & 1) as f64);
    let subjects = (0..16)
        .map(|mask| {
            let [a, b, c, d] = flags(mask);
            Subject::builder(format!("s{mask:02}"))
                .covariate("a", 0., a)
                .covariate("b", 0., b)
                .covariate("c", 0., c)
                .covariate("d", 0., d)
                .missing_observation(0., "cp")
                .observation(1., 4., "cp")
                .build()
        })
        .collect();
    let m = model(source, subjects);
    let p = [0.2, 0.3, 0.4, 0.5, 0.8];
    // Single-worker dispatch exercises 16 distinct axis sets on one
    // engine. Only the first eight get a compact collocation map.
    let all = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| m.ode_proposal(&p, 2).unwrap());
    for mask in 0..16 {
        let single = m.ode_patient_proposal(mask, &p, 2).unwrap();
        assert_eq!(single.logs, all.logs[mask..=mask]);
        assert_eq!(single.gradients, all.gradients[mask..=mask]);
        assert_eq!(single.hessians, all.hessians[mask..=mask]);
        let g = flags(mask);
        let x = std::array::from_fn::<_, 4, _>(|i| (i + 1) as f64 * (-p[i] * g[i]).exp());
        let sum = x.iter().sum::<f64>();
        let r = 4. - p[4] * sum;
        let mut dy = [0.; 5];
        for i in 0..4 {
            dy[i] = -p[4] * x[i] * g[i];
        }
        dy[4] = sum;
        close(all.logs[mask], -0.5 * (TAU.ln() + r * r), 2e-7);
        let mut k = 0;
        for i in 0..5 {
            close(all.gradients[mask][i], r * dy[i], 2e-7);
            for j in i..5 {
                let d2 = if i == 4 {
                    0.
                } else if i == j {
                    -dy[i]
                } else if j == 4 {
                    -x[i] * g[i]
                } else {
                    0.
                };
                close(all.hessians[mask][k], r * d2 - dy[i] * dy[j], 2e-7);
                k += 1;
            }
        }
    }
}

#[test]
fn response_metric_uses_prediction_derivatives_and_censor_curvature() {
    // For an affine observation map the metric equals -H exactly,
    // including both censor directions. A very negative standardized
    // tail must retain nonzero curvature after CDF underflow.
    let m = model(
        r#"
name = score_metric
kind = ode
params = a, b
states = x
outputs = cp
init(x) = a
dx(x) = b
out(cp) = x
"#,
        vec![Subject::builder("p")
            .observation(0., 2., "cp")
            .censored_observation(0.25, 0.5, "cp", Censor::BLOQ)
            .censored_observation(1., 2000., "cp", Censor::ALOQ)
            .observation(2., 2.5, "cp")
            .build()],
    );
    let p = [0.6, 0.8];
    let a = m.ode_patient_metric(0, &p).unwrap();
    let b = m.ode_patient_proposal(0, &p, 1).unwrap();
    assert_eq!(a.log, b.logs[0]);
    assert_eq!(a.gradient, b.gradients[0]);
    assert_eq!(a.attempts, b.attempts);
    let b = m.ode_patient_proposal(0, &p, 2).unwrap();
    assert_eq!(a.metric.len(), 3);
    for (&g, &h) in a.metric.iter().zip(&b.hessians[0]) {
        close(g, -h, 5e-10);
    }
    assert!(a.metric[0] > 3. && a.metric[0] * a.metric[2] >= a.metric[1].powi(2));
    assert!(m.ode_patient_metric(1, &p).is_err());
    assert!(m.ode_patient_metric(0, &[0.6]).is_err());
}

#[test]
fn response_metric_excludes_residual_times_model_curvature() {
    let m = model(
        DECAY,
        vec![Subject::builder("p")
            .bolus(0., 12., "iv")
            .observation(1.5, 0.1, "cp")
            .build()],
    );
    let a = m.ode_patient_metric(0, &[0.3, 2.]).unwrap();
    let y = 6. * (-0.45f64).exp();
    let gx = -1.5 * y;
    let gv = -0.5 * y;
    for (&g, h) in a.metric.iter().zip([gx * gx, gx * gv, gv * gv]) {
        close(g, h, 1e-8);
    }
    let b = m.ode_patient_proposal(0, &[0.3, 2.], 2).unwrap();
    assert!((a.metric[0] + b.hessians[0][0]).abs() > 1.);
}

#[test]
fn zero_primal_preserves_requested_derivatives_and_stage_variation() {
    let site = [0.];
    for (rhs, init, first, second) in [
        ("0", "p", 1., -1.),
        ("0", "p*p", 0., 2.),
        ("p", "0", 1., -1.),
        ("p*p", "0", 0., 2.),
    ] {
        let src = format!(
            "name = atzero\nkind = ode\nparams = p\nstates = x\noutputs = cp\ninit(x) = {init}\ndx(x) = {rhs}\nout(cp) = x\n"
        );
        let data = Subject::builder("p")
            .missing_observation(0., "cp")
            .observation(1., 1., "cp")
            .build();
        let m = model(&src, vec![data]);
        let out = m.ode_proposal(&site, 2).unwrap();
        close(out.gradients[0][0], first, 1e-10);
        close(out.hessians[0][0], second, 1e-10);
    }

    // Zero left endpoint and no parameter derivative at any time,
    // yet the forcing is nonzero between the endpoints.
    let src = "name = fromzero\nkind = ode\nparams = p\nstates = x\noutputs = cp\ndx(x) = time\nout(cp) = x + p\n";
    let m = model(
        src,
        vec![Subject::builder("p")
            .missing_observation(0., "cp")
            .observation(1., 1., "cp")
            .build()],
    );
    let (_, rows) = m.ode_trial_readings(&site, 0).unwrap();
    close(rows[0][0].predicted, 0.5, 1e-10);
}

#[test]
fn zero_trajectory_respects_step_limit_across_occasions() {
    let src = "name = constout\nkind = ode\nparams = p\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = x + p\n";
    let data = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(7., 1., "cp")
        .reset()
        .missing_observation(0., "cp")
        .observation(1., 1., "cp")
        .build();
    // Durations are 1+5+1, then 1 after the reset.
    for limit in [3, 4] {
        let cfg = Integration {
            max_attempts: limit,
            ..Default::default()
        };
        let m = model_with(src, vec![data.clone()], cfg);
        for order in 0..=2 {
            let result = m.ode_proposal(&[0.], order);
            if limit == 3 {
                assert!(matches!(result, Err(RegionError::Unresolved(_))));
            } else {
                assert_eq!(result.unwrap().attempts, 4);
            }
        }
    }
}
