//! Fractional powers whose inputs start at zero. No model-specific
//! derivatives or substitutions are given to the integrator.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::TAU;

fn compile(source: &str, patient: Subject) -> RegionalModel {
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
        Integration::default(),
    )
    .unwrap()
}
fn one() -> Subject {
    Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1., 1.4, "cp")
        .build()
}
fn encloses(i: I, y: f64, width: f64) {
    // The closed-form comparison itself is evaluated in binary64.
    assert!(
        i.lower() - 5e-14 <= y && y <= i.upper() + 5e-14,
        "{i:?} excludes {y}"
    );
    assert!(i.upper() - i.lower() <= width, "{i:?} wider than {width}");
}
const CASCADE: &str = r#"
name = cascade
kind = ode
params = a, p
states = speed, signal, response
outputs = cp
dx(speed) = a
dx(signal) = speed
dx(response) = pow(max(signal,0.0) / 1.0, p)
out(cp) = response
"#;
fn ll(a: f64, p: f64) -> f64 {
    // signal(t) = a t² / 2, response(T) = (a/2)^p T^(2p+1)/(2p+1).
    let y = (a / 2.).powf(p) / (2. * p + 1.);
    -0.5 * ((1.4 - y).powi(2) + TAU.ln())
}
#[test]
fn variable_exponent_has_finite_parameter_derivatives_at_startup() {
    let m = compile(CASCADE, one());
    let site = [2., 0.75];
    let (scalar, _) = m.ode_values(&site).unwrap();
    encloses(scalar[0], ll(site[0], site[1]), 1e-8);
    let p = m.ode_patch(&[(2., 2.), (0.75, 0.75)], &site).unwrap();
    let z = &p.scores(p.bounds()).unwrap()[0].log;
    encloses(z.value, ll(2., 0.75), 1e-8);
    encloses(z.gradient[0], 0.15, 1e-8);
    encloses(z.gradient[1], -0.32, 1e-8);
    // Upper triangle of one half the log likelihood Hessian.
    encloses(z.curvature[0], -0.020625, 1e-8);
    encloses(z.curvature[1], 0.064, 1e-8);
    encloses(z.curvature[2], 0.2048, 1e-8);
}
#[test]
fn square_root_of_an_independent_source_has_the_same_startup_as_a_half_power() {
    // signal(t) = a t² / 2 and response(1) = sqrt(a/2)/2.
    for arg in ["signal", "max(signal, 0.0) / 1.0"] {
        let source = CASCADE
            .replace("params = a, p", "params = a")
            .replace("pow(max(signal,0.0) / 1.0, p)", &format!("sqrt({arg})"));
        let m = compile(&source, one());
        encloses(m.ode_values(&[2.]).unwrap().0[0], ll(2., 0.5), 1e-8);
        let patch = m.ode_patch(&[(2., 2.)], &[2.]).unwrap();
        let z = &patch.scores(patch.bounds()).unwrap()[0].log;
        encloses(z.value, ll(2., 0.5), 1e-8);
        encloses(z.gradient[0], 0.1125, 1e-8);
        encloses(z.curvature[0], -0.021875, 1e-8);
        let region = m.ode_patch(&[(1.875, 2.125)], &[2.]).unwrap();
        for a in [1.875, 2., 2.125] {
            let score = &region.scores(&[(a, a)]).unwrap()[0];
            encloses(score.bound, ll(a, 0.5), 0.01);
        }
        if arg == "signal" {
            assert!(m.ode_values(&[-2.]).is_err());
            assert!(m.ode_patch(&[(-2.125, -1.875)], &[-2.]).is_err());
        } else {
            let patch = m.ode_patch(&[(-2.125, -1.875)], &[-2.]).unwrap();
            encloses(patch.anchor_logs().unwrap()[0], ll(0., 0.5), 1e-8);
        }
    }
}

#[test]
fn square_root_startup_preserves_scale_and_mixed_derivatives() {
    // At time one, response = sqrt(a/(2*p))/2 for p > 0.
    for arg in ["max(signal / p, 0.0)", "max(signal, 0.0) / p"] {
        let source = CASCADE.replace("pow(max(signal,0.0) / 1.0, p)", &format!("sqrt({arg})"));
        let m = compile(&source, one());
        let patch = m.ode_patch(&[(2., 2.), (1., 1.)], &[2., 1.]).unwrap();
        let z = &patch.scores(patch.bounds()).unwrap()[0].log;
        encloses(z.gradient[1], -0.225, 1e-8);
        encloses(z.curvature[1], -0.0125, 1e-8);
        encloses(z.curvature[2], 0.1375, 1e-8);
        assert!(m.ode_values(&[2., 0.]).is_err());
        assert!(m
            .ode_patch(&[(1.9, 2.1), (-0.1, 0.1)], &[2., 0.05])
            .is_err());
    }
}

#[test]
fn startup_patch_includes_concentrations_away_from_anchor() {
    let m = compile(CASCADE, one());
    let region = m
        .ode_patch(&[(1.875, 2.125), (0.725, 0.775)], &[2., 0.75])
        .unwrap();
    for a in [1.875, 2., 2.125] {
        for p in [0.725, 0.75, 0.775] {
            let r = &region.scores(&[(a, a), (p, p)]).unwrap()[0];
            let da = I::point(a) - I::point(2.);
            let dp = I::point(p) - I::point(0.75);
            let j = &r.log;
            let y = j.value
                + j.gradient[0] * da
                + j.gradient[1] * dp
                + j.curvature[0] * da.square()
                + I::point(2.) * j.curvature[1] * da * dp
                + j.curvature[2] * dp.square();
            encloses(r.bound, ll(a, p), 0.05);
            encloses(y, ll(a, p), 0.05);
        }
    }
}

#[test]
fn exact_zero_drive_can_precede_a_dose() {
    let s = r#"
name = plateau
kind = ode
params = p
states = speed, signal, response
outputs = cp
dx(speed) = bolus(oral)
dx(signal) = speed
dx(response) = pow(max(signal,0.0) / 2.0, p)
out(cp) = response
"#;
    let patient = Subject::builder("0")
        .observation(0., 0., "cp")
        .observation(1., 0., "cp")
        .bolus(1., 2., "oral")
        .observation(2., 0., "cp")
        .build();
    let m = compile(s, patient);
    let answer = -0.5 * ((4_f64 / 7.).powi(2) + 3. * TAU.ln());
    let (vals, _) = m.ode_values(&[0.75]).unwrap();
    encloses(vals[0], answer, 1e-8);
    let patch = m.ode_patch(&[(0.75, 0.75)], &[0.75]).unwrap();
    let row = &patch.scores(patch.bounds()).unwrap()[0].log;
    encloses(row.value, answer, 1e-8);
    encloses(row.gradient[0], (4_f64 / 7.).powi(3), 1e-8);
}

#[test]
fn nonunique_direct_and_indirect_feedback_are_rejected() {
    // Both systems admit the zero solution and positive solutions starting
    // after arbitrary delays. The second has a two-state feedback loop.
    for signal in ["response", "signal"] {
        let s = format!(
            "name = feedback
kind = ode
params = p
states = signal, response
outputs = cp
dx(signal) = response
dx(response) = pow(max({signal},0.0),p)
out(cp) = response
"
        );
        let root = s.replace(
            &format!("pow(max({signal},0.0),p)"),
            &format!("sqrt(max({signal},0.0) / p)"),
        );
        for expr in [s, root] {
            let m = compile(&expr, one());
            assert!(m.ode_values(&[0.5]).is_err());
            assert!(m.ode_patch(&[(0.4, 0.6)], &[0.5]).is_err());
        }
    }
}

#[test]
fn a_drive_with_feedback_through_its_scale_or_exponent_is_not_exogenous() {
    for drive in [
        "sqrt(max(signal,0.0) / (1.0 + response))",
        "pow(max(signal,0.0) / (1.0 + response), 0.5)",
        "pow(max(signal,0.0), 0.5 + response)",
    ] {
        let source = CASCADE
            .replace("params = a, p", "params = a")
            .replace("pow(max(signal,0.0) / 1.0, p)", drive);
        let m = compile(&source, one());
        assert!(m.ode_values(&[2.]).is_err(), "{drive}");
        assert!(m.ode_patch(&[(1.9, 2.1)], &[2.]).is_err(), "{drive}");
    }
}

#[test]
fn no_extension_to_explicit_log_zero_or_nonpositive_powers() {
    let logged = CASCADE.replace(
        "pow(max(signal,0.0) / 1.0, p)",
        "exp(p * ln(max(signal,0.0)))",
    );
    assert!(compile(&logged, one()).ode_values(&[2., 0.75]).is_err());
    let m = compile(CASCADE, one());
    assert!(m.ode_values(&[2., -0.5]).is_err());
    assert!(m.ode_patch(&[(2., 2.), (-0.1, 0.5)], &[2., 0.25]).is_err());
}

// Three equally fast transit compartments give signal(t)=t² exp(-t).
// Expand 1/(1+(signal/c)^p) in a geometric series and integrate each
// term against the linear response's exponential kernel at T=1. Taylor
// expansion about t=1 gives positive terms with ratio < 1/2. For the
// inputs in this test, omitted tails are below 1e-17 before rounding.
fn inhibition(p: f64, c: f64, r: f64, b: f64) -> f64 {
    let mut total = 0.;
    let mut weight = 1.;
    let a = -(-p * (1. + c.ln())).exp();
    for n in 1..=32 {
        weight *= a;
        let u = n as f64 * p;
        let mut term = 1. / (2. * u + 1.);
        let mut moment = term;
        for j in 2..=65 {
            term *= (u - r) / (2. * u + j as f64);
            moment += term;
        }
        total += weight * moment;
    }
    b + b * r * total
}
#[test]
fn indirect_inhibition_with_a_varying_scale_and_initial_value() {
    let source = r#"
name = turnover
kind = ode
params = p, scale, kout, baseline
covariates = wt
states = depot, central, signal, activity
outputs = cp
allometry = pow(wt / 70.0, 0.75)
inhibition = pow(max(signal, 0.0) / scale, p)
init(activity) = baseline
dx(depot) = bolus(oral) - depot
dx(central) = depot - allometry * central
dx(signal) = central - signal
dx(activity) = kout * (baseline / (1.0 + inhibition) - activity)
out(cp) = activity
"#;
    let patient = Subject::builder("0")
        .covariate("wt", 0., 70.)
        .bolus(0., 2., "oral")
        .observation(1., 80., "cp")
        .build();
    let m = compile(source, patient);
    let at = [0.75, 4., 0.125, 80.];
    let obs = |p, c, r, b| -0.5 * ((80. - inhibition(p, c, r, b)).powi(2) + TAU.ln());
    let answer = obs(0.75, 4., 0.125, 80.);
    encloses(m.ode_values(&at).unwrap().0[0], answer, 1e-7);
    let cell = [(0.745, 0.755), (3.95, 4.05), (0.123, 0.127), (79.9, 80.1)];
    let patch = m.ode_patch(&cell, &at).unwrap();
    let row = &patch.scores(&at.map(|t| (t, t))).unwrap()[0].log;
    encloses(row.value, answer, 1e-7);
    let ratio = inhibition(0.75, 4., 0.125, 1.);
    encloses(row.gradient[3], 80. * (1. - ratio) * ratio, 1e-7);
    for [p, c, r, b] in [[0.745, 4.05, 0.123, 80.1], [0.755, 3.95, 0.127, 79.9]] {
        let term = &patch.scores(&[p, c, r, b].map(|t| (t, t))).unwrap()[0];
        encloses(term.bound, obs(p, c, r, b), 1e-2);
    }
}

#[test]
fn raw_power_needs_a_positive_factor_even_when_clamping_would_be_legal() {
    let source = CASCADE.replace("max(signal,0.0) / 1.0", "signal");
    let plain = compile(&source, one());
    let clamped = compile(CASCADE, one());
    let at = [2., 0.75];
    encloses(plain.ode_values(&at).unwrap().0[0], ll(2., 0.75), 1e-8);
    assert!(plain.ode_values(&[-2., 0.75]).is_err());
    let negative = [(-2.125, -1.875), (0.7, 0.8)];
    assert!(plain.ode_patch(&negative, &[-2., 0.75]).is_err());
    let ok = clamped.ode_patch(&negative, &[-2., 0.75]).unwrap();
    encloses(
        ok.scores(&negative).unwrap()[0].bound,
        -0.5 * (1.4_f64.powi(2) + TAU.ln()),
        1e-8,
    );
}

#[test]
fn cubic_source_is_factored_at_its_first_nonzero_order() {
    // At a=6, signal(t)=t^3 and the final response is 1/(3p+1).
    let source = CASCADE.replace("dx(speed) = a", "dx(speed) = a * time");
    let m = compile(&source, one());
    let patch = m.ode_patch(&[(6., 6.), (0.5, 0.5)], &[6., 0.5]).unwrap();
    let row = &patch.scores(patch.bounds()).unwrap()[0].log;
    encloses(row.value, -0.5 * (1. + TAU.ln()), 1e-8);
    encloses(row.gradient[1], -0.48, 1e-8);
    encloses(row.curvature[2], 0.4608, 1e-8);
}

#[test]
fn flat_parameter_jet_does_not_remove_a_singular_derivative() {
    // At a=0 a⁴ has zero first and second derivatives. Taking the square
    // root afterwards changes the second derivative. A verifier may reject
    // this singular representation, but cannot claim zero curvature.
    for (initial, field, coefficient) in [("0.0", "a*a*a*a", 2. / 3.), ("a*a*a*a", "0.0", 1.)] {
        let s = format!(
            "name = flat
kind = ode
params = a
states = signal, response
outputs = cp
init(signal) = {initial}
dx(signal) = {field}
dx(response) = pow(max(signal, 0.0), 0.5)
out(cp) = response
"
        );
        let m = compile(&s, one());
        encloses(
            m.ode_values(&[0.]).unwrap().0[0],
            -0.5 * (TAU.ln() + 1.4_f64.powi(2)),
            1e-8,
        );
        if let Ok(p) = m.ode_patch(&[(0., 0.)], &[0.]) {
            encloses(
                p.scores(p.bounds()).unwrap()[0].log.curvature[0],
                1.4 * coefficient,
                1e-8,
            );
        }
    }
}
