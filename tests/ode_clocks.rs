#![cfg(feature = "regions")]
//! The mathematical timestamp uses the real sum of the binary64 inputs.
//! Three distinct sums in the tests below round to 121.0 in binary64.
use pharmsol::{
    regions::{RegionError, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

fn model(source: &str, subject: Subject) -> RegionalModel {
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap()
}

fn check(model: &RegionalModel, site: &[f64], predictions: &[f64]) {
    let normalizer = 0.5 * std::f64::consts::TAU.ln();
    // Every test observation is zero, every fixed SD is one.
    let expected: f64 = predictions.iter().map(|p| -normalizer - 0.5 * p * p).sum();
    let (values, _) = model.ode_values(site).unwrap();
    assert_eq!(values.len(), 1);
    let got = values[0];
    assert!(
        got.contains(expected),
        "site {site:?} expected {expected:.16e}, got {got:?}"
    );
    assert!(
        got.upper() - got.lower() < 1e-8,
        "weak value enclosure {got:?}"
    );
}

const BOLUS: &str = r#"
name = precise_lag
kind = ode
params = delay
states = central
outputs = cp
lag(oral) = delay
dx(central) = bolus(oral) + 0.0
out(cp) = central
"#;

#[test]
fn sub_ulp_separation_and_observation_first_at_exact_tie() {
    let model = model(
        BOLUS,
        Subject::builder("p")
            .bolus(120., 4., "oral")
            .observation(119., 0., "cp")
            .observation(121., 0., "cp")
            .observation(122., 0., "cp")
            .build(),
    );
    let before = 1_f64.next_down();
    let after = 1_f64.next_up();
    assert_eq!(120. + before, 121.);
    assert_eq!(120. + after, 121.);
    check(&model, &[before], &[0., 4., 4.]);
    check(&model, &[1.], &[0., 0., 4.]);
    check(&model, &[after], &[0., 0., 4.]);

    // A scalar comparison cannot justify a derivative at a tie or a single
    // branch across a crossing. The original affine enclosure still refuses.
    let bounds = [(before, after)];
    assert!(matches!(
        model.enclose(&bounds),
        Err(RegionError::Unresolved(_))
    ));
    assert!(matches!(
        model.ode_patch(&bounds, &[1.]),
        Err(RegionError::Unresolved(_))
    ));
    assert!(matches!(
        model.ode_patch(&[(1., 1.)], &[1.]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn near_event_duration_is_positive_and_absolute_time_is_preserved() {
    let source = r#"
name = absolute_clock
kind = ode
params = delay
states = a
outputs = cp
lag(oral) = delay
init(a) = 0.01 * time
dx(a) = bolus(oral) + 1e14 * time
out(cp) = a
"#;
    let model = model(
        source,
        Subject::builder("p")
            .bolus(120., 1., "oral")
            .observation(121., 0., "cp")
            .build(),
    );
    let left = 1_f64.next_down();
    let dt = 1. - left;
    // This first positive interval is shorter than one ulp of absolute time.
    let exact = 0.01 * (121. - dt) + 1. + 1e14 * dt * (121. - dt / 2.);
    check(&model, &[left], &[exact]);
    check(&model, &[1.], &[1.21]);
    check(&model, &[1_f64.next_up()], &[1.21]);
}

#[test]
fn two_moving_doses_on_either_side_of_a_sample() {
    let source = r#"
name = two_routes
kind = ode
params = dl, dr
states = a
outputs = cp
lag(left) = dl
lag(right) = dr
dx(a) = bolus(left) + bolus(right) + 0.0
out(cp) = a
"#;
    let model = model(
        source,
        Subject::builder("p")
            .bolus(120., 2., "left")
            .bolus(120., 5., "right")
            .observation(121., 0., "cp")
            .observation(121.5, 0., "cp")
            .build(),
    );
    let lo = 1_f64.next_down();
    let hi = 1_f64.next_up();
    check(&model, &[lo, hi], &[2., 7.]);
    check(&model, &[hi, lo], &[5., 7.]);
    check(&model, &[lo, lo], &[7., 7.]);
    check(&model, &[hi, 1.], &[0., 7.]);
}

#[test]
fn dose_uses_correct_covariate_piece_at_infusion_end() {
    let source = r#"
name = delayed_and_infused
kind = ode
params = delay
covariates = f
states = a
outputs = cp
lag(oral) = delay
dx(a) = bolus(oral) * f + infusion(drip)
out(cp) = a
"#;
    let mut subject = Subject::builder("p")
        .infusion(120., 5., "drip", 1.)
        .bolus(120., 2., "oral")
        .covariate("f", 120., 0.5)
        .covariate("f", 121., 1.)
        .observation(120.5, 0., "cp")
        .observation(121., 0., "cp")
        .observation(122., 0., "cp")
        .build();
    subject.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("f")
        .unwrap()
        .set_fixed(true);
    let model = model(source, subject);
    check(&model, &[1_f64.next_down()], &[2.5, 6., 6.]);
    check(&model, &[1.], &[2.5, 5., 7.]);
    check(&model, &[1_f64.next_up()], &[2.5, 5., 7.]);
}

#[test]
fn a_non_singleton_lag_expression_is_never_rounded_into_a_decision() {
    let source = BOLUS.replace("lag(oral) = delay", "lag(oral) = delay * 10.0");
    let model = model(
        &source,
        Subject::builder("p")
            .bolus(120., 2., "oral")
            .observation(121., 0., "cp")
            .build(),
    );
    assert!(matches!(
        model.ode_values(&[0.1]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn literal_lag_preserves_the_likelihood_peak_and_the_true_tie() {
    // A rounded tie makes the entire box look flat at LL = -48.616...
    // With delay just below one, the real peak is at k = 1 and the loss
    // at k = 1/2 is 12.5 natural log likelihood units.
    let subject = Subject::builder("p")
        .bolus(120., 1., "oral")
        .observation_with_error(
            121.,
            1.,
            "cp",
            ErrorPoly::new(0.1, 0., 0., 0.),
            Censor::None,
        )
        .build();
    let domain = [(0.5, 1.5)];
    let peak = -0.5 * std::f64::consts::TAU.ln() - 0.1_f64.ln();
    for (lag, before) in [
        ("0.9999999999999999", true),
        ("1.0", false),
        ("1.0000000000000002", false),
    ] {
        let source = BOLUS
            .replace("params = delay", "params = k")
            .replace("lag(oral) = delay", &format!("lag(oral) = {lag}"))
            .replace("out(cp) = central", "out(cp) = k * central");
        let m = model(&source, subject.clone());
        let p = m.ode_patch(&domain, &[0.5]).unwrap();
        let all = p.scores(&domain).unwrap();
        let gradient = if before { 50. } else { 0. };
        assert!(all[0].log.gradient[0].contains(gradient));
        for k in [0.5, 1., 1.5] {
            let prediction = if before { k } else { 0. };
            let expected = peak - 50. * (1_f64 - prediction).powi(2);
            let point = m.ode_values(&[k]).unwrap().0[0];
            let spot = p.scores(&[(k, k)]).unwrap()[0].bound;
            assert!(point.contains(expected), "{lag}: {point:?} vs {expected}");
            assert!(spot.contains(expected), "{lag}: {spot:?} vs {expected}");
            assert!(spot.upper() - spot.lower() < 1e-8);
            assert!(all[0].bound.contains(expected));
        }
        if before {
            assert!(p.anchor_logs().unwrap()[0].contains(peak - 12.5));
            assert!(matches!(
                m.enclose(&domain),
                Err(RegionError::Unresolved(_))
            ));
        }
    }
}

#[test]
fn literal_lag_uses_the_compensated_scalar_screen() {
    let source = r#"
name = fixed_screen
kind = ode
params = m, fraction
states = a
outputs = cp
lag(load) = 1.0
dx(a) = fraction * bolus(load) + infusion(iv) - m * a / (1.0 + a)
out(cp) = a
"#;
    let s = Subject::builder("p")
        .bolus(120., 1., "load")
        .observation(121., 0., "cp")
        .observation(122., 0., "cp")
        .build();
    let cell = [(1., 1.), (1., 1.)];
    assert!(model(source, s.clone())
        .ode_screen(&cell)
        .unwrap()
        .is_some());
    let delayed = source.replace("lag(load) = 1.0", "lag(load) = 0.9999999999999999");
    let m = model(&delayed, s);
    let bands = m.ode_screen(&cell).unwrap().unwrap();
    let exact = m.ode_values(&[1., 1.]).unwrap().0;
    assert!((bands[0] - exact[0]).contains(0.));
}

#[test]
fn literal_delay_retains_absolute_time_on_a_sub_ulp_step() {
    let source = r#"
name = literal_absolute_clock
kind = ode
params = k
states = a
outputs = cp
lag(oral) = 0.9999999999999999
init(a) = 0.01 * time
dx(a) = bolus(oral) + k * 1e14 * time
out(cp) = a
"#;
    let m = model(
        source,
        Subject::builder("p")
            .bolus(120., 1., "oral")
            .observation(121., 0., "cp")
            .build(),
    );
    let bounds = [(0.5, 1.5)];
    let patch = m.ode_patch(&bounds, &[1.]).unwrap();
    let dt = 1. - 1_f64.next_down();
    for k in [0.5, 1., 1.5] {
        let exact = 0.01 * (121. - dt) + 1. + k * 1e14 * dt * (121. - dt / 2.);
        check(&m, &[k], &[exact]);
        let ll = -0.5 * (std::f64::consts::TAU.ln() + exact * exact);
        assert!(patch.scores(&[(k, k)]).unwrap()[0].bound.contains(ll));
    }
}

#[test]
fn signed_zero_does_not_change_observation_before_bolus() {
    for time in [-0., 0.] {
        let subject = Subject::builder("p")
            .bolus(time, 4., "oral")
            .observation(-time, 0., "cp")
            .observation(1., 0., "cp")
            .build();
        let m = model(BOLUS, subject);
        for delay in [-0., 0.] {
            check(&m, &[delay], &[0., 4.]);
        }
    }
}
