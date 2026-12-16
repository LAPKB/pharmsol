use pharmsol::{
    ode_with_source,
    prelude::*,
    regions::{RegionError, RegionalModel},
};

fn regional(native: &equation::ODE, subject: Subject) -> RegionalModel {
    let errors = crate::assay("cp", 1.);
    RegionalModel::from_equation(
        native,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap()
}

fn check(
    (native, source): (equation::ODE, &str),
    k: f64,
    subject: Subject,
    expected: f64,
) -> RegionalModel {
    let native = native
        .with_solver(OdeSolver::ExplicitRk(ExplicitRkTableau::Tsit45))
        .with_tolerances(1e-11, 1e-12)
        .with_max_steps(1024);
    assert_eq!(native.regional_source(), Some(source));
    let model = regional(&native, subject.clone());
    let (logs, _) = model.ode_values(&[k]).unwrap();
    let peak = -0.5 * std::f64::consts::TAU.ln();
    assert!(
        (logs[0].lower() - peak).abs() < 1e-8 && (logs[0].upper() - peak).abs() < 1e-8,
        "{logs:?}"
    );
    let prediction = native.predict(&subject, &[k]).unwrap();
    let actual = prediction.flat_predictions()[0];
    assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    model
}

#[test]
fn additive_dose_survives_large_canceling_flow() {
    let pair = ode_with_source! {
        name: "jump", params: [k], states: [a], outputs: [cp],
        diffeq: |_x, _t, dx| { dx[a] = bolus[iv] + k - k; },
        out: |x, _t, y| { y[cp] = x[a]; },
    };
    let subject = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 1., "cp")
        .build();
    check(pair, 2.0_f64.powi(53), subject, 1.);
}

#[test]
fn availability_is_computed_before_scaling_the_amount() {
    // Multiplying the dose by 1e-200 first would underflow.
    let pair = ode_with_source! {
        name: "factor", params: [k], states: [a], outputs: [cp],
        diffeq: |_x, _t, dx| { dx[a] = bolus[iv] * 1.0e-200 * k; },
        out: |x, _t, y| { y[cp] = x[a]*k; },
    };
    let subject = Subject::builder("p")
        .bolus(0., 1e-200, "iv")
        .observation(1., 1., "cp")
        .build();
    check(pair, 1e200, subject, 1.);
}

#[test]
fn scale_only_needs_to_exist_at_delivery() {
    let pair = ode_with_source! {
        name: "finite", params: [k], states: [a], outputs: [cp],
        diffeq: |x, t, dx| { dx[a] = bolus[iv] * (1.0 - t).sqrt() - k*x[a]; },
        out: |x, _t, y| { y[cp] = x[a]; },
    };
    let expected = (-0.5_f64).exp();
    let subject = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(2., expected, "cp")
        .build();
    check(pair, 0.25, subject, expected);
}

#[test]
fn inactive_inputs_do_not_contaminate_other_scales() {
    let pair = ode_with_source! {
        name: "separate", params: [k], states: [a], outputs: [cp],
        lag: |_t| {lag!{7 => 0.25}},
        diffeq: |_x, t, dx| {
            let early = 1.0 - t;
            let scale = early.sqrt()*k;
            dx[a] = bolus[7] * scale + (t - 1.0).sqrt() * bolus(other);
        },
        out: |x, _t, y| { y[cp] = x[a]; },
    };
    let expected = 0.25 * 0.75_f64.sqrt() + 2.;
    let subject = Subject::builder("p")
        .bolus(0., 1., "7")
        .bolus(2., 2., "other")
        .observation(3., expected, "cp")
        .build();
    let bad = Subject::builder("p")
        .bolus(0., 1., "other")
        .observation(3., expected, "cp")
        .build();
    let bad = regional(&pair.0, bad);
    let bounds = [(0.24, 0.26)];
    let at = [0.25];
    for failure in [
        bad.enclose(&bounds).err(),
        bad.ode_values(&at).err(),
        bad.ode_patch(&bounds, &at).err(),
        bad.ode_contracted_patch(&bounds, &at).err(),
    ] {
        assert!(matches!(failure, Some(RegionError::Unresolved(_))));
    }
    assert!(matches!(
        bad.ode_proposal(&at, 2),
        Err(RegionError::Unsupported(_))
    ));
    let model = check(pair, 0.25, subject, expected);
    let peak = -0.5 * std::f64::consts::TAU.ln();
    for order in 0..=2 {
        let trial = model.ode_proposal(&at, order).unwrap();
        assert!((trial.logs[0] - peak).abs() < 1e-10);
        if order == 2 {
            assert!((trial.hessians[0][0] + 0.75).abs() < 1e-10);
        }
    }
    let direct = model.enclose(&bounds).unwrap();
    assert!(direct.patients[0].upper >= peak);
    let patch = model.ode_patch(&bounds, &at).unwrap();
    let contracted = model.ode_contracted_patch(&bounds, &at).unwrap();
    for x in [
        patch.anchor_logs().unwrap()[0],
        contracted.anchor_logs().unwrap()[0],
    ] {
        assert!(x.lower() <= peak && peak <= x.upper());
    }
}
