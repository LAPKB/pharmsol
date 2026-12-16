use pharmsol::{
    regions::{Interval, RegionalModel},
    Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const DECAY: &str = r#"
name = tracer_recovery
kind = analytical
params = clearance, size
states = reservoir
outputs = reading
bolus(pulse) -> reservoir
ke = clearance / size
structure = one_compartment
out(reading) = reservoir / size
"#;

const MIXTURE: &str = r#"
name = two_binding_sites
kind = ode
params = alpha, beta, frac, gain
states = placeholder
outputs = reading
dx(placeholder) = 0
out(reading) = ln(gain * (frac * (1 / (1 + alpha * time)) + (1 - frac) * (1 / (1 + beta * time))))
"#;

fn compile(source: &str, data: Vec<Subject>) -> RegionalModel {
    let assay = crate::assay("reading", 0.35);
    RegionalModel::new(source, &Data::new(data), &assay, Default::default()).unwrap()
}

fn samples() -> Vec<Subject> {
    vec![
        Subject::builder("p")
            .observation(0.75, 1.2, "reading")
            .observation(3.25, 0.4, "reading")
            .build(),
        Subject::builder("q")
            .observation(0.75, 1.6, "reading")
            .observation(5., 0.75, "reading")
            .build(),
    ]
}

/// Compare a whole patient including log normalization, rather than only
/// testing whether the parser recognized a particular string.
fn check_recovery(model: &RegionalModel, point: &[f64]) {
    let response = model.responses().unwrap();
    let actual = model.at(point).unwrap();
    let params = response.trial_components(point).unwrap();
    let predicted = response.trial_jacobian(point).unwrap();
    let fixed = point.iter().map(|&x| (x, x)).collect::<Vec<_>>();
    let parts = response.ranges(&fixed).unwrap();
    assert_eq!(response.patients().len(), actual.patients.len());
    for (records, score) in response.patients().iter().zip(&actual.patients) {
        let mut ll = 0.;
        for record in records {
            let j = record.design;
            let val = response.trial_response(j, &params).unwrap();
            let raw = parts.iter().fold(Interval::ZERO, |y, &(weight, axis)| {
                y + weight * response.basis(j, axis).unwrap().value
            });
            assert!(raw.contains(val), "{raw:?} missed {val}");
            let fitted = if response.log_scale() { val.ln() } else { val };
            assert!((predicted[j].0 - fitted).abs() < 1e-12);
            let z = (record.observed - fitted) * record.inv_sd.midpoint();
            ll += record.log_peak.midpoint() - 0.5 * z * z;
        }
        assert!((ll - score.center).abs() <= score.error + 1e-10);
    }
}

#[test]
fn scalar_decay_tracks_same_time_bolus_order_and_resets() {
    let subject = Subject::builder("p")
        .bolus(0., 12., "pulse")
        .observation(0., 0., "reading")
        .observation(1., 2.4, "reading")
        .bolus(1., 4., "pulse")
        .missing_observation(2., "reading")
        .observation_with_error(
            3.,
            1.7,
            "reading",
            ErrorPoly::new(0.2, 0.01, 0., 0.),
            Censor::None,
        )
        .reset()
        .bolus(0., 5., "pulse")
        .observation(0.5, 0.8, "reading")
        .build();
    let model = compile(DECAY, vec![subject]);
    let response = model.responses().unwrap();
    let point = [1., 4.];
    let jacobian = response.trial_jacobian(&point).unwrap();
    let expected = [
        0.,
        3. * (-0.25_f64).exp(),
        3. * (-0.75_f64).exp() + (-0.5_f64).exp(),
        1.25 * (-0.125_f64).exp(),
    ];
    let records = &response.patients()[0];
    assert_eq!(records.len(), expected.len());
    for (row, mean) in records.iter().zip(expected) {
        assert!((jacobian[row.design].0 - mean).abs() < 1e-12);
    }
    check_recovery(&model, &point);
}

#[test]
fn overlapping_elapsed_intervals_do_not_merge_distinct_bolus_histories() {
    let subject = |id: &str, time| {
        Subject::builder(id)
            .bolus(time, 1., "pulse")
            .observation(1., 0.6, "reading")
            .build()
    };
    // Both differences round to 0.75, but the second dose is later.
    let a = 0.25_f64;
    let b = a.next_up();
    let age = |t| Interval::ONE - Interval::point(t);
    assert_eq!(age(a), age(b));
    assert_ne!(age(a).lower(), age(a).upper());
    let model = compile(DECAY, vec![subject("A", a), subject("B", b)]);
    let response = model.responses().unwrap();
    let records = response.patients();
    assert_ne!(records[0][0].design, records[1][0].design);
    assert_eq!(response.designs(), 2);
}

#[test]
fn positive_rational_mixture_matches_likelihood_and_physical_derivatives() {
    let model = compile(MIXTURE, samples());
    let r = model.responses().unwrap();
    assert!(r.log_scale());
    assert_eq!(r.designs(), 3);
    let bounds = [(0.01, 0.1), (0.25, 1.), (0.1, 0.9), (0.7, 3.)];
    assert_eq!(r.ranges(&bounds).unwrap().len(), 2);
    let x = [0.07, 0.6, 0.25, 2.2];
    check_recovery(&model, &x);
    let jac = r.trial_jacobian(&x).unwrap();
    for axis in 0..x.len() {
        let (mut lo, mut hi) = (x, x);
        lo[axis] -= 1e-6;
        hi[axis] += 1e-6;
        let left = r.trial_components(&lo).unwrap();
        let right = r.trial_components(&hi).unwrap();
        for (j, (_, derivatives)) in jac.iter().enumerate() {
            let f = |parts: &[(f64, f64)]| r.trial_response(j, parts).unwrap().ln();
            let finite = (f(&right) - f(&left)) / 2e-6;
            assert!((finite - derivatives[axis]).abs() < 1e-7);
        }
    }
    let mut signed = bounds;
    signed[2] = (0.2, 1.3);
    assert!(r.ranges(&signed).is_none());
    assert!(r.ranges(&bounds[..3]).is_none());
}

#[test]
fn reject_censoring_and_unequal_basis_shapes() {
    for censor in [Censor::BLOQ, Censor::ALOQ] {
        let patient = Subject::builder("p")
            .observation(0.25, 1., "reading")
            .censored_observation(1.75, 0.2, "reading", censor)
            .build();
        assert!(compile(MIXTURE, vec![patient]).responses().is_none());
    }
    let mixed = MIXTURE.replace("1 / (1 + beta * time)", "exp(-beta * time)");
    assert!(compile(&mixed, samples()).responses().is_none());
}

#[test]
fn state_independent_output_does_not_prove_existence_of_hidden_dynamics() {
    // At x(0)=1, x'=x² has a pole one time unit later. An output that
    // ignores x is insufficient grounds for skipping validation of the ODE.
    let hidden = MIXTURE.replace(
        "dx(placeholder) = 0",
        "init(placeholder) = 1\ndx(placeholder) = placeholder * placeholder",
    );
    assert!(compile(&hidden, samples()).responses().is_none());
}

#[test]
fn moving_lag_and_active_infusion_require_the_standard_enclosure() {
    let lagged = DECAY
        .replace(
            "params = clearance, size",
            "params = clearance, size, delay",
        )
        .replace("structure =", "lag(pulse) = delay\nstructure =");
    let bolus = Subject::builder("q")
        .bolus(0., 5., "pulse")
        .observation(0.5, 2., "reading")
        .build();
    assert!(compile(&lagged, vec![bolus]).responses().is_none());
    let infusion = DECAY.replace("bolus(pulse)", "infusion(drip)");
    let infused = Subject::builder("r")
        .infusion(0., 10., "drip", 1.5)
        .observation(1., 2.4, "reading")
        .build();
    assert!(compile(&infusion, vec![infused]).responses().is_none());
}

#[test]
fn ongoing_and_completed_infusions_use_the_ode_path() {
    let source = r#"
name = overlapping_drips
kind = ode
params = k
states = amount
outputs = reading
dx(amount) = infusion(drip) - k * amount
out(reading) = amount
"#;
    let subject = Subject::builder("p")
        .infusion(0., 4., "drip", 2.)
        .infusion(1., 1., "drip", 1.)
        .observation(1.5, 3.2, "reading")
        .observation(3., 3., "reading")
        .build();
    let model = compile(source, vec![subject]);
    assert!(model.responses().is_none());
    for k in [0_f64, 0.25] {
        let integral = |h: f64| if k == 0. { h } else { -(-k * h).exp_m1() / k };
        let expected = [
            2. * integral(1.5) + integral(0.5),
            (2. * integral(2.) + integral(1.)) * (-k).exp(),
        ];
        let (logs, _) = model.ode_values(&[k]).unwrap();
        let (_, trial) = model.ode_trial_readings(&[k], 1).unwrap();
        let ll = [3.2, 3.]
            .into_iter()
            .zip(expected)
            .map(|(observed, y)| {
                -0.5 * (std::f64::consts::TAU.ln() + ((observed - y) / 0.35).powi(2))
                    - 0.35_f64.ln()
            })
            .sum::<f64>();
        assert!(logs[0].lower() <= ll + 1e-12 && logs[0].upper() >= ll - 1e-12);
        assert_eq!(trial[0].len(), 2);
        for (i, y) in expected.into_iter().enumerate() {
            assert!((trial[0][i].predicted * 0.35 - y).abs() < 1e-7);
        }
    }
}

#[test]
fn equal_outward_intervals_do_not_identify_a_shared_anchor() {
    // At binary64 precision 1 + 1e-17 and 1 + 2e-17 round to the same
    // number, but their exact values differ. Collapsing the interval to
    // one common anchor would impose a false equality between patients.
    let src = r#"
name = distinct_clocks
kind = ode
params = alpha, beta, frac
covariates = bias
states = placeholder
outputs = reading
dx(placeholder) = 0
out(reading) = frac * exp(-alpha * min(time + bias, 10)) + (1 - frac) * exp(-beta * min(time + bias, 10))
"#;
    let patient = |id: &str, bias| {
        Subject::builder(id)
            .covariate("bias", 0., bias)
            .observation(1., 0.6, "reading")
            .build()
    };
    let model = compile(
        src,
        vec![
            patient("A", 1e-17),
            patient("B", 2e-17),
            patient("C", 1e-17),
        ],
    );
    let response = model.responses().unwrap();
    let patients = response.patients();
    assert_ne!(patients[0][0].design, patients[1][0].design);
    assert_eq!(patients[0][0].design, patients[2][0].design);
    assert_eq!(response.designs(), 2);
}

#[test]
fn matching_intervals_do_not_establish_a_common_basis_within_one_record() {
    let src = |a: &str, b: &str| {
        format!(
            r#"
name = separate_designs
kind = ode
params = alpha, beta, frac
covariates = first, second
states = placeholder
outputs = reading
dx(placeholder) = 0
out(reading) = frac * exp(-alpha * {a}) + (1 - frac) * exp(-beta * {b})
"#
        )
    };
    let patient = || {
        Subject::builder("p")
            .covariate("first", 0., 1.)
            .covariate("first", 1e17, 2.)
            .covariate("second", 0., 1.)
            .covariate("second", 1e17, 3.)
            .observation(1., 0.6, "reading")
            .build()
    };
    // At time one the two covariate slopes are distinct and the exact
    // interpolants differ. All of these expressions have the same interval.
    let a = Interval::ONE + Interval::point(1e-17);
    let b = Interval::ONE + Interval::point(2e-17);
    assert_eq!(a, b);
    assert_ne!(a.lower(), a.upper());
    for (a, b) in [
        ("first", "second"),
        ("min(first,10)", "min(second,10)"),
        ("min(first,second)", "max(first,second)"),
        ("max(first,0)", "max(time + 2e-17,0)"),
    ] {
        assert!(
            compile(&src(a, b), vec![patient()]).responses().is_none(),
            "{a} vs {b}"
        );
    }
    // Identical nested computations still match when compiled separately.
    let shared = "min(max(first,second),10)";
    let response = compile(&src(shared, shared), vec![patient()])
        .responses()
        .unwrap();
    assert_eq!(response.component_count(), 2);
    assert_eq!(
        response
            .component_vertices(&[(0.1, 1.), (1., 2.), (0., 1.)])
            .unwrap()
            .len(),
        8
    );
}
