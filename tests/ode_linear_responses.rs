#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const ODE: &str = r#"
name = single
kind = ode
params = cl, v
states = a
outputs = cp
dx(a) = bolus(push) + infusion(drip) - cl * a / v
out(cp) = a / v
"#;
fn compile(source: &str, patients: Vec<Subject>) -> RegionalModel {
    let assay = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &Data::new(patients), &assay, Default::default()).unwrap()
}
fn histories() -> Vec<Subject> {
    vec![
        Subject::builder("p")
            .bolus(0., 8., "push")
            .infusion(0., 8., "drip", 2.)
            .observation(0.5, 2.1, "cp")
            .infusion(1., 2., "drip", 2.)
            .observation(1.5, 1.3, "cp")
            .observation_with_error(
                3.,
                1.1,
                "cp",
                ErrorPoly::new(0.2, 0.12, 0., 0.),
                Censor::None,
            )
            .reset()
            .bolus(0., 4., "push")
            .observation(0.5, 0.9, "cp")
            .build(),
        Subject::builder("q")
            .bolus(0., 2., "push")
            .observation(0.5, 1.2, "cp")
            .bolus(0.5, 1., "push")
            .observation(0.75, 0.4, "cp")
            .build(),
    ]
}

fn check(m: &RegionalModel, point: [f64; 2]) {
    assert!(m.responses().is_none());
    let r = m.linear_responses().unwrap();
    assert_eq!(r.component_count(), 1);
    let params = point.map(|x| (x, x));
    let (a, k) = r.ranges(&params).unwrap()[0];
    let actual = m.ode_observations(&point).unwrap().0;
    let trial = r.trial_jacobian(&point).unwrap();
    assert_eq!(r.patients().len(), actual.len());
    for (records, computed) in r.patients().iter().zip(actual) {
        assert_eq!(records.len(), computed.len());
        for (row, measured) in records.iter().zip(computed) {
            let b = r.basis(row.design, k).unwrap().value;
            let y = if r.log_scale() { (a * b).ln() } else { a * b };
            let ll =
                row.log_peak - I::point(0.5) * ((I::point(row.observed) - y) * row.inv_sd).square();
            assert!(y.is_valid() && ll.is_valid());
            assert!(
                y.lower() <= measured.prediction.upper()
                    && y.upper() >= measured.prediction.lower(),
                "{y:?} {:?}",
                measured.prediction
            );
            assert!(
                ll.lower() <= measured.log_kernel.upper()
                    && ll.upper() >= measured.log_kernel.lower()
            );
            assert!((trial[row.design].0 - y.midpoint()).abs() < 1e-9);
        }
    }
}

#[test]
fn raw_and_log_match_direct_ode_on_overlaps_ties_and_resets() {
    for s in [
        ODE.to_string(),
        ODE.replace("out(cp) = a / v", "out(cp) = ln(a / v)"),
    ] {
        let m = compile(&s, histories());
        for cl in [0., 1e-14, 0.5, 2., 4.] {
            check(&m, [cl, 3.]);
        }
    }
}

#[test]
fn infusion_moments_cover_zero_decay_and_crossing_zero() {
    let p = Subject::builder("p")
        .infusion(0., 1., "drip", 1.)
        .observation(1., 0.9, "cp")
        .build();
    let m = compile(ODE, vec![p]);
    let r = m.linear_responses().unwrap();
    let j = r.patients()[0][0].design;
    let zero = r.basis(j, I::ZERO).unwrap();
    assert!(zero.value.contains(1.) && zero.first.contains(-0.5) && zero.second.contains(1. / 3.));
    let wide = r.basis_taylor(j, I::new(-1., 15.)).unwrap();
    let mut exact = 1.;
    for (n, v) in r.basis_taylor(j, I::ZERO).unwrap().iter().enumerate() {
        assert!(v.contains(exact) && wide[n].contains(exact));
        exact /= -((n + 2) as f64);
    }
    for k in [-0.5, 0., 1e-12, 0.2, 2.9, 3.1, 14.9, 1e6] {
        let jet = r.basis(j, I::point(k)).unwrap();
        let value = if k == 0. { 1. } else { -(-k).exp_m1() / k };
        assert!(jet.value.contains(value), "{k} {value} {:?}", jet.value);
        if k < 15. {
            assert!(wide[0].contains(value));
        }
    }
}

#[test]
fn initial_amount_infusion_and_parameter_gain_use_the_compiled_inputs() {
    let s = ODE
        .replace(
            "dx(a) = bolus(push) + infusion(drip) - cl * a / v",
            "init(a) = 2.0\ndx(a) = infusion(drip) - cl * a",
        )
        .replace("out(cp) = a / v", "out(cp) = v * a");
    let p = Subject::builder("p")
        .infusion(0., 2., "drip", 1.)
        .observation(1., 1.2, "cp")
        .build();
    let m = compile(&s, vec![p]);
    check(&m, [0.25, 0.5]);
    let r = m.linear_responses().unwrap();
    let expected = (2. * (-0.25_f64).exp() - 8. * (-0.25_f64).exp_m1()) * 0.5;
    let got = r.trial_jacobian(&[0.25, 0.5]).unwrap()[0].0;
    assert!((got - expected).abs() < 1e-12);
}

#[test]
fn decline_nonhomogeneous_or_unresolved_models() {
    for src in [
        ODE.replace("cl * a / v", "cl * a * a / v"),
        ODE.replace("cl * a / v", "cl * a / (v + a)"),
        ODE.replace("cl * a / v", "time * cl * a"),
        ODE.replace("out(cp) = a / v", "out(cp) = a / v + 1.0"),
        ODE.replace("out(cp) = a / v", "out(cp) = v / a"),
        ODE.replace("dx(a) =", "lag(push) = cl\ndx(a) ="),
        ODE.replace("dx(a) =", "init(a) = v\ndx(a) ="),
        ODE.replace("infusion(drip)", "infusion(drip) * cl"),
        ODE.replace("bolus(push)", "bolus(push) * v"),
    ] {
        assert!(
            compile(&src, histories()).linear_responses().is_none(),
            "{src}"
        );
    }
    let censored = Subject::builder("p")
        .bolus(0., 2., "push")
        .censored_observation(1., 0.2, "cp", Censor::BLOQ)
        .build();
    assert!(compile(ODE, vec![censored]).linear_responses().is_none());
    let unsafe_range = compile(ODE, histories()).linear_responses().unwrap();
    assert!(unsafe_range.ranges(&[(0., 1.), (-0.1, 0.2)]).is_none());
}

#[test]
fn literal_delay_distinguishes_a_true_tie_from_a_rounded_tie() {
    // All three delayed doses round to 121 if the absolute clock is added
    // in native f64. The exact compensated schedule distinguishes them.
    let subject = Subject::builder("p")
        .bolus(120., 8., "push")
        .observation(121., 0.1, "cp")
        .observation(121.5, 1.5, "cp")
        .build();
    for (lag, expected) in [
        ("0.9999999999999999", 4.),
        ("1.0", 0.),
        ("1.0000000000000002", 0.),
    ] {
        let s = ODE.replace("dx(a) =", &format!("lag(push) = {lag}\ndx(a) ="));
        let m = compile(&s, vec![subject.clone()]);
        check(&m, [0.2, 2.]);
        let r = m.linear_responses().unwrap();
        let got = r.trial_jacobian(&[0.2, 2.]).unwrap()[0].0;
        assert!((got - expected).abs() < 1e-12);
    }
}

#[test]
fn unresolved_poles_negative_gains_and_undefined_logs_fail_closed() {
    let bad = ODE.replace("cl * a / v", "(cl / (v - 1.0)) * (v - 1.0) * a");
    let r = compile(&bad, histories()).linear_responses().unwrap();
    let domain = [(0.01, 2.), (0.5, 1.5)];
    assert!(r.ranges(&domain).is_none());
    assert!(r.component_vertices(&domain).is_none());
    let r = compile(ODE, histories()).linear_responses().unwrap();
    let domain = [(0.01, 2.), (-3., -2.)];
    assert!(r.ranges(&domain).is_none());
    assert!(r.component_vertices(&domain).is_none());
    let empty = Subject::builder("p")
        .observation(0., 0.2, "cp")
        .bolus(1., 1., "push")
        .observation(2., 0.5, "cp")
        .build();
    let bad = ODE.replace("out(cp) = a / v", "out(cp) = ln(a / v)");
    assert!(compile(&bad, vec![empty]).linear_responses().is_none());
}

#[test]
fn trial_parameter_derivatives_are_consistent_with_central_differences() {
    let m = compile(ODE, histories());
    let r = m.linear_responses().unwrap();
    for point in [[0., 2.], [1e-10, 2.], [1., 2.]] {
        let rows = r.trial_jacobian(&point).unwrap();
        for j in 0..point.len() {
            let h = 1e-5;
            let mut up = point;
            let mut down = point;
            up[j] += h;
            down[j] -= h;
            let plus = r.trial_jacobian(&up).unwrap();
            let minus = r.trial_jacobian(&down).unwrap();
            for ((a, b), c) in plus.iter().zip(minus.iter()).zip(rows.iter()) {
                let d = (a.0 - b.0) / (2. * h);
                assert!((c.1[j] - d).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn an_uninterrupted_infusion_has_one_term_even_with_frequent_sampling() {
    // Storing each segment separately would exceed the history-work limit.
    let mut patient = Subject::builder("p").infusion(0., 1., "drip", 1.);
    for n in 1..=700 {
        patient = patient.observation(n as f64 / 700., 0.9, "cp");
    }
    let m = compile(ODE, vec![patient.build()]);
    let r = m.linear_responses().unwrap();
    assert_eq!(r.patients()[0].len(), 700);
    let last = r.patients()[0].last().unwrap().design;
    let value = r.basis(last, I::point(2.)).unwrap().value;
    assert!(value.contains(-(-2_f64).exp_m1() / 2.));
    assert!(value.upper() - value.lower() < 1e-10);
}

#[test]
fn gaps_and_boluses_do_not_extend_an_infusion() {
    let patient = Subject::builder("p")
        .infusion(0., 2., "drip", 1.)
        .observation(0.25, 0.2, "cp")
        .bolus(0.5, 0.8, "push")
        .observation(0.75, 0.9, "cp")
        .observation(1.5, 0.1, "cp")
        .infusion(2., 2., "drip", 1.)
        .observation(2.5, 0.9, "cp")
        .observation(3., 1.1, "cp")
        .build();
    let m = compile(ODE, vec![patient]);
    check(&m, [0.2, 1.]);
    check(&m, [1.25, 2.]);
}
