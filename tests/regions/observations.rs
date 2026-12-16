//! Point likelihoods must preserve subject order and include censored terms.
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    Censor, Data, Subject, SubjectBuilderExt,
};

fn model(moving: bool) -> RegionalModel {
    let source = r#"
name = public_observations
kind = ode
params = k, lagtime
states = a
outputs = cp
dx(a) = bolus(iv) - k*a
out(cp) = a
"#;
    let mut text = source.to_string();
    if moving {
        text.push_str("lag(iv) = lagtime\n");
    }
    let people = [0., 1.]
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            Subject::builder(format!("p{i}"))
                .bolus(0., 2., "iv")
                .observation(1., 1. + x, "cp")
                .censored_observation(2., 0.4 + x, "cp", Censor::BLOQ)
                .reset()
                .bolus(0., 3., "iv")
                .censored_observation(1., 0.9 + x, "cp", Censor::ALOQ)
                .build()
        })
        .collect();
    let errors = crate::assay("cp", 0.3);
    RegionalModel::new(&text, &Data::new(people), &errors, Default::default()).unwrap()
}

#[test]
fn same_scores_for_static_shared_and_moving_calendars() {
    for moving in [false, true] {
        let m = model(moving);
        let x = [0.2, 0.25];
        let (ll, steps) = m.ode_values(&x).unwrap();
        assert!(steps > 0);
        assert_eq!(ll.len(), 2);
        // Closed-form decay. Both censoring tails contribute to each trajectory.
        let delay = if moving { x[1] } else { 0. };
        let predict = |dose: f64, time: f64| dose * (-x[0] * (time - delay)).exp();
        let sd = I::point(0.3);
        let norm = (I::point(2.) * I::pi()).ln() * I::point(0.5) + sd.ln();
        for (i, &got) in ll.iter().enumerate() {
            let shift = i as f64;
            let z = I::point(1. + shift - predict(2., 1.)) / sd;
            let below = I::point(0.4 + shift - predict(2., 2.)) / sd;
            let above = I::point(predict(3., 1.) - (0.9 + shift)) / sd;
            let expected = I::point(-0.5) * z.square() - norm + below.log_phi() + above.log_phi();
            assert!(
                got.lower() <= expected.upper() + 1e-12 && expected.lower() <= got.upper() + 1e-12
            );
        }
        assert_ne!(ll[0], ll[1]);
        assert!(m.ode_values(&[0.2]).is_err());
        assert!(m.ode_values(&[f64::NAN, 0.25]).is_err());
    }
}

#[test]
fn tightening_point_controls_is_local_and_preserves_the_objective() {
    for moving in [true, false] {
        let m = model(moving);
        let x = [0.2, 0.25];
        let key = m.replay_fingerprint();
        let initial = m.ode_values(&x).unwrap();
        let t = m.integration().remainder_target;
        assert_eq!(m.ode_values_at_target(&x, t).unwrap(), initial);
        let next = m.ode_values_at_target(&x, t / 100.).unwrap();
        assert_eq!(initial.0.len(), next.0.len());
        for (a, b) in initial.0.iter().zip(next.0) {
            assert!(a.upper() >= b.lower() && b.upper() >= a.lower());
        }
        for y in [0., -t, f64::INFINITY, t.next_up(), f64::NAN] {
            assert!(m.ode_values_at_target(&x, y).is_err());
        }
        assert_eq!(key, m.replay_fingerprint());
        assert_eq!(m.ode_values(&x).unwrap(), initial);
    }
}
