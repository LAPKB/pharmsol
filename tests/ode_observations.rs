//! Public forecast terms and the ordinary point likelihood must coincide.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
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
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.3, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(&text, &Data::new(people), &errors, Default::default()).unwrap()
}

#[test]
fn same_scores_for_static_shared_and_moving_calendars() {
    for moving in [false, true] {
        let m = model(moving);
        let x = [0.2, 0.25];
        let (ll, steps) = m.ode_values(&x).unwrap();
        let (rows, n) = m.ode_observations(&x).unwrap();
        assert_eq!(n, steps);
        assert_eq!(rows.len(), 2);
        for (i, p) in rows.iter().enumerate() {
            assert_eq!(p.len(), 3);
            assert_eq!(p.iter().fold(I::ZERO, |s, r| s + r.log_kernel), ll[i]);
            assert_eq!(p[0].observed, 1. + i as f64);
            for (j, &(occ, t, dose, c)) in [
                (0, 1., 2., Censor::None),
                (0, 2., 2., Censor::BLOQ),
                (1, 1., 3., Censor::ALOQ),
            ]
            .iter()
            .enumerate()
            {
                let row = p[j];
                assert_eq!((row.occasion, row.output, row.censor), (occ, 0, c));
                assert!(row.time.lower() <= t && t <= row.time.upper());
                let y = dose * (-x[0] * (t - if moving { x[1] } else { 0. })).exp();
                assert!(row.prediction.lower() <= y + 1e-14 && row.prediction.upper() >= y - 1e-14);
                assert!(!format!("{row:?}").contains("observed"));
                assert!(row.log_kernel.is_valid());
            }
        }
        assert_ne!(ll[0], ll[1]);
        assert!(m.ode_observations(&[0.2]).is_err());
        assert!(m.ode_observations(&[f64::NAN, 0.25]).is_err());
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
