#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionError, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::TAU;

const FIELD: &str = r#"
name = rational
kind = ode
params = m, fraction
states = a
outputs = cp
dx(a) = fraction * bolus(load) + infusion(iv) - m * a / (1.0 + a)
out(cp) = a
"#;

fn errors() -> Errors {
    Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap()
}
fn model(src: &str, subjects: Vec<Subject>) -> RegionalModel {
    RegionalModel::new(src, &Data::new(subjects), &errors(), Default::default()).unwrap()
}
fn interval_contains(x: I, value: f64) {
    assert!(x.contains(value), "{x:?} excludes {value}");
}
fn exact(x: I, value: f64) {
    interval_contains(x, value);
    assert!(x.upper() - x.lower() < 1e-10, "{x:?}");
}

#[test]
fn patient_order_joint_scores_bolus_tie_infusion_bioavailability_and_reset() {
    // At rate=m=2, x(t)=sqrt((1+x0)^2+4t)-1. The tied sample
    // precedes the bolus. At t=4, x=4 and the overridden SD is 2.
    let a = Subject::builder("A")
        .bolus(0., 4., "load")
        .infusion(0., 8., "iv", 4.)
        .observation(0., 0., "cp")
        .observation_with_error(4., 3., "cp", ErrorPoly::new(0.5, 0.5, 0., 0.), Censor::None)
        .reset()
        .observation(0., 1., "cp")
        .build();
    let b = Subject::builder("B")
        .censored_observation(0., 1., "cp", Censor::BLOQ)
        .censored_observation(0., 1., "cp", Censor::ALOQ)
        .build();
    let c = Subject::builder("C").missing_observation(0., "cp").build();
    let m = model(FIELD, vec![a, b, c]);
    let logs = m.ode_screen(&[(2., 2.), (0.5, 0.5)]).unwrap().unwrap();
    assert_eq!(logs.len(), 3);
    exact(logs[0], -1.5 * TAU.ln() - 2_f64.ln() - 0.625);
    exact(logs[1], -2.0137754240327137);
    assert_eq!(logs[2], I::ZERO);

    let wide = m.ode_screen(&[(2., 2.), (0.25, 0.75)]).unwrap().unwrap();
    for x0 in [1_f64, 2., 3.] {
        let y = ((1. + x0).powi(2) + 16.).sqrt() - 1.;
        interval_contains(
            wide[0],
            -1.5 * TAU.ln() - 2_f64.ln() - 0.5 - 0.125 * (3. - y).powi(2),
        );
    }
}

#[test]
fn repeated_doses_and_infusion_changes_cover_independent_taylor_solutions() {
    // A spectator state disables scalar reduction for the reference.
    let direct = FIELD
        .replace("states = a", "states = a, aux")
        .replace("out(cp) =", "dx(aux) = a\nout(cp) =");
    let a = Subject::builder("A")
        .bolus(0., 2., "load")
        .infusion(0.25, 0.75, "iv", 0.75)
        .observation(0.5, 2., "cp")
        .bolus(0.75, 1., "load")
        .observation(1.25, 1.5, "cp")
        .observation(1.5, 1., "cp")
        .build();
    let m = model(FIELD, vec![a.clone()]);
    let reference = model(&direct, vec![a]);
    let logs = m.ode_screen(&[(0.2, 0.7), (0.5, 0.75)]).unwrap().unwrap();
    assert_eq!(logs.len(), 1);
    for a in [0.2, 0.45, 0.7] {
        for b in [0.5, 0.625, 0.75] {
            let ll = reference.ode_values(&[a, b]).unwrap().0[0];
            interval_contains(logs[0], ll.midpoint());
            let point = m.ode_screen(&[(a, a), (b, b)]).unwrap().unwrap()[0];
            assert!(
                point.lower() <= ll.upper()
                    && point.upper() >= ll.lower()
                    && point.upper() - point.lower() < 1e-10,
                "{point:?} vs {ll:?}"
            );
        }
    }
    assert!(reference
        .ode_screen(&[(0.2, 0.7), (0.5, 0.75)])
        .unwrap()
        .is_none());
}

#[test]
fn one_failed_output_or_domain_refuses_the_whole_population() {
    let a = Subject::builder("A").observation(0., 0., "cp").build();
    let b = Subject::builder("B")
        .bolus(0., 2., "load")
        .observation(0., 0., "cp")
        .observation(1., 1., "cp")
        .build();
    let src = FIELD.replace("out(cp) = a", "out(cp) = a / (a - 2.0)");
    let cell = [(0., 0.), (1., 1.)];
    assert!(model(&src, vec![a.clone()])
        .ode_screen(&cell)
        .unwrap()
        .is_some());
    assert!(model(&src, vec![a.clone(), b.clone()])
        .ode_screen(&cell)
        .unwrap()
        .is_none());
    let src = FIELD.replace("1.0 + a", "m + a");
    assert!(model(&src, vec![a.clone(), b.clone()])
        .ode_screen(&cell)
        .unwrap()
        .is_none());
    let src = FIELD.replace("out(cp) = a", "out(cp) = 0.0 / (fraction - 1.0)");
    assert!(model(&src, vec![a.clone(), b.clone()])
        .ode_screen(&[(1., 2.), (0.9, 1.1)])
        .unwrap()
        .is_none());
    let src = FIELD.replace("dx(a)", "lag(load) = m\ndx(a)");
    assert!(model(&src, vec![a, b])
        .ode_screen(&[(0.25, 1.25), (1., 1.)])
        .unwrap()
        .is_none());
}

#[test]
fn invalid_boxes_and_nonfinite_observations_cannot_yield_a_screen() {
    let a = Subject::builder("A").observation(0., 0., "cp").build();
    let m = model(FIELD, vec![a.clone()]);
    assert!(m.ode_screen(&[]).is_err());
    for cell in [
        (1., 0.),
        (0., f64::INFINITY),
        (f64::NAN, 1.),
        (-f64::MAX, f64::MAX),
    ] {
        assert!(m.ode_screen(&[cell, (1., 1.)]).is_err());
    }
    // The second prediction is finite but squaring its residual overflows.
    let b = Subject::builder("B")
        .bolus(0., 2., "load")
        .observation(1., 0., "cp")
        .build();
    let scaled = FIELD.replace("out(cp) = a", "out(cp) = a * 1.0e180");
    assert!(matches!(
        model(&scaled, vec![a.clone(), b]).ode_screen(&[(2., 2.), (1., 1.)]),
        Ok(None) | Err(RegionError::Unresolved(_))
    ));
    let c = Subject::builder("C")
        .observation(0., f64::NAN, "cp")
        .build();
    assert!(
        RegionalModel::new(FIELD, &Data::new(vec![a, c]), &errors(), Default::default()).is_err()
    );
}

#[test]
fn cache_is_local_to_the_box_and_stationary_covariate_piece() {
    let src = r#"
name = with_covariate
kind = ode
params = p
covariates = wt
states = a
outputs = cp
dx(a) = p * wt / (1.0 + a)
out(cp) = a
"#;
    let weights = [1., 1., 4., 1.];
    let patients = weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            Subject::builder(format!("S{i}"))
                .covariate("wt", 0., weight)
                .missing_observation(0., "cp")
                .observation(1., 0., "cp")
                .build()
        })
        .collect();
    let m = model(src, patients);
    for p in [1_f64, 2., 1.] {
        let scores = m.ode_screen(&[(p, p)]).unwrap().unwrap();
        assert_eq!(scores.len(), weights.len());
        for (&score, w) in scores.iter().zip(weights) {
            let x = (1. + 2. * p * w).sqrt() - 1.;
            exact(score, -0.5 * (TAU.ln() + x * x));
        }
    }

    let mut varying = Subject::builder("V")
        .covariate("wt", 0., 1.)
        .covariate("wt", 1., 3.)
        .missing_observation(0., "cp")
        .observation(1., 0., "cp")
        .build();
    varying.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("wt")
        .unwrap()
        .set_fixed(false);
    let m = model(
        &src.replace("covariates = wt", "covariates = wt@linear"),
        vec![varying],
    );
    assert!(m.ode_screen(&[(1., 1.)]).unwrap().is_none());
}

#[test]
fn long_repeated_chains_overlap_directed_mpfr_replay() {
    // At h=2 the comparison uses the table exponential. At h=512
    // its inversion exponent is below -700 and must use MPFR.
    for h in [2., 512.] {
        let mut patient = Subject::builder("A");
        for k in 0..256 {
            let t = h * (k as f64);
            patient = patient.bolus(t, 2., "load").observation(t + h, 0.5, "cp");
        }
        let m = model(FIELD, vec![patient.build()]);
        let a = m.ode_screen(&[(2., 2.), (1., 1.)]).unwrap().unwrap()[0];
        let b = m.ode_values(&[2., 1.]).unwrap().0[0];
        assert!(
            a.lower() <= b.upper() && b.lower() <= a.upper(),
            "h={h}: {a:?} vs {b:?}"
        );
        assert!(
            a.upper() - a.lower() < 1e-8 && b.upper() - b.lower() < 1e-8,
            "h={h}: {a:?} vs {b:?}"
        );
    }
}

#[test]
#[ignore = "synthetic repeated-dose CPU benchmark, run separately with --ignored --nocapture"]
fn synthetic_profile_for_repeated_doses() {
    let model = model(
        FIELD,
        (0..32)
            .map(|id| {
                let mut s = Subject::builder(format!("S{id}"));
                for k in 0..160 {
                    let time = k as f64;
                    s = s.bolus(time, 1. + (id as f64) / 64., "load");
                    if k % 10 == 0 {
                        s = s.observation(time + 0.5, 0.9, "cp");
                    }
                }
                s.build()
            })
            .collect(),
    );
    let start = std::time::Instant::now();
    for _ in 0..10 {
        let v = model
            .ode_screen(&[(0.75, 2.), (0.5, 0.875)])
            .unwrap()
            .unwrap();
        assert_eq!(v.len(), 32);
        std::hint::black_box(v);
    }
    eprintln!("synthetic 51200 advances {:?}", start.elapsed());
}
