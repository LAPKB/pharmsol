use super::*;
use crate::{
    regions::{OdeProposal, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const ODE: &str = r#"
name = resets
kind = ode
params = k, v
covariates = driver
states = x, y
outputs = cp, marker
init(x) = driver
dx(x) = bolus(iv) - k * x + infusion(drip)
dx(y) = driver * x - k * y * y
out(cp) = x / v
out(marker) = y / v
"#;
const X: [f64; 2] = [0.25, 2.];
const B: [(f64, f64); 2] = [(0.24, 0.26), (1.99, 2.01)];

fn subject(i: usize, c: usize) -> Subject {
    let t = i as f64;
    let censor = [Censor::None, Censor::BLOQ, Censor::ALOQ][i % 3];
    Subject::builder(format!("p{i}"))
        .covariate("driver", 0., 1.0)
        .covariate("driver", 0.125, 1.25 + c as f64 / 10.)
        .covariate("driver", 0.5, 0.875)
        .bolus(0., 2., "iv")
        .infusion(0.0625, 1., "drip", 0.1875)
        .observation_with_error(
            0.125,
            0.5 + t * 0.02,
            "cp",
            ErrorPoly::new(0.25 + t / 100., 0., 0., 0.),
            censor,
        )
        .censored_observation(0.25, 1.5 - t * 0.01, "marker", censor)
        .observation(0.25, 1.0 + t * 0.125, "cp")
        .reset()
        .covariate("driver", 0., 1.125)
        .bolus(0., 1., "iv")
        .observation(0.25, 2.0 + t * 0.02, "cp")
        .build()
}

fn model(src: &str, patients: Vec<Subject>) -> RegionalModel {
    let error = Error::proportional_fixed(ErrorPoly::new(0.5, 0.125, 0., 0.), 1.);
    let errors = Errors::new()
        .add("cp", error.clone())
        .unwrap()
        .add("marker", error)
        .unwrap();
    RegionalModel::new(src, &Data::new(patients), &errors, Default::default()).unwrap()
}
fn bits(p: &OdeProposal) -> Vec<u64> {
    p.logs
        .iter()
        .chain(p.gradients.iter().flatten())
        .chain(p.hessians.iter().flatten())
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn raw_outputs_only_across_resets_censoring_and_assay_overrides() {
    for src in [ODE.to_owned(), ODE.replace("k * y * y", "k * y")] {
        let make = || model(&src, (0..6).map(|i| subject(i, i % 2)).collect());
        let m = make();
        let mut baseline = make();
        baseline.calendars = None;
        assert_eq!(
            m.calendars.as_ref().unwrap().groups,
            [vec![0, 2, 4], vec![1, 3, 5]]
        );
        let (values, n) = m.ode_values(&X).unwrap();
        assert_eq!((values, 3 * n), baseline.ode_values(&X).unwrap());
        for selected in [&[0, 1, 2, 3, 4, 5][..], &[2, 4], &[1, 2, 3, 4]] {
            let p = m.ode_patch_subset(&B, &X, selected).unwrap();
            let q = baseline.ode_patch_subset(&B, &X, selected).unwrap();
            let copies = if selected.len() == 6 { 3 } else { 2 };
            assert!(p.attempts() > 0);
            assert_eq!(p.attempts() * copies, q.attempts());
            assert_eq!(p.anchor_logs().unwrap(), q.anchor_logs().unwrap());
            assert_eq!(p.scores(&B).unwrap(), q.scores(&B).unwrap());
            assert_eq!(p.log_contacts(&[0., 0.]), q.log_contacts(&[0., 0.]));
        }
        for order in 0..=2 {
            let (p, r) = m.ode_trial_readings(&X, order).unwrap();
            let (q, s) = baseline.ode_trial_readings(&X, order).unwrap();
            assert_eq!(3 * p.attempts, q.attempts);
            assert_eq!(bits(&p), bits(&q));
            assert_eq!(bits(&m.ode_proposal(&X, order).unwrap()), bits(&q));
            for (a, b) in r.iter().flatten().zip(s.iter().flatten()) {
                assert_eq!(a.observed.to_bits(), b.observed.to_bits());
                assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                assert_eq!(a.gaussian.map(f64::to_bits), b.gaussian.map(f64::to_bits));
            }
            assert!(r.iter().all(|row| row.len() == 4));
            let one = m.ode_patient_proposal(4, &X, order).unwrap();
            assert_eq!(one.logs, [q.logs[4]]);
        }
    }
}

#[test]
fn error_order_and_selection_are_patient_order_even_with_interleaved_groups() {
    let rows = (0..6)
        .map(|i| {
            let (y, sd) = if i == 1 || i == 2 {
                (1e100, 1e-250)
            } else {
                (1., 1.)
            };
            Subject::builder(format!("p{i}"))
                .covariate("driver", 0., 1.)
                .bolus(0., 1. + (i % 2) as f64, "iv")
                .observation_with_error(0.25, y, "cp", ErrorPoly::new(sd, 0., 0., 0.), Censor::None)
                .build()
        })
        .collect();
    let m = model(ODE, rows);
    assert!(m.calendars.is_some());
    let err = m.ode_patch(&B, &X).unwrap_err();
    assert!(err.to_string().contains("patient 1, occasion 0"), "{err}");
    assert!(!format!("{err:?}").contains("p1"));
    let err = m.ode_patch_subset(&B, &X, &[0, 2]).unwrap_err();
    // Report the original cohort position even within a subset, never the ID.
    assert!(err.to_string().contains("patient 2, occasion 0"), "{err}");
    assert!(!format!("{err:?}").contains("p2"));
    assert!(m.ode_patch_subset(&B, &X, &[3, 5]).is_ok());
    assert!(m.ode_proposal(&X, 2).is_err());
    assert!(m.ode_patient_proposal(3, &X, 2).is_ok());
}

#[test]
fn work_limit_still_spans_all_occasions() {
    let mut m = model(ODE, vec![subject(0, 0), subject(1, 0)]);
    let n = m.ode_patch_subset(&B, &X, &[0]).unwrap().attempts();
    m.config.max_attempts = n;
    assert_eq!(m.ode_patch(&B, &X).unwrap().attempts(), n);
    m.config.max_attempts = n - 1;
    assert!(m
        .ode_patch(&B, &X)
        .unwrap_err()
        .to_string()
        .contains("occasion 1"));
    m.config.max_attempts = 8192;
    let n = m.ode_patient_proposal(0, &X, 2).unwrap().attempts;
    m.config.max_attempts = n;
    assert_eq!(m.ode_proposal(&X, 2).unwrap().attempts, n);
    m.config.max_attempts = n - 1;
    assert!(m.ode_proposal(&X, 2).is_err());
}

#[test]
fn recompute_after_projection_and_disable_for_moving_clocks() {
    let make = |id| {
        Subject::builder(id)
            .covariate("driver", 0., 1.)
            .bolus(0., 2., "iv")
            .observation(0.25, 1., "cp")
    };
    let m = model(
        ODE,
        vec![
            make("a").observation(0.25, 1., "marker").build(),
            make("b").build(),
        ],
    );
    assert!(m.calendars.is_none());
    let p = m.ode_projection_named(&["cp"]).unwrap();
    assert!(p.model.calendars.is_some());
    let n = p.model.ode_patch_subset(&B, &X, &[0]).unwrap().attempts();
    assert_eq!(p.model.ode_patch(&B, &X).unwrap().attempts(), n);
    let src = ODE.replace("init(x)", "lag(iv) = k\ninit(x)");
    let lagged = model(&src, vec![make("a").build(), make("b").build()]);
    assert!(lagged.calendars.is_none());
    assert!(lagged.ode_proposal(&X, 1).is_err());
}

#[test]
fn exact_key_keeps_every_driver_and_rejects_bad_readout_counts() {
    let at = Settings {
        scalar_duration: None,
        time: A::value(0.),
        rates: vec![I::ZERO],
        covariates: vec![(I::ONE, I::ZERO)],
    };
    let t = Timeline {
        lag_clocks: vec![],
        initial: at.clone(),
        actions: vec![
            Action::Bolus {
                state: 0,
                input: 0,
                amount: 1.,
                at: at.clone(),
            },
            Action::Advance(at.clone(), A::value(1.)),
            Action::Score {
                at: Settings {
                    time: A::value(1.),
                    ..at
                },
                output: 0,
                y: 1.,
                inv_sd: I::ONE,
                log_sd: Some(I::ZERO),
                censor: Censor::None,
            },
        ],
    };
    let key = |s: &Timeline| Key::of(&[Plan::Fixed(s.clone())]);
    let original = key(&t);
    assert!(original.is_some());
    let separate = |f: fn(&mut Timeline)| {
        let mut copy = t.clone();
        f(&mut copy);
        assert!(original != key(&copy));
    };
    separate(|s| s.initial.time = A::value(-0.));
    separate(|s| s.initial.covariates[0].0 = I::point(1f64.next_up()));
    separate(|s| {
        if let Action::Bolus { state, .. } = &mut s.actions[0] {
            *state = 1;
        }
    });
    separate(|s| {
        if let Action::Bolus { input, .. } = &mut s.actions[0] {
            *input = 1;
        }
    });
    separate(|s| {
        if let Action::Bolus { amount, .. } = &mut s.actions[0] {
            *amount = 1f64.next_up();
        }
    });
    separate(|s| {
        if let Action::Advance(_, end) = &mut s.actions[1] {
            *end = A::value(1f64.next_up());
        }
    });
    separate(|s| {
        if let Action::Advance(at, _) = &mut s.actions[1] {
            at.covariates[0].1 = I::point(0f64.next_up());
        }
    });
    separate(|s| {
        if let Action::Advance(at, _) = &mut s.actions[1] {
            at.scalar_duration = Some(CertifiedDuration::Fixed(I::ONE));
        }
    });
    separate(|s| {
        if let Action::Score { at, .. } = &mut s.actions[2] {
            at.rates[0] = I::ONE;
        }
    });
    separate(|s| {
        if let Action::Score { output, .. } = &mut s.actions[2] {
            *output = 1;
        }
    });
    separate(|s| s.actions.swap(0, 2));
    assert!(replay(&[Plan::Fixed(t.clone())], 0..0, |_, _, _| Ok(())).is_err());
    assert!(replay(&[Plan::Fixed(t)], 0..2, |_, _, _| Ok(())).is_err());
}
