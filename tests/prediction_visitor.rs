//! A visitor sees a borrowed trajectory or a succession of pre-resampling clouds.
use pharmsol::{prelude::*, Cache, PharmsolError};

#[derive(Default)]
struct BorrowCheck(Vec<(usize, usize)>);
impl PredictionVisitor for BorrowCheck {
    type Error = PharmsolError;
    fn trajectory(&mut self, rows: &[Prediction]) -> Result<(), Self::Error> {
        assert_eq!(rows.len(), 2);
        assert!(rows[0].prediction().is_finite());
        assert_eq!(rows[1].observation(), None);
        self.0
            .push((rows.as_ptr() as usize, rows[0].state().as_ptr() as usize));
        Ok(())
    }
}

fn check_cache(eq: impl Equation) {
    let subject = Subject::builder("p")
        .bolus(0., 4., "iv")
        .observation(0.5, 1., "cp")
        .missing_observation(2., "cp")
        .build();
    let mut visit = BorrowCheck::default();
    for _ in 0..2 {
        eq.visit_predictions(&subject, &[0.2], &mut visit).unwrap();
    }
    assert_eq!(visit.0.len(), 2);
    assert_eq!(visit.0[0], visit.0[1]);
}

#[test]
fn both_deterministic_drivers_borrow_cached_rows_and_states() {
    check_cache(analytical! {
        name: "visit_analytical", params: [ke], states: [central], outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |x, _t, y| { y[cp] = x[central]; },
    });
    check_cache(ode! {
        name: "visit_ode", params: [ke], states: [central], outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = bolus[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]; },
    });
}

fn particles() -> equation::SDE {
    sde! {
        name: "visit_cloud", params: [ke], states: [central], outputs: [cp],
        particles: 8, routes: [bolus(iv) -> central],
        drift: |x, _t, dx| { dx[central] = -ke * x[central]; },
        diffusion: |sigma| { sigma[central] = 0.1; },
        out: |x, _t, y| { y[cp] = x[central]; },
    }
}

fn subject() -> Subject {
    Subject::builder("p")
        .bolus(0., 3., "iv")
        .observation(1., 1., "cp")
        .observation(1., 2., "cp")
        .observation(1.5, 3., "cp")
        .reset()
        .observation(0., 4., "cp")
        .build()
}

struct Choose {
    first: Option<Result<ParticleAction, PharmsolError>>,
    columns: Vec<Vec<f64>>,
}

impl PredictionVisitor for Choose {
    type Error = PharmsolError;
    fn trajectory(&mut self, _: &[Prediction]) -> Result<(), Self::Error> {
        panic!("particle trajectories must not be averaged");
    }
    fn particles(&mut self, rows: &[Prediction]) -> Result<ParticleAction, Self::Error> {
        self.columns
            .push(rows.iter().map(Prediction::prediction).collect());
        self.first.take().unwrap_or(Ok(ParticleAction::Skip))
    }
}

#[test]
fn skip_preserves_the_random_stream_and_resampling_is_immediate() {
    let eq = particles();
    let subject = subject();
    let raw = eq.predict(&subject, &[0.1]).unwrap();
    let mut visit = Choose {
        first: None,
        columns: vec![],
    };
    eq.visit_predictions(&subject, &[0.1], &mut visit).unwrap();
    assert_eq!(visit.columns.len(), raw.ncols());
    for (col, expected) in visit.columns.iter().zip(raw.columns()) {
        assert_eq!(
            *col,
            expected
                .iter()
                .map(Prediction::prediction)
                .collect::<Vec<_>>()
        );
    }
    let mut weights = vec![0.; 8];
    weights[3] = 7.;
    visit.first = Some(Ok(ParticleAction::Resample(weights)));
    visit.columns.clear();
    eq.visit_predictions(&subject, &[0.1], &mut visit).unwrap();
    assert_eq!(visit.columns[1], vec![raw[(3, 0)].prediction(); 8]);
}

#[test]
fn invalid_weights_and_visitor_errors_stop_before_the_next_observation() {
    let eq = particles();
    for weights in [
        vec![1.],
        vec![0.; 8],
        vec![f64::NAN; 8],
        vec![f64::MAX; 8],
        vec![-1., 2., 1., 1., 1., 1., 1., 1.],
    ] {
        let mut visit = Choose {
            first: Some(Ok(ParticleAction::Resample(weights))),
            columns: vec![],
        };
        assert!(eq
            .visit_predictions(&subject(), &[0.1], &mut visit)
            .is_err());
        assert_eq!(visit.columns.len(), 1);
    }
    let mut visit = Choose {
        first: Some(Err(PharmsolError::OtherError("external".into()))),
        columns: vec![],
    };
    let error = eq
        .visit_predictions(&subject(), &[0.1], &mut visit)
        .unwrap_err();
    assert!(matches!(error, PharmsolError::OtherError(s) if s == "external"));
    assert_eq!(visit.columns.len(), 1);
    visit.first = Some(Ok(ParticleAction::Stop));
    eq.visit_predictions(&subject(), &[0.1], &mut visit)
        .unwrap();
    assert_eq!(visit.columns.len(), 2);
}

#[test]
fn particle_summary_cache_is_opt_in_and_never_keeps_errors() {
    use std::cell::Cell;
    let eq = particles();
    let subject = subject();
    let calls = Cell::new(0);
    let count = || {
        calls.set(calls.get() + 1);
        Ok::<_, ()>(f64::from(calls.get()))
    };
    let get = |model: &equation::SDE, subject: &Subject, p: f64, key| {
        model
            .cached_particle_summary(subject, &[p], key, count)
            .unwrap()
    };
    let key = 123;
    assert!(eq
        .cached_particle_summary(&subject, &[0.1], key, || Err(()))
        .is_err());
    assert_eq!(get(&eq, &subject, 0.1, key), 1.);
    assert_eq!(get(&eq.clone(), &subject, 0.1, key), 1.);
    assert_eq!(get(&eq, &subject, 0.1, key + 1), 2.);
    assert_eq!(get(&eq, &subject, 0.2, key), 3.);
    assert_eq!(get(&eq.clone().with_seed(11), &subject, 0.1, key), 4.);
    let other = Subject::builder("p2").observation(1., 1., "cp").build();
    assert_eq!(get(&eq, &other, 0.1, key), 5.);
    eq.clear_cache();
    assert_eq!(get(&eq, &subject, 0.1, key), 6.);
    let uncached = eq.disable_cache();
    assert_eq!(get(&uncached, &subject, 0.1, key), 7.);
    assert_eq!(get(&uncached, &subject, 0.1, key), 8.);
}

#[test]
fn retaining_and_streaming_visit_the_same_clouds() {
    let eq = particles();
    let subject = subject();
    let choose = || Choose {
        first: Some(Ok(ParticleAction::Resample(vec![
            0., 0., 1., 0., 0., 0., 0., 0.,
        ]))),
        columns: vec![],
    };
    let mut visit = choose();
    eq.visit_predictions(&subject, &[0.1], &mut visit).unwrap();
    let mut retained = choose();
    let rows = eq.predict_with(&subject, &[0.1], &mut retained).unwrap();
    assert_eq!(visit.columns, retained.columns);
    assert_eq!(rows.dim(), (8, 4));
    for (column, expected) in rows.columns().into_iter().zip(&visit.columns) {
        assert!(column
            .iter()
            .map(Prediction::prediction)
            .eq(expected.iter().copied()));
    }
}
