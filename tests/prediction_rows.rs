//! Cached predictions share immutable data until modified.
use pharmsol::{prelude::*, Predictions};

fn check_cache(eq: impl Equation<P = SubjectPredictions>) {
    let subject = Subject::builder("p")
        .bolus(0., 4., "iv")
        .observation(0.5, 1., "cp")
        .missing_observation(2., "cp")
        .build();
    let predict = || eq.predict(&subject, &[0.2]).unwrap();
    let mut first = predict();
    let second = predict();
    let rows = second.prediction_rows();
    assert!(matches!(rows, std::borrow::Cow::Borrowed(_)));
    assert_eq!(rows.len(), 2);
    assert!(rows[0].prediction().is_finite());
    assert_eq!(rows[1].observation(), None);
    assert_eq!(first.predictions().as_ptr(), rows.as_ptr());
    assert_eq!(
        first.predictions()[0].state().as_ptr(),
        rows[0].state().as_ptr()
    );
    first.add_prediction(rows[0].clone());
    assert_eq!(first.predictions().len(), 3);
    assert_eq!(second.predictions().len(), 2);
    assert_eq!(predict().predictions().len(), 2);
}

#[test]
fn both_deterministic_drivers_borrow_cached_rows_and_states() {
    check_cache(analytical! {
        name: "cached_analytical", params: [ke], states: [central], outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |x, _t, y| { y[cp] = x[central]; },
    });
    check_cache(ode! {
        name: "cached_ode", params: [ke], states: [central], outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = bolus[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]; },
    });
}

#[test]
fn existing_containers_can_return_owned_predictions() {
    struct Custom;
    impl Predictions for Custom {
        fn get_predictions(&self) -> Vec<Prediction> {
            vec![Prediction::default()]
        }
    }

    let predictions: &dyn Predictions = &Custom;
    let rows = predictions.prediction_rows();
    assert!(matches!(rows, std::borrow::Cow::Owned(_)));
    assert_eq!(rows.len(), 1);
}
