//! An opaque callback may inspect the sign bit of a parameter.
use pharmsol::{analytical, ode, Cache, Equation, Predictions, Subject, SubjectBuilderExt};

fn check(eq: impl Equation + Cache) {
    let subject = Subject::builder("p").observation(0., 0., "cp").build();
    let direct = eq.clone().disable_cache();
    for x in [-0.0, 0.0, -0.0] {
        let parameters = [0.2, x];
        assert_eq!(
            eq.predict(&subject, &parameters).unwrap().get_predictions()[0].prediction(),
            direct
                .predict(&subject, &parameters)
                .unwrap()
                .get_predictions()[0]
                .prediction()
        );
    }
}

#[test]
fn ode_cache_keeps_signed_zeros_distinct() {
    check(ode! {
        name: "sign",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = -ke * x[central]; },
        out: |_x, _t, y| { y[cp] = if v.is_sign_negative() { 1. } else { 0. }; },
    });
}

#[test]
fn analytical_cache_keeps_signed_zeros_distinct() {
    check(analytical! {
        name: "sign",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |_x, _t, y| { y[cp] = if v.is_sign_negative() { 1. } else { 0. }; },
    });
}
