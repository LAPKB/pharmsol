//! An opaque callback may inspect the sign bit of a parameter.
use pharmsol::{analytical, ode, Cache, Equation, Subject, SubjectBuilderExt};

fn check(eq: impl Equation + Cache) {
    let subject = Subject::builder("p").observation(0., 0., "cp").build();
    let errors = pharmsol::AssayErrorModels::new()
        .add(
            "cp",
            pharmsol::AssayErrorModel::additive_fixed(
                pharmsol::ErrorPoly::new(0.1, 0., 0., 0.),
                0.,
            ),
        )
        .unwrap();
    let direct = eq.clone().disable_cache();
    for x in [-0.0, 0.0, -0.0] {
        let parameters = [0.2, x];
        assert_eq!(
            eq.log_likelihood(&subject, &parameters, &errors).unwrap(),
            direct
                .log_likelihood(&subject, &parameters, &errors)
                .unwrap()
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
