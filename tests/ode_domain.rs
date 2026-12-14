//! A valid identity on finite real arguments must not make an
//! undefined subexpression disappear from a regional proof.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(rhs: &str, output: &str) -> RegionalModel {
    let source = format!(
        "name = domain
kind = ode
params = p
states = amount
outputs = cp
dx(amount) = {rhs}
out(cp) = {output}
"
    );
    let data = Data::new(vec![Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1., 1., "cp")
        .build()]);
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(&source, &data, &errors, Integration::default()).unwrap()
}

#[test]
fn zero_exponent_does_not_hide_a_pole_in_the_field() {
    let m = model("pow(1.0 / p, 0.0)", "amount");
    assert!(m.ode_values(&[0.]).is_err());
    // The center is regular but its box crosses the pole.
    assert!(m.ode_patch(&[(-0.25, 0.25)], &[0.125]).is_err());
    let patch = m.ode_patch(&[(0.125, 0.25)], &[0.125]).unwrap();
    let log = &patch.scores(patch.bounds()).unwrap()[0].log;
    assert!(log.value.contains(-0.5 * std::f64::consts::TAU.ln()));
    assert!(log.gradient[0].contains(0.));
    assert!(log.curvature[0].contains(0.));
}

#[test]
fn zero_exponent_does_not_hide_a_pole_between_observations() {
    let m = model("pow(1.0 / (time - p), 0.0)", "amount");
    assert!(m.ode_values(&[0.5]).is_err());
    assert!(m.ode_patch(&[(0.45, 0.55)], &[0.5]).is_err());
    assert!(m.ode_values(&[2.]).is_ok());
}

#[test]
fn zero_exponent_does_not_hide_an_undefined_output() {
    let m = model("p", "ln(amount)^0");
    assert!(m.ode_values(&[0.]).is_err());
    assert!(m.ode_values(&[-1.]).is_err());
    assert!(m.ode_patch(&[(-2., -1.)], &[-1.5]).is_err());
    assert!(m.ode_values(&[1.]).is_ok());
}
