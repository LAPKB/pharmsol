#![cfg(feature = "regions")]
//! The validated backend must see operations on literal-only subexpressions.
//! Rounding the result first can change a comparison or exclude the true value.

use pharmsol::{
    regions::{RegionError, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

fn regional(source: &str, sample: f64) -> Result<RegionalModel, RegionError> {
    let subject = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(sample, 0., "cp")
        .build();
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
}

fn log_density(prediction: f64) -> f64 {
    -0.5 * (prediction * prediction + std::f64::consts::TAU.ln())
}

const DELAYED: &str = r#"
name = delayed
kind = ode
params = k
states = a
outputs = cp
lag(iv) = 0.1 + 0.2
dx(a) = bolus(iv)
out(cp) = a * k
"#;

#[test]
fn literal_sum_must_not_create_an_observation_tie() {
    // The real sum of the two binary64 literals is exactly 2^-55
    // below this sample. A folded addition gives a false predose reading.
    let model = regional(DELAYED, 0.30000000000000004).unwrap();
    let truth = log_density(1.);
    match model.ode_values(&[1.]) {
        Ok((values, _)) => assert!(values[0].contains(truth), "{values:?}"),
        Err(RegionError::Unresolved(_)) => {}
        Err(e) => panic!("{e}"),
    }
    match model.enclose(&[(1., 1.)]) {
        Ok(result) => {
            let plane = &result.patients[0];
            assert!((plane.center - truth).abs() <= plane.error && truth <= plane.upper);
        }
        Err(RegionError::Unresolved(_)) => {}
        Err(e) => panic!("{e}"),
    }
    // A separated event still gives an informative answer on each side.
    for (time, prediction) in [(0.25, 0.), (0.5, 1.)] {
        let model = regional(DELAYED, time).unwrap();
        let value = model.ode_values(&[1.]).unwrap().0[0];
        assert!(value.contains(log_density(prediction)));
        assert!(value.upper() - value.lower() < 1e-10);
    }
}

fn output(formula: &str) -> Result<RegionalModel, RegionError> {
    let src = format!(
        "name = arithmetic\nkind = ode\nparams = k\nstates = a\noutputs = cp\ndx(a) = bolus(iv)\nout(cp) = {formula}\n"
    );
    regional(&src, 1.)
}

#[test]
fn scalar_flow_and_circuit_enclose_unrounded_constant_arithmetic() {
    // Every exact result here follows from a binary fraction or from sqrt(2)^2=2.
    for (formula, k, expected) in [
        (
            "k * ((0.1 + 0.2) - 0.30000000000000004)",
            2f64.powi(55),
            -1.,
        ),
        (
            "k * (1.0 / 3.0 - 0.3333333333333333)",
            3. * 2f64.powi(54),
            1.,
        ),
        ("k * (sqrt(2.0) * sqrt(2.0) - 2.0)", 2f64.powi(51), 0.),
    ] {
        let model = output(formula).unwrap();
        let value = model.ode_values(&[k]).unwrap().0[0];
        assert!(
            value.contains(log_density(expected)),
            "{formula}: {value:?}"
        );
        let circuit = model.ode_circuit().unwrap().unwrap();
        let bands = circuit.bands(&[(k, k)]).unwrap().gaussians().unwrap();
        let prediction = bands[0].readings[0].1;
        assert!(prediction.contains(expected), "{formula}: {prediction:?}");
    }
}

#[test]
fn signed_integer_power_and_extreme_real_literals_remain_usable() {
    // A generic exp(log(x)*y) lowering would incorrectly reject the negative base.
    let k = -2.;
    for (formula, expected) in [
        ("pow(k, -2)", 0.25),
        ("9223372036854775808 / 9223372036854775808", 1.),
    ] {
        let model = output(formula).unwrap();
        let value = model.ode_values(&[k]).unwrap().0[0];
        assert!(value.contains(log_density(expected)));
        assert!(value.upper() - value.lower() < 1e-10);
    }
}

#[test]
fn unsafe_integer_intermediates_do_not_disappear_by_constant_folding() {
    // The final answer alone is small. The existing guard must see the
    // intermediate integer exceeding the proven exact range of binary64.
    assert!(matches!(
        output("(9007199254740992 + 1) - 9007199254740992"),
        Err(RegionError::Unsupported(_))
    ));
}

#[test]
fn negating_a_named_integer_minimum_cannot_bypass_the_integer_guard() {
    // The ordinary DSL promotes the overflow of -i64::MIN to a Real
    // constant. Its enclosing expression is still integer typed.
    let src = r#"
model guard {
  kind ode
  constants { v = -4611686018427387904 - 4611686018427387904 }
  parameters { k }
  states { a }
  routes { iv -> a }
  dynamics { ddt(a) = 0 }
  outputs { cp = -v }
}
"#;
    assert!(matches!(
        regional(src, 1.),
        Err(RegionError::Unsupported(_))
    ));
}
