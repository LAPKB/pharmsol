#![cfg(feature = "regions")]
//! The same accepted declaration must mean the same thing after Rust macro
//! expansion and in the regional scalar language, including through wrappers.

use pharmsol::{
    ode_with_source, prelude::*, regions::RegionalModel, AssayErrorModel, AssayErrorModels,
    ErrorPoly, Parameters,
};

// Every reading was chosen to equal its analytical prediction. A permutation
// or sign error cannot hide in the sum of squared residuals against zero.
fn check(
    (native, source): (equation::ODE, &str),
    k: f64,
    outputs: &[&str],
    subject: Subject,
    expected: &[f64],
) {
    let native = native
        .with_solver(OdeSolver::ExplicitRk(ExplicitRkTableau::Tsit45))
        .with_tolerances(1e-11, 1e-12);
    let params = Parameters::with_model(&native, [("k", k)]).unwrap();
    let predictions = native.predict(&subject, &params).unwrap();
    let values = predictions.flat_predictions();
    assert_eq!(values.len(), expected.len());
    for (x, y) in values.iter().zip(expected) {
        assert!((x - y).abs() < 1e-9, "{source}\n{values:?} vs {expected:?}");
    }
    let mut errors = AssayErrorModels::new();
    for &output in outputs {
        errors = errors
            .add(
                output,
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    let model = RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap();
    let (logs, _) = model.ode_values(&[k]).unwrap();
    let best = -0.5 * (expected.len() as f64) * std::f64::consts::TAU.ln();
    assert!(
        (logs[0].lower() - best).abs() < 1e-10 && (logs[0].upper() - best).abs() < 1e-10,
        "{source}\n{logs:?} vs {best}"
    );
}

#[test]
#[allow(unused_macros, dead_code)]
fn declaration_labels_and_lag_are_not_captured_by_the_caller() {
    // All three names used to be looked up at the call site.
    macro_rules! stringify {
        (primary) => {
            "other"
        };
        (other) => {
            "primary"
        };
        (wt) => {
            "another"
        };
        ($name:tt) => {
            ::core::stringify!($name)
        };
    }
    macro_rules! lag {
        ($($args:tt)*) => {
            [(0usize, 0.75f64)].into()
        };
    }
    mod core {
        pub mod convert {
            pub struct From;
            impl From {
                pub fn from(_: [(usize, f64); 1]) -> std::collections::HashMap<usize, f64> {
                    [(0, 0.75)].into()
                }
            }
        }
    }

    let pair = ode_with_source! {
        name: "delivery", params: [k], covariates: [wt], states: [a], outputs: [primary, other],
        lag: |t| {lag!{iv => k*t}},
        diffeq: |_x,t,dx| {dx[a] = bolus[iv]*(t+wt);},
        out: |x,_t,y| {y[primary] = x[a]; y[other] = 2.0*k;},
    };
    // Delay evaluated at administration (0.5) gives delivery at 0.75.
    // The dose then receives scale 0.75 + wt(0.75) = 2.5.
    let subject = Subject::builder("p")
        .covariate("wt", 0., 1.)
        .covariate("wt", 2., 3.)
        .covariate("another", 0., 9.)
        .bolus(0.5, 2., "iv")
        .observation(0.625, 0., "primary")
        .observation(1., 5., "primary")
        .observation(1.25, 1., "other")
        .build();
    check(pair, 0.5, &["primary", "other"], subject, &[0., 5., 1.]);
}

#[test]
#[allow(dead_code)]
fn unsuffixed_floats_use_primitive_methods_in_every_section() {
    trait Extension {
        fn exp(self) -> f64;
    }
    impl<T> Extension for T {
        fn exp(self) -> f64 {
            42.
        }
    }

    let pair = ode_with_source! {
        name: "typed", params: [k], states: [a], outputs: [cp],
        lag: |_t| {lag!{iv => 0.25*0.0.exp()}},
        init: |_t,x| {x[a] = 0.0.exp();},
        diffeq: |_x,_t,dx| {dx[a] = bolus[iv]*0.0.exp();},
        out: |x,_t,y| {let v = 0.0; y[cp] = x[a] + v.exp()*k;},
    };
    let subject = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(0.5, 3., "cp")
        .build();
    check(pair, 1., &["cp"], subject, &[3.]);
}

#[test]
fn forwarded_expression_groups_preserve_precedence_and_label_mapping() {
    // A forwarded expr has an invisible delimiter. Rust must keep arithmetic
    // parentheses, while an index uses the mapped slot of the numeric label.
    macro_rules! declare {
        ($one:expr, $zero:expr, $rate:expr, $state:expr) => {
            ode_with_source! {
                name: "forwarded", params: [k], states: [central], outputs: [1,0],
                lag: |_t| {lag!{$one => 2.0*$rate}},
                init: |_t,x| {x[central] = 4.0*$rate;},
                diffeq: |x,_t,dx| {
                    let rate = 2.0*$rate;
                    dx[central] = bolus[$one] - rate*x[$state];
                },
                out: |x,_t,y| {y[$one] = x[$state]; y[$zero] = 3.0*$rate;},
            }
        };
    }
    let pair = declare!(1, 0, k + 0.125, central);
    let before = 1.5 * (-0.75_f64 * 0.6875).exp();
    let after = 1.5 * (-0.75_f64 * 0.875).exp() + (-0.75_f64 * 0.125).exp();
    let subject = Subject::builder("p")
        .bolus(0., 1., "1")
        .observation(0., 1.125, "0")
        .observation(0.6875, before, "1")
        .observation(0.875, after, "1")
        .build();
    check(pair, 0.25, &["1", "0"], subject, &[1.125, before, after]);
}

#[test]
#[allow(clippy::zero_prefixed_literal)]
fn distinct_decimal_spellings_and_shared_route_names_use_separate_slots() {
    let pair = ode_with_source! {
        name: "routes", params: [k], states: [a,b], outputs: [01,1],
        lag: |_t| {lag!{1 => 2.0*k, 01 => k}},
        diffeq: |_x,_t,dx| {
            dx[a] = infusion(01) + bolus(1)*k;
            dx[b] = bolus[01] + infusion[1];
        },
        out: |x,_t,y| {y[01] = x[a]; y[1] = x[b];},
    };
    let subject = Subject::builder("p")
        .bolus(0., 2., "1")
        .bolus(0., 3., "01")
        .infusion(0., 4., "1", 1.)
        .infusion(0., 5., "01", 1.)
        .observation(0.375, 4.5, "1")
        .observation(0.625, 3.625, "01")
        .build();
    check(pair, 0.25, &["01", "1"], subject, &[4.5, 3.625]);
}
