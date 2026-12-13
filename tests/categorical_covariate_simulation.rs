//! A categorical covariate that a model does not read must not change its
//! predictions, even though its level changes feed the ODE breakpoints. A
//! numeric read of a categorical covariate must fail instead of becoming NaN.

use approx::assert_relative_eq;
use pharmsol::prelude::*;
use pharmsol::Predictions;

/// Doses and observations, with categorical changes that coincide with an
/// infusion end (2.0) and an infusion start (5.0), and one between events.
fn subject(with_sex: bool) -> Subject {
    let mut builder = Subject::builder("categorical-unread")
        .infusion(0.0, 120.0, "iv", 2.0)
        .infusion(5.0, 80.0, "iv", 1.0)
        .covariate("wt", 0.0, 68.0)
        .covariate("wt", 8.0, 74.0);
    for time in [0.5, 1.0, 2.0, 3.0, 5.0, 5.5, 7.0, 10.0] {
        builder = builder.missing_observation(time, "cp");
    }
    if with_sex {
        builder = builder
            .covariate("sex", 0.0, "female")
            .covariate("sex", 2.0, "male")
            .covariate("sex", 5.0, "female")
            .covariate("sex", 7.5, "male");
    }
    let mut subject = builder.build().unwrap();
    // Weight is carry-forward: analytical models hold covariates constant per
    // segment, so extra split points would refine a linear weight and change
    // results even though `sex` is never read.
    for occasion in subject.occasions_mut() {
        assert!(occasion.covariates_mut().set_covariate_fixed("wt", true));
    }
    subject
}

fn ode_model() -> equation::ODE {
    let model = ode! {
        name: "categorical_unread_ode",
        params: [ke, v],
        covariates: [wt],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * (wt / 70.0) * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };
    // Tight tolerances, so that the extra categorical breakpoint changes the
    // result only far below the comparison tolerance.
    model.with_tolerances(1e-10, 1e-10)
}

fn analytical_model() -> equation::Analytical {
    analytical! {
        name: "categorical_unread_analytical",
        params: [ke0, v],
        derived: [ke],
        covariates: [wt],
        states: [central],
        outputs: [cp],
        routes: [
            infusion(iv) -> central,
        ],
        structure: one_compartment,
        derive: |_t| {
            ke = ke0 * (wt / 70.0);
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn sde_model() -> equation::SDE {
    sde! {
        name: "categorical_unread_sde",
        params: [ke, sigma_ke, v],
        covariates: [wt],
        states: [central],
        outputs: [cp],
        particles: 4,
        routes: [
            infusion(iv) -> central,
        ],
        drift: |x, _t, dx| {
            dx[central] = -ke * (wt / 70.0) * x[central];
        },
        diffusion: |sigma| {
            sigma[central] = sigma_ke;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn subject_predictions<E: Equation>(
    model: &E,
    subject: &Subject,
    parameters: &Parameters,
) -> Vec<f64>
where
    E::P: Predictions,
{
    model
        .predict(subject, parameters)
        .expect("model should simulate")
        .get_predictions()
        .iter()
        .map(|prediction| prediction.prediction())
        .collect()
}

fn assert_unchanged(name: &str, with_sex: &[f64], without_sex: &[f64], epsilon: f64) {
    assert_eq!(with_sex.len(), without_sex.len(), "{name}");
    assert!(with_sex.iter().all(|value| value.is_finite()), "{name}");
    for (with_sex, without_sex) in with_sex.iter().zip(without_sex) {
        assert_relative_eq!(
            *with_sex,
            *without_sex,
            epsilon = epsilon,
            max_relative = epsilon
        );
    }
}

#[test]
fn unread_categorical_does_not_change_ode_predictions() {
    let model = ode_model();
    let parameters = Parameters::with_model(&model, [("ke", 0.3), ("v", 10.0)]).unwrap();
    assert_unchanged(
        "ode",
        &subject_predictions(&model, &subject(true), &parameters),
        &subject_predictions(&model, &subject(false), &parameters),
        1e-6,
    );
}

#[test]
fn unread_categorical_does_not_change_analytical_predictions() {
    let model = analytical_model();
    let parameters = Parameters::with_model(&model, [("ke0", 0.3), ("v", 10.0)]).unwrap();
    assert_unchanged(
        "analytical",
        &subject_predictions(&model, &subject(true), &parameters),
        &subject_predictions(&model, &subject(false), &parameters),
        1e-12,
    );
}

#[test]
fn unread_categorical_does_not_change_sde_predictions() {
    let model = sde_model();
    // Without diffusion the particles are deterministic, so a different seed
    // from the covariate hash cannot change the result.
    let parameters =
        Parameters::with_model(&model, [("ke", 0.3), ("sigma_ke", 0.0), ("v", 10.0)]).unwrap();
    assert_unchanged(
        "sde",
        &subject_predictions(&model, &subject(true), &parameters),
        &subject_predictions(&model, &subject(false), &parameters),
        1e-10,
    );
}

#[cfg(feature = "dsl")]
#[test]
fn dsl_numeric_read_of_categorical_data_is_an_error() {
    use pharmsol::dsl::compile_module_source_to_runtime;

    const SOURCE: &str = r#"
name = numeric_reads_sex
kind = ode

params = ke, v
covariates = sex
states = central
outputs = cp

dx(central) = 1 - ke * sex * central

out(cp) = central / v
"#;

    let model = compile_module_source_to_runtime(SOURCE, Some("numeric_reads_sex"), |_, _| {})
        .expect("model should compile");
    let parameters = Parameters::with_model(&model, [("ke", 0.3), ("v", 10.0)]).unwrap();
    let subject = Subject::builder("numeric-reads-sex")
        .missing_observation(1.0, "cp")
        .covariate("sex", 0.0, "female")
        .build()
        .unwrap();
    let error = model
        .predict(&subject, &parameters)
        .expect_err("a numeric read of a categorical covariate must fail");
    assert!(
        error.to_string().contains("`sex` is categorical"),
        "{error}"
    );
}
