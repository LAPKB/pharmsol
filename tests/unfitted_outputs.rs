//! Outputs marked [`AssayErrorModel::None`] are predicted but not fitted.
//!
//! A dataset can keep observations of outputs that are not being fitted, such
//! as a metabolite that will be added later or an AUC output without an error
//! polynomial. When the output is explicitly marked [`AssayErrorModel::None`],
//! those observations are still predicted and returned, but contribute nothing
//! to the likelihood. An observed output with no entry at all is an error, so a
//! misspelled or renamed label cannot silently drop out of the fit.

use approx::assert_relative_eq;
use pharmsol::data::error_model::ErrorModelError;
use pharmsol::prelude::simulator::log_likelihood_matrix;
use pharmsol::prelude::*;
use pharmsol::Predictions;

fn cp_auc_ode() -> equation::ODE {
    ode! {
        name: "cp_auc",
        params: [ke, v],
        states: [central, area],
        outputs: [cp, auc],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
            dx[area] = x[central] / v;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
            y[auc] = x[area];
        },
    }
}

fn cp_auc_sde() -> equation::SDE {
    sde! {
        name: "cp_auc_sde",
        params: [ke, sigma_ke, v],
        states: [central, area],
        outputs: [cp, auc],
        particles: 64,
        routes: [
            bolus(iv) -> central,
        ],
        drift: |x, _t, dx| {
            dx[central] = -ke * x[central];
            dx[area] = x[central] / v;
        },
        diffusion: |sigma| {
            sigma[central] = sigma_ke;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
            y[auc] = x[area];
        },
    }
}

/// A subject with `cp` observations, plus `auc` observations with the given
/// values when `auc` is `Some`.
fn subject(auc: Option<[f64; 2]>) -> Subject {
    let builder = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .observation(4.0, 2.0, "cp");
    match auc {
        Some([first, second]) => builder
            .observation(1.5, first, "auc")
            .observation(3.0, second, "auc")
            .build()
            .unwrap(),
        None => builder.build().unwrap(),
    }
}

fn cp_error_model() -> AssayErrorModel {
    AssayErrorModel::additive(ErrorPoly::new(0.5, 0.1, 0.0, 0.0), 0.0)
}

/// Only `cp` has an error model; `auc` has no entry.
fn cp_only() -> AssayErrorModels {
    AssayErrorModels::new()
        .add("cp", cp_error_model())
        .expect("cp error model")
}

/// `cp` has an error model; `auc` is explicitly [`AssayErrorModel::None`].
fn auc_none() -> AssayErrorModels {
    cp_only()
        .add("auc", AssayErrorModel::None)
        .expect("auc error model")
}

fn ode_parameters(model: &equation::ODE) -> Parameters {
    Parameters::with_model(model, [("ke", 0.2), ("v", 20.0)]).expect("valid named parameters")
}

fn sde_parameters(model: &equation::SDE, sigma_ke: f64) -> Parameters {
    Parameters::with_model(model, [("ke", 0.2), ("sigma_ke", sigma_ke), ("v", 20.0)])
        .expect("valid named parameters")
}

/// The log-likelihood of the `cp` observations alone, scored by hand.
fn cp_log_likelihood(predictions: &[Prediction]) -> f64 {
    let fitted = cp_only();
    predictions
        .iter()
        .filter(|prediction| prediction.outeq().as_str() == "cp")
        .map(|prediction| {
            let observation = prediction.observation().expect("cp is observed");
            let sigma = fitted.sigma(prediction).expect("cp is fitted");
            let z = (observation - prediction.prediction()) / sigma;
            -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
        })
        .sum()
}

/// The error for an observed `auc` with no entry, which says how to fix it.
fn assert_unmodeled_auc<T: std::fmt::Debug>(entry_point: &str, result: Result<T, PharmsolError>) {
    match result {
        Err(PharmsolError::ErrorModelError(error @ ErrorModelError::UnmodeledOutput(_))) => {
            assert!(
                matches!(&error, ErrorModelError::UnmodeledOutput(label) if label == "auc"),
                "{entry_point}: wrong label in {error:?}"
            );
            let message = error.to_string();
            assert!(
                message.contains("`auc`") && message.contains("AssayErrorModel::None"),
                "{entry_point}: the message must say how to fix it: {message}"
            );
        }
        other => panic!("{entry_point}: expected UnmodeledOutput(`auc`), got {other:?}"),
    }
}

#[test]
fn none_output_does_not_contribute_to_the_likelihood() -> Result<(), PharmsolError> {
    let ode = cp_auc_ode();
    let parameters = ode_parameters(&ode);
    let subject = subject(Some([30.0, 60.0]));
    let predictions = ode.predict(&subject, &parameters)?;
    let expected = cp_log_likelihood(predictions.predictions());
    assert!(expected.is_finite());

    let error_models = auc_none();
    assert!(error_models.is_fitted("cp"));
    assert!(!error_models.is_fitted("auc"));

    let log_likelihood = ode.log_likelihood(&subject, &parameters, &error_models)?;
    assert_relative_eq!(log_likelihood, expected, max_relative = 1e-12);
    assert_eq!(predictions.log_likelihood(&error_models)?, log_likelihood);

    // Each `None` observation scores zero, like a missing observation.
    for prediction in predictions.predictions() {
        if prediction.outeq().as_str() == "auc" {
            assert_eq!(prediction.log_likelihood(&error_models)?, 0.0);
        }
    }

    // The likelihood matrix goes through the same path.
    let support_points =
        ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).unwrap();
    let matrix = log_likelihood_matrix(
        &ode,
        &Data::new(vec![subject.clone()]),
        &support_points,
        &error_models,
        false,
    )?;
    assert_eq!(matrix[[0, 0]], log_likelihood);

    // The same as scoring a subject that never observed `auc`.
    let without_auc = ode.log_likelihood(&self::subject(None), &parameters, &cp_only())?;
    // Not exact: the solver also stops at the `auc` observation times.
    assert_relative_eq!(without_auc, expected, max_relative = 1e-5);
    Ok(())
}

#[test]
fn observed_output_without_an_entry_fails() -> Result<(), PharmsolError> {
    let ode = cp_auc_ode();
    let parameters = ode_parameters(&ode);
    let subject = subject(Some([30.0, 60.0]));
    let error_models = cp_only();
    assert!(!error_models.is_fitted("auc"));

    assert_unmodeled_auc(
        "Equation::log_likelihood",
        ode.log_likelihood(&subject, &parameters, &error_models),
    );
    let predictions = ode.predict(&subject, &parameters)?;
    assert_unmodeled_auc(
        "Predictions::log_likelihood",
        predictions.log_likelihood(&error_models),
    );
    let auc = predictions
        .predictions()
        .iter()
        .find(|prediction| prediction.outeq().as_str() == "auc")
        .expect("auc is predicted");
    assert_unmodeled_auc(
        "Prediction::log_likelihood",
        auc.log_likelihood(&error_models),
    );
    assert_unmodeled_auc(
        "Equation::simulate",
        ode.simulate(&subject, &parameters, Some(&error_models)),
    );

    let support_points =
        ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).unwrap();
    assert_unmodeled_auc(
        "log_likelihood_matrix",
        log_likelihood_matrix(
            &ode,
            &Data::new(vec![subject.clone()]),
            &support_points,
            &error_models,
            false,
        ),
    );

    // A missing *observation* of `auc` needs no error model.
    let missing_auc = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .missing_observation(1.5, "auc")
        .build()
        .unwrap();
    assert!(ode
        .log_likelihood(&missing_auc, &parameters, &error_models)?
        .is_finite());
    Ok(())
}

#[test]
fn none_output_is_still_predicted() -> Result<(), PharmsolError> {
    let ode = cp_auc_ode();
    let parameters = ode_parameters(&ode);
    let subject = subject(Some([30.0, 60.0]));
    let (predictions, likelihood) = ode.simulate(&subject, &parameters, Some(&auc_none()))?;
    assert!(likelihood.is_some_and(|likelihood| likelihood > 0.0));

    let auc: Vec<(f64, f64)> = predictions
        .predictions()
        .iter()
        .filter(|prediction| prediction.outeq().as_str() == "auc")
        .map(|prediction| (prediction.time(), prediction.prediction()))
        .collect();
    assert_eq!(auc.len(), 2, "both auc observations are predicted");
    assert!(auc.iter().all(|(_, prediction)| *prediction > 0.0));
    assert!(auc[1].1 > auc[0].1, "auc grows over time");

    let cp = predictions
        .predictions()
        .iter()
        .filter(|prediction| prediction.outeq().as_str() == "cp")
        .count();
    assert_eq!(cp, 3);
    Ok(())
}

#[test]
fn sde_skips_none_outputs() -> Result<(), PharmsolError> {
    let sde = cp_auc_sde();
    let subject_with_auc = subject(Some([30.0, 60.0]));

    // Without diffusion the particle filter reduces to the deterministic
    // likelihood of the `cp` observations alone.
    let deterministic = sde_parameters(&sde, 0.0);
    let expected = sde.log_likelihood(&self::subject(None), &deterministic, &cp_only())?;
    let log_likelihood = sde.log_likelihood(&subject_with_auc, &deterministic, &auc_none())?;
    assert_relative_eq!(log_likelihood, expected, max_relative = 1e-5);

    // With diffusion, `auc` observations far from every particle cost nothing
    // while `auc` is `None`, and a lot once it is fitted.
    let stochastic = sde_parameters(&sde, 0.1);
    let far_auc = subject(Some([1.0e6, 2.0e6]));
    let unfitted = sde.log_likelihood(&far_auc, &stochastic, &auc_none())?;
    assert!(unfitted.is_finite());
    let auc_fitted = cp_only()
        .add("auc", cp_error_model())
        .expect("auc error model");
    let fitted = sde.log_likelihood(&far_auc, &stochastic, &auc_fitted)?;
    assert!(
        fitted < unfitted - 20.0,
        "fitted auc must be scored: {fitted} vs {unfitted}"
    );

    // Both outputs are still predicted by every particle.
    let predictions = sde.predict(&subject_with_auc, &stochastic)?;
    let mean = predictions.get_predictions();
    let auc = mean
        .iter()
        .filter(|prediction| prediction.outeq().as_str() == "auc")
        .count();
    assert_eq!(auc, 2);
    assert_eq!(mean.len(), 5);
    assert!(predictions.log_likelihood(&auc_none())?.is_finite());
    Ok(())
}

#[test]
fn sde_observed_output_without_an_entry_fails() -> Result<(), PharmsolError> {
    let sde = cp_auc_sde();
    let subject = subject(Some([30.0, 60.0]));
    let parameters = sde_parameters(&sde, 0.1);

    assert_unmodeled_auc(
        "SDE::log_likelihood",
        sde.log_likelihood(&subject, &parameters, &cp_only()),
    );
    assert_unmodeled_auc(
        "SDE predictions",
        sde.predict(&subject, &parameters)?
            .log_likelihood(&cp_only()),
    );
    Ok(())
}

#[test]
fn error_model_for_undeclared_output_still_fails() {
    let ode = cp_auc_ode();
    let sde = cp_auc_sde();
    let subject = subject(Some([30.0, 60.0]));
    let error_models = auc_none()
        .add("metabolite", cp_error_model())
        .expect("metabolite error model");

    let unknown = |result: Result<f64, PharmsolError>| {
        matches!(
            result,
            Err(PharmsolError::ErrorModelError(ErrorModelError::UnknownOutputLabel(label)))
                if label == "metabolite"
        )
    };
    assert!(unknown(ode.log_likelihood(
        &subject,
        &ode_parameters(&ode),
        &error_models
    )));
    assert!(unknown(sde.log_likelihood(
        &subject,
        &sde_parameters(&sde, 0.1),
        &error_models
    )));
}
