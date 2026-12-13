//! A carry-forward covariate that changes inside a dosing interval takes
//! effect at its own time in ODE, analytical and SDE models alike.

use pharmsol::{prelude::*, Parameters};

const KE0: f64 = 0.3;
const V: f64 = 10.0;
const DOSE: f64 = 100.0;

/// Bolus at 0 and 6; `scale` is 1 until 2 (inside the first interval), 3
/// until 6, and 0.5 from the second dose on.
fn subject_with(input: &str, output: &str) -> Subject {
    let mut subject = Subject::builder("locf-timing")
        .bolus(0.0, DOSE, input)
        .bolus(6.0, DOSE, input)
        .missing_observation(1.0, output)
        .missing_observation(4.0, output)
        .missing_observation(8.0, output)
        .missing_observation(10.0, output)
        .covariate("scale", 0.0, 1.0)
        .covariate("scale", 2.0, 3.0)
        .covariate("scale", 6.0, 0.5)
        .build()
        .unwrap();
    for occasion in subject.occasions_mut() {
        assert!(occasion.covariates_mut().set_covariate_fixed("scale", true));
    }
    subject
}

fn subject() -> Subject {
    subject_with("iv", "cp")
}

/// Closed-form concentrations at the observation times.
fn expected() -> [f64; 4] {
    let amount_at = |t: f64| {
        let k1 = KE0;
        let k2 = KE0 * 3.0;
        let k3 = KE0 * 0.5;
        if t < 2.0 {
            DOSE * (-k1 * t).exp()
        } else if t < 6.0 {
            DOSE * (-k1 * 2.0).exp() * (-k2 * (t - 2.0)).exp()
        } else {
            let at_six = DOSE * (-k1 * 2.0).exp() * (-k2 * 4.0).exp() + DOSE;
            at_six * (-k3 * (t - 6.0)).exp()
        }
    };
    [1.0, 4.0, 8.0, 10.0].map(|t| amount_at(t) / V)
}

fn assert_close(label: &str, actual: &[f64], tolerance: f64) {
    for (actual, expected) in actual.iter().zip(expected()) {
        let relative = (actual - expected).abs() / expected;
        assert!(
            relative <= tolerance,
            "{label}: {actual} vs {expected} (relative error {relative:.2e})\n{actual_all:?}",
            actual_all = actual,
        );
    }
}

fn concentrations(predictions: &SubjectPredictions) -> Vec<f64> {
    predictions
        .predictions()
        .iter()
        .map(|prediction| prediction.prediction())
        .collect()
}

#[test]
fn ode_applies_locf_covariate_at_its_own_time() {
    let ode = ode! {
        name: "one_cmt_locf",
        params: [ke0, v],
        covariates: [scale],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke0 * scale * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };
    let parameters = Parameters::with_model(&ode, [("ke0", KE0), ("v", V)]).unwrap();
    let predictions = ode.predict(&subject(), &parameters).unwrap();
    assert_close("ode", &concentrations(&predictions), 1e-3);
}

// Handwritten, because `analytical!` evaluates `derive` inside the kernel,
// whose time argument is the step length rather than the absolute time.
#[test]
fn analytical_applies_locf_covariate_at_its_own_time() {
    use std::collections::HashMap;

    // p = [ke, ke0, v]; the secondary equation sets ke from ke0 and the
    // covariate at the start of each step.
    let analytical = equation::Analytical::new(
        equation::one_compartment,
        |p, t, cov| {
            fetch_cov!(cov, t, scale);
            p[0] = p[1] * scale;
        },
        |_p, _t, _cov| HashMap::new(),
        |_p, _t, _cov| HashMap::new(),
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            y[0] = x[0] / p[2];
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1);
    let predictions = analytical
        .predict(&subject_with("0", "0"), &[0.0, KE0, V])
        .unwrap();
    assert_close("analytical", &concentrations(&predictions), 1e-10);
}

#[test]
fn sde_applies_locf_covariate_at_its_own_time() {
    let sde = sde! {
        name: "one_cmt_locf",
        params: [ke0, sigma, v],
        covariates: [scale],
        states: [central],
        outputs: [cp],
        particles: 200,
        routes: [
            bolus(iv) -> central,
        ],
        drift: |x, _t, dx| {
            dx[central] = -ke0 * scale * x[central];
        },
        diffusion: |s| {
            s[central] = sigma;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };
    // Zero diffusion makes Euler-Maruyama deterministic, so the test checks
    // step timing, not noise.
    let parameters =
        Parameters::with_model(&sde, [("ke0", KE0), ("sigma", 0.0), ("v", V)]).unwrap();
    let means = |subject: &Subject| -> Vec<(f64, f64)> {
        let predictions = sde.predict(subject, &parameters).unwrap();
        // One row per particle, one column per observation.
        predictions
            .columns()
            .into_iter()
            .map(|column| {
                let mean = column.iter().map(|p| p.prediction()).sum::<f64>() / column.len() as f64;
                (column[0].time(), mean)
            })
            .collect()
    };

    // Closed-form check with loose tolerance (Euler-Maruyama step error).
    let closed_form: Vec<f64> = means(&subject()).iter().map(|(_, mean)| *mean).collect();
    assert_close("sde", &closed_form, 0.05);

    // A change at t = 2.35 is off the 0.1 step grid. An observation there forces
    // an integration boundary there; with the fix the solver already stops
    // at the change, so both runs agree exactly.
    let build = |boundary: bool| {
        let mut builder = Subject::builder("locf-timing")
            .bolus(0.0, DOSE, "iv")
            .missing_observation(1.0, "cp")
            .missing_observation(4.0, "cp");
        if boundary {
            builder = builder.missing_observation(2.35, "cp");
        }
        let mut subject = builder
            .covariate("scale", 0.0, 1.0)
            .covariate("scale", 2.35, 3.0)
            .build()
            .unwrap();
        for occasion in subject.occasions_mut() {
            assert!(occasion.covariates_mut().set_covariate_fixed("scale", true));
        }
        subject
    };
    let actual = means(&build(false));
    let with_boundary: Vec<(f64, f64)> = means(&build(true))
        .into_iter()
        .filter(|(time, _)| *time != 2.35)
        .collect();
    assert_eq!(actual.len(), with_boundary.len());
    for ((time, mean), (_, expected)) in actual.iter().zip(&with_boundary) {
        assert!(
            (mean - expected).abs() <= 1e-12 * expected.abs(),
            "sde at t = {time}: {mean} vs {expected} with an explicit boundary"
        );
    }
}

#[cfg(feature = "dsl")]
#[test]
fn dsl_analytical_applies_locf_covariate_at_its_own_time() {
    let source = r#"
name = one_cmt_locf
kind = analytical

params = ke0, v
covariates = scale@locf
derived = ke
states = central
outputs = cp

bolus(iv) -> central

ke = ke0 * scale
structure = one_compartment
out(cp) = central / v ~ continuous()
"#;
    let model =
        pharmsol::dsl::compile_module_source_to_runtime(source, Some("one_cmt_locf"), |_, _| {})
            .unwrap();
    let parameters = Parameters::with_model(&model, [("ke0", KE0), ("v", V)]).unwrap();
    let predictions = model
        .predict(&subject(), &parameters)
        .unwrap()
        .into_subject()
        .unwrap();
    assert_close("dsl analytical", &concentrations(&predictions), 1e-10);
}
