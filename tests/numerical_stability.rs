use pharmsol::prelude::models::{
    one_compartment, one_compartment_with_absorption, two_compartments,
};
use pharmsol::*;

const REL_TOL: f64 = 1e-2;
const ABS_TOL: f64 = 1e-2;

fn parameters_for_analytical(
    label: &str,
    analytical: &equation::Analytical,
    param_names: &[&str],
    params: &[f64],
) -> Parameters {
    assert_eq!(
        param_names.len(),
        params.len(),
        "{label}: expected {} parameter value(s), got {}",
        param_names.len(),
        params.len()
    );

    Parameters::with_model(
        analytical,
        param_names.iter().copied().zip(params.iter().copied()),
    )
    .unwrap_or_else(|error| panic!("{label}: analytical parameters should validate: {error}"))
}

fn parameters_for_ode(
    label: &str,
    ode: &equation::ODE,
    param_names: &[&str],
    params: &[f64],
) -> Parameters {
    assert_eq!(
        param_names.len(),
        params.len(),
        "{label}: expected {} parameter value(s), got {}",
        param_names.len(),
        params.len()
    );

    Parameters::with_model(ode, param_names.iter().copied().zip(params.iter().copied()))
        .unwrap_or_else(|error| panic!("{label}: ODE parameters should validate: {error}"))
}

#[test]
fn infusion_vs_analytical_is_stable() {
    let subject = infusion_subject();
    let params = vec![0.1, 1.0];
    let (analytical, ode) = infusion_models();

    assert_models_agree(
        "infusion",
        &analytical,
        &ode,
        &subject,
        &["ke", "v"],
        &params,
    );
}

#[test]
fn oral_absorption_tracks_reference() {
    let subject = absorption_subject();
    let params = vec![1.0, 0.1, 1.0];
    let (analytical, ode) = absorption_models();

    // At 1 h only the oral dose contributes. Two models with the same
    // routing mistake could still agree with each other.
    let p = parameters_for_analytical("absorption", &analytical, &["ka", "ke", "v"], &params);
    let predicted = analytical.predict(&subject, &p).unwrap();
    let (ka, ke, v) = (params[0], params[1], params[2]);
    let expected = 100.0 * ka / (v * (ka - ke)) * ((-ke).exp() - (-ka).exp());
    assert!((predicted.flat_predictions()[1] - expected).abs() < 1e-10);

    assert_models_agree(
        "absorption",
        &analytical,
        &ode,
        &subject,
        &["ka", "ke", "v"],
        &params,
    );
}

#[test]
fn two_compartment_multi_dose_is_well_behaved() {
    let subject = two_compartment_subject();
    let params = vec![0.1, 3.0, 1.0, 1.0];
    let (analytical, ode) = two_compartment_models();

    assert_models_agree(
        "two_compartment",
        &analytical,
        &ode,
        &subject,
        &["ke", "kcp", "kpc", "v"],
        &params,
    );
}

fn assert_models_agree(
    label: &str,
    analytical: &equation::Analytical,
    ode: &equation::ODE,
    subject: &Subject,
    param_names: &[&str],
    params: &[f64],
) {
    let analytical_params = parameters_for_analytical(label, analytical, param_names, params);
    let ode_params = parameters_for_ode(label, ode, param_names, params);
    let analytical_predictions = analytical
        .predict(subject, &analytical_params)
        .expect("analytical predictions");
    let ode_predictions = ode.predict(subject, &ode_params).expect("ode predictions");

    let expected = analytical_predictions.flat_predictions();
    let actual = ode_predictions.flat_predictions();

    assert_eq!(
        expected.len(),
        actual.len(),
        "{}: prediction vector length mismatch",
        label
    );

    for (idx, (&reference, &candidate)) in expected.iter().zip(actual.iter()).enumerate() {
        let abs_err = (reference - candidate).abs();
        let rel_err = abs_err / reference.abs().max(ABS_TOL);
        assert!(
            abs_err <= ABS_TOL || rel_err <= REL_TOL,
            "{}: prediction {} differs (ref={} vs cand={}, abs_err={}, rel_err={})",
            label,
            idx,
            reference,
            candidate,
            abs_err,
            rel_err
        );
    }
}

fn infusion_subject() -> Subject {
    let mut builder = Subject::builder("infusion_reference")
        .bolus(0.0, 100.0, "load")
        .infusion(24.0, 150.0, "iv", 3.0);

    for &time in &[
        0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 25.0, 26.0, 27.0, 28.0, 32.0, 36.0,
    ] {
        builder = builder.missing_observation(time, "cp");
    }

    builder.build()
}

fn infusion_models() -> (equation::Analytical, equation::ODE) {
    let analytical = equation::Analytical::new(
        one_compartment,
        |_p, _t, _cov| {},
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("infusion_reference")
            .kind(equation::ModelKind::Analytical)
            .parameters(["ke", "v"])
            .states(["central"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load").to_state("central"),
                equation::Route::infusion("iv").to_state("central"),
            ])
            .analytical_kernel(equation::AnalyticalKernel::OneCompartment),
    )
    .expect("infusion analytical metadata should validate");

    let ode = equation::ODE::new(
        |x, p, _t, dx, b, rateiv, _cov| {
            fetch_params!(p, ke, _v);
            dx[0] = -ke * x[0] + rateiv[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("infusion_reference")
            .parameters(["ke", "v"])
            .states(["central"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load")
                    .to_state("central")
                    .expect_explicit_input(),
                equation::Route::infusion("iv")
                    .to_state("central")
                    .expect_explicit_input(),
            ]),
    )
    .expect("infusion ODE metadata should validate");

    (analytical, ode)
}

fn absorption_subject() -> Subject {
    let mut builder = Subject::builder("absorption_reference")
        .bolus(0.0, 100.0, "oral")
        .infusion(24.0, 150.0, "iv", 3.0)
        .bolus(48.0, 100.0, "load");

    for &time in &[
        0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 25.0, 26.0, 27.0, 28.0, 32.0, 36.0, 48.0, 49.0, 50.0,
        52.0, 56.0, 60.0,
    ] {
        builder = builder.missing_observation(time, "cp");
    }

    builder.build()
}

fn absorption_models() -> (equation::Analytical, equation::ODE) {
    let analytical = equation::Analytical::new(
        one_compartment_with_absorption,
        |_p, _t, _cov| {},
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ka, _ke, v);
            y[0] = x[1] / v;
        },
    )
    .with_nstates(2)
    .with_ndrugs(2)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("absorption_reference")
            .kind(equation::ModelKind::Analytical)
            .parameters(["ka", "ke", "v"])
            .states(["gut", "central"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load").to_state("central"),
                equation::Route::bolus("oral").to_state("gut"),
                equation::Route::infusion("iv").to_state("central"),
            ])
            .analytical_kernel(equation::AnalyticalKernel::OneCompartmentWithAbsorption),
    )
    .expect("absorption analytical metadata should validate");

    let ode = equation::ODE::new(
        |x, p, _t, dx, b, rateiv, _cov| {
            fetch_params!(p, ka, ke, _v);
            // Bolus slots follow the declared routes (load, oral).
            dx[0] = -ka * x[0] + b[1];
            dx[1] = ka * x[0] - ke * x[1] + rateiv[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ka, _ke, v);
            y[0] = x[1] / v;
        },
    )
    .with_nstates(2)
    .with_ndrugs(2)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("absorption_reference")
            .parameters(["ka", "ke", "v"])
            .states(["gut", "central"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load")
                    .to_state("central")
                    .expect_explicit_input(),
                equation::Route::bolus("oral")
                    .to_state("gut")
                    .expect_explicit_input(),
                equation::Route::infusion("iv")
                    .to_state("central")
                    .expect_explicit_input(),
            ]),
    )
    .expect("absorption ODE metadata should validate");

    (analytical, ode)
}

fn two_compartment_subject() -> Subject {
    let mut builder = Subject::builder("two_comp_reference")
        .bolus(0.0, 100.0, "load")
        .infusion(24.0, 150.0, "iv", 3.0);

    for &time in &[
        0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 25.0, 26.0, 27.0, 28.0, 32.0, 36.0,
    ] {
        builder = builder.missing_observation(time, "cp");
    }

    builder.build()
}

fn two_compartment_models() -> (equation::Analytical, equation::ODE) {
    let analytical = equation::Analytical::new(
        two_compartments,
        |_p, _t, _cov| {},
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, _kcp, _kpc, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(2)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("two_comp_reference")
            .kind(equation::ModelKind::Analytical)
            .parameters(["ke", "kcp", "kpc", "v"])
            .states(["central", "peripheral"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load").to_state("central"),
                equation::Route::infusion("iv").to_state("central"),
            ])
            .analytical_kernel(equation::AnalyticalKernel::TwoCompartments),
    )
    .expect("two-compartment analytical metadata should validate");

    let ode = equation::ODE::new(
        |x, p, _t, dx, b, rateiv, _cov| {
            fetch_params!(p, ke, kcp, kpc, _v);
            dx[0] = rateiv[0] - ke * x[0] - kcp * x[0] + kpc * x[1] + b[0];
            dx[1] = kcp * x[0] - kpc * x[1] + b[1];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, _kcp, _kpc, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(2)
    .with_ndrugs(2)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("two_comp_reference")
            .parameters(["ke", "kcp", "kpc", "v"])
            .states(["central", "peripheral"])
            .outputs(["cp"])
            .routes([
                equation::Route::bolus("load")
                    .to_state("central")
                    .expect_explicit_input(),
                equation::Route::bolus("peripheral_load")
                    .to_state("peripheral")
                    .expect_explicit_input(),
                equation::Route::infusion("iv")
                    .to_state("central")
                    .expect_explicit_input(),
            ]),
    )
    .expect("two-compartment ODE metadata should validate");

    (analytical, ode)
}
