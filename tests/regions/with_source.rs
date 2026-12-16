use pharmsol::{
    ode_with_source, prelude::*, regions::RegionalModel, AssayErrorModels, Cache, Parameters,
};

fn paired_decay() -> (equation::ODE, &'static str) {
    ode_with_source! {
        name: "decay", params: [ke], states: [central], outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = infusion[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]; },
    }
}

#[test]
fn cloned_equation_keeps_the_same_source_across_settings() {
    let (native, source) = paired_decay();
    let configured = native
        .clone()
        .disable_cache()
        .enable_cache()
        .with_cache_capacity(8)
        .with_solver(OdeSolver::ExplicitRk(ExplicitRkTableau::Tsit45))
        .with_tolerances(1e-8, 1e-9)
        .with_max_steps(1024);
    configured.clear_cache();
    assert!(std::ptr::eq(
        Equation::regional_source(&configured).unwrap(),
        source
    ));
}

#[test]
fn model_edits_clear_source_only_on_the_edited_clone() {
    let (native, source) = paired_decay();
    let renamed = equation::metadata::new("renamed")
        .parameters(["ke"])
        .states(["central"])
        .outputs(["other"])
        .route(equation::Route::infusion("iv").to_state("central"));
    for edited in [
        native.clone().with_nstates(2),
        native.clone().with_ndrugs(2),
        native.clone().with_nout(2),
        native.clone().with_metadata(renamed).unwrap(),
    ] {
        assert_eq!(edited.regional_source(), None);
    }
    assert_eq!(native.regional_source(), Some(source));
}

#[test]
fn matching_metadata_does_not_identify_the_equations() {
    let (paired, source) = paired_decay();
    let other = pharmsol::ode! {
        name: "decay", params: [ke], states: [central], outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = infusion[iv] - 2.0 * ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]; },
    };
    assert_eq!(other.metadata(), paired.metadata());
    assert_eq!(other.regional_source(), None);
    assert!(matches!(
        RegionalModel::from_equation(
            &other,
            &Data::new(vec![]),
            &AssayErrorModels::new(),
            Default::default()
        ),
        Err(pharmsol::regions::RegionError::Unsupported(_))
    ));
    assert_eq!(paired.regional_source(), Some(source));
}

fn compare<const N: usize>(
    pair: (equation::ODE, &str),
    names: [(&str, f64); N],
    outputs: &[&str],
    subject: Subject,
) -> Vec<f64> {
    let (native, source) = pair;
    let native = native
        .with_solver(OdeSolver::ExplicitRk(ExplicitRkTableau::Tsit45))
        .with_tolerances(1e-11, 1e-12);
    assert_eq!(native.regional_source(), Some(source));
    let params = Parameters::with_model(&native, names).unwrap();
    let values = native
        .predict(&subject, &params)
        .unwrap()
        .flat_predictions()
        .to_vec();
    let mut errors = AssayErrorModels::new();
    for &output in outputs {
        errors = errors.add(output, crate::fixed(1.)).unwrap();
    }
    let model = RegionalModel::from_equation(
        &native,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap();
    let physical = names.map(|(_, v)| v);
    let (logs, _) = model.ode_values(&physical).unwrap();
    let reference = values
        .iter()
        .map(|v| -0.5 * (v * v + std::f64::consts::TAU.ln()))
        .sum::<f64>();
    assert!(
        logs[0].lower() - 1e-7 <= reference && reference <= logs[0].upper() + 1e-7,
        "{source}\n{values:?}: {reference} vs {logs:?}"
    );
    assert!(logs[0].upper() - logs[0].lower() < 1e-6);
    values
}

#[test]
fn nonlinear_covariate_and_time() {
    let pair = ode_with_source! {
        name: "nonlinear",
        params: [v,vmax,km],
        covariates: [wt],
        states: [central],
        outputs: [cp],
        diffeq: |x,t,dx|{
            let c=x[central]/v;
            let rate=vmax*(wt/70.0).powf(0.75)*(1.0+0.01*t);
            dx[central]=infusion[iv]-rate*c/(km+c);
        },
        out: |x,_t,y|{let c=x[central]/v; y[cp]=c;},
    };
    let subject = Subject::builder("p")
        .covariate("wt", 0., 64.)
        .covariate("wt", 1., 68.)
        .infusion(0., 2., "iv", 1.)
        .observation(0.5, 0., "cp")
        .observation(1., 0., "cp")
        .observation(2., 0., "cp")
        .build();
    let values = compare(
        pair,
        [("v", 2.), ("vmax", 0.5), ("km", 0.9)],
        &["cp"],
        subject,
    );
    assert_eq!(values.len(), 3);
    assert!(values[1] > values[0] && values[1] > values[2]);
}

#[test]
fn scaled_delayed_bolus_and_two_outputs() {
    let pair = ode_with_source! {
        name:"oral",params:[ka,delay,f],states:[gut,central],outputs:[cp,aux],
        init: |_t,x|{x[central]=f.powi(2);},
        lag: |_t| {lag!{oral=>delay}},
        diffeq: |x,_t,dx|{
            let transfer=ka*x[gut];
            dx[gut]=bolus[oral]*f-transfer;
            dx[central]=transfer-0.1*x[central];
        },
        out: |x,_t,y|{y[cp]=x[central]; y[aux]=x[gut];},
    };
    let subject = Subject::builder("p")
        .bolus(0., 2., "oral")
        .observation(0., 0., "cp")
        .observation(0.1, 0., "aux")
        .observation(0.5, 0., "aux")
        .observation(1., 0., "cp")
        .build();
    let values = compare(
        pair,
        [("ka", 1.), ("delay", 0.25), ("f", 0.75)],
        &["cp", "aux"],
        subject,
    );
    assert!((values[0] - 0.5625).abs() < 1e-10);
    assert_eq!(values[1], 0.);
    assert!((values[2] - 1.5 * (-0.25f64).exp()).abs() < 1e-7);
}

#[test]
fn numeric_labels_do_not_mean_vector_indices() {
    let pair = ode_with_source! {
        name:"numeric",params:[ke],states:[central],outputs:[7],
        lag: |_t| {lag!{9=>0.25}},
        diffeq: |x,_p,_t,dx,_cov|{dx[central]=bolus(9)+infusion(5)-ke*x[central];},
        out: |x,_p,_t,_cov,y|{y[7]=x[central];},
    };
    let subject = Subject::builder("p")
        .bolus(0., 1., "9")
        .infusion(0., 2., "5", 1.)
        .observation(0.125, 0., "7")
        .observation(0.5, 0., "7")
        .observation(2., 0., "7")
        .build();
    let values = compare(pair, [("ke", 1.)], &["7"], subject);
    assert!((values[0] - 2. * (1. - (-0.125f64).exp())).abs() < 1e-7);
}
