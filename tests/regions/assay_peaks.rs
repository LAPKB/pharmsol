//! Patient-level assay caps in the ordinary regional API.
use pharmsol::{
    regions::{Interval as I, RegionError, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const ODE: &str = r#"
name = assay
kind = ode
params = k
states = x
outputs = cp, aux
dx(x) = bolus(iv) - k*x
out(cp) = x
out(aux) = x
"#;

fn moving() -> String {
    ODE.replace("params = k", "params = k, delay")
        .replace("dx(x)", "lag(iv) = delay\ndx(x)")
}

fn model(src: &str, patients: Vec<Subject>) -> RegionalModel {
    let assay = crate::fixed(2.);
    let mut errors = Errors::new().add("cp", assay).unwrap();
    if src.contains("out(aux)") {
        errors = errors.add("aux", Error::None).unwrap();
    }
    RegionalModel::new(src, &Data::new(patients), &errors, Default::default()).unwrap()
}

#[test]
fn keep_assay_order_and_rounding_on_fixed_and_moving_calendars() {
    let measured = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation_with_error(
            0.25,
            2.,
            "cp",
            ErrorPoly::new(0.0625, 0.03125, 0., 0.),
            Censor::None,
        )
        .observation(0.5, 4., "aux")
        .missing_observation(1., "cp")
        .reset()
        .observation(1., 1., "cp")
        .build();
    let tails = Subject::builder("q")
        .censored_observation(1., 1., "cp", Censor::ALOQ)
        .censored_observation(2., 2., "cp", Censor::BLOQ)
        .build();
    let norm = I::point(0.5) * (I::point(2.) * I::pi()).ln();
    let expected = I::ZERO - norm - I::point(0.125).ln() - norm - I::point(2.).ln();
    for src in [ODE, &moving()] {
        let m = model(src, vec![measured.clone(), tails.clone()]);
        let peaks = m.ode_assay_log_peaks().unwrap();
        assert_eq!(peaks, [expected, I::ZERO]);
        assert!(peaks[0].contains(-(std::f64::consts::TAU * 0.25).ln()));
    }
}

#[test]
fn moving_clocks_still_validate_output_labels_and_assay_errors() {
    for (out, sigma) in [("bad_output", 1.), ("cp", 0.)] {
        let p = Subject::builder("p")
            .observation_with_error(0., 1., out, ErrorPoly::new(sigma, 0., 0., 0.), Censor::None)
            .observation(1., 2., "cp")
            .build();
        assert!(model(&moving(), vec![p]).ode_assay_log_peaks().is_err());
    }
}

#[test]
fn analytical_models_keep_their_own_bound() {
    let src = r#"
name = analytical_check
kind = analytical
params = cl, v, ka
states = depot, central
outputs = cp
bolus(oral) -> depot
ke = cl / v
structure = one_compartment_with_absorption
out(cp) = central / v
"#;
    let p = Subject::builder("p")
        .bolus(0., 2., "oral")
        .observation(1., 1., "cp")
        .build();
    assert!(matches!(
        model(src, vec![p]).ode_assay_log_peaks(),
        Err(RegionError::Unsupported(_))
    ));
}

#[test]
fn circuit_views_agree_and_debug_omits_observations() {
    let patient = |id| {
        Subject::builder(id)
            .bolus(0., 2., "iv")
            .observation(1., 98765., "cp")
            .build()
    };
    let m = model(ODE, vec![patient("p"), patient("q")]);
    let bounds = [(0.25, 0.375)];
    let c = m.ode_circuit().unwrap().unwrap();
    let bands = c.bands(&bounds).unwrap();
    let (traced, info) = c.trace(&bounds).unwrap();
    let logs = bands.logs(I::ONE).unwrap();
    assert_eq!(traced.logs(I::ONE).unwrap(), logs);
    assert!(info.priorities(|_, _| 1.).iter().all(|v| v.is_finite()));
    let patch = m.ode_patch(&bounds, &[0.3]).unwrap();
    let contracted = m.ode_contracted_patch(&bounds, &[0.3]).unwrap();
    let measured = patch.measured().unwrap();
    let gaussian = bands.gaussians().unwrap();
    let summary = format!(
        "{bands:?} {gaussian:?} {patch:?} {measured:?} {contracted:?} {:?}",
        contracted.rows()
    );
    assert!(summary.contains("patients: 2"));
    for marker in [
        "98765",
        "49382",
        "observed:",
        "value:",
        "log_sd:",
        "prediction:",
    ] {
        assert!(!summary.contains(marker));
    }
}
