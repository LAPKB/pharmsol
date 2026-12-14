#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, LogPlane, RegionError, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::{LN_2, TAU};
fn errors(sd: f64) -> Errors {
    Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
        )
        .unwrap()
}
fn normal(y: f64, p: f64, s: f64) -> f64 {
    -0.5 * ((y - p) / s).powi(2) - 0.5 * TAU.ln() - s.ln()
}
fn covers(p: &LogPlane, u: &[f64], ll: f64) {
    assert_eq!(p.slopes.len(), u.len());
    assert!(p.upper >= ll, "trajectory cap {p:?} excludes {ll}");
    assert!(p
        .proposal
        .as_ref()
        .is_none_or(|v| v.len() == u.len() && v.iter().all(|u| u.abs() <= 1.)));
    if let Some(tangent) = &p.tangent {
        let t = tangent.intercept
            + tangent
                .slopes
                .iter()
                .zip(u)
                .map(|(x, y)| x * y)
                .sum::<f64>();
        assert!(t + 1e-12 >= ll, "invalid trajectory tangent {t} < {ll}");
    }
    let a = p.center + p.slopes.iter().zip(u).map(|(x, y)| x * y).sum::<f64>();
    assert!(
        (a - ll).abs() <= p.error,
        "{p:?} at {u:?} misses {ll:.17}, diff {}",
        (a - ll).abs()
    );
}
const ONE: &str = r#"
name = regional
kind = ode
params = ke, v
states = central
outputs = cp
dx(central) = bolus(iv) - ke * central
out(cp) = central / v
"#;
#[test]
fn encloses_shared_parameters_and_entire_patient() {
    let a = Subject::builder("A")
        .bolus(0., 100., "iv")
        .observation(1., 8., "cp")
        .observation(3., 4., "cp")
        .build();
    let b = Subject::builder("B")
        .bolus(0., 50., "iv")
        .observation(2., 2., "cp")
        .build();
    let model = RegionalModel::new(
        ONE,
        &Data::new(vec![a, b]),
        &errors(0.7),
        Integration::default(),
    )
    .unwrap();
    assert_eq!(model.parameters(), ["ke", "v"]);
    let area = model.enclose(&[(0.28, 0.32), (8., 10.)]).unwrap();
    assert!(area.attempts > 0);
    for j in -5..=5 {
        for k in -5..=5 {
            let (u, w) = (j as f64 / 5., k as f64 / 5.);
            let (ke, v) = (0.3 + 0.02 * u, 9. + w);
            let f = |d: f64, t: f64| d * (-ke * t).exp() / v;
            covers(
                &area.patients[0],
                &[u, w],
                normal(8., f(100., 1.), 0.7) + normal(4., f(100., 3.), 0.7),
            );
            covers(&area.patients[1], &[u, w], normal(2., f(50., 2.), 0.7));
        }
    }
    let small = model.enclose(&[(0.29, 0.31), (8.5, 9.5)]).unwrap();
    assert!(small.patients[1].error < area.patients[1].error * 0.4);
    let at = model.at(&[0.3, 9.]).unwrap();
    for p in &at.patients {
        assert!(p.error < 1e-8, "{p:?}");
    }
    covers(
        &at.patients[1],
        &[0., 0.],
        normal(2., 50. * (-0.6_f64).exp() / 9., 0.7),
    );
}
#[test]
fn nonlinear_flow_matches_separable_solution() {
    let src = r#"
name = nonlinear
kind = ode
params = ke
states = a
outputs = cp
init(a) = 2
dx(a) = -ke * pow(a, 2)
out(cp) = ln(1 + a)
"#;
    let data = Data::new(vec![Subject::builder("P")
        .missing_observation(2., "cp")
        .observation(3., 0.6, "cp")
        .build()]);
    let model = RegionalModel::new(src, &data, &errors(0.4), Integration::default()).unwrap();
    let box_score = model.enclose(&[(0.2, 0.3)]).unwrap();
    for i in -4..=4 {
        let u = i as f64 / 4.;
        let k = 0.25 + 0.05 * u;
        let ll = normal(0.6, (1. + 2. / (1. + 2. * k)).ln(), 0.4);
        covers(&box_score.patients[0], &[u], ll);
        let point = model.at(&[k]).unwrap();
        covers(&point.patients[0], &[0.], ll);
        assert!(point.patients[0].error < 1e-8);
    }
}
#[test]
fn exact_event_order_overlap_resets_and_row_override() {
    let src = r#"
name = events
kind = ode
params = scale
states = a
outputs = cp
dx(a) = bolus(load) + infusion(iv)
init(a) = 1
out(cp) = a * scale
"#;
    let patient = Subject::builder("P")
        .bolus(1., 2., "load")
        .observation(1., 3., "cp")
        .infusion(1., 6., "iv", 2.)
        .infusion(2., 4., "iv", 2.)
        .observation(2., 5., "cp")
        .observation(3.5, 12., "cp")
        .observation_with_error(
            5.,
            10.,
            "cp",
            ErrorPoly::new(0.5, 0.1, 0., 0.),
            Censor::None,
        )
        .reset()
        .observation(3., 8., "cp")
        .build();
    let e = Errors::new()
        .add(
            "cp",
            Error::proportional_fixed(ErrorPoly::new(1., 0., 0., 0.), 2.),
        )
        .unwrap();
    let model =
        RegionalModel::new(src, &Data::new(vec![patient]), &e, Integration::default()).unwrap();
    let p = model.at(&[1.]).unwrap();
    let truth = normal(3., 1., 2.)
        + normal(5., 6., 2.)
        + normal(12., 12., 2.)
        + normal(10., 13., 3.)
        + normal(8., 1., 2.);
    covers(&p.patients[0], &[0.], truth);
}
#[test]
fn censored_rows_and_ignored_observations() {
    let src = ONE.replace("outputs = cp", "outputs = cp, skip") + "out(skip) = central\n";
    let p = Subject::builder("A")
        .censored_observation(0., 0., "cp", Censor::ALOQ)
        .observation(0., 100., "skip")
        .censored_observation(0., -40., "cp", Censor::BLOQ)
        .missing_observation(0., "cp")
        .build();
    let e = errors(1.).add("skip", Error::None).unwrap();
    let model = RegionalModel::new(&src, &Data::new(vec![p]), &e, Integration::default()).unwrap();
    let score = model.at(&[0.1, 3.]).unwrap();
    covers(&score.patients[0], &[0., 0.], -LN_2 - 804.6084420137538);
}
#[test]
fn unresolved_and_unsupported_are_not_scores() {
    let data = Data::new(vec![Subject::builder("B")
        .bolus(0., 30., "iv")
        .observation(10., 1., "cp")
        .build()]);
    let model = RegionalModel::new(
        ONE,
        &data,
        &errors(1.),
        Integration {
            max_attempts: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        model.at(&[1., 4.]),
        Err(RegionError::Unresolved(_))
    ));
    assert!(matches!(model.at(&[0.]), Err(RegionError::Invalid(_))));
    assert!(matches!(
        model.enclose(&[(0., 1.), (2., 1.)]),
        Err(RegionError::Invalid(_))
    ));
    let variable = Errors::new()
        .add("cp", Error::additive(ErrorPoly::new(1., 0., 0., 0.), 1.))
        .unwrap();
    assert!(matches!(
        RegionalModel::new(ONE, &data, &variable, Integration::default()),
        Err(RegionError::Invalid(_))
    ));
    let lag = ONE.replace("dx(central)", "lag(iv) = ke\ndx(central)");
    let dynamic = RegionalModel::new(&lag, &data, &errors(1.), Integration::default()).unwrap();
    assert!(matches!(
        dynamic.enclose(&[(9., 11.), (5., 6.)]),
        Err(RegionError::Unresolved(_))
    ));
    let model = RegionalModel::new(ONE, &data, &errors(1.), Integration::default()).unwrap();
    assert!(matches!(
        model.enclose(&[(0.1, 0.1), (-1., 1.)]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn absolute_clock_and_piecewise_covariates() {
    let source = r#"
name = covariates_check
kind = ode
params = scale
covariates = wt@linear, level
states = a
outputs = cp
dx(a) = scale * wt + level
init(a) = time
out(cp) = a + time
"#;
    let mut patient = Subject::builder("A")
        .missing_observation(1., "cp")
        .covariate("wt", 1., 2.)
        .covariate("wt", 2., 4.)
        .covariate("wt", 4., 2.)
        .covariate("level", 1., 0.)
        .covariate("level", 2., 3.)
        .observation(4., 15., "cp")
        .build();
    let cov = patient.occasions_mut()[0].covariates_mut();
    cov.get_covariate_mut("wt").unwrap().set_fixed(false);
    cov.get_covariate_mut("level").unwrap().set_fixed(true);
    let model = RegionalModel::new(
        source,
        &Data::new(vec![patient]),
        &errors(1.),
        Integration::default(),
    )
    .unwrap();
    // Initial state 1, integral of weight 9, integral of level 6, output adds 4.
    let p = model.at(&[0.5]).unwrap();
    covers(&p.patients[0], &[0.], normal(15., 15.5, 1.));
}
#[test]
fn two_states_and_derived_rate() {
    let source = r#"
name = absorption
kind = ode
params = ka, cl, v
states = depot, central
outputs = cp
ke = cl / v
dx(depot) = bolus(po) - ka * depot
dx(central) = ka * depot - ke * central
out(cp) = central / v
"#;
    let patient = Subject::builder("P")
        .bolus(0., 10., "po")
        .observation(2., 2., "cp")
        .build();
    let model = RegionalModel::new(
        source,
        &Data::new(vec![patient]),
        &errors(1.),
        Integration::default(),
    )
    .unwrap();
    let box_score = model
        .enclose(&[(0.9, 1.1), (0.4, 0.6), (1.8, 2.2)])
        .unwrap();
    for u in [-1., 0., 1.] {
        for w in [-1., 0., 1.] {
            for z in [-1., 0., 1.] {
                let (ka, cl, v): (f64, f64, f64) = (1. + 0.1 * u, 0.5 + 0.1 * w, 2. + 0.2 * z);
                let ke = cl / v;
                let truth = normal(
                    2.,
                    10. * ka / (ka - ke) * ((-ke * 2.).exp() - (-ka * 2.).exp()) / v,
                    1.,
                );
                covers(&box_score.patients[0], &[u, w, z], truth);
                let p = model.at(&[ka, cl, v]).unwrap();
                covers(&p.patients[0], &[0.; 3], truth);
                assert!(p.patients[0].error < 1e-8);
            }
        }
    }
}

#[cfg(feature = "dsl")]
#[test]
fn agrees_with_independent_jit_to_solver_accuracy() {
    use pharmsol::{
        dsl::{compile_module_source_to_runtime, CompiledRuntimeModel},
        Equation, Predictions,
    };
    let subject = Subject::builder("P")
        .bolus(0., 100., "iv")
        .observation(0.5, 9., "cp")
        .observation(1.5, 6., "cp")
        .bolus(1.5, 50., "iv")
        .censored_observation(2., 10., "cp", Censor::BLOQ)
        .build();
    let data = Data::new(vec![subject.clone()]);
    let assay = errors(1.);
    let regional = RegionalModel::new(ONE, &data, &assay, Integration::default()).unwrap();
    let ordinary = compile_module_source_to_runtime(ONE, Some("regional"), |_, _| {}).unwrap();
    let CompiledRuntimeModel::Ode(ordinary) = ordinary else {
        panic!("expected ODE")
    };
    let ordinary = ordinary.with_tolerances(1e-11, 1e-11);
    let pred = ordinary.predict(&subject, &[0.4, 10.]).unwrap();
    let ll = pred
        .get_predictions()
        .iter()
        .map(|p| p.log_likelihood(&assay).unwrap())
        .sum::<f64>();
    let given = &regional.at(&[0.4, 10.]).unwrap().patients[0];
    // Independent closed-form solution, including the second bolus after
    // the simultaneous sample, and log Phi for the final censored row.
    covers(given, &[0., 0.], -2.381223346382223);
    assert!((ll - given.center).abs() < 2e-8, "{ll} vs {given:?}");
}

#[test]
fn analytical_equal_rates_do_not_require_dividing_by_the_rate_difference() {
    // At equal ka and ke the usual Bateman fraction has a removable
    // singularity. The solution is D * k * t * exp(-k*t).
    let src = r#"
name = repeated_root
kind = analytical
params = cl, v, ka
states = depot, central
outputs = cp
bolus(oral) -> depot
ke = cl / v
structure = one_compartment_with_absorption
out(cp) = central / v
"#;
    let subject = Subject::builder("p")
        .bolus(0., 6., "oral")
        .observation(2., 0.9, "cp")
        .build();
    let m = RegionalModel::new(
        src,
        &Data::new(vec![subject]),
        &errors(0.5),
        Default::default(),
    )
    .unwrap();
    let ll = normal(0.9, 3. * (-1_f64).exp(), 0.5);
    let at = m.at(&[1., 2., 0.5]).unwrap();
    covers(&at.patients[0], &[0.; 3], ll);
    assert!(at.patients[0].error < 1e-8);
    let area = m
        .enclose(&[(0.95, 1.05), (1.95, 2.05), (0.4, 0.6)])
        .unwrap();
    covers(&area.patients[0], &[0.; 3], ll);
    for k in [0.4, 0.6] {
        let c = 3. * k / (k - 0.5) * ((-1_f64).exp() - (-2_f64 * k).exp());
        covers(
            &area.patients[0],
            &[0., 0., if k < 0.5 { -1. } else { 1. }],
            normal(0.9, c, 0.5),
        );
    }
}

#[cfg(feature = "dsl")]
#[test]
fn analytical_structures_match_independent_runtime() {
    use pharmsol::{
        dsl::{compile_module_source_to_runtime, CompiledRuntimeModel},
        Equation, Predictions,
    };
    let structures = [
        ("one_compartment", "ke", vec![0.2], 1),
        ("one_compartment_cl", "v, cl", vec![10., 2.], 1),
        (
            "one_compartment_with_absorption",
            "ke, ka",
            vec![0.2, 1.3],
            2,
        ),
        (
            "one_compartment_cl_with_absorption",
            "ka, cl, v",
            vec![1.3, 2., 10.],
            2,
        ),
        ("two_compartments", "ke, kcp, kpc", vec![0.2, 0.1, 0.3], 2),
        (
            "two_compartments_cl",
            "cl, q, vc, vp",
            vec![2., 1., 10., 3.],
            2,
        ),
        (
            "two_compartments_with_absorption",
            "ka, ke, kcp, kpc",
            vec![1.3, 0.2, 0.1, 0.3],
            3,
        ),
        (
            "two_compartments_cl_with_absorption",
            "ka, cl, q, vc, vp",
            vec![1.3, 2., 1., 10., 3.],
            3,
        ),
        (
            "three_compartments",
            "k10, k12, k13, k21, k31",
            vec![0.2, 0.1, 0.05, 0.3, 0.4],
            3,
        ),
        (
            "three_compartments_cl",
            "cl, q2, q3, vc, v2, v3",
            vec![2., 1., 0.5, 10., 3., 1.],
            3,
        ),
        (
            "three_compartments_with_absorption",
            "ka, k10, k12, k13, k21, k31",
            vec![1.3, 0.2, 0.1, 0.05, 0.3, 0.4],
            4,
        ),
        (
            "three_compartments_cl_with_absorption",
            "ka, cl, q2, q3, vc, v2, v3",
            vec![1.3, 2., 1., 0.5, 10., 3., 1.],
            4,
        ),
    ];
    for (name, inputs, p, n) in structures {
        let c = usize::from(name.ends_with("_with_absorption"));
        let states = (0..n)
            .map(|j| format!("x{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let src=format!("name = check\nkind = analytical\nparams = {inputs}\nstates = {states}\noutputs = cp\nbolus(dose) -> x0\ninfusion(iv) -> x{c}\nstructure = {name}\nout(cp) = x{c}\n");
        let subject = Subject::builder("p")
            .bolus(0., 4., "dose")
            .infusion(0.1, 2., "iv", 1.)
            .observation(0.5, 2., "cp")
            .observation(2., 3., "cp")
            .build();
        let data = Data::new(vec![subject.clone()]);
        let assay = errors(0.5);
        let regional = RegionalModel::new(&src, &data, &assay, Default::default()).unwrap();
        let CompiledRuntimeModel::Analytical(runtime) =
            compile_module_source_to_runtime(&src, None, |_, _| {}).unwrap()
        else {
            panic!("expected analytical driver")
        };
        let ll = runtime
            .predict(&subject, &p)
            .unwrap()
            .get_predictions()
            .iter()
            .map(|r| r.log_likelihood(&assay).unwrap())
            .sum::<f64>();
        let score = regional.at(&p).unwrap();
        let row = &score.patients[0];
        assert!(
            (ll - row.center).abs() < 2e-9 && row.error < 1e-8,
            "{name} got {row:?}, reference {ll}"
        );
    }
}

#[test]
fn delayed_bolus_uses_bioavailability_at_delivery_and_reorders_events() {
    let source = r#"
name = delayed
kind = ode
params = f
covariates = wt@linear
states = a
outputs = cp
lag(oral) = 0.5
dx(a) = bolus(oral) * (min(1.0, max(0.0, f * wt))) + 0.0
out(cp) = a
"#;
    let subject = Subject::builder("p")
        .bolus(1., 4., "oral")
        .covariate("wt", 1., 1.)
        .covariate("wt", 2., 3.)
        .observation(1.1, 0.3, "cp")
        .observation(1.5, 0.4, "cp")
        .observation(2., 2., "cp")
        .build();
    let data = Data::new(vec![subject]);
    let model = RegionalModel::new(source, &data, &errors(1.), Default::default()).unwrap();
    let area = model.enclose(&[(0.25, 0.75)]).unwrap();
    for f in [0.25_f64, 0.5, 0.75] {
        let c = 4. * (2. * f).min(1.);
        let ll = normal(0.3, 0., 1.) + normal(0.4, 0., 1.) + normal(2., c, 1.);
        covers(&area.patients[0], &[(f - 0.5) / 0.25], ll);
        let point = model.at(&[f]).unwrap();
        covers(&point.patients[0], &[0.], ll);
    }
}
#[test]
fn refuses_a_time_jet_through_a_kink() {
    let source = r#"
name = switched
kind = ode
params = speed
states = a
outputs = cp
dx(a) = speed * max(0.0, time - 0.5)
out(cp) = a
"#;
    let data = Data::new(vec![Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(1., 0., "cp")
        .build()]);
    let model = RegionalModel::new(source, &data, &errors(1.), Default::default()).unwrap();
    assert!(matches!(model.at(&[1.]), Err(RegionError::Unresolved(_))));
}

#[test]
fn periodic_input_and_hill_output_include_a_pre_dose_sample() {
    let source = r#"
name = hill_test
kind = ode
params = speed, hill
states = a
outputs = cp
dx(a) = speed * (1.0 + sin(time) + cos(time))
out(cp) = effect50(0.1, 2.1, 1.0, hill, a)
"#;
    let data = Data::new(vec![Subject::builder("p")
        .observation(0., 0.3, "cp")
        .observation(0.75, 0.7, "cp")
        .build()]);
    let model = RegionalModel::new(source, &data, &errors(1.), Default::default()).unwrap();
    let area = model.enclose(&[(0.45, 0.55), (1.2, 1.4)]).unwrap();
    for k in [0.45, 0.5, 0.55] {
        for h in [1.2, 1.3, 1.4] {
            let time = 0.75_f64;
            let x = k * (time + 1. - time.cos() + time.sin());
            let effect = 0.1 + 2. / (1. + (1. / x).powf(h));
            let exact = normal(0.3, 0.1, 1.) + normal(0.7, effect, 1.);
            covers(
                &area.patients[0],
                &[(k - 0.5) / 0.05, (h - 1.3) / 0.1],
                exact,
            );
            let site = model.at(&[k, h]).unwrap();
            covers(&site.patients[0], &[0., 0.], exact);
            assert!(site.patients[0].error < 1e-8);
        }
    }
}

#[test]
fn static_decisions_and_zero_drug_crossing_are_enclosed() {
    let source = r#"
name = static_choice
kind = ode
params = x
states = a
outputs = cp
dx(a) = 0.0
out(cp) = ifelse(x > 0.5, floor(3.0*x), ceil(3.0*x)) + round(x) + effect50(0.0, 1.0, 1.0, 1.5, x) + tan(x)
"#;
    let data = Data::new(vec![Subject::builder("p")
        .observation(0., 0.3, "cp")
        .build()]);
    let model = RegionalModel::new(source, &data, &errors(1.), Default::default()).unwrap();
    let area = model.enclose(&[(-0.75, 0.75)]).unwrap();
    for x in [-0.75_f64, -0.5, 0., 0.5, 0.75] {
        let c = if x > 0.5 {
            (3. * x).floor()
        } else {
            (3. * x).ceil()
        };
        let effect = if x <= 0. {
            0.
        } else {
            1. / (1. + (1. / x).powf(1.5))
        };
        let exact = normal(0.3, c + x.round() + effect + x.tan(), 1.);
        covers(&area.patients[0], &[x / 0.75], exact);
        covers(&model.at(&[x]).unwrap().patients[0], &[0.], exact);
    }
    assert!(matches!(
        model.enclose(&[(1.5, 1.7)]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn moving_boluses_match_solution_or_refuse_crossings() {
    let ode = r#"
name = moving_ode
kind = ode
params = ke, delay
states = central
outputs = cp
lag(iv) = delay
dx(central) = bolus(iv) - ke * central
out(cp) = central
"#;
    let analytic = r#"
name = moving_analytic
kind = analytical
params = ke, delay
states = central
outputs = cp
bolus(iv) -> central
lag(iv) = delay
structure = one_compartment
out(cp) = central
"#;
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 6., "iv")
        .observation(0.125, 0.2, "cp")
        .observation(1., 4.5, "cp")
        .bolus(1., 2., "iv")
        .observation(1.75, 5., "cp")
        .build()]);
    for src in [ode, analytic] {
        let reg = RegionalModel::new(src, &data, &errors(1.), Default::default()).unwrap();
        let area = reg.enclose(&[(0.25, 0.375), (0.25, 0.5)]).unwrap();
        for k in [0.25_f64, 0.3125, 0.375] {
            for lag in [0.25, 0.375, 0.5] {
                let x = 6. * (-k * (1. - lag)).exp();
                let y = 6. * (-k * (1.75 - lag)).exp() + 2. * (-k * (0.75 - lag)).exp();
                let exact = normal(0.2, 0., 1.) + normal(4.5, x, 1.) + normal(5., y, 1.);
                let p = reg.at(&[k, lag]).unwrap();
                covers(
                    &area.patients[0],
                    &[(k - 0.3125) / 0.0625, (lag - 0.375) / 0.125],
                    exact,
                );
                covers(&p.patients[0], &[0., 0.], exact);
                assert!(p.patients[0].error < 1e-8);
            }
        }
        let crossing = reg.enclose(&[(0.25, 0.375), (0.05, 0.25)]);
        assert!(
            matches!(crossing,Err(RegionError::Unresolved(ref s)) if s.contains("change event order"))
        );
        let crossing = reg.enclose(&[(0.25, 0.375), (0.6, 0.8)]);
        assert!(matches!(crossing, Err(RegionError::Unresolved(_))));
    }
}

#[test]
fn moving_initial_time_and_covariate_guard() {
    let src = r#"
name = clock
kind = ode
params = delay
covariates = wt@linear
states = a
outputs = cp
lag(oral) = delay
dx(a) = bolus(oral) * wt + time
out(cp) = a
"#;
    let mut s = Subject::builder("p")
        .bolus(0., 2., "oral")
        .covariate("wt", 0., 1.)
        .covariate("wt", 1., 2.)
        .covariate("wt", 2., 3.)
        .observation(2., 5., "cp")
        .build();
    s.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("wt")
        .unwrap()
        .set_fixed(false);
    let reg =
        RegionalModel::new(src, &Data::new(vec![s]), &errors(1.), Default::default()).unwrap();
    let area = reg.enclose(&[(0.25, 0.75)]).unwrap();
    for lag in [0.25, 0.5, 0.75] {
        let exact = normal(5., 2. * (1. + lag) + 0.5 * (4. - lag * lag), 1.);
        covers(&area.patients[0], &[(lag - 0.5) / 0.25], exact);
        covers(&reg.at(&[lag]).unwrap().patients[0], &[0.], exact);
    }
    assert!(matches!(
        reg.enclose(&[(0.9, 1.1)]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn batches_preserve_order_failures_and_every_enclosure_bit() {
    let data = Data::new(
        (0..7)
            .map(|k| {
                Subject::builder(format!("private-id-{k}"))
                    .bolus(0., 100. + k as f64, "iv")
                    .observation(0.25 + k as f64 / 4., 2. + k as f64, "cp")
                    .build()
            })
            .collect(),
    );
    let reg = RegionalModel::new(ONE, &data, &errors(1.), Default::default()).unwrap();
    let a = &[(0.25, 0.30), (7., 8.)][..];
    let b = &[(0.5, 0.6), (10., 12.)][..];
    let c = &[(0.1, 0.25), (-1., 1.)][..];
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                reg.enclose_batch(&[a, c, b, a])
                    .into_iter()
                    .map(|r| r.map_err(|e| e.to_string()))
                    .collect::<Vec<_>>()
            })
    };
    let one = run(1);
    let two = run(2);
    assert_eq!(one, two);
    assert_eq!(two[0].as_ref().unwrap().patients.len(), 7);
    assert!(two[1].as_ref().unwrap_err().contains("patient 0"));
    assert!(!format!("{two:?}").contains("private-id-"));
    assert_eq!(two[2].as_ref().unwrap(), &reg.enclose(b).unwrap());
    assert_eq!(two[0], two[3]);
}

#[test]
fn positive_products_at_output_can_use_direct_intervals() {
    let source = r#"
name = positive_readout
kind = ode
params = a, b
states = dummy
outputs = cp
dx(dummy) = 0
out(cp) = ln(a*b)
"#;
    let s = Subject::builder("p").observation(1., 1., "cp").build();
    let m = RegionalModel::new(
        source,
        &Data::new(vec![s]),
        &errors(0.5),
        Integration::default(),
    )
    .unwrap();
    let p = m.enclose(&[(0.1, 2.), (0.1, 2.)]).unwrap();
    for a in [0.1_f64, 0.9, 2.] {
        for b in [0.1, 1.5, 2.] {
            covers(
                &p.patients[0],
                &[(a - 1.05) / 0.95, (b - 1.05) / 0.95],
                normal(1., (a * b).ln(), 0.5),
            );
        }
    }
    assert!(m.enclose(&[(-0.2, 1.), (0.1, 2.)]).is_err());
}

#[test]
fn infusion_calendar_rejects_lost_duration_or_underflow_before_fitting() {
    let src = r#"
name = clock
kind = ode
params = scale
states = a
outputs = cp
dx(a) = infusion(iv)
out(cp) = a * scale
"#;
    let build = |at: f64, amount, duration| {
        let s = Subject::builder("private-id-7")
            .infusion(at, amount, "iv", duration)
            .observation(at + 3., 1.5, "cp")
            .build();
        RegionalModel::new(src, &Data::new(vec![s]), &errors(1.), Default::default())
    };
    let t = 2_f64.powi(52);
    assert_eq!(t + 1.5 - t, 2.);
    let bad = build(t, 1.5, 1.5).err().unwrap().to_string();
    assert!(bad.contains("patient 0") && bad.contains("infusion duration"));
    assert!(!bad.contains("private-id"));
    // A subnormal nonzero rate rounds 1.5 units of least precision to 2.
    let tiny = build(0., f64::from_bits(3), 2.).err().unwrap().to_string();
    assert!(tiny.contains("infusion amount"));
    // A large origin can also be perfectly valid. Harmless binary64
    // rounding of the end of a nominal decimal dose is permitted.
    assert!(build(t, 2., 2.).is_ok());
    assert!(build(0.1, 1.5, 0.2).is_ok());
    let result = build(0., 1.5, 1.5).unwrap().at(&[1.]).unwrap();
    covers(&result.patients[0], &[0.], normal(1.5, 1.5, 1.));
}
