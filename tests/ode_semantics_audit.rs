#![cfg(all(feature = "regions", feature = "dsl"))]
//! Synthetic tests against closed-form trajectories and the native JIT.
use pharmsol::{
    dsl::{compile_module_source_to_runtime, CompiledRuntimeModel},
    prelude::SubjectPredictions,
    regions::{RegionError, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Parameters,
    Subject, SubjectBuilderExt,
};

fn compile(source: &str) -> CompiledRuntimeModel {
    let runtime = compile_module_source_to_runtime(source, None, |_, _| {}).unwrap();
    let CompiledRuntimeModel::Ode(ode) = runtime else {
        panic!("expected ODE")
    };
    CompiledRuntimeModel::Ode(ode.with_tolerances(1e-10, 1e-10))
}

fn replay(
    model: &CompiledRuntimeModel,
    subject: &Subject,
    name: &str,
    value: f64,
) -> SubjectPredictions {
    let parameters = Parameters::with_model(model, [(name, value)]).unwrap();
    model
        .predict(subject, &parameters)
        .unwrap()
        .into_subject()
        .unwrap()
}

const INPUTS: &str = r#"
name = inputs
kind = ode
params = d
states = amount
covariates = wt, shift
outputs = cp, aux
lag(oral) = wt * d
init(amount) = wt + time
dx(amount) = bolus(oral) * (wt / 4.0) + infusion(iv) + wt + shift
out(cp) = amount
out(aux) = amount + 1.0
"#;

fn inputs() -> (Subject, Errors) {
    let mut subject = Subject::builder("p")
        .covariate("wt", 0., 1.)
        .covariate("wt", 1., 2.)
        .covariate("shift", 0., 0.)
        .covariate("shift", 1., 3.)
        .infusion(0., 1., "iv", 1.)
        .infusion(0.5, 2., "iv", 1.)
        .bolus(0.5, 8., "oral")
        .observation_with_error(
            0.5,
            3.125,
            "cp",
            ErrorPoly::new(0.5, 0., 0., 0.),
            Censor::None,
        )
        .missing_observation(0.625, "cp")
        .observation(1., -999., "aux")
        .censored_observation(1., 8.25, "cp", Censor::ALOQ)
        .censored_observation(2., 14.25, "cp", Censor::BLOQ)
        .reset()
        .covariate("wt", 2., 2.)
        .covariate("shift", 2., 0.)
        .observation(2., 4., "cp")
        .observation(3., 7., "cp")
        .build();
    subject.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("shift")
        .unwrap()
        .set_fixed(true);
    let errors = Errors::new()
        .add(
            "cp",
            Error::proportional_fixed(ErrorPoly::new(1., 0.25, 0., 0.), 2.),
        )
        .unwrap()
        .add("aux", Error::None)
        .unwrap();
    (subject, errors)
}

#[test]
fn moving_bolus_covariates_resets_and_observation_errors() {
    let (subject, errors) = inputs();
    let data = Data::new(vec![subject.clone()]);
    let region = RegionalModel::new(INPUTS, &data, &errors, Default::default()).unwrap();
    let native = compile(INPUTS);
    let patch = region.ode_patch(&[(0.125, 0.3125)], &[0.25]).unwrap();
    for d in [0.125, 0.25, 0.3125] {
        let actual = replay(&native, &subject, "d", d);
        // At t=.5, wt=1.5. At delivery, wt=1.5+1.5*d. Availability
        // multiplies the 8-unit bolus by wt/4 at the latter instant.
        let jump = 3. + 3. * d;
        assert_eq!(actual.predictions().len(), 7);
        for p in actual.predictions() {
            let prediction = match (p.occasion(), p.time()) {
                (0, 0.5) => 2.125,
                (0, 0.625) => 1.0 + 0.625 + 0.625_f64.powi(2) / 2. + 0.625 + 0.25,
                (0, 1.) => 4.5 + jump + if p.outeq().as_str() == "aux" { 1. } else { 0. },
                (0, 2.) => 10.5 + jump,
                (1, 2.) => 4.,
                (1, 3.) => 6.,
                _ => panic!("unexpected observation"),
            };
            assert!(
                (p.prediction() - prediction).abs() < 1e-4,
                "{p:?}, expected {prediction}"
            );
        }
        let expected = actual.log_likelihood(&errors).unwrap();
        let score = region.ode_values(&[d]).unwrap().0[0];
        assert!(
            (score.midpoint() - expected).abs() < 1e-4,
            "{d} {score:?}, expected {expected}"
        );
        if d == 0.25 {
            // The first assay overrides SD to 1, the reset observations
            // use SDs 4 and 5.5 based on the observed values. Each
            // censored observation lies exactly at the prediction.
            let exact = -1.5 * std::f64::consts::TAU.ln()
                - 0.5
                - 2. * 2_f64.ln()
                - 4_f64.ln()
                - 5.5_f64.ln()
                - 0.5 / 5.5_f64.powi(2);
            assert!(score.contains(exact), "{score:?} excludes {exact}");
            // At z=0 the derivative of log Phi is sqrt(2/pi), and
            // the coefficient of z² is -1/pi. ALOQ and BLOQ are signed
            // oppositely. The observation-based SDs are unequal.
            let (a, b) = (3.0 / 6.125, -3.0 / 9.125);
            let slope = (2. / std::f64::consts::PI).sqrt() * (a + b);
            let curve = -(a * a + b * b) / std::f64::consts::PI;
            let central = patch.scores(&[(d, d)]).unwrap();
            let log = &central[0].log;
            assert!(log.value.contains(exact), "{log:?} excludes {exact}");
            assert!(log.gradient[0].contains(slope), "{log:?} excludes {slope}");
            assert!(log.curvature[0].contains(curve), "{log:?} excludes {curve}");
        }
        let bound = patch.scores(&[(d, d)]).unwrap()[0].bound;
        assert!(
            bound.contains(score.midpoint()),
            "{d} {bound:?} vs {score:?}"
        );
    }
}

fn one(source: &str, subject: Subject) -> RegionalModel {
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn availability_uses_the_right_piece_at_an_exact_change() {
    // All three delivery times round to 121 in ordinary binary64. The
    // mathematical real clock is just below, exactly on or just above
    // the covariate jump. An AD patch must not cross this discontinuity.
    let src = r#"
name = boundary
kind = ode
params = d
states = x
covariates = bio
lag(oral) = d
dx(x) = bolus(oral) * bio
out(cp) = x
"#;
    let mut subject = Subject::builder("p")
        .covariate("bio", 120., 0.25)
        .covariate("bio", 121., 0.75)
        .bolus(120., 4., "oral")
        .observation(122., 0., "cp")
        .build();
    subject.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("bio")
        .unwrap()
        .set_fixed(true);
    let model = one(src, subject);
    let (a, b) = (1_f64.next_down(), 1_f64.next_up());
    for (d, x) in [(a, 1.), (1., 3.), (b, 3.)] {
        assert_eq!(120. + d, 121.);
        let score = model.ode_values(&[d]).unwrap().0[0];
        let exact = -0.5 * (std::f64::consts::TAU.ln() + x * x);
        assert!(score.contains(exact), "d={d} {score:?} excludes {exact}");
    }
    assert!(model.ode_patch(&[(a, b)], &[1.]).is_err());
    assert!(model.ode_patch(&[(1., 1.)], &[1.]).is_err());
}

#[test]
fn no_ghost_rate_or_lost_rate_after_overlapping_infusion_ends() {
    // At t=1 the gate switches from zero to one. The state should then
    // change only by the rates of infusions that are still running.
    let src = r#"
name = rates
kind = ode
params = scale
states = amount
covariates = gate
dx(amount) = infusion(iv) * (gate * scale)
out(cp) = amount
"#;
    let native = compile(src);
    for (first, second, duration, scale, expected) in
        [(1e16, 2., 2., 1., 1.), (0.1, 0.2, 1.0, 2_f64.powi(55), 0.)]
    {
        let mut subject = Subject::builder("p")
            .covariate("gate", 0., 0.)
            .covariate("gate", 1., 1.)
            .infusion(0., first, "iv", 1.)
            .infusion(0., second, "iv", duration)
            .observation(2., 0., "cp")
            .build();
        subject.occasions_mut()[0]
            .covariates_mut()
            .get_covariate_mut("gate")
            .unwrap()
            .set_fixed(true);
        let actual = replay(&native, &subject, "scale", scale);
        let observed = actual.predictions()[0].prediction();
        let model = one(src, subject);
        let score = model.ode_values(&[scale]).unwrap().0[0];
        let exact = -0.5 * (std::f64::consts::TAU.ln() + expected * expected);
        assert!(
            score.contains(exact),
            "scale={scale} {score:?} excludes {exact}"
        );
        assert!(
            (observed - expected).abs() < 1e-7,
            "scale={scale}, native {observed}, expected {expected}, regional {score:?}"
        );
    }
}

#[test]
fn gaussian_normalization_does_not_require_a_representable_variance() {
    let source =
        "name = large_scale\nkind = ode\nparams = a\nstates = x\ndx(x) = 0.0\nout(cp) = a\n";
    let subject = Subject::builder("p").observation(0., 0., "cp").build();
    let data = Data::new(vec![subject.clone()]);
    let native = compile(source);
    for a in [1.5e-162, 1.0e154] {
        let errors = Errors::new()
            .add(
                "cp",
                Error::proportional_fixed(ErrorPoly::new(a, 0., 0., 0.), 1.),
            )
            .unwrap();
        let regional = RegionalModel::new(source, &data, &errors, Default::default()).unwrap();
        let actual = replay(&native, &subject, "a", a);
        let observed = actual.predictions()[0].log_likelihood(&errors).unwrap();
        let score = regional.ode_values(&[a]).unwrap().0[0];
        let exact = -0.5 * (std::f64::consts::TAU.ln() + 1.) - a.ln();
        assert!(score.contains(exact), "a={a} {score:?} excludes {exact}");
        assert!(
            (observed - exact).abs() < 1e-10,
            "a={a:e}, native {observed}, expected {exact}, regional {score:?}"
        );
    }
}

#[test]
fn dynamic_integer_arithmetic_cannot_wrap_during_jit_replay() {
    // All literals are representable. An integer branch times an
    // integer before conversion to real may still overflow i64.
    let src = r#"
name = types
kind = ode
params = a
states = amount
dx(amount) = 0.0
out(cp) = (ifelse(a > 0.0, 4294967296, 0) * 4294967296) / 1.8446744073709552e19
"#;
    let subject = Subject::builder("p").observation(0., 0., "cp").build();
    let data = Data::new(vec![subject.clone()]);
    let native = compile(src);
    let actual = replay(&native, &subject, "a", 1.);
    assert_eq!(actual.predictions()[0].prediction(), 0.);
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    assert!(matches!(
        RegionalModel::new(src, &data, &errors, Default::default()),
        Err(RegionError::Unsupported(reason)) if reason.contains("dynamic integer")
    ));
    // A real multiplier makes the intermediate product representable.
    // The DSL classifies a literal ending in .0 as an integer too.
    let real = src.replace("* 4294967296)", "* (a * 4294967296))");
    let actual = replay(&compile(&real), &subject, "a", 1.);
    assert_eq!(actual.predictions()[0].prediction(), 1.);
    let small = src
        .replace("4294967296", "2")
        .replace("1.8446744073709552e19", "4");
    for supported in [real, small] {
        let score = one(&supported, subject.clone())
            .ode_values(&[1.])
            .unwrap()
            .0[0];
        assert!(score.contains(-0.5 * (std::f64::consts::TAU.ln() + 1.)));
    }
}

#[test]
fn readouts_see_both_endpoint_rates_and_the_prebolus_state() {
    let source = r#"
model shared_endpoint {
  kind ode
  parameters { p }
  states { x }
  routes {
    oral -> x
    iv -> x
  }
  init { x = p + rate(iv) }
  dynamics { ddt(x) = rate(iv) }
  outputs { cp = x + rate(iv) }
}
"#;
    let subject = Subject::builder("p")
        .infusion(0., 2., "iv", 1.)
        .infusion(1., 3., "iv", 1.)
        .bolus(1., 4., "oral")
        .observation(0., 0., "cp")
        .observation(1., 0., "cp")
        .observation(2., 0., "cp")
        .observation(3., 0., "cp")
        .build();
    let model = one(source, subject.clone());
    let native = compile(source);
    let actual = replay(&native, &subject, "p", 1.);
    let expected = [3., 8., 13., 10.];
    assert_eq!(actual.predictions().len(), expected.len());
    for (p, x) in actual.predictions().iter().zip(expected) {
        assert!((p.prediction() - x).abs() < 1e-5, "{p:?} excludes {x}");
    }
    let score = model.ode_values(&[1.]).unwrap().0[0];
    let exact =
        -0.5 * (4. * std::f64::consts::TAU.ln() + expected.iter().map(|x| x * x).sum::<f64>());
    assert!(score.contains(exact), "{score:?} excludes {exact}");
}

#[test]
fn signed_zero_does_not_change_the_predose_tie() {
    let source = r#"
name = signed
kind = ode
params = d
states = x
lag(oral) = d
dx(x) = bolus(oral)
out(cp) = x
"#;
    let subject = Subject::builder("p")
        .bolus(-0., 4., "oral")
        .observation(0., 0., "cp")
        .build();
    let model = one(source, subject.clone());
    let native = compile(source);
    let actual = replay(&native, &subject, "d", -0.);
    let score = model.ode_values(&[-0.]).unwrap().0[0];
    assert!(score.contains(-0.5 * std::f64::consts::TAU.ln()));
    assert_eq!(actual.predictions()[0].prediction(), 0.);
}

#[test]
fn an_unrepresentable_sum_of_finite_rates_fails_closed() {
    let source = r#"
name = too_many
kind = ode
params = p
states = x
dx(x) = infusion(iv) * p
out(cp) = x
"#;
    let subject = Subject::builder("p")
        .infusion(0., 1e308, "iv", 1.)
        .infusion(0., 1e308, "iv", 1.)
        .observation(2., 0., "cp")
        .build();
    let native = compile(source);
    let params = Parameters::with_model(&native, [("p", 1.)]).unwrap();
    assert!(native.predict(&subject, &params).is_err());
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    assert!(matches!(
        RegionalModel::new(source, &Data::new(vec![subject]), &errors, Default::default()),
        Err(RegionError::Invalid(reason)) if reason.contains("non-finite rate")
    ));
}
