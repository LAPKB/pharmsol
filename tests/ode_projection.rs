//! Independent tests of closed-output relaxation and unaltered calendars.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::TAU;

fn fixed(sd: f64) -> Error {
    Error::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.)
}
fn model(source: &str, patients: Vec<Subject>) -> RegionalModel {
    let mut errors = Errors::new()
        .add("read", fixed(1.))
        .unwrap()
        .add("other", fixed(2.))
        .unwrap();
    if source.contains("out(aux)") {
        errors = errors.add("aux", Error::None).unwrap();
    }
    RegionalModel::new(source, &Data::new(patients), &errors, Default::default()).unwrap()
}
fn close(x: I, y: f64) {
    assert!(
        x.contains(y) || (x.midpoint() - y).abs() < 2e-12,
        "{x:?} versus {y}"
    );
    assert!(x.upper() - x.lower() < 1e-8, "{x:?}");
}

const CASCADE: &str = r#"
name = separated
kind = ode
params = drain, transfer, loss, absorbed, exponent
covariates = size
states = tail, store, observed
outputs = other, read, aux
factor = pow(size / 5.0, 0.75)
dx(tail) = pow(max(observed, 0.0), exponent) - drain * tail
dx(store) = absorbed * bolus(load) - transfer * store
dx(observed) = transfer * store - loss * factor * observed
out(other) = tail
out(read) = observed / size
out(aux) = drain
"#;

#[test]
fn indirect_nonlinear_state_drops_out_and_the_remapped_affine_solver_works() {
    let p = Subject::builder("p")
        .covariate("size", 0., 5.)
        .bolus(0., 8., "load")
        .observation(1., 2., "other")
        .observation(1., 0., "read")
        .observation(1., 2., "aux")
        .build();
    let m = model(CASCADE, vec![p]);
    assert_eq!(m.ode_output_names(), ["other", "read", "aux"]);
    let mut limited = m.ode_projections().unwrap();
    assert_eq!(limited.len(), 1);
    let proj = limited.pop().unwrap();
    assert_eq!(proj.outputs, [1]);
    assert_eq!(proj.parameters, [1, 2, 3]);
    assert_eq!(proj.states, [1, 2]);
    assert_eq!(proj.model.parameters(), ["transfer", "loss", "absorbed"]);
    assert_eq!(proj.model.ode_output_names(), ["read"]);
    assert_eq!(proj.retained, [1]);
    let pred = 8. * 0.5 * 0.25 * (-0.25_f64).exp() / 5.;
    let score = -0.5 * (TAU.ln() + pred * pred);
    close(
        proj.model.ode_values(&[0.25, 0.25, 0.5]).unwrap().0[0],
        score,
    );
    let band = proj
        .model
        .ode_screen(&[(0.2, 0.3), (0.1, 0.4), (0.4, 0.7)])
        .unwrap()
        .unwrap();
    assert!(band[0].contains(score));
    close(proj.omitted[0], -0.5 * TAU.ln() - 2_f64.ln());
    let both = m.ode_projection(&[2, 1]).unwrap();
    assert_eq!(both.outputs, [1, 2]);
    assert_eq!(both.parameters, [0, 1, 2, 3]);
    let again = both.model.ode_projection_named(&["read"]).unwrap();
    assert_eq!(again.parameters, [1, 2, 3]);
    assert_eq!(again.retained, [1]);
    assert_eq!(again.omitted, [I::ZERO]);
    assert!(m.ode_projection_named(&["1"]).is_err());
    assert!(m.ode_projection_named(&["READ"]).is_err());
    assert!(m.ode_projection_named(&["read", "read"]).is_err());
    assert!(m.ode_projection(&[3]).is_err());
}

const FEEDBACK: &str = r#"
name = feedback
kind = ode
params = start, exchange, loss, offset
states = a, b
outputs = read, other
init(b) = start
dx(a) = b - loss * a
dx(b) = exchange * a - b
out(read) = a
out(other) = b + offset
"#;

#[test]
fn feedback_and_initial_conditions_are_in_the_closure() {
    let p = Subject::builder("p")
        .observation(0., 0., "other")
        .observation(1., 0., "read")
        .build();
    let m = model(FEEDBACK, vec![p]);
    let p = m.ode_projection(&[0]).unwrap();
    assert_eq!(p.states, [0, 1]);
    assert_eq!(p.parameters, [0, 1, 2]);
    let a = (1. - (-2_f64).exp()) * 0.5;
    close(
        p.model.ode_values(&[1., 1., 1.]).unwrap().0[0],
        -0.5 * (TAU.ln() + a * a),
    );
    let identity = m.ode_projection(&[0, 1]).unwrap();
    assert_eq!(identity.omitted, [I::ZERO]);
    let x = [1., 1., 1., 0.1];
    assert_eq!(
        identity.model.ode_values(&x).unwrap().0,
        m.ode_values(&x).unwrap().0
    );
}

const CALENDAR: &str = r#"
name = calendar
kind = ode
params = random, gain, start
covariates = driver
states = spectator, primary
outputs = other, read
init(primary) = start
dx(spectator) = random * bolus(unused)
dx(primary) = infusion(drip) + gain * driver
out(other) = spectator
out(read) = primary
"#;

#[test]
fn omitted_rows_preserve_origin_occasions_overlapping_infusions_and_covariates() {
    let a = Subject::builder("a")
        .covariate("driver", 0., 1.)
        .covariate("driver", 1., 3.)
        .covariate("driver", 3., 2.)
        .observation(0., 0., "other")
        .bolus(0.5, 2., "unused")
        .infusion(1., 2., "drip", 2.)
        .infusion(2., 3., "drip", 2.)
        .observation(2.5, 3., "read")
        .observation(3., 4., "read")
        .reset()
        .covariate("driver", 0., 4.)
        .missing_observation(0., "other")
        .observation(1., 3., "read")
        .build();
    let b = Subject::builder("b")
        .covariate("driver", 0., 1.)
        .observation(0., 0., "other")
        .build();
    let m = model(CALENDAR, vec![a, b]);
    let p = m.ode_projection_named(&["read"]).unwrap();
    assert_eq!(p.model.subject_count(), 2);
    assert_eq!(p.retained, [3, 0]);
    assert_eq!(p.states, [1]);
    assert_eq!(p.parameters, [1, 2]);
    let logs = p.model.ode_values(&[0.25, 0.5]).unwrap().0;
    // Integral of the piecewise-linear driver is 5.9375 at 2.5, 7 at 3.
    let r = [
        3. - (0.5 + 2.25 + 0.25 * 5.9375),
        4. - (0.5 + 3.5 + 0.25 * 7.),
        3. - (0.5 + 0.25 * 4.),
    ];
    close(
        logs[0],
        -0.5 * (3. * TAU.ln() + r.iter().map(|z| z * z).sum::<f64>()),
    );
    assert_eq!(logs[1], I::ZERO);
    let full = m.ode_values(&[0.3, 0.25, 0.5]).unwrap().0;
    for i in 0..2 {
        assert!((full[i] - logs[i] - p.omitted[i]).contains(0.));
    }
}

const STATIC: &str = r#"
name = static_projection
kind = ode
params = level, alternate
states = w
outputs = read, other
init(w) = level
dx(w) = 0.0
out(read) = w
out(other) = alternate
"#;

#[test]
fn positive_and_negative_log_peaks_both_censor_tails_missing_and_mixture() {
    let a = Subject::builder("p")
        .observation_with_error(
            0.,
            2.,
            "other",
            ErrorPoly::new(0.05, 0.025, 0., 0.),
            Censor::None,
        )
        .observation(0., 1., "read")
        .censored_observation(1., 1., "read", Censor::BLOQ)
        .censored_observation(2., 1., "read", Censor::ALOQ)
        .missing_observation(2., "other")
        .build();
    let b = Subject::builder("q")
        .observation(0., 2., "other")
        .censored_observation(1., 2., "other", Censor::ALOQ)
        .censored_observation(2., 2., "other", Censor::BLOQ)
        .build();
    let m = model(STATIC, vec![a, b]);
    let read = m.ode_projection_named(&["read"]).unwrap();
    let other = m.ode_projection_named(&["other"]).unwrap();
    let peaks = m.ode_projection(&[]).unwrap();
    let norm = 0.5 * TAU.ln();
    close(read.omitted[0], -norm - 0.1_f64.ln());
    close(read.omitted[1], -norm - 2_f64.ln());
    assert_eq!(read.retained, [3, 0]);
    assert!(other.states.is_empty());
    assert_eq!(other.parameters, [1]);
    let a = read.model.ode_values(&[1.]).unwrap().0;
    let b = other.model.ode_values(&[2.]).unwrap().0;
    close(a[0], -norm - 2. * 2_f64.ln());
    close(b[0], -norm - 0.1_f64.ln());
    close(b[1], -norm - 3. * 2_f64.ln());
    assert_eq!(peaks.model.ode_values(&[]).unwrap().0, vec![I::ZERO; 2]);
    assert!(peaks.lift(f64::INFINITY).is_err());
    assert!(peaks.lift(f64::NAN).is_err());
    let mixture = |m: &RegionalModel, x: &[f64], y: &[f64]| {
        let l = m.ode_values(x).unwrap().0;
        let r = m.ode_values(y).unwrap().0;
        l.iter().zip(r).fold(I::ZERO, |s, (&a, b)| {
            s + (I::point(0.25) * a.exp() + I::point(0.75) * b.exp()).ln()
        })
    };
    let full = mixture(&m, &[1., 2.], &[2., 2.25]);
    let projected = mixture(&read.model, &[1.], &[2.]);
    let upper = read.lift(projected.upper()).unwrap();
    assert!(full.upper() < upper && upper < peaks.lift(0.).unwrap());
}

const MOVING: &str = r#"
name = dynamic_calendar
kind = ode
params = nuisance, lagtime, fraction, gain
states = primary, spectator
outputs = other, read
lag(load) = lagtime
dx(primary) = fraction * bolus(load) + gain
dx(spectator) = nuisance
out(read) = primary
out(other) = spectator
"#;
#[test]
fn moving_lag_preserves_a_discarded_first_sample_ties_and_availability() {
    let p = Subject::builder("p")
        .observation(0., 0., "other")
        .bolus(0.25, 4., "load")
        .observation(1., 0., "read")
        .observation(2., 0., "read")
        .build();
    let m = model(MOVING, vec![p]);
    let reduced = m.ode_projection_named(&["read"]).unwrap();
    assert_eq!(reduced.parameters, [1, 2, 3]);
    for (lag, first) in [(0.5, 3.), (0.75, 1.), (1., 1.)] {
        let p = reduced.model.ode_values(&[lag, 0.5, 1.]).unwrap().0[0];
        let f = m.ode_values(&[0.6, lag, 0.5, 1.]).unwrap().0[0];
        close(p, -TAU.ln() - 0.5 * (first * first + 16.));
        assert!((f - p - reduced.omitted[0]).contains(0.));
    }
}

#[test]
fn discarded_moving_label_and_invalid_assay_cannot_escape_validation() {
    for o in ["other", "not_declared"] {
        let p = Subject::builder("p")
            .observation_with_error(0., 1., o, ErrorPoly::new(0., 0., 0., 0.), Censor::None)
            .observation(1., 0., "read")
            .build();
        let m = model(MOVING, vec![p]);
        assert!(m.ode_projection(&[1]).is_err());
        assert!(m.ode_projection(&[]).is_err());
    }
}

#[test]
fn guards_both_alternatives_and_a_removable_value_with_a_pole_stay_live() {
    let source = r#"
name = conditional_branch
kind = ode
params = guard, discarded, left, divisor, right
states = one, two
outputs = other, read
init(one) = left
init(two) = right
dx(one) = 0.0
dx(two) = 0.0
out(other) = discarded
out(read) = ifelse(guard > 0.0, one, two) * pow(1.0 / divisor, 0.0)
"#;
    let m = model(
        source,
        vec![Subject::builder("p").observation(0., 0., "read").build()],
    );
    let p = m.ode_projection_named(&["read"]).unwrap();
    assert_eq!(p.parameters, [0, 2, 3, 4]);
    assert_eq!(p.states, [0, 1]);
    assert!(p.model.ode_values(&[1., 2., 0., 3.]).is_err());
    for (guard, mean) in [(1., 2.), (-1., 3.)] {
        let value = p.model.ode_values(&[guard, 2., 1., 3.]).unwrap().0[0];
        close(value, -0.5 * (TAU.ln() + mean * mean));
    }
}

#[test]
fn replay_identity_changes_with_time_order_assay_and_output_selection() {
    let subject = |id: &str, time, size, censor| {
        Subject::builder(id)
            .covariate("size", 0., size)
            .bolus(0., 8., "load")
            .observation(1., 2., "other")
            .censored_observation(time, 1., "read", censor)
            .build()
    };
    let first = || subject("a", 1., 5., Censor::BLOQ);
    let second = || subject("b", 2., 4., Censor::BLOQ);
    let data = || vec![first(), second()];
    let m = model(CASCADE, data());
    let a = m.replay_fingerprint();
    assert_eq!(a, model(CASCADE, data()).replay_fingerprint());
    for subjects in [
        vec![second(), first()],
        vec![subject("a", 1_f64.next_up(), 5., Censor::BLOQ), second()],
        vec![subject("a", 1., 5_f64.next_down(), Censor::BLOQ), second()],
        vec![subject("a", 1., 5., Censor::ALOQ), second()],
    ] {
        assert_ne!(a, model(CASCADE, subjects).replay_fingerprint());
    }
    assert_ne!(
        a,
        model(&format!("{CASCADE}\n"), data()).replay_fingerprint()
    );
    let one = m.ode_projection_named(&["read"]).unwrap().model;
    let both = m.ode_projection_named(&["read", "aux"]).unwrap().model;
    assert_ne!(a, one.replay_fingerprint());
    assert_ne!(one.replay_fingerprint(), both.replay_fingerprint());
    assert_eq!(
        one.replay_fingerprint(),
        m.ode_projection(&[1]).unwrap().model.replay_fingerprint()
    );
    let settings = pharmsol::regions::Integration::default();
    let altered = pharmsol::regions::Integration {
        max_attempts: settings.max_attempts + 1,
        ..settings
    };
    let assay = |sd| {
        Errors::new()
            .add("read", fixed(sd))
            .unwrap()
            .add("other", fixed(2.))
            .unwrap()
            .add("aux", Error::None)
            .unwrap()
    };
    let rebuild =
        |sd, cfg| RegionalModel::new(CASCADE, &Data::new(data()), &assay(sd), cfg).unwrap();
    assert_eq!(a, rebuild(1., settings).replay_fingerprint());
    assert_ne!(a, rebuild(1., altered).replay_fingerprint());
    assert_ne!(a, rebuild(1_f64.next_up(), settings).replay_fingerprint());
}

#[test]
fn ignored_missing_and_nonfinite_observations_have_distinct_replay_ids() {
    // All four changes leave the scored records identical. JSON alone
    // would turn each ignored observation value into a null.
    let mut fingerprints = std::collections::BTreeSet::new();
    for x in [
        None,
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ] {
        let subject = Subject::builder("p")
            .covariate("size", 0., 5.)
            .bolus(0., 8., "load")
            .observation(1., 0., "read");
        let p = match x {
            Some(y) => subject.observation(1., y, "aux"),
            None => subject.missing_observation(1., "aux"),
        }
        .build();
        assert!(fingerprints.insert(model(CASCADE, vec![p]).replay_fingerprint()));
    }
}
