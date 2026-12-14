//! Independent tests of order-based bounds on omitted trajectories.
#![cfg(feature = "regions")]
#[path = "ode_projection_order/cascade.rs"]
mod cascade;
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(source: &str, patients: Vec<Subject>) -> RegionalModel {
    let mut errors = Errors::new();
    for label in ["keep", "measure"] {
        errors = errors
            .add(
                label,
                Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    RegionalModel::new(source, &Data::new(patients), &errors, Default::default()).unwrap()
}

const INDIRECT: &str = r#"
name = turnover
kind = ode
params = enter, flux, size, equil, threshold, degree, restore, baseline
covariates = mass
states = source, pool, drive, index
outputs = keep, measure
vol = size * mass / 10.0
removal = flux * pow(mass / 10.0, 0.75)
effect = pow(max(drive, 0.0) / threshold, degree)
init(index) = baseline
dx(source) = bolus(load) - enter * source
dx(pool) = enter * source - removal * pool / vol
dx(drive) = equil * (pool / vol - drive)
dx(index) = restore * (baseline / (1.0 + effect) - index)
out(keep) = pool / vol
out(measure) = index
"#;
const BOX: [(f64, f64); 8] = [
    (0.05, 2.),
    (0.1, 1.),
    (1., 6.),
    (0.02, 0.7),
    (0.1, 3.),
    (0.6, 2.4),
    (0.01, 0.4),
    (5., 20.),
];
fn irregular() -> Subject {
    Subject::builder("p")
        .bolus(0., 2., "load")
        .covariate("mass", 0., 12.)
        .observation(0., 12., "measure")
        .observation(0.5, 4., "measure")
        .observation(1., 1., "keep")
        .observation(1.25, 10., "measure")
        .observation(2., 2., "measure")
        .observation(3., 7., "measure")
        .build()
}

#[test]
fn zero_start_variable_power_remains_a_provable_trajectory() {
    let m = model(INDIRECT, vec![irregular()]);
    let pure = m.ode_projection(&[0]).unwrap();
    let p = m.ode_ordered_projection(&[0], &BOX).unwrap();
    assert_eq!(p.parameters, [0, 1, 2]);
    assert_eq!(p.omitted, pure.omitted);
    assert!(p.order_gain[0] > 8., "{:?}", p.order_gain);
    assert!(p.lift(0.).unwrap() < pure.lift(0.).unwrap() - 8.);
    // The true omitted cost must dominate the order lower bound, even
    // with an exponent below one at the initially zero input.
    for site in [
        [0.35, 0.4, 2., 0.3, 1., 0.75, 0.3, 12.],
        [1., 0.3, 3., 0.4, 1.2, 1.5, 0.2, 15.],
    ] {
        let y = m.ode_values(&site).unwrap().0[0];
        let keep = p.model.ode_values(&site[..3]).unwrap().0[0];
        assert!(y.upper() < (keep + p.omitted[0] - I::point(p.order_gain[0])).lower());
    }
    assert!(m.ode_ordered_projection(&[0], &BOX[..7]).is_err());
    let mut invalid = BOX;
    invalid[1] = (2., 1.);
    assert!(m.ode_ordered_projection(&[0], &invalid).is_err());
}

const SIMPLE: &str = r#"
name = simple
kind = ode
params = a, k, start
states = source, response
outputs = keep, measure
init(response) = start
dx(source) = bolus(load) - a * source
dx(response) = k * (start / (1.0 + source) - response)
out(keep) = source
out(measure) = response
"#;
const LIMITS: [(f64, f64); 3] = [(0.1, 2.), (0.1, 1.), (1., 12.)];
fn conflict() -> Subject {
    Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(10., 4., "measure")
        .observation(20., 8., "measure")
        .observation(30., 2., "measure")
        .observation(40., 9., "measure")
        .build()
}

#[test]
fn every_observed_turn_including_boundaries_is_required() {
    let a = conflict();
    let b = Subject::builder("q")
        .bolus(0., 2., "load")
        .observation(0., 9., "measure")
        .observation(10., 4., "measure")
        .observation(20., 2., "measure")
        .build();
    let c = Subject::builder("r")
        .bolus(0., 2., "load")
        .observation(10., 1., "measure")
        .observation(20., 4., "measure")
        .observation(30., 8., "measure")
        .build();
    // A clipped monotone input admits the single-turn relaxation alone.
    let clipped = SIMPLE.replace("1.0 + source", "1.0 + min(source, 1.0)");
    let m = model(&clipped, vec![a, b, c]);
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    // Of 10,4,8,2,9 the nearest trough sequence is 10,6,6,2,9.
    // The other two permit an extremum after or before the observations.
    let g = p.order_gain;
    assert!(3.999999 < g[0] && g[0] <= 4., "{g:?}");
    assert_eq!(g[1..], [0., 0.]);
}

#[test]
fn weights_ties_recovery_and_both_tails() {
    let a = Subject::builder("a")
        .bolus(1., 2., "load")
        .observation(0., 4., "measure")
        .observation_with_error(
            1.,
            8.,
            "measure",
            ErrorPoly::new(2., 0., 0., 0.),
            Censor::None,
        )
        .censored_observation(1., -500., "measure", Censor::BLOQ)
        .censored_observation(1., 500., "measure", Censor::ALOQ)
        .build();
    let b = Subject::builder("b")
        .bolus(0., 2., "load")
        .observation(0., 6., "measure")
        .observation(100., 1., "measure")
        .observation(100.01, 5., "measure")
        .build();
    let c = Subject::builder("c")
        .bolus(0., 2., "load")
        .observation(100., 1., "measure")
        .observation(100.01, 5., "measure")
        .build();
    let m = model(SIMPLE, vec![a, b, c]);
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    // The two pre-dose predictions must agree. Their weighted mean is 4.8.
    assert!(
        p.order_gain[0] > 1.59999 && p.order_gain[0] <= 1.6,
        "{:?}",
        p.order_gain
    );
    // A single trough alone would allow an arbitrarily fast recovery.
    assert!(
        p.order_gain[1] > 3.5 && p.order_gain[2] > 3.5,
        "{:?}",
        p.order_gain
    );
    assert!(p.order_gain[1] >= p.order_gain[2]);
}

fn fallback(m: &RegionalModel, b: &[(f64, f64)]) {
    let p = m.ode_ordered_projection(&[0], b).unwrap();
    let pure = m.ode_projection(&[0]).unwrap();
    assert!(p.order_gain.iter().all(|&x| x == 0.), "{:?}", p.order_gain);
    assert_eq!(p.lift(-1.).unwrap(), pure.lift(-1.).unwrap());
}

#[test]
fn feedback_unequal_baselines_and_unproved_signs_never_supply_a_bound() {
    for source in [
        SIMPLE.replace("- a * source", "- a * source + response"),
        SIMPLE.replace("1.0 + source", "1.0 + source * time"),
        SIMPLE.replace("1.0 + source", "1.0 + sin(source)"),
        SIMPLE.replace("1.0 + source", "1.0 + response"),
        SIMPLE.replace("bolus(load)", "-1.0 * bolus(load)"),
        SIMPLE.replace("out(measure) = response", "out(measure) = -response"),
        SIMPLE.replace("dx(source)", "lag(load) = a\ndx(source)"),
    ] {
        fallback(&model(&source, vec![conflict()]), &LIMITS);
    }
    let source = SIMPLE
        .replace("params = a, k, start", "params = a, k, start, different")
        .replace("init(response) = start", "init(response) = different");
    let mut b = LIMITS.to_vec();
    b.push(LIMITS[2]);
    fallback(&model(&source, vec![conflict()]), &b);
    let m = model(INDIRECT, vec![irregular()]);
    for i in 0..BOX.len() {
        let mut b = BOX;
        b[i].0 = -0.1;
        fallback(&m, &b);
    }
}

#[test]
fn repeated_doses_drips_resets_and_changing_covariates_fail_closed_per_patient() {
    let mut twice = conflict();
    twice.occasions_mut()[0].add_bolus(12., 2., "load");
    let reset = Subject::builder("c")
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(1., 1., "measure")
        .reset()
        .observation(0., 3., "measure")
        .build();
    let m = model(SIMPLE, vec![conflict(), twice, reset]);
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    assert!(p.order_gain[0] > 3.99);
    assert_eq!(p.order_gain[1..], [0., 0.]);

    let s = INDIRECT.replace("dx(pool) = ", "dx(pool) = infusion(drip) + ");
    let mut drip = irregular();
    drip.occasions_mut()[0].add_infusion(1., 2., "drip", 0.5);
    fallback(&model(&s, vec![drip]), &BOX);
    let changing = Subject::builder("d")
        .covariate("mass", 0., 12.)
        .covariate("mass", 1., 7.)
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(1., 1., "measure")
        .observation(2., 11., "measure")
        .build();
    fallback(&model(INDIRECT, vec![changing]), &BOX);
}

#[test]
fn positive_scaled_readout_of_a_peak_has_the_opposite_order() {
    let src = SIMPLE
        .replace("init(response) = start", "init(response) = 0.0")
        .replace(
            "k * (start / (1.0 + source) - response)",
            "a * source - k * response",
        )
        .replace("out(measure) = response", "out(measure) = response / start");
    let patient = Subject::builder("a")
        .bolus(0., 2., "load")
        .observation(0., 0., "measure")
        .observation(10., 6., "measure")
        .observation(20., 2., "measure")
        .observation(30., 6., "measure")
        .observation(40., 1., "measure")
        .build();
    let m = model(&src, vec![patient]);
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    assert!(
        3.99999 < p.order_gain[0] && p.order_gain[0] <= 4.,
        "{:?}",
        p.order_gain
    );
    let no_omissions = m.ode_ordered_projection(&[1, 0], &LIMITS).unwrap();
    assert_eq!(no_omissions.order_gain, [0.]);
    assert_eq!(no_omissions.lift(1.).unwrap(), 1.);
}

#[test]
fn dense_schedules_retain_late_readings_in_independent_blocks() {
    let mut p = Subject::builder("p").bolus(0., 2., "load");
    for j in 0..64 {
        p = p.observation(j as f64, 10., "measure");
    }
    let m = model(SIMPLE, vec![p.observation(64., 20., "measure").build()]);
    // The first block alone permits a flat sequence. The last observation
    // exceeds even the largest possible baseline by eight standard deviations.
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    assert!(
        31.9999 < p.order_gain[0] && p.order_gain[0] <= 32.,
        "{:?}",
        p.order_gain
    );
}

#[test]
fn the_omitted_domain_and_the_retained_cover_must_both_match() {
    let m = model(INDIRECT, vec![irregular()]);
    let p = m.ode_ordered_projection(&[0], &BOX).unwrap();
    assert_eq!(p.source_domain(), Some(BOX.as_slice()));
    assert_eq!(p.lift(0.).unwrap(), p.lift_on(&BOX, &BOX[..3], 0.).unwrap());
    let mut wider = BOX;
    wider[7].1 = 40.;
    assert!(p.lift_on(&wider, &BOX[..3], 0.).is_err());
    let mut short = BOX;
    short[0].0 = 0.1;
    assert!(p.lift_on(&BOX, &short[..3], 0.).is_err());
    assert!(p.lift_on(&short, &BOX[..3], 0.).is_ok());
    let any = m.ode_projection(&[0]).unwrap();
    assert!(any.source_domain().is_none());
    assert!(any.lift_on(&wider, &BOX[..3], 0.).is_ok());
}

#[test]
fn inverse_turn_is_in_the_unobserved_drive() {
    // At k=log(2) the monotone observations would imply the sequence of
    // filter input means 2,5,1,2. That has a forbidden interior peak.
    let p = Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(1., 6., "measure")
        .observation(2., 5.5, "measure")
        .observation(3., 3.25, "measure")
        .observation(4., 2.625, "measure")
        .build();
    let m = model(SIMPLE, vec![p]);
    let k = std::f64::consts::LN_2;
    let domain = [(0.1, 2.), (k, k), (1., 12.)];
    let gains = m.ode_filter_costs(&[0], &domain, 8).unwrap();
    // In particular Z2<=Z1 or Z2<=Z3, with normals (1,-3,2) and
    // (-1,3,-2) of squared length 14. The distance cost is >= 9/28.
    assert!(gains[0] > 0.31, "{gains:?}");
    assert!(m.ode_filter_costs(&[0], &domain, 0).is_err());
    assert!(m.ode_filter_costs(&[0, 0], &domain, 1).is_err());
    assert!(m.ode_filter_costs(&[2], &domain, 1).is_err());
    assert_eq!(m.ode_filter_costs(&[0, 1], &domain, 1).unwrap(), [0.]);
}

#[test]
fn inverse_dual_covers_direct_solutions_and_variable_powers() {
    let times = [0., 0.25, 1.5, 2., 5., 8., 12.];
    let observed = [7., 1., 6., 3., 5., 4., 8.];
    for dose in [0.1_f64, 1., 8.] {
        let mut p = Subject::builder("p").bolus(0., dose, "load");
        for (&t, &y) in times.iter().zip(&observed) {
            p = p.observation(t, y, "measure");
        }
        let m = model(SIMPLE, vec![p.build()]);
        // With identical source and filter rates, solve the equation by
        // multiplying through by exp(k*t). No interval solver is invoked.
        for j in 1..=16 {
            let k = j as f64 / 16.0;
            let rate = [(k * 0.9, k * 1.1), (k * 0.65, k * 1.4), (4., 10.)];
            for count in [1, 9] {
                let v = m.ode_filter_costs(&[0], &rate, count).unwrap()[0];
                assert!(v.is_finite() && v >= 0.);
                for b in [4., 7., 10.] {
                    let truth = times
                        .iter()
                        .zip(&observed)
                        .map(|(&t, &y)| {
                            let e = (k * t).exp();
                            let x = b * (1. - dose / e * ((e + dose) / (1. + dose)).ln());
                            (x - y).powi(2) * 0.5
                        })
                        .sum::<f64>();
                    assert!(v <= truth + 1e-12, "{v} > {truth}");
                }
            }
        }
    }
    let m = model(INDIRECT, vec![irregular()]);
    let p = m.ode_projection(&[0]).unwrap();
    let cost = m.ode_filter_costs(&[0], &BOX, 12).unwrap()[0];
    assert!(cost > 15.);
    let mut interior = BOX;
    interior[6] = (0.2, 0.3);
    let sharp = m.ode_filter_costs(&[0], &interior, 12).unwrap()[0];
    assert!(sharp > 20.);
    for site in [
        [0.35, 0.4, 2., 0.3, 1., 0.75, 0.3, 12.],
        [1., 0.3, 3., 0.4, 1.2, 1.5, 0.2, 15.],
    ] {
        let y = m.ode_values(&site).unwrap().0[0];
        let keep = p.model.ode_values(&site[..3]).unwrap().0[0];
        assert!(y.upper() < (keep + p.omitted[0] - I::point(cost.max(sharp))).lower());
    }
}
