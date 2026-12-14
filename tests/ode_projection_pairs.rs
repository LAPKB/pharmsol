//! Cross-patient lower bounds are constraints at one common site.
#![cfg(feature = "regions")]
#[path = "ode_projection_pairs/group.rs"]
mod group;
#[path = "ode_projection_pairs/inhibition.rs"]
mod inhibition;
#[path = "ode_projection_pairs/translated.rs"]
mod translated;
use pharmsol::{
    regions::RegionalModel, AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data,
    ErrorPoly, Subject, SubjectBuilderExt,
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
fn cost(c: f64, target: f64) {
    assert!(
        c >= 0. && c <= target && target - c < 1e-8,
        "{c} versus {target}"
    );
}

const SIMPLE: &str = r#"
name = turnover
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

fn one(id: &str, t0: f64, t: f64, y: f64) -> Subject {
    Subject::builder(id)
        .bolus(t0, 2., "load")
        .observation(t, y, "measure")
        .build()
}

#[test]
fn the_same_prediction_has_an_exact_two_sample_penalty_and_rows_cannot_be_reused() {
    let a = Subject::builder("p")
        .bolus(1., 2., "load")
        .observation(0., 1., "measure")
        .observation(1., 1., "measure")
        .observation(2., 2., "measure")
        .censored_observation(2., 500., "measure", Censor::ALOQ)
        .build();
    let b = Subject::builder("q")
        .bolus(1., 2., "load")
        .observation_with_error(
            1.,
            5.,
            "measure",
            ErrorPoly::new(2., 0., 0., 0.),
            Censor::None,
        )
        .observation(2., 8., "measure")
        .missing_observation(2., "measure")
        .censored_observation(2., -500., "measure", Censor::BLOQ)
        .build();
    let c = Subject::builder("r")
        .bolus(1., 2., "load")
        .observation(2., 70., "keep")
        .build();
    let m = model(SIMPLE, vec![a, b, c]);
    let v = m.ode_pair_costs(&[0], &LIMITS).unwrap();
    // Two equal baseline residuals in p compete for ONE reading in q.
    // 4²/(2*(1+4)) + 6²/(2*(1+1)); censor tails give no extra penalty.
    cost(v[0][1], 1.6 + 9.);
    assert_eq!(v[0][1], v[1][0]);
    assert_eq!(v[2], vec![0.; 3]);
    assert!((0..3).all(|i| v[i][i] == 0.));
    assert_eq!(
        m.ode_pair_costs(&[1, 0], &LIMITS).unwrap(),
        vec![vec![0.; 3]; 3]
    );
    assert!(m.ode_pair_costs(&[2], &LIMITS).is_err());
    assert!(m.ode_pair_costs(&[0, 0], &LIMITS).is_err());
    assert!(m.ode_pair_costs(&[0], &LIMITS[..2]).is_err());
}

#[test]
fn elapsed_time_is_compared_exactly_including_a_hidden_rounding_remainder() {
    let tiny = f64::EPSILON / 8.;
    assert_eq!(1. - tiny, 1.);
    let m = model(
        SIMPLE,
        vec![
            one("p", 0., 1., 1.),
            one("q", 2., 3., 5.),
            one("r", tiny, 1., 9.),
        ],
    );
    let v = m.ode_pair_costs(&[0], &LIMITS).unwrap();
    cost(v[0][1], 4.);
    assert_eq!(v[2], vec![0.; 3]);
}

const INDIRECT: &str = r#"
name = inhibitor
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
fn custom(id: &str, mass: f64, dose: f64, y: f64) -> Subject {
    Subject::builder(id)
        .bolus(0., dose, "load")
        .covariate("mass", 0., mass)
        .observation(2., y, "measure")
        .build()
}
fn two(dose: f64) -> Vec<Subject> {
    vec![custom("p", 10., 2., 2.), custom("q", 12., dose, 8.)]
}

#[test]
fn varying_clearance_and_independent_dose_rounding_preserve_only_proved_order() {
    let m = model(INDIRECT, two(2.4_f64.next_down()));
    let pair = m.ode_pair_costs(&[0], &BOX).unwrap()[0][1];
    // The second pulse per mass is slightly smaller. A rigorous slack is
    // necessary before an increasing exposure can imply decreasing effect.
    cost(pair, 9.);
    assert!(pair < 9.);
    let mut reversed = two(2.4_f64.next_down());
    reversed.reverse();
    assert_eq!(
        model(INDIRECT, reversed)
            .ode_pair_costs(&[0], &BOX)
            .unwrap()[0][1],
        pair
    );
    let ordinary = m.ode_projection(&[0]).unwrap();
    for point in [
        [0.35, 0.4, 2., 0.3, 1., 0.75, 0.3, 12.],
        [1., 0.3, 3., 0.4, 1.2, 1.5, 0.2, 15.],
    ] {
        let ll = m.ode_values(&point).unwrap().0;
        let true_cost = (ordinary.omitted[0] - ll[0]) + (ordinary.omitted[1] - ll[1]);
        assert!(pair <= true_cost.lower());
    }
    // A very different dose can reverse the order. The larger value
    // must not be ruled out based on the covariate alone.
    let m = model(INDIRECT, two(0.024));
    assert_eq!(m.ode_pair_costs(&[0], &BOX).unwrap()[0][1], 0.);
}

#[test]
fn unproved_common_exponents_and_invalid_chains_keep_zero() {
    for source in [
        INDIRECT.replace(", degree)", ", degree * mass / 10.0)"),
        INDIRECT.replace("- enter * source", "- enter * source + index"),
        INDIRECT.replace("out(measure) = index", "out(measure) = index - drive"),
        INDIRECT.replace("out(measure) = index", "out(measure) = -1.0 * index"),
    ] {
        let m = model(&source, two(2.4));
        assert_eq!(m.ode_pair_costs(&[0], &BOX).unwrap()[0][1], 0.);
    }
    let mut s = two(2.4);
    s[1].occasions_mut()[0].add_bolus(1., 1., "load");
    assert_eq!(
        model(INDIRECT, s).ode_pair_costs(&[0], &BOX).unwrap()[0][1],
        0.
    );
    for i in 0..BOX.len() {
        let mut b = BOX;
        b[i].0 = -0.1;
        assert_eq!(
            model(INDIRECT, two(2.4)).ode_pair_costs(&[0], &b).unwrap()[0][1],
            0.
        );
    }
}

#[test]
fn independently_scaled_boluses_and_loss_rates_match_the_closed_form() {
    let source = r#"
name = first_order_transfer
kind = ode
params = transfer, elimination, volume
covariates = delivered, removal
states = depot, pool
outputs = keep, measure
dx(depot) = delivered * bolus(load) - transfer * depot
dx(pool) = transfer * depot - elimination * removal * pool
out(keep) = depot
out(measure) = pool / volume
"#;
    let concentration = |a: f64, b: f64, v: f64, f: f64, w: f64| {
        let k = b * w;
        let kernel = if a == k {
            2. * (-2. * a).exp()
        } else {
            ((-2. * a).exp() - (-2. * k).exp()) / (k - a)
        };
        20. * f * a * kernel / v
    };
    let cases = [
        (0.25, 1., 1.),
        (0.25, 2., 6.),
        (0.25, 1., concentration(0.5, 0.25, 1., 0.25, 1.)),
        (0.9, 2., concentration(0.5, 0.25, 1., 0.9, 2.)),
    ];
    let subjects = cases
        .iter()
        .enumerate()
        .map(|(i, &(f, w, y))| {
            Subject::builder(format!("s{i}"))
                .bolus(0., 20., "load")
                .covariate("delivered", 0., f)
                .covariate("removal", 0., w)
                .observation(2., y, "measure")
                .build()
        })
        .collect();
    let m = model(source, subjects);
    let pairs = m
        .ode_pair_costs(&[0], &[(0.1, 2.), (0.1, 1.), (1., 2.)])
        .unwrap();
    cost(pairs[0][1], 6.25);
    // The greater input fraction can reverse the order. The latter two
    // observations are simultaneously feasible at the same parameters.
    assert!(pairs[2][3] < 1e-20);
    for a in [0.1, 0.5, 2.] {
        for b in [0.1, 0.25, 1.] {
            for v in [1., 2.] {
                let costs = cases.map(|(f, w, y)| 0.5 * (y - concentration(a, b, v, f, w)).powi(2));
                for i in 0..cases.len() {
                    for j in 0..i {
                        assert!(pairs[i][j] <= costs[i] + costs[j] + 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn unequal_penalties_recover_the_weighted_least_squares_value() {
    let m = model(SIMPLE, vec![one("p", 0., 1., 1.), one("q", 0., 1., 9.)]);
    for w in [0.125, 1., 3., 5., 32.] {
        let bound = m.ode_weighted_pair_costs(&[0], &LIMITS, w).unwrap();
        cost(bound[0][1], 32. * w / (1. + w));
        cost(bound[1][0], 32. * w / (1. + w));
    }
    for w in [-1., 0., f64::NAN, f64::INFINITY] {
        assert!(m.ode_weighted_pair_costs(&[0], &LIMITS, w).is_err());
    }
}
