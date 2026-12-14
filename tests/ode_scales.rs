//! Structural homogeneity must hold independently of names, observation
//! values and the apparent symmetry of a particular fitted trajectory.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, OdeScale, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const DELAYED: &str = r#"
name = delayed
kind = ode
params = speed, shift, capacity
covariates = body
states = depot, plasma
outputs = cp
lag(oral) = shift
absorbed = body / 80.0
init(plasma) = body / 40.0
dx(depot) = absorbed * bolus(oral) - speed * depot
dx(plasma) = speed * depot - plasma
out(cp) = plasma / (capacity * body / 80.0)
"#;

const SATURABLE: &str = r#"
name = saturable
kind = ode
params = capacity, speed, threshold
covariates = body
states = pool
outputs = cp
space = capacity * body / 80.0
level = max(pool, 0.0) / space
dx(pool) = infusion(iv) - speed * pow(body / 80.0, 0.75) * level / (threshold + level)
out(cp) = pool / space
"#;

const SINGLE: OdeScale = OdeScale {
    pivot: 2,
    paired: None,
    ratio: false,
};
const PAIR: OdeScale = OdeScale {
    pivot: 0,
    paired: Some(2),
    ratio: false,
};
const DOMAIN: [(f64, f64); 3] = [(0.25, 4.), (0.25, 2.), (1., 8.)];

fn model(source: &str, infusion: bool) -> RegionalModel {
    let subject = Subject::builder("p").covariate("body", 0., 60.);
    let subject = if infusion {
        subject.infusion(0., 8., "iv", 1.)
    } else {
        subject.bolus(0., 8., "oral")
    };
    let data = Data::new(vec![subject.observation(2., 0., "cp").build()]);
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &data, &errors, Default::default()).unwrap()
}

fn compare(m: &RegionalModel, scale: OdeScale, x: [f64; 3]) {
    let mut normalized = scale.forward(&x).unwrap();
    normalized[scale.pivot] = 1.;
    // At the single observation y=0 and SD=1, double the centered
    // log likelihood is the negative squared prediction.
    let norm = (I::point(2.) * I::pi()).ln();
    let squared = |site: &[f64]| -I::point(2.) * m.ode_values(site).unwrap().0[0] - norm;
    let physical = squared(&x);
    let rescaled = squared(&normalized) / I::point(x[scale.pivot]).square();
    assert!(physical.lower() > 0.);
    assert!(
        (physical - rescaled).contains(0.),
        "{physical:?} vs {rescaled:?}"
    );
}

#[test]
fn delayed_bolus_and_covariates_allow_a_single_scale() {
    let m = model(DELAYED, false);
    assert_eq!(m.ode_scales(&DOMAIN).unwrap(), [SINGLE]);
    compare(&m, SINGLE, [0.5, 0.25, 4.]);
    let mut invalid = DOMAIN;
    invalid[2].0 = 0.;
    assert!(m.ode_scales(&invalid).unwrap().is_empty());
    assert!(m.ode_scales(&DOMAIN[..2]).is_err());
}

#[test]
fn compensated_scale_is_proved_on_the_full_nonlinear_field() {
    let m = model(SATURABLE, true);
    assert_eq!(m.ode_scales(&DOMAIN).unwrap(), [PAIR]);
    assert_eq!(PAIR.forward(&[4., 1., 2.]).unwrap(), [0.25, 1., 8.]);
    compare(&m, PAIR, [4., 1., 2.]);
    let changed = SATURABLE.replace("threshold + level", "threshold + level + 0.01");
    assert!(model(&changed, true)
        .ode_scales(&DOMAIN)
        .unwrap()
        .is_empty());
}

#[test]
fn each_stage_and_even_an_unscored_output_can_break_the_identity() {
    for changed in [
        DELAYED.replace("= shift", "= shift + capacity"),
        DELAYED.replace("= body / 80.0", "= body / capacity"),
        DELAYED.replace("= body / 40.0", "= body / capacity"),
        DELAYED.replace("- plasma", "- capacity * plasma"),
        DELAYED.replace("= plasma /", "= 0.5 + plasma /"),
        DELAYED.replace("= plasma /", "= ifelse(body > 0.0, plasma, 0.0) /"),
        DELAYED.replace("outputs = cp", "outputs = cp, aux") + "out(aux) = plasma\n",
    ] {
        assert!(
            model(&changed, false)
                .ode_scales(&DOMAIN)
                .unwrap()
                .is_empty(),
            "{changed}"
        );
    }
}

#[test]
fn only_ode_programs_can_supply_ode_scales() {
    let source = r#"
name = analytic
kind = analytical
params = ke, capacity
states = central
outputs = cp
bolus(oral) -> central
structure = one_compartment
out(cp) = central / capacity
"#;
    assert!(model(source, false)
        .ode_scales(&DOMAIN[..2])
        .unwrap()
        .is_empty());
}

#[test]
fn transformed_box_contains_all_corners_and_outward_singletons() {
    let domain = [(3., 9.), (-2., 4.), (0.125, 3.25)];
    let image = PAIR.transform(&domain).unwrap();
    assert_eq!(image[1], domain[1]);
    for v in [3., 9.] {
        for k in [0.125, 3.25] {
            let y = PAIR.forward(&[v, 0., k]).unwrap();
            for (&z, &(a, b)) in y.iter().zip(&image) {
                assert!(a <= z && z <= b);
            }
        }
    }
    let point = PAIR.transform(&[(3., 3.), (0., 0.), (2., 2.)]).unwrap();
    assert!(point[0].0 < 1. / 3. && 1. / 3. < point[0].1);
    assert!(point[2].0 <= 6. && 6. <= point[2].1);
}

#[test]
fn malformed_maps_and_unrepresentable_coordinates_fail_closed() {
    for map in [
        OdeScale {
            pivot: 3,
            paired: None,
            ratio: false,
        },
        OdeScale {
            pivot: 1,
            paired: Some(1),
            ratio: false,
        },
        OdeScale {
            pivot: 0,
            paired: Some(usize::MAX),
            ratio: false,
        },
    ] {
        assert!(map.transform(&DOMAIN).is_err());
        assert!(map.forward(&[1., 1., 1.]).is_err());
    }
    for x in [
        [0., 1., 2.],
        [-1., 1., 2.],
        [f64::INFINITY, 1., 2.],
        [1., f64::NAN, 1.],
        [1., 1., 0.],
        [f64::from_bits(1), 1., 2.],
        [f64::MAX, 1., 2.],
        [f64::MIN_POSITIVE, 1., f64::MIN_POSITIVE],
    ] {
        assert!(PAIR.transform(&x.map(|a| (a, a))).is_err(), "{x:?}");
        assert!(PAIR.forward(&x).is_err(), "{x:?}");
    }
}

#[test]
fn same_normalized_patch_handles_both_tails_of_the_output_scale() {
    for (m, scale, x) in [
        (model(DELAYED, false), SINGLE, [0.5, 0.25, 4.]),
        (model(SATURABLE, true), PAIR, [4., 1., 2.]),
    ] {
        let c = scale.forward(&x).unwrap();
        let mut cell = c
            .iter()
            .map(|&a| (a * 0.99999, a * 1.00001))
            .collect::<Vec<_>>();
        let p = scale.pivot;
        cell[p] = (0.125, 0.5);
        let patch = m.ode_scaled_patch(scale, &cell, &c).unwrap();
        let log = patch.anchor_logs().unwrap()[0];
        let reference = m.ode_values(&x).unwrap().0[0];
        assert!((log - reference).contains(0.));
        for s in [0.125, 0.25, 0.375, 0.5] {
            for factor in [0.999995, 1., 1.000005] {
                let mut pos = c.iter().map(|&v| v * factor).collect::<Vec<_>>();
                pos[p] = s;
                let b = pos.iter().map(|&v| (v, v)).collect::<Vec<_>>();
                let mut site = pos.clone();
                site[p] = 1. / s;
                if let Some(k) = scale.paired {
                    site[k] *= s;
                }
                let actual = m.ode_values(&site).unwrap().0[0];
                let base = patch.scores(&b).unwrap();
                let (recentered, v) = patch.price_scores(&b).unwrap();
                for (u, y) in [
                    (patch.displacement(&b).unwrap(), &base[0]),
                    (v, &recentered[0]),
                ] {
                    let mut r = y.log.value;
                    let mut k = 0;
                    for (i, &a) in u.iter().enumerate() {
                        r = r + y.log.gradient[i] * a;
                        for (j, &b) in u.iter().enumerate().skip(i) {
                            r = r + a
                                * b
                                * y.log.curvature[k]
                                * I::point(if i == j { 1. } else { 2. });
                            k += 1;
                        }
                    }
                    assert!(
                        (r - actual).contains(0.) && (y.bound - actual).contains(0.),
                        "{actual:?} vs {r:?}, {:?}",
                        y.bound
                    );
                }
            }
        }
        let mut norm = cell.clone();
        norm[p] = (1., 1.);
        if let Some(b) = m.ode_bands(&norm).unwrap() {
            let broad = b.logs(I::new(0.125, 0.5)).unwrap();
            assert!((broad[0] - reference).contains(0.));
            let tangent = b.tangent(I::new(0.125, 0.5)).unwrap().unwrap()[0];
            assert!(tangent[0].max(tangent[1]) >= reference.lower());
        }
        assert!(m
            .ode_scaled_patch(if scale == SINGLE { PAIR } else { SINGLE }, &cell, &c)
            .is_err());
    }
}

#[test]
fn proportional_pair_uses_a_ratio_and_checks_the_physical_wedge() {
    let source = DELAYED
        .replace(
            "speed * depot - plasma",
            "speed * depot - speed * plasma / capacity",
        )
        .replace("- speed * depot", "- depot")
        .replace("speed * depot -", "depot -");
    let m = model(&source, false);
    let scale = OdeScale {
        pivot: 2,
        paired: Some(0),
        ratio: true,
    };
    assert!(m.ode_scales(&DOMAIN).unwrap().contains(&scale));
    let physical = [0.5, 0.25, 4.];
    assert_eq!(scale.forward(&physical).unwrap(), [0.125, 0.25, 0.25]);
    compare(&m, scale, physical);
    let chart = scale.transform(&DOMAIN).unwrap();
    for a in [0.25, 0.5, 2., 4.] {
        for b in [1., 2., 4., 8.] {
            let site = [a, 0.25, b];
            let z = scale.forward(&site).unwrap();
            assert!(z
                .iter()
                .zip(&chart)
                .all(|(&x, &(lo, hi))| lo <= x && x <= hi));
            assert_eq!(z[0] / z[2], a);
            let b = z.iter().map(|&x| (x, x)).collect::<Vec<_>>();
            let patch = m.ode_scaled_patch(scale, &b, &z).unwrap();
            assert!(
                (patch.anchor_logs().unwrap()[0] - m.ode_values(&site).unwrap().0[0]).contains(0.)
            );
        }
    }
    let wrong = OdeScale {
        ratio: false,
        ..scale
    };
    assert!(m
        .ode_scaled_patch(wrong, &chart, &[0.125, 0.25, 0.25])
        .is_err());
    let wrong = OdeScale {
        paired: None,
        ..scale
    };
    assert!(wrong.forward(&physical).is_err());
}
