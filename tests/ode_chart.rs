//! Affine charts and translations must preserve the original *real*
//! trajectory for every point, including in nonrepresentable images.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(moving: bool) -> RegionalModel {
    let source = r#"
name = timewarp
kind = ode
params = k, v, b
states = amount
outputs = cp
dx(amount) = bolus(iv) - k * (1 + b*time) * amount
out(cp) = amount/v
"#;
    let m = if moving {
        source.replace("dx(amount)", "lag(iv) = b\ndx(amount)")
    } else {
        source.to_string()
    };
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(0.5, 0.8, "cp")
        .censored_observation(1.0, 0.5, "cp", Censor::BLOQ)
        .censored_observation(1.5, 0.25, "cp", Censor::ALOQ)
        .build()]);
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        &m,
        &data,
        &errors,
        Integration {
            order: 10,
            remainder_target: 1e-12,
            ..Default::default()
        },
    )
    .unwrap()
}

// Independent power series for the normal CDF. For |x|<=4 the
// ratio of absolute terms after k=60 is less than 1/2.
fn logcdf(x: I) -> I {
    assert!(x.magnitude() <= 4.);
    let mut term = x;
    let mut sum = x;
    for k in 1..=60 {
        term = -term * x.square() / I::point(2. * k as f64);
        sum = sum + term / I::point((2 * k + 1) as f64);
    }
    let tail = I::symmetric(term.magnitude());
    (I::point(0.5) + (sum + tail) / (I::point(2.) * I::pi()).sqrt()).ln()
}

fn closed_form(u: [I; 3]) -> I {
    let [k, v, b] = u;
    let z = |t: f64, y: f64| {
        let p = I::point(t);
        let x = I::point(2.) * (-k * p * (I::ONE + I::point(0.5) * b * p)).exp();
        (I::point(y) - x / v) * I::point(4.)
    };
    -I::point(0.5) * (z(0.5, 0.8).square() + (I::point(2.) * I::pi()).ln()) - I::point(0.25).ln()
        + logcdf(z(1., 0.5))
        + logcdf(-z(1.5, 0.25))
}

#[test]
fn tilted_taylor_coefficients_and_translated_readings_cover_real_affine_images() {
    let m = model(false);
    let origin = [0.6, 1.4, 0.24];
    let map = [
        vec![0.13, -0.21, 0.07],
        vec![0.09, 0.25, 0.],
        vec![0., 0., 0.2],
    ];
    let cell = [(-0.2, 0.3); 3];
    let anchor = [0.031, 0.2, -0.055];
    let patch = m.ode_chart_patch(&cell, &anchor, &origin, &map).unwrap();
    assert!(patch.slope_metric(&[1.]).is_some());
    assert!(patch.slope_metric(&[-1.]).is_none());
    for code in 0..27 {
        let x =
            std::array::from_fn::<_, 3, _>(|j| [-0.2, 0.05, 0.3][code / 3usize.pow(j as u32) % 3]);
        let site = std::array::from_fn(|i| {
            map[i]
                .iter()
                .zip(x)
                .fold(I::point(origin[i]), |s, (&k, t)| {
                    s + I::point(k) * I::point(t)
                })
        });
        let v = closed_form(site);
        let single = x.map(|t| (t, t));
        let centered = patch.centered_scores(&single).unwrap();
        let plain = patch.price_scores(&single).unwrap();
        for (z, w) in [centered, plain] {
            let j = &z[0].log;
            let mut out = j.value;
            let mut next = 0;
            for k in 0..3 {
                out = out + j.gradient[k] * w[k];
                for h in k..3 {
                    out = out
                        + j.curvature[next]
                            * w[h]
                            * w[k]
                            * if k == h { I::ONE } else { I::point(2.) };
                    next += 1;
                }
            }
            assert!((out - v).contains(0.), "{out:?} vs {v:?}");
            assert!((z[0].bound - v).contains(0.));
        }
    }
}

#[test]
fn unsupported_calendars_and_invalid_maps_are_rejected() {
    let cell = [(-0.01, 0.01); 3];
    let anchor = [0.; 3];
    let origin = [0.55, 1.5, 0.25];
    let mut map = [vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]];
    let moving = model(true);
    assert!(!moving.ode_fixed_calendar());
    assert!(moving
        .ode_chart_patch(&cell, &anchor, &origin, &map)
        .is_err());
    let m = model(false);
    assert!(m
        .ode_chart_patch(&cell, &anchor, &origin, &map[..2])
        .is_err());
    map[1][1] = f64::NAN;
    assert!(m.ode_chart_patch(&cell, &anchor, &origin, &map).is_err());
    map[1].pop();
    assert!(m.ode_chart_patch(&cell, &anchor, &origin, &map).is_err());
}

#[test]
fn subset_rows_match_independent_evaluations_and_reject_misordered_indices() {
    let source = r#"
name = local_order
kind = ode
params = k, v, b
states = amount
outputs = cp
dx(amount) = bolus(iv) - k * (1 + b*time) * amount
out(cp) = amount/v
"#;
    let data = Data::new(
        (0..4)
            .map(|i| {
                Subject::builder(format!("p{i}"))
                    .bolus(0., 2. + i as f64, "iv")
                    .observation(0.5, 0.8, "cp")
                    .censored_observation(1.0, 0.5, "cp", Censor::BLOQ)
                    .censored_observation(1.5, 0.25, "cp", Censor::ALOQ)
                    .build()
            })
            .collect(),
    );
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
        )
        .unwrap();
    let m = RegionalModel::new(
        source,
        &data,
        &errors,
        Integration {
            order: 10,
            remainder_target: 1e-12,
            ..Default::default()
        },
    )
    .unwrap();
    let origin = [0.6, 2., 0.2];
    let axes = vec![vec![0.1, 0., 0.], vec![-0.03, 0.1, 0.], vec![0., 0.01, 0.1]];
    let cell = [(-0.2, 0.1); 3];
    let center = [0.; 3];
    let all = m.ode_chart_patch(&cell, &center, &origin, &axes).unwrap();
    let sub = |ids: &[usize]| m.ode_chart_subset(&cell, &center, &origin, &axes, ids);
    let slice = sub(&[1, 3]).unwrap();
    assert!(slice.attempts() < all.attempts());
    let (a, b) = (all.anchor_logs().unwrap(), slice.anchor_logs().unwrap());
    assert_eq!(b, vec![a[1], a[3]]);
    assert_ne!(a[1], a[3]);
    for child in [cell, [(-0.04, 0.05); 3]] {
        let (a, b) = (all.scores(&child).unwrap(), slice.scores(&child).unwrap());
        assert_eq!(b, vec![a[1].clone(), a[3].clone()]);
    }
    let physical = [(0.56, 0.62), (1.95, 2.1), (0.18, 0.22)];
    for box_ in [physical, origin.map(|x| (x, x))] {
        let all = m.ode_patch(&box_, &origin).unwrap();
        let subset = m.ode_patch_subset(&box_, &origin, &[0, 2]).unwrap();
        assert!(subset.attempts() < all.attempts());
        let a = all.anchor_logs().unwrap();
        assert_eq!(subset.anchor_logs().unwrap(), vec![a[0], a[2]]);
        let scores = all.scores(&box_).unwrap();
        assert_eq!(
            subset.scores(&box_).unwrap(),
            vec![scores[0].clone(), scores[2].clone()]
        );
    }
    for ids in [vec![], vec![3, 2], vec![1, 1], vec![0, 4], vec![usize::MAX]] {
        assert!(sub(&ids).is_err());
        assert!(m.ode_patch_subset(&physical, &origin, &ids).is_err());
    }
}
