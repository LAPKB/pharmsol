#![cfg(feature = "regions")]
use pharmsol::{
    regions::{OdeScaling, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const STRESS: &str = r#"
name = exchange
kind = ode
params = k, v, q, half, back, slope
states = central, peripheral
outputs = cp
c = central / v
transfer = q * (1.0 + slope * time) * (c - back * peripheral)
dx(central) = bolus(iv) - k * c / (half + c) - transfer
dx(peripheral) = transfer
out(cp) = central/v
"#;

const BOX: [(f64, f64); 6] = [
    (0.4, 1.35),
    (0.85, 1.2),
    (0.18, 0.55),
    (0.45, 0.8),
    (0.75, 1.3),
    (0., 0.2),
];
const SITE: [f64; 6] = [0.75, 1., 0.5, 0.5, 1., 0.125];

fn model(source: &str) -> RegionalModel {
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 1.25, "iv")
        .observation(0.25, 1., "cp")
        .censored_observation(0.5, 0.75, "cp", Censor::BLOQ)
        .build()]);
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &data, &errors, Default::default()).unwrap()
}

fn volume() -> OdeScaling {
    OdeScaling {
        pivot: 1,
        partners: vec![(2, true), (3, false), (4, false)],
    }
}

#[test]
fn nonlinear_transfer_is_discovered_and_replays_both_pivots() {
    let five = STRESS
        .replace(", slope\n", "\n")
        .replace("slope * time", "0.1 * time");
    for (n, source) in [(5, five.as_str()), (6, STRESS)] {
        let m = model(source);
        assert!(m.ode_scales(&BOX[..n]).unwrap().is_empty());
        let maps = m.ode_scalings(&BOX[..n]).unwrap();
        assert_eq!(
            maps,
            [
                volume(),
                OdeScaling {
                    pivot: 2,
                    partners: vec![(1, true), (3, false), (4, false)]
                }
            ]
        );
        let initial = &SITE[..n];
        let log = m.ode_values(initial).unwrap().0[0];
        for map in maps {
            let p = map.pivot;
            let anchor = map.forward(initial).unwrap();
            let mut cell = anchor
                .iter()
                .map(|&x| (x - 1. / 65536., x + 1. / 65536.))
                .collect::<Vec<_>>();
            cell[p] = (0.5, 2.);
            let patch = m.ode_shape_patch(&map, &cell, &anchor).unwrap();
            assert!((patch.anchor_logs().unwrap()[0] - log).contains(0.));
            for s in [0.5, 1., 2.] {
                let mut z = anchor.clone();
                z[p] = s;
                z[0] += 1. / 131072.;
                let mut x = z.clone();
                x[p] = 1. / s;
                for &(j, ratio) in &map.partners {
                    x[j] = if ratio { z[j] / s } else { z[j] * s };
                }
                assert_eq!(map.forward(&x).unwrap(), z);
                let ll = m.ode_values(&x).unwrap().0[0];
                let point = z.iter().map(|&t| (t, t)).collect::<Vec<_>>();
                for score in [
                    patch.scores(&point).unwrap(),
                    patch.price_scores(&point).unwrap().0,
                    patch.centered_scores(&point).unwrap().0,
                ] {
                    let u = score[0].bound;
                    assert!(
                        (ll - u).contains(0.),
                        "pivot={p}, scale={s}: {ll:?} vs {u:?}"
                    );
                    assert!(u.upper() - u.lower() < 1e-4);
                }
            }
        }
    }
}

#[test]
fn image_contains_all_physical_corners_while_preserving_free_axes() {
    for map in model(STRESS).ode_scalings(&BOX).unwrap() {
        let image = map.transform(&BOX).unwrap();
        assert_eq!(image[5], BOX[5]);
        for bits in 0..64 {
            let x: [f64; 6] = std::array::from_fn(|i| {
                if bits & (1 << i) == 0 {
                    BOX[i].0
                } else {
                    BOX[i].1
                }
            });
            let z = map.forward(&x).unwrap();
            let outer = map.transform(&x.map(|a| (a, a))).unwrap();
            for (i, &v) in z.iter().enumerate() {
                assert!(image[i].0 <= v && v <= image[i].1);
                assert!(outer[i].0 <= v && v <= outer[i].1);
            }
        }
    }
}

#[test]
fn an_unproved_identity_never_authorizes_a_patch() {
    let m = model(STRESS);
    let cell = SITE.map(|x| (x, x));
    for changed in [
        STRESS.replace("half + c", "half + c + 0.01"),
        STRESS.replace("outputs = cp", "outputs = cp, aux") + "out(aux) = peripheral\n",
        STRESS.replace("outputs = cp", "outputs = cp\ninit(central) = back"),
        STRESS.replace("outputs = cp", "outputs = cp\nlag(iv) = v"),
        STRESS.replace("bolus(iv)", "half * bolus(iv)"),
        STRESS.replace("out(cp) = central/v", "out(cp) = ifelse(c > 1.0, c, 0.0)"),
    ] {
        let changed = model(&changed);
        assert!(changed.ode_scalings(&BOX).unwrap().is_empty());
        assert!(changed.ode_shape_patch(&volume(), &cell, &SITE).is_err());
    }
    let compatible = STRESS.replace("out(cp) = central/v", "out(cp) = ifelse(c > half, c, 0.0)");
    assert!(model(&compatible)
        .ode_scalings(&BOX)
        .unwrap()
        .contains(&volume()));
    let mut wrong = volume();
    wrong.partners[0].1 = false;
    assert!(m.ode_shape_patch(&wrong, &cell, &SITE).is_err());
    let mut missing = volume();
    missing.partners.pop();
    assert!(m.ode_shape_patch(&missing, &cell, &SITE).is_err());
}

#[test]
fn malformed_coordinates_nonpositive_bounds_and_overflow_fail_closed() {
    let m = model(STRESS);
    let map = volume();
    assert!(m.ode_scalings(&BOX[..5]).is_err());
    assert!(m.ode_shape_patch(&map, &BOX, &SITE[..5]).is_err());
    for j in [1, 2, 3, 4] {
        let mut bad = BOX;
        bad[j].0 = 0.;
        assert!(m.ode_scalings(&bad).unwrap().is_empty());
        assert!(map.transform(&bad).is_err());
        assert!(m.ode_shape_patch(&map, &bad, &SITE).is_err());
    }
    for j in [1, 2, usize::MAX] {
        let mut bad = map.clone();
        bad.partners.push((j, false));
        assert!(bad.transform(&BOX).is_err() && bad.forward(&SITE).is_err());
        assert!(m.ode_shape_patch(&bad, &BOX, &SITE).is_err());
    }
    for (j, a) in [
        (0, f64::NAN),
        (1, f64::from_bits(1)),
        (2, -1.),
        (3, f64::INFINITY),
    ] {
        let mut x = SITE;
        x[j] = a;
        assert!(map.transform(&x.map(|t| (t, t))).is_err());
        assert!(map.forward(&x).is_err());
    }
    assert!(map
        .transform(&[
            (1., 1.),
            (2., 2.),
            (f64::from_bits(1), f64::from_bits(1)),
            (1., 1.),
            (1., 1.)
        ])
        .is_err());
}

#[test]
fn many_free_degrees_need_only_sparse_assignments() {
    let names = (0..32).map(|j| format!("vol{j}")).collect::<Vec<_>>();
    let source=format!("name = product\nkind = ode\nparams = {}\nstates = a\noutputs = cp\ndx(a) = bolus(iv)\nout(cp) = a / ({})\n",names.join(", "),names.join(" * "));
    let m = model(&source);
    // d0+...+d31=1. Each choice of a single pivot suffices.
    let mut domain = [(0.5, 2.); 32];
    let maps = m.ode_scalings(&domain).unwrap();
    assert_eq!(maps.len(), 32);
    assert!(maps
        .iter()
        .enumerate()
        .all(|(j, s)| j == s.pivot && s.partners.is_empty()));
    domain[0].0 = 0.;
    assert_eq!(m.ode_scalings(&domain).unwrap(), maps[1..]);
}

#[test]
fn fractional_degrees_and_integer_overflow_are_not_proofs() {
    let source =
        "name = powers\nkind = ode\nparams = v\nstates = a\noutputs = cp\ndx(a) = bolus(iv)\n";
    let map = OdeScaling {
        pivot: 0,
        partners: vec![],
    };
    let domain = [(0.5, 2.)];
    for readout in [
        "out(cp) = a / (v*v)\n",
        "huge = pow(pow(pow(pow(v,1024),1024),1024),1024)\nout(cp) = a / v * huge / huge\n",
    ] {
        let m = model(&format!("{source}{readout}"));
        assert!(m.ode_scalings(&domain).unwrap().is_empty());
        assert!(m.ode_shape_patch(&map, &domain, &[1.]).is_err());
    }
}
