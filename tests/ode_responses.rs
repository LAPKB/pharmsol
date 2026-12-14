#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const SYSTEM: &str = r#"
name = induced
kind = ode
params = cl, v, b, q
states = x, z
outputs = cp, biomarker
ke = cl/v
dx(x) = bolus(iv) - ke*x/(1.0+x)
dx(z) = b*x/(1.0+x) - q*z
out(cp) = x/v
out(biomarker) = z
"#;
const D: [(f64, f64); 4] = [(0.25, 2.), (0.75, 1.25), (0.5, 2.), (0.25, 1.)];
fn model(source: &str) -> RegionalModel {
    let mut assays = AssayErrorModels::new();
    for label in ["cp", "biomarker"] {
        assays = assays
            .add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 1.25, "iv")
        .observation(0.375, 1., "cp")
        .censored_observation(0.75, 0.5, "cp", Censor::BLOQ)
        .observation(0.875, 0.5, "biomarker")
        .censored_observation(1.0, 0.75, "biomarker", Censor::ALOQ)
        .build()]);
    RegionalModel::new(source, &data, &assays, Default::default()).unwrap()
}
#[test]
fn separate_positive_multipliers_include_derived_states_and_censors() {
    let m = model(SYSTEM);
    let s = m.ode_response_pair(&D).unwrap().unwrap();
    assert_eq!(s.pivots(), [1, 2]);
    assert_eq!(s.powers(), [&[1, 1, 0, 0][..], &[0, 0, -1, 0]]);
    assert_eq!(s.second(), &[vec![false, false, true, true]]);
    let range = s.transform(&D).unwrap();
    let scales = [
        I::new(range[1].0, range[1].1),
        I::new(range[2].0, range[2].1),
    ];
    for j in 0..6 {
        let ka = 0.375 + (j as f64) * 0.125;
        let pe = 0.5 + (j as f64) * 0.0625;
        let anchor = [ka, 1., 1., pe];
        let domains = [
            (ka - 0.125, ka + 0.125),
            (1., 1.),
            (1., 1.),
            (pe - 0.125, pe + 0.125),
        ];
        let patch = m.ode_patch(&domains, &anchor).unwrap();
        let mut cell = domains;
        cell[0].0 = ka + 0.03125;
        cell[3].1 = pe - 0.03125;
        let upper = patch.response_upper(&cell, scales, s.second()).unwrap();
        assert_eq!(upper.forms[0].len(), 4);
        for k in 0..5 {
            let u = ka + 0.03125 + (k as f64) * 0.015625;
            let q = pe - 0.03125 - (k as f64) * 0.015625;
            let v = 0.75 + 0.125 * (k as f64);
            let b = 2. - 0.375 * (k as f64);
            let site = [u * v, v, b, q];
            let checked = m.ode_values(&site).unwrap().0[0];
            let point = [u, 1., 1., q];
            let bnd = &upper.bands[0];
            let (mut direct, mut affine) = (bnd.normalization, bnd.normalization);
            for (i, &(y, x)) in bnd.readings.iter().enumerate() {
                let form = &upper.forms[0][i];
                let mult = if s.second()[0][i] {
                    I::point(b)
                } else {
                    I::point(v).reciprocal()
                };
                let z = form
                    .direction
                    .iter()
                    .zip(point)
                    .zip(cell)
                    .fold(form.offset, |sum, ((&g, t), (l, h))| {
                        sum + g * (I::point(t) - I::point(l.midpoint(h)))
                    });
                direct = direct - I::point(0.5) * (y - mult * x).square();
                affine = affine - I::point(0.5) * (y - mult * z).square();
            }
            assert!(direct.upper() >= checked.lower() && affine.upper() >= checked.lower());
        }
    }
    let mut bad = D;
    bad[2].0 = 0.;
    assert!(s.transform(&bad).is_err());
    assert!(m.ode_response_pair(&bad).unwrap().is_none());
}
#[test]
fn a_common_dose_or_nonlinear_state_feedback_blocks_unproved_scaling() {
    for bad in ["b*x/(1.0+x)-q*z*z", "b*x/(1.0+x)-q*z+0.1"] {
        let m = model(&SYSTEM.replace("b*x/(1.0+x) - q*z", bad));
        let p = m.ode_response_pair(&D).unwrap();
        if bad.contains("z*z") {
            // A compensating reciprocal rate may recover the symmetry.
            if let Some(p) = p {
                assert!(p.powers().iter().any(|d| d[2] != 0 && d[2] == -d[3]));
            }
        } else {
            assert!(p.is_none());
        }
    }
    let m = model(&SYSTEM.replace("dx(z) =", "dx(z) = bolus(other) +"));
    assert!(m.ode_response_pair(&D).unwrap().is_none());
    let m = model(&SYSTEM.replace("out(biomarker) = z", "out(biomarker) = z + x"));
    assert!(m.ode_response_pair(&D).unwrap().is_none());
}

#[test]
fn scaled_trial_matches_both_exact_score_directions_after_other_coordinates_change() {
    let m = model(SYSTEM);
    let s = m.ode_response_pair(&D).unwrap().unwrap();
    let x = [0.6, 0.875, 1.1, 0.7];
    for order in [0, 1, 2] {
        let (ordinary, rows) = m.ode_trial_readings(&x, order).unwrap();
        let other = m.ode_proposal(&x, order).unwrap();
        assert_eq!(ordinary.logs, other.logs);
        assert_eq!(ordinary.attempts, other.attempts);
        assert_eq!(ordinary.gradients, other.gradients);
        assert_eq!(ordinary.hessians, other.hessians);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].len(), 4);
        for u in [0.75, 1., 1.1] {
            for v in [0.5, 1., 1.375] {
                let trial = [x[0] / u, x[1] / u, x[2] * v, x[3]];
                let ll = m.ode_values(&trial).unwrap().0[0].midpoint();
                let mut slope = [0.; 2];
                let score = |r: [f64; 2]| {
                    rows[0]
                        .iter()
                        .zip(&s.second()[0])
                        .map(|(a, &g)| a.scaled(r[usize::from(g)]).0)
                        .sum::<f64>()
                };
                assert!((ll - score([u, v])).abs() < 1e-6);
                for (a, &g) in rows[0].iter().zip(&s.second()[0]) {
                    let k = usize::from(g);
                    slope[k] += a.scaled([u, v][k]).1;
                }
                for j in 0..2 {
                    let mut lo = [u, v];
                    let mut hi = [u, v];
                    lo[j] -= 1e-5;
                    hi[j] += 1e-5;
                    assert!((slope[j] - (score(hi) - score(lo)) / 2e-5).abs() < 2e-6);
                }
            }
        }
    }
}

#[test]
fn slice_preserves_the_active_columns_and_freezes_the_rest() {
    let m = model(SYSTEM);
    let at = [0.6, 1., 1., 0.7];
    for live in 0..16 {
        let mut cell = at.map(|t| (t, t));
        for (j, a) in cell.iter_mut().enumerate() {
            if live & (1 << j) != 0 {
                a.0 -= 0.02;
                a.1 += 0.02;
            }
        }
        let slice = m.ode_slice_patch(&cell, &at).unwrap();
        let full = m.ode_patch(&cell, &at).unwrap();
        let a = &slice.scores(&cell).unwrap()[0].log;
        let b = &full.scores(&cell).unwrap()[0].log;
        let overlap = |a: I, b: I| {
            a.is_valid() && b.is_valid() && a.lower() <= b.upper() && b.lower() <= a.upper()
        };
        assert!(overlap(a.value, b.value));
        for (j, (&x, &y)) in a.gradient.iter().zip(&b.gradient).enumerate() {
            if live & (1 << j) != 0 {
                assert!(overlap(x, y));
            } else {
                assert!(x.contains(0.));
            }
        }
        let mut idx = 0;
        for i in 0..4 {
            for j in i..4 {
                if live & (1 << i) != 0 && live & (1 << j) != 0 {
                    assert!(overlap(a.curvature[idx], b.curvature[idx]));
                } else {
                    assert!(a.curvature[idx].contains(0.));
                }
                idx += 1;
            }
        }
        let mut corner = at;
        for (j, (low, high)) in cell.into_iter().enumerate() {
            corner[j] = if j % 2 == 0 { low } else { high };
        }
        let z = m.ode_values(&corner).unwrap().0[0];
        let subcell = corner.map(|t| (t, t));
        assert!(overlap(slice.scores(&subcell).unwrap()[0].bound, z));
    }
}
