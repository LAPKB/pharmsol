#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, OdeScore, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::f64::consts::TAU;

fn errors(sd: f64) -> Errors {
    Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
        )
        .unwrap()
}
fn model(s: &str, patient: Subject, config: Integration) -> RegionalModel {
    RegionalModel::new(s, &Data::new(vec![patient]), &errors(1.), config).unwrap()
}
fn close(x: I, expected: f64, tol: f64) {
    assert!(
        x.contains(expected)
            || (x.lower() - expected)
                .abs()
                .min((x.upper() - expected).abs())
                < 3e-15,
        "{x:?} excludes {expected}"
    );
    assert!(x.upper() - x.lower() < tol, "{x:?} wider than {tol}");
}
fn covers(row: &OdeScore, v: &[f64], expected: f64) {
    let mut total = row.log.value;
    let mut k = 0;
    for (i, &u) in v.iter().enumerate() {
        total = total + row.log.gradient[i] * I::point(u);
        for (j, &w) in v.iter().enumerate().skip(i) {
            total = total
                + row.log.curvature[k]
                    * I::point(u)
                    * I::point(w)
                    * I::point(if i == j { 1. } else { 2. });
            k += 1;
        }
    }
    for r in [total, row.bound] {
        assert!(
            r.lower() - 1e-13 <= expected && r.upper() + 1e-13 >= expected,
            "{r:?} excludes {expected}"
        );
    }
}
const DECAY: &str = r#"
name = washout
kind = ode
params = p
states = central
outputs = cp
init(central) = p * p
dx(central) = -central + 0.0 * central * central
out(cp) = central * exp(25.0)
"#;

#[test]
fn signed_transition_preserves_a_long_washout() {
    let s = Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(25., 0., "cp")
        .build();
    let m = model(
        DECAY,
        s,
        Integration {
            order: 15,
            remainder_target: 1e-20,
            ..Default::default()
        },
    );
    let patch = m.ode_patch(&[(0.5, 1.5)], &[1.]).unwrap();
    assert!(
        patch.attempts() > 1,
        "exercise the generic signed transition"
    );
    let anchor = patch.scores(&[(1., 1.)]).unwrap();
    let ll = &anchor[0].log;
    close(ll.value, -0.5 * (1. + TAU.ln()), 1e-7);
    close(ll.gradient[0], -2., 1e-6);
    close(ll.curvature[0], -3., 1e-6);
    let cell = [(0.5, 0.75)];
    let row = &patch.scores(&cell).unwrap()[0];
    for p in [0.5_f64, 0.625, 0.75] {
        covers(row, &[p - 1.], -0.5 * (p.powi(4) + TAU.ln()));
    }
    assert!(patch.scores(&[(0., 0.5)]).is_err());
    assert!(patch.scores(&[(1., 0.5)]).is_err());
    assert!(patch.scores(&[]).is_err());
    assert!(m.ode_patch(&cell, &[1.]).is_err());
}

#[test]
fn a_moving_nonlinear_clock_has_its_own_sensitivity() {
    let ode = r#"
name = delayed
kind = ode
params = p
states = central
outputs = cp
lag(iv) = p * p
dx(central) = bolus(iv) - central
out(cp) = central
"#;
    let s = Subject::builder("0")
        .bolus(0., 1., "iv")
        .observation(1., 0., "cp")
        .build();
    let m = model(ode, s, Default::default());
    let patch = m.ode_patch(&[(0.4, 0.6)], &[0.5]).unwrap();
    let mut score = patch.scores(&[(0.5, 0.5)]).unwrap();
    let ll = score.pop().unwrap().log;
    let sq = (-1.5_f64).exp();
    close(ll.value, -0.5 * (sq + TAU.ln()), 1e-9);
    close(ll.gradient[0], -sq, 1e-9);
    assert!(ll.curvature[0].contains(-2. * sq));
    let local = m.ode_patch(&[(0.5, 0.5)], &[0.5]).unwrap();
    close(
        local.scores(local.bounds()).unwrap()[0].log.curvature[0],
        -2. * sq,
        1e-9,
    );
    let row = &patch.scores(patch.bounds()).unwrap()[0];
    for p in [0.4_f64, 0.5, 0.6] {
        covers(
            row,
            &[p - 0.5],
            -0.5 * ((2. * (p * p - 1.)).exp() + TAU.ln()),
        );
    }
    assert!(m.ode_patch(&[(0.9, 1.1)], &[1.]).is_err());
}

#[test]
fn two_outputs_in_one_patient_are_not_two_independent_patients() {
    let ode = DECAY.replace("central * exp(25.0)", "p");
    let a = Subject::builder("A")
        .censored_observation(0., 0., "cp", Censor::BLOQ)
        .build();
    let b = Subject::builder("B")
        .censored_observation(0., 0., "cp", Censor::ALOQ)
        .build();
    let both = Subject::builder("C")
        .censored_observation(0., 0., "cp", Censor::BLOQ)
        .censored_observation(0., 0., "cp", Censor::ALOQ)
        .build();
    let m = RegionalModel::new(
        &ode,
        &Data::new(vec![a, b, both]),
        &errors(1.),
        Default::default(),
    )
    .unwrap();
    let patch = m.ode_patch(&[(-2., 2.)], &[0.]).unwrap();
    let rows = patch.scores(&[(0., 0.)]).unwrap();
    close(rows[0].log.value, -2_f64.ln(), 1e-12);
    close(rows[1].log.gradient[0], 2. / TAU.sqrt(), 1e-12);
    close(rows[2].log.gradient[0], 0., 1e-12);
    close(rows[2].log.curvature[0], -4. / TAU, 1e-12);
    for p in [-2., -0.5, 0., 1.5, 2.] {
        let (ll, _) = m.ode_values(&[p]).unwrap();
        close(ll[0].exp() + ll[1].exp(), 1., 1e-12);
        assert!(ll[2].exp().upper() <= 0.25 + 1e-13);
        let rows = patch.scores(&[(p, p)]).unwrap();
        for (row, truth) in rows.iter().zip(ll) {
            covers(row, &[p], truth.midpoint());
        }
    }
}

#[test]
fn inward_face_does_not_authorize_a_discontinuous_field() {
    // At x(0)=0 both x=0 and x=-t^2/2 solve this initial value problem.
    let bad = DECAY
        .replace("p * p", "0.0")
        .replace(
            "= -central",
            "= ifelse(min(central, 0.0) < 0.0, -time, 0.0)",
        )
        .replace("central * exp(25.0)", "central + p");
    let s = Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1., 0., "cp")
        .build();
    let m = model(&bad, s, Default::default());
    assert!(m.ode_values(&[1.]).is_err());
    assert!(m.ode_patch(&[(0.5, 1.5)], &[1.]).is_err());
}

#[test]
fn linear_lag_sensitivity_is_retained_even_at_a_single_site() {
    let source = DECAY
        .replace("init(central) = p * p", "lag(iv) = p")
        .replace("= -central", "= bolus(iv) - central")
        .replace("central * exp(25.0)", "central");
    let s = Subject::builder("0")
        .bolus(0., 1., "iv")
        .observation(1., 0., "cp")
        .build();
    let m = model(&source, s, Default::default());
    let p = m.ode_patch(&[(0.5, 0.5)], &[0.5]).unwrap();
    let ll = &p.scores(p.bounds()).unwrap()[0].log;
    close(ll.gradient[0], -(-1_f64).exp(), 1e-9);
    close(ll.curvature[0], -(-1_f64).exp(), 1e-9);
}

#[test]
fn same_rational_field_by_time_inversion_and_direct_taylor() {
    // Includes an increasing field, a decreasing field, and b=0 in
    // (a+b*x)/(c+x). A dummy second state prevents scalar reduction.
    let src = r#"
name = fraction
kind = ode
params = alpha, beta
states = center
outputs = cp
init(center) = 0.75
dx(center) = (alpha + beta * center) / (1.5 + center)
out(cp) = center
"#;
    let direct = src
        .replace("states = center", "states = center, aux")
        .replace("out(cp) =", "dx(aux) = center\nout(cp) =");
    let s = Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1.25, 1.375, "cp")
        .build();
    let closed = model(
        src,
        s.clone(),
        Integration {
            max_attempts: 1,
            ..Default::default()
        },
    );
    let taylor = model(&direct, s.clone(), Default::default());
    // covers() compares a point to the interval within 1e-13. A midpoint
    // from a wider Taylor enclosure need not meet that accuracy.
    let reference = model(
        &direct,
        s,
        Integration {
            remainder_target: 1e-14,
            ..Integration::default()
        },
    );
    for c in [-1_f64, 0., 0.5] {
        let center = [0.375, c];
        let b = [(0.3, 0.45), (c - 0.1, c + 0.1)];
        let patch = closed.ode_patch(&b, &center).unwrap();
        assert_eq!(patch.attempts(), 1);
        let row = patch.scores(&b).unwrap().remove(0);
        let cell = [(0.375, 0.375), (c, c)];
        let check = |m: &RegionalModel| {
            m.ode_patch(&cell, &center)
                .unwrap()
                .scores(&cell)
                .unwrap()
                .remove(0)
                .log
        };
        let l = check(&closed);
        let r = check(&taylor);
        for (u, w) in std::iter::once(&l.value)
            .chain(&l.gradient)
            .chain(&l.curvature)
            .zip(
                std::iter::once(&r.value)
                    .chain(&r.gradient)
                    .chain(&r.curvature),
            )
        {
            assert!(
                u.lower() <= w.upper() && w.lower() <= u.upper() && u.upper() - u.lower() < 1e-10,
                "{u:?}, {w:?}"
            );
        }
        for a in [0.3, 0.375, 0.45] {
            for y in [c - 0.1, c, c + 0.1] {
                let x = reference.ode_values(&[a, y]).unwrap().0[0];
                assert!(x.is_valid() && x.upper() - x.lower() <= 2e-13);
                if a == center[0] && y == center[1] {
                    let scalar = taylor.ode_values(&center).unwrap().0[0];
                    for other in [scalar, row.log.value] {
                        assert!(x.lower() <= other.upper() && other.lower() <= x.upper());
                    }
                    if y == 0. {
                        // (1.5 + center)^2 = 2.25^2 + 2*0.375*1.25 = 6.
                        let residual = I::point(2.875) - I::point(6.).sqrt();
                        let exact =
                            I::point(-0.5) * (residual.square() + (I::point(2.) * I::pi()).ln());
                        for got in [x, scalar, row.log.value] {
                            assert!(got.lower() <= exact.upper() && exact.lower() <= got.upper());
                        }
                    }
                }
                covers(&row, &[a - 0.375, y - c], x.midpoint());
            }
        }
    }
}

#[test]
fn never_cancel_a_singular_dynamics_denominator() {
    let source = DECAY
        .replace("p * p", "0.0")
        .replace("= -central", "= central / central");
    let s = Subject::builder("0")
        .missing_observation(0., "cp")
        .observation(1., 0., "cp")
        .build();
    let m = model(&source, s, Default::default());
    assert!(m.ode_values(&[1.]).is_err());
    assert!(m.ode_patch(&[(0.9, 1.1)], &[1.]).is_err());
}

#[test]
fn adaptive_cells_preserve_the_fixed_solver_and_all_irregular_dose_limits() {
    // Exact 1/x increments on each smooth segment. Include both short
    // and long steps, and a sample on the left side of the second dose.
    let src = "
name = quadratic
kind = ode
params = k, a
states = central
outputs = cp
dx(central) = bolus(iv) - k * (1.0 + a * time) * central * central
out(cp) = central
";
    let targets = [
        (0.0625, 1.1),
        (0.5, 0.8),
        (0.625, 0.7),
        (0.6875, 0.9),
        (1.375, 0.5),
    ];
    let build = || {
        let mut b = Subject::builder("0")
            .bolus(0., 1.25, "iv")
            .bolus(0.625, 0.25, "iv");
        for (t, y) in targets {
            b = b.observation(t, y, "cp");
        }
        model(src, b.build(), Integration::default())
    };
    let fine = build();
    let m = build().with_ode_patch_control(Default::default()).unwrap();
    let bounds = [(0.375, 0.5), (0.0625, 0.1875)];
    let center = [0.4375, 0.125];
    let broad = m.ode_patch(&bounds, &center).unwrap();
    let ref_patch = fine.ode_patch(&bounds, &center).unwrap();
    assert!(broad.attempts() < ref_patch.attempts());
    let singleton = [(center[0], center[0]), (center[1], center[1])];
    let singleton_a = m.ode_patch(&singleton, &center).unwrap();
    let singleton_b = fine.ode_patch(&singleton, &center).unwrap();
    assert_eq!(singleton_a.attempts(), singleton_b.attempts());
    assert_eq!(
        singleton_a.anchor_logs().unwrap(),
        singleton_b.anchor_logs().unwrap()
    );
    assert_eq!(
        m.ode_values(&center).unwrap(),
        fine.ode_values(&center).unwrap()
    );
    for i in 0..=8 {
        for j in 0..=8 {
            let k = 0.375 + i as f64 / 64.;
            let a = 0.0625 + j as f64 / 64.;
            let mut last = 0.;
            let mut x = 1.25;
            let mut ll = 0.;
            for (t, y) in targets {
                x = 1. / (1. / x + k * ((t - last) + 0.5 * a * (t * t - last * last)));
                ll -= 0.5 * (TAU.ln() + (y - x) * (y - x));
                if t == 0.625 {
                    x += 0.25;
                }
                last = t;
            }
            let z = broad.scores(&[(k, k), (a, a)]).unwrap();
            assert!(z[0].bound.contains(ll));
            covers(&z[0], &[k - center[0], a - center[1]], ll);
        }
    }
    use pharmsol::regions::OdePatchControl;
    for setting in [
        OdePatchControl {
            order: 1,
            ..Default::default()
        },
        OdePatchControl {
            rate: 0.,
            ..Default::default()
        },
        OdePatchControl {
            ceiling: f64::INFINITY,
            ..Default::default()
        },
        OdePatchControl {
            rate: f64::NAN,
            ..Default::default()
        },
    ] {
        assert!(build().with_ode_patch_control(setting).is_err());
    }
}
