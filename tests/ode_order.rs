#![cfg(feature = "regions")]
//! Continuous and discontinuous observations across a moving dose.
use pharmsol::{
    regions::{Interval, RegionError, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const ORAL: &str = r#"
name = delayed_parent
kind = ode
params = delay
states = gut, central
outputs = cp
lag(oral) = delay
dx(gut) = bolus(oral) - 0.5 * gut
dx(central) = 0.5 * gut - 0.2 * central
out(cp) = central
"#;

fn model(source: &str, subject: Subject) -> RegionalModel {
    let assay = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &assay,
        Default::default(),
    )
    .unwrap()
}

fn single(source: &str) -> RegionalModel {
    model(
        source,
        Subject::builder("p")
            .bolus(120., 3., "oral")
            .observation(121., 1.5, "cp")
            .build(),
    )
}

fn concentration(dt: f64) -> f64 {
    if dt <= 0. {
        0.
    } else {
        5. * (-0.2 * dt).exp() * (-(-0.3 * dt).exp_m1())
    }
}

fn ll(c: f64) -> f64 {
    -0.5 * std::f64::consts::TAU.ln() - 0.5 * (1.5 - c).powi(2)
}

fn check(i: Interval, x: f64) {
    assert!(i.contains(x), "{x:.17e} outside {i:?}");
}

#[test]
fn continuous_tie_keeps_both_closures_and_their_distinct_derivatives() {
    let m = single(ORAL);
    let domain = [(0.8, 1.3)];
    assert_eq!(m.ode_breaks(&domain).unwrap(), [(0, 1.)]);
    assert!(matches!(
        m.ode_patch(&domain, &[1.]),
        Err(RegionError::Unresolved(_))
    ));
    assert!(m.ode_patch(&[(1., 1.)], &[1.]).is_err());
    for (cell, derivative) in [((0.8, 1.), -2.25), ((1., 1.3), 0.)] {
        let p = m.ode_patch(&[cell], &[1.]).unwrap();
        let value = p.anchor_logs().unwrap()[0];
        check(value, ll(0.));
        let j = &p.scores(&[cell]).unwrap()[0].log;
        check(j.gradient[0], derivative);
        assert!(j.gradient[0].upper() - j.gradient[0].lower() < 1e-8);
        for d in [cell.0, cell.0.midpoint(cell.1), cell.1] {
            let expected = ll(concentration(1. - d));
            check(p.scores(&[(d, d)]).unwrap()[0].bound, expected);
            check(m.ode_values(&[d]).unwrap().0[0], expected);
        }
    }
}

#[test]
fn visible_jump_refuses_the_wrong_side_even_through_a_derived_expression() {
    let m = single(&ORAL.replace("out(cp) = central", "amount = 2.0 * gut\nout(cp) = amount"));
    // At the tie the true readout sees the pre-dose state. The left
    // extension would see the jump. It may not bound the closed cell.
    assert!(matches!(
        m.ode_patch(&[(0.9, 1.)], &[0.95]),
        Err(RegionError::Unresolved(_))
    ));
    assert!(m.ode_patch(&[(0.95, 1.05)], &[1.]).is_err());
    let p = m.ode_patch(&[(1., 1.1)], &[1.]).unwrap();
    check(p.anchor_logs().unwrap()[0], ll(0.));
    check(m.ode_values(&[1.]).unwrap().0[0], ll(0.));
    assert!(!m.ode_values(&[1_f64.next_down()]).unwrap().0[0].contains(ll(0.)));
}

#[test]
fn bracket_a_nonrepresentable_transition_without_losing_the_sliver() {
    let m = model(
        ORAL,
        Subject::builder("p")
            .bolus(0.1, 3., "oral")
            .observation(1., 1.5, "cp")
            .build(),
    );
    // 1 - binary64(0.1) lies strictly between the two adjacent floats.
    let (a, b) = (0.9_f64.next_down(), 0.9);
    assert_eq!(m.ode_breaks(&[(0.5, 1.5)]).unwrap(), [(0, a), (0, b)]);
    assert!(m.ode_patch(&[(0.5, a)], &[a]).is_ok());
    assert!(m.ode_patch(&[(b, 1.5)], &[b]).is_ok());
    assert!(matches!(
        m.ode_patch(&[(a, b)], &[a]),
        Err(RegionError::Unresolved(_))
    ));
}

#[test]
fn repeated_oral_doses_share_the_full_closed_lag_cover() {
    let times = [120., 120.125, 120.75, 121.02, 122.25];
    let mut subject = Subject::builder("p");
    for j in 0..6 {
        subject = subject.bolus(24. * f64::from(j), 3., "oral");
    }
    for t in times {
        subject = subject.observation(t, 1.5, "cp");
    }
    let m = model(ORAL, subject.build());
    let cuts = m.ode_breaks(&[(0., 4.)]).unwrap();
    assert_eq!(
        cuts,
        times[1..]
            .iter()
            .map(|&t| (0, t - 120.))
            .collect::<Vec<_>>()
    );
    let mut edges = vec![0.];
    edges.extend(cuts.iter().map(|&(_, x)| x));
    edges.push(4.);
    for endpoints in edges.windows(2) {
        let (a, b) = (endpoints[0], endpoints[1]);
        let mid = a.midpoint(b);
        let patch = m.ode_patch(&[(a, b)], &[mid]).unwrap();
        for d in [a, mid, b] {
            let value: f64 = times
                .iter()
                .map(|&time| {
                    ll((0..6)
                        .map(|i| concentration((time - 120.) + 24. * f64::from(i) - d))
                        .sum())
                })
                .sum();
            check(patch.scores(&[(d, d)]).unwrap()[0].bound, value);
            check(m.ode_values(&[d]).unwrap().0[0], value);
        }
    }
}

#[test]
fn no_extension_across_switching_initialization_or_concurrent_input_changes() {
    let cell = [(0.9, 1.)];
    let dynamic = single(&ORAL.replace("dx(gut)", "init(central) = time\ndx(gut)"));
    assert!(dynamic.ode_breaks(&[(0.9, 1.1)]).unwrap().is_empty());
    assert!(dynamic.ode_patch(&cell, &[0.95]).is_err());
    let iv = model(
        &ORAL.replace("= 0.5 * gut", "= infusion(iv) + 0.5 * gut"),
        Subject::builder("p")
            .infusion(120., 2., "iv", 1.)
            .bolus(120., 3., "oral")
            .observation(121., 1.5, "cp")
            .build(),
    );
    assert!(iv.ode_patch(&cell, &[0.95]).is_err());
    let source = ORAL
        .replace("outputs = cp", "covariates = wt\noutputs = cp")
        .replace("out(cp) = central", "out(cp) = central / wt");
    let varied = model(
        &source,
        Subject::builder("p")
            .bolus(120., 3., "oral")
            .covariate("wt", 120., 1.)
            .covariate("wt", 121., 2.)
            .observation(121., 1.5, "cp")
            .build(),
    );
    assert!(varied.ode_patch(&cell, &[0.95]).is_err());
}
