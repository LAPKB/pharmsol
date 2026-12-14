use super::{
    cost, model, one, Censor, ErrorPoly, RegionalModel, Subject, SubjectBuilderExt, LIMITS, SIMPLE,
};

const FIXED: [(f64, f64); 3] = [(0.1, 2.), (0.1, 1.), (10., 10.)];

#[test]
fn matching_is_global_and_keeps_occurrences_clocks_and_censor_tails_distinct() {
    let a = Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(1., 2., "measure")
        .observation(1., 2., "measure")
        .observation(2., 2., "measure")
        .censored_observation(1., 500., "measure", Censor::ALOQ)
        .build();
    let b = one("q", 2., 3., 6.);
    let tiny = f64::EPSILON / 8.;
    assert_eq!(1. - tiny, 1.);
    let c = one("r", tiny, 1., 11.);
    let mut d = one("s", 0., 1., 99.);
    d.occasions_mut()[0].add_bolus(0.5, 1., "load");
    let pts = vec![a, b, c, d];
    let m = model(SIMPLE, pts.clone());
    let (g, x) = m.ode_group_distances(&[0], &LIMITS, false).unwrap();
    assert_eq!(g, vec![0.; 4]);
    cost(x[0][1], 8.);
    assert_eq!(x[0][1], x[1][0]);
    assert_eq!(x[2], vec![0.; 4]);
    assert_eq!(x[3], vec![0.; 4]);
    let reverse = model(SIMPLE, pts.into_iter().rev().collect());
    for shifted in [false, true] {
        let (g, x) = m.ode_group_distances(&[0], &LIMITS, shifted).unwrap();
        let (h, y) = reverse.ode_group_distances(&[0], &LIMITS, shifted).unwrap();
        for i in 0..4 {
            assert_eq!(g[i], h[3 - i]);
            assert_eq!(x[i][i], 0.);
            for j in 0..4 {
                assert_eq!(x[i][j], y[3 - i][3 - j]);
            }
        }
        assert_eq!(g[3], 0.);
        assert_eq!(x[3], vec![0.; 4]);
        assert_eq!(
            m.ode_group_distances(&[1, 0], &LIMITS, shifted).unwrap(),
            (vec![0.; 4], vec![vec![0.; 4]; 4])
        );
        assert!(m.ode_group_distances(&[2], &LIMITS, shifted).is_err());
        assert!(m.ode_group_distances(&[0, 0], &LIMITS, shifted).is_err());
        assert!(m.ode_group_distances(&[0], &LIMITS[..2], shifted).is_err());
    }
}

#[test]
fn inhibition_gap_is_at_most_the_tangent_with_unit_slope() {
    let a = one("a", 0., 1., 2.);
    let b = Subject::builder("b")
        .bolus(0., 1., "load")
        .observation(1., 8., "measure")
        .build();
    let m = model(SIMPLE, vec![a, b]);
    let (_, d) = m.ode_group_distances(&[0], &FIXED, false).unwrap();
    // At a twofold dose ratio the bound from the linear inequality
    // is just (6-5)^2/2. Maximize z-z/(2-z) on [0,1] instead.
    let slack = 10. * (2_f64.sqrt() - 1.).powi(2);
    cost(d[0][1], 0.5 * (6. - slack).powi(2));
}

#[test]
fn exact_baseline_shift_leaves_no_further_distance_to_spend() {
    let a = one("a", 0., 0., 4.);
    let b = Subject::builder("b")
        .bolus(0., 2., "load")
        .observation_with_error(
            0.,
            12.,
            "measure",
            ErrorPoly::new(2., 0., 0., 0.),
            Censor::None,
        )
        .build();
    let m = model(SIMPLE, vec![a, b]);
    let (g, d) = m.ode_group_distances(&[0], &FIXED, true).unwrap();
    cost(g[0], 18.);
    cost(g[1], 0.5);
    assert!(d[0][1] < 1e-20);
}

#[test]
fn omitted_channels_are_orthogonal_and_invalid_readouts_are_never_combined() {
    let patients = || {
        vec![
            Subject::builder("p")
                .bolus(0., 2., "load")
                .observation(0., 8., "measure")
                .observation(0., 21., "keep")
                .build(),
            Subject::builder("q")
                .bolus(0., 2., "load")
                .observation(0., 11., "measure")
                .observation(0., 18., "keep")
                .build(),
        ]
    };
    let source = SIMPLE.replace("out(keep) = source", "out(keep) = 2.0 * response");
    let m = model(&source, patients());
    let (_, d) = m.ode_group_distances(&[], &FIXED, false).unwrap();
    cost(d[0][1], 9.);
    for keep in [0, 1] {
        let (_, d) = m.ode_group_distances(&[keep], &FIXED, false).unwrap();
        cost(d[0][1], 4.5);
    }
    let (g, d) = m.ode_group_distances(&[], &FIXED, true).unwrap();
    for value in g {
        cost(value, 2.5);
    }
    assert!(d[0][1] < 1e-20);

    for src in [
        SIMPLE.replace("out(measure) = response", "out(measure) = -response"),
        SIMPLE.replace("- a * source", "- a * source + response"),
    ] {
        let m = model(&src, patients());
        for shifted in [false, true] {
            let (g, d) = m.ode_group_distances(&[0], &FIXED, shifted).unwrap();
            assert_eq!(g, vec![0.; 2]);
            assert_eq!(d, vec![vec![0.; 2]; 2]);
        }
    }
}

pub(super) fn check_group(m: &RegionalModel, domain: &[(f64, f64)], truth: &[f64], tol: f64) {
    let n = truth.len();
    for shifted in [false, true] {
        let (g, d) = m.ode_group_distances(&[0], domain, shifted).unwrap();
        if !shifted {
            assert!(g.iter().all(|&x| x == 0.));
        }
        for i in 0..n {
            assert!(
                g[i] >= 0. && g[i] <= truth[i] + tol,
                "{i}: {g:?} vs {truth:?}"
            );
            assert_eq!(d[i][i], 0.);
            for j in 0..i {
                assert!(d[i][j] >= 0.);
                assert_eq!(d[i][j], d[j][i]);
                let upper =
                    ((truth[i] - g[i]).max(0.).sqrt() + (truth[j] - g[j]).max(0.).sqrt()).powi(2);
                assert!(
                    d[i][j] <= upper + 4. * tol,
                    "({i},{j}) {} > {upper}",
                    d[i][j]
                );
            }
        }
        // Check a weighted simultaneous variance bound. Each row participates
        // in more than one pair, so independently chosen shifts would fail.
        let total = (n * (n + 1) / 2) as f64;
        let weights = (1..=n).map(|k| k as f64 / total).collect::<Vec<_>>();
        let mut scatter = 0.;
        let mut available = 0.;
        let mut score = 0.;
        for i in 0..n {
            for j in 0..i {
                scatter += weights[i] * weights[j] * d[i][j];
            }
            available += weights[i] * (truth[i] - g[i]);
            score += weights[i] * (-truth[i]).exp();
        }
        assert!(scatter <= available + tol);
        // The Gaussian Gram kernel has K(r,0)^2=exp(-||r||²/2).
        // Each positive test vector supplies a Collatz upper bound.
        let mut x = vec![1.; n];
        for _ in 0..6 {
            let y = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| x[j] * weights[j] * (-g[j] - 0.5 * d[i][j]).exp())
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let upper = (0..n).map(|i| y[i] / x[i]).fold(0., f64::max);
            assert!(
                upper.is_finite() && score <= upper + tol,
                "{score} > {upper}"
            );
            x = y;
        }
    }
}

#[test]
fn raw_distance_and_shifted_price_agree_with_closed_form_under_unequal_assays() {
    for k in [0.1_f64, 0.7, 1.] {
        let mut patients = vec![];
        let mut errors = vec![];
        for (i, dose) in [0.01, 0.1, 1., 2., 15., 1000.].into_iter().enumerate() {
            let start = (i % 2) as f64;
            let mut s = Subject::builder(format!("p{i}")).bolus(start, dose, "load");
            let mut r = vec![];
            for (j, t) in [0., 0.125, 0.5, 2., 5., 12.].into_iter().enumerate() {
                // Independent solution of the first-order response at a=k.
                let z = (k * t).exp();
                let mu = 10. * (1. - dose / z * ((z + dose) / (1. + dose)).ln());
                let sd = [0.5, 1., 2.][(2 * i + j) % 3];
                let e = 0.25 * (((2 * i + 3 * j) % 7) as f64 - 3.);
                r.push(e);
                s = s.observation_with_error(
                    start + t,
                    mu + e * sd,
                    "measure",
                    ErrorPoly::new(sd, 0., 0., 0.),
                    Censor::None,
                );
            }
            patients.push(s.build());
            errors.push(r);
        }
        let m = model(SIMPLE, patients);
        let (_, d) = m.ode_group_distances(&[0], &FIXED, false).unwrap();
        let mut active = false;
        let mut truth = vec![];
        for (i, r) in errors.iter().enumerate() {
            for (j, s) in errors[..i].iter().enumerate() {
                let exact = 0.5 * r.iter().zip(s).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
                assert!(d[i][j] <= exact + 1e-10);
                active |= d[i][j] > 1e-5;
            }
            truth.push(0.5 * r.iter().map(|x| x * x).sum::<f64>());
        }
        assert!(active);
        check_group(&m, &FIXED, &truth, 1e-9);
    }
}
