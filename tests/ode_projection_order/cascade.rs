use super::{conflict, model, Subject, SubjectBuilderExt, BOX, INDIRECT, LIMITS, SIMPLE};

#[test]
fn growth_cut_retains_the_fitted_baseline_as_an_unknown() {
    let pair = Subject::builder("post")
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(20., 6., "measure")
        .observation(30., 2., "measure")
        .build();
    let m = model(SIMPLE, vec![conflict(), pair]);
    let p = m.ode_ordered_projection(&[0], &LIMITS).unwrap();
    // With only one upstream pole the growth rule from 20 to 30 is
    // X_3 >= 1.5 X_2 - 0.5 B. The shape-only solution (10,6,6,2,9)
    // fails this test. Projecting on X_1=X_2 and the growth boundary
    // gives (198,102,102,54,171)/19 and cost 92/19. This solution also
    // violates the additional log-concavity condition. With just two
    // post-dose readings the single half-space gives cost 2²/(2*3.5).
    let g = p.order_gain[0];
    assert!(g > 92. / 19., "{g}");
    let h = p.order_gain[1];
    assert!(h > 4. / 7. - 1e-8 && h <= 4. / 7., "{h}");
}

#[test]
fn growth_limb_chord_and_upper_curvature_each_exclude_a_feasible_pair_sequence() {
    let s = |id: &str, first: f64, middle: f64, last: f64| {
        Subject::builder(id)
            .bolus(0., 2., "load")
            .observation(first, 8., "measure")
            .observation(first + 10., middle, "measure")
            .observation(first + 20., last, "measure")
            .build()
    };
    // D=(2,2,2.7) satisfies all adjacent growth constraints but
    // log concavity with D3/D1<=3 forces D2>=D1+g*(D3-D1).
    let m = model(
        SIMPLE,
        vec![s("growth", 10., 8., 7.3), s("peak", 100., 7.86, 8.)],
    );
    let p = m
        .ode_ordered_projection(&[0], &[(0.01, 0.01), (0.5, 0.5), (10., 10.)])
        .unwrap();
    let g = (3_f64.sqrt() - 1.) / 2.;
    let exact = (0.7 * g).powi(2) / (2. * (1. + (1. - g).powi(2) + g * g));
    assert!(
        p.order_gain[0] <= exact && p.order_gain[0] > exact - 1e-8,
        "{:?} vs {exact}",
        p.order_gain
    );
    // At 100,110,120 the upper curvature condition is
    // c*D2 <= (D1+D3)/2. D=(2,2.14,2) violates this even though
    // a rise followed by recovery is allowed by both adjacent tests.
    let c = (12000_f64.sqrt() / 110.) * (-0.00125_f64).exp();
    let exact = (2.14 * c - 2.).powi(2) / (2. * (c * c + 0.5));
    assert!(
        p.order_gain[1] <= exact + 1e-14 && p.order_gain[1] > exact - 1e-8,
        "{:?} vs {exact}",
        p.order_gain
    );
}

fn curve(id: &str, a: f64, b: f64, dt: f64) -> Subject {
    Subject::builder(id)
        .covariate("mass", 0., 10.)
        .bolus(0., 7., "load")
        .observation(0., 12., "measure")
        .observation(40., a, "measure")
        .observation(40. + dt, b, "measure")
        .build()
}

#[test]
fn conditional_slowest_pole_and_elapsed_time_constrain_both_limbs() {
    let mut sub = BOX;
    sub[1] = (0.1, 0.2);
    sub[2] = (4., 6.);
    sub[5] = (0.8, 1.2);
    let m = model(
        INDIRECT,
        vec![curve("first", 3., 9., 3.), curve("second", 11., 8., 1.)],
    );
    let p = m.ode_ordered_projection(&[0], &sub).unwrap();
    let broad = m.ode_ordered_projection(&[0], &BOX).unwrap();
    // The projected parameter box limits the slowest rate to 0.05.
    // From X/B=1/4, recovery in three time units can reach at most
    // 1/(1+3 exp(-0.18)) ≈ 0.285. This excludes 9/12 even though
    // the terminal filter with rate up to 0.4 would allow it.
    assert!(p.order_gain[0] > 6., "{:?}", p.order_gain);
    assert!(broad.order_gain[0] < 1e-9, "{:?}", broad.order_gain);
    // From 40 to 41 the input can grow by at most (41/40)^2.
    assert!(p.order_gain[1] > 1., "{:?}", p.order_gain);
    assert!(broad.order_gain[1] > 1., "{:?}", broad.order_gain);
}

#[test]
fn a_nonlinear_prefix_or_clipped_drive_does_not_inherit_the_pole_bounds() {
    let mut sub = BOX;
    sub[1] = (0.1, 0.2);
    sub[2] = (4., 6.);
    sub[5] = (0.8, 1.2);
    for source in [
        INDIRECT.replace("pool / vol - drive", "sqrt(pool / vol) - drive"),
        INDIRECT.replace("max(drive, 0.0)", "min(max(drive, 0.0), 0.2)"),
    ] {
        let m = model(
            &source,
            vec![curve("first", 3., 9., 3.), curve("second", 11., 8., 1.)],
        );
        let p = m.ode_ordered_projection(&[0], &sub).unwrap();
        assert_eq!(p.order_gain, [0., 0.], "{source}");
    }
}

#[test]
fn exact_equal_rates_with_shifted_pulses_and_unobserved_scaled_baselines() {
    // For X'=a*(B/(1+A exp(-at))-X), integrating directly gives
    // X/B=1-A exp(-at) log((exp(at)+A)/(1+A)). This witness has no
    // numerical ODE integration and is independent of the inequality.
    let scaled = SIMPLE.replace("out(measure) = response", "out(measure) = 2.0 * response");
    for a in [0.1_f64, 0.5, 1.] {
        let mut subjects = vec![];
        for amount in [0.001_f64, 0.2, 2., 1000.] {
            for measured in [true, false] {
                let id = format!("case_{}", subjects.len());
                let mut s = Subject::builder(&id).bolus(7., amount, "load");
                if measured {
                    s = s.observation(0., 16., "measure");
                }
                for t in [0.01, 0.5, 1., 2., 3., 5., 12.] {
                    let u = (a * t).exp();
                    let x = 16. * (1. - amount / u * ((u + amount) / (1. + amount)).ln());
                    s = s.observation(7. + t, x, "measure");
                }
                subjects.push(s.build());
            }
        }
        let m = model(&scaled, subjects);
        let p = m
            .ode_ordered_projection(&[0], &[(a, a), (a, a), (6., 10.)])
            .unwrap();
        assert!(
            p.order_gain.iter().all(|&x| x < 1e-12),
            "{:?}",
            p.order_gain
        );
    }
}

#[test]
#[ignore = "local synthetic timing check"]
fn timing_for_repeated_subcell_projections() {
    let clipped = INDIRECT.replace("max(drive, 0.0)", "min(max(drive, 0.0), 0.2)");
    for (name, source) in [("single-turn", clipped.as_str()), ("cascade", INDIRECT)] {
        let subjects = (0..32)
            .map(|case| {
                let id = format!("case_{case}");
                let mut s = Subject::builder(&id)
                    .covariate("mass", 0., 8. + case as f64 / 8.)
                    .bolus(0., 7., "load");
                for (j, y) in [12., 10., 8., 4., 7., 8., 10., 9.].into_iter().enumerate() {
                    s = s.observation(j as f64 * 8., y, "measure");
                }
                s.build()
            })
            .collect();
        let m = model(source, subjects);
        let since = std::time::Instant::now();
        for cell in 0..32 {
            let mut domain = BOX;
            domain[1] = (0.1, 0.12 + cell as f64 / 50.);
            domain[2] = (4., 6.);
            std::hint::black_box(m.ode_ordered_projection(&[0], &domain).unwrap());
        }
        eprintln!("{name} 32 projections of 32 x 8 in {:?}", since.elapsed());
    }
}
