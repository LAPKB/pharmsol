//! Regression tests for a repeated root of the oral one-compartment model.
use approx::assert_relative_eq;
use diffsol::{NalgebraContext, Vector};
use pharmsol::{simulator::V, *};

fn step(ka: f64, ke: f64, t: f64, infusion: f64) -> f64 {
    step_from(100.0, ka, ke, t, infusion)
}

fn step_from(gut: f64, ka: f64, ke: f64, t: f64, infusion: f64) -> f64 {
    let ctx = NalgebraContext::new();
    one_compartment_with_absorption(
        &V::from_vec(vec![gut, 0.0], ctx),
        &V::from_vec(vec![ka, ke], ctx),
        t,
        &V::from_vec(vec![infusion], ctx),
        &Covariates::new(),
    )[1]
}

#[test]
fn oral_amount_is_continuous_on_both_sides_of_equal_rates() {
    // Issue #428. The adjacent rates previously returned zero and five,
    // despite the same limiting amount to within a few ulps in each case.
    let k: f64 = 0.25;
    for ka in [k.next_down(), k, k.next_up()] {
        assert_relative_eq!(
            step_from(10.0, ka, k, 2.0, 0.0),
            5.0 * (-0.5_f64).exp(),
            max_relative = 2e-15
        );
    }

    // Central amounts from a high-precision evaluation of the Bateman function.
    // In the last pair the rate gap is tiny, but the elapsed time is large.
    for (ka, ke, t, expected) in [
        (0.2, 0.2, 1.0, 16.374615061559638),
        (0.1999999985098839, 0.2, 1.0, 16.374614951759288),
        (0.20000000149011612, 0.2, 1.0, 16.374615171359988),
        (0.2 - 1e-12, 0.2, 100.0, 4.122307245062616e-6),
        (0.2 + 1e-12, 0.2, 100.0, 4.1223072446916066e-6),
        (0.01, 1000.0, 1.0, 0.0009900597343465115),
        (1000.0, 0.01, 1.0, 99.00597343465115),
        (1e-14, 2e-14, 1e14, 23.254415793482963),
        (2e-14, 1e-14, 1e14, 46.508831586965926),
    ] {
        assert_relative_eq!(
            step(ka, ke, t, 0.0),
            expected,
            epsilon = 0.0,
            max_relative = 2e-14
        );
    }
}

#[test]
fn oral_clearance_and_rate_limits_only_apply_to_supported_inputs() {
    let ctx = NalgebraContext::new();
    let central = |cl, v| {
        one_compartment_cl_with_absorption(
            &V::from_vec(vec![10.0, 0.0], ctx),
            &V::from_vec(vec![0.25, cl, v], ctx),
            2.0,
            &V::from_vec(vec![0.0], ctx),
            &Covariates::new(),
        )[1]
    };
    assert_relative_eq!(
        central(2.0, 8.0),
        5.0 * (-0.5_f64).exp(),
        max_relative = 2e-15
    );
    assert_relative_eq!(
        central(0.0, 8.0),
        -10.0 * (-0.5_f64).exp_m1(),
        max_relative = 2e-15
    );
    // These divisions were indeterminate before extending the physical limits.
    for (cl, v) in [(0.0, 0.0), (0.0, -1.0), (-0.25, -1.0), (1.0, f64::INFINITY)] {
        assert!(central(cl, v).is_nan());
    }
    assert!(step(-0.25, -0.25, 2.0, 0.0).is_nan());
}

#[test]
fn oral_zero_time_and_zero_rate_limits() {
    assert_eq!(step(0.2, 0.2, 0.0, 3.0), 0.0);
    assert_eq!(step(0.0, 0.0, 2.0, 3.0), 6.0);
    assert_eq!(step_from(f64::MAX, 0.0, 0.0, 2.0, 0.0), 0.0);
    assert_relative_eq!(
        step(0.2, 0.0, 2.0, 3.0),
        6.0 - 100.0 * (-0.4_f64).exp_m1(),
        max_relative = 2e-15
    );
    assert_relative_eq!(step(0.0, 1e-20, 2.0, 3.0), 6.0, max_relative = 2e-15);
    assert_relative_eq!(
        step(0.0, 1e-200, 1e-123, 1.0),
        1e-123,
        epsilon = 0.0,
        max_relative = 2e-15
    );
}

#[test]
fn equal_rates_allow_changes_of_time_units() {
    let expected = 100.0 * 100.0 * (-100.0_f64).exp();
    for (k, t) in [(1e-300, 1e302), (1e300, 1e-298)] {
        assert_relative_eq!(
            step(k, k, t, 0.0),
            expected,
            epsilon = 0.0,
            max_relative = 3e-14
        );
    }
    assert_eq!(step(1e308, 1e308, 2.0, 0.0), 0.0);
    // The steady-state infusion amount would overflow, but this interval is short.
    assert_relative_eq!(step(0.0, 1e-200, 1e-80, 1e200), 1e120, max_relative = 2e-15);
}

#[test]
fn subnormal_factors_do_not_erase_the_absorbed_amount() {
    // High-precision references in units of the smallest subnormal. Each
    // case has a representable final amount even though a factor rounds to zero.
    let tiny = f64::from_bits(1);
    for (ka, ke, t, units) in [
        (1.0, 1.0, 746.0, 15677),
        (0.1, 1e15, 7083.0, 50),
        (tiny, tiny, 0.25, 25),
    ] {
        assert!((step(ka, ke, t, 0.0) - f64::from_bits(units)).abs() <= tiny);
    }
}

#[test]
fn oral_and_infusion_amounts_at_a_half_life() {
    // The two forms for exp(z) and 1 - exp(z) meet when each equals one half.
    let half_life = std::f64::consts::LN_2;
    for t in [half_life.next_down(), half_life, half_life.next_up()] {
        assert_relative_eq!(step(2.0, 1.0, t, 3.0), 51.5, max_relative = 3e-15);
        assert_relative_eq!(step(1.0, 2.0, t, 3.0), 26.125, max_relative = 3e-15);
    }
}

#[test]
fn repeated_oral_doses_with_infusion_at_equal_rates() -> Result<(), PharmsolError> {
    let model = analytical! {
        name: "oral_limits",
        params: [ka, ke, v],
        states: [gut, central],
        outputs: [cp],
        routes: [bolus(oral) -> gut, infusion(iv) -> central],
        structure: one_compartment_with_absorption,
        out: |x, _t, y| { y[cp] = x[central] / v; },
    };
    let subject = Subject::builder("repeated")
        .bolus(0.0, 100.0, "oral")
        .observation(1.0, 0.5, "cp")
        .infusion(2.0, 12.0, "iv", 2.0)
        .bolus(3.0, 50.0, "oral")
        .missing_observation(3.5, "cp")
        .missing_observation(6.0, "cp")
        .build();
    let k: f64 = 0.2;
    let predictions = model.predict(&subject, &[k, k, 25.0])?;
    let oral = |dose: f64, t: f64| dose * k * t * (-k * t).exp();
    let iv = |on: f64, off: f64| 6.0 / k * (1.0 - (-k * on).exp()) * (-k * off).exp();
    let expected = [
        oral(100.0, 1.0),
        oral(100.0, 3.5) + oral(50.0, 0.5) + iv(1.5, 0.0),
        oral(100.0, 6.0) + oral(50.0, 3.0) + iv(2.0, 2.0),
    ];
    let actual = predictions.flat_predictions();
    assert_eq!(actual.len(), expected.len());
    for (cp, amount) in actual.iter().zip(expected) {
        assert_relative_eq!(*cp, amount / 25.0, max_relative = 2e-14);
    }
    Ok(())
}
