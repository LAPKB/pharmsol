use super::{comparison, Equation, Input::*, I, M, N};

fn model_decay(rate: f64) -> Equation<'static> {
    Equation {
        tape: vec![
            X(0),
            Fixed(I::point(rate)),
            Fixed(I::ONE),
            Add(2, 0),
            Mul(0, 1),
            Div(4, 3),
            Fixed(I::ZERO),
            Sub(6, 5),
        ],
        outputs: &[7],
    }
}

#[test]
fn derivative_of_affine_ratio_keeps_the_cancelled_coordinate() {
    let eq = model_decay(33.);
    let x = [I::new(0., 512.); N];
    let row = eq.jacobian(I::ZERO, &x).unwrap()[0];
    assert!(row[0].upper() < 0. && row[0].lower() >= -33.00000000001);
    for j in 0..=512 {
        assert!(row[0].contains(-33. / f64::from(j + 1).powi(2)));
    }
    assert!(eq.jacobian(I::ZERO, &[I::new(-1., 1.); N]).is_none());
    // Numerator and denominator use both state variables.
    let f = Equation {
        tape: vec![
            X(0),
            X(1),
            Fixed(I::ONE),
            Add(1, 2),
            Add(0, 3),
            Sub(0, 1),
            Div(5, 4),
        ],
        outputs: &[6, 1],
    };
    let jac = f.jacobian(I::ZERO, &x).unwrap();
    for a in 0..=32 {
        for b in 0..=32 {
            let (s, t) = (f64::from(16 * a), f64::from(16 * b));
            let den = (s + t + 1.).powi(2);
            assert!(jac[0][0].contains((1. + 2. * t) / den));
            assert!(jac[0][1].contains(-(1. + 2. * s) / den));
        }
    }
}

#[test]
fn nonsingular_endpoints_do_not_hide_an_interior_pole() {
    let eq = Equation {
        tape: vec![
            X(0),
            Fixed(I::ZERO),
            Clock(I::point(-0.2), I::ONE),
            Div(1, 2),
            Add(0, 3),
        ],
        outputs: &[4],
    };
    assert!(eq
        .verify([I::ZERO; N], I::ZERO, I::ONE, &[[0.; M]; N])
        .is_none());
    // Even a completely discarded operation still needs a defined argument.
    let discarded = Equation {
        outputs: &[1],
        ..eq
    };
    assert!(discarded
        .verify([I::ZERO; N], I::ZERO, I::ONE, &[[0.; M]; N])
        .is_none());
    let q = Equation {
        tape: vec![X(0), Fixed(I::ZERO), Fixed(I::ONE), Add(0, 2), Div(1, 3)],
        outputs: &[4],
    };
    let mut origin = [I::ZERO; N];
    origin[0] = I::new(-1., 1.);
    assert!(q.verify(origin, I::ZERO, I::ONE, &[[0.; M]; N]).is_none());
}

#[test]
fn comparison_scales_the_fast_mode_without_losing_its_sign() {
    let mut a = [[I::ZERO; N]; N];
    for k in -8..=42 {
        let r = 2_f64.powi(k);
        a[0][0] = I::point(-r);
        let b = comparison::transport(1, &a, I::ONE, &[I::ONE; N], &[I::ONE; N]).unwrap();
        let phi = -(-r).exp_m1() / r;
        assert!(
            b.local[0] >= phi && b.local[0] <= phi * (1. + 1e-10),
            "{k} {}",
            b.local[0]
        );
        assert!(b.end[0] >= (-r).exp() + phi);
        assert!(b.tube[0] >= 1.);
    }
    a[0][0] = I::point(2.);
    let b = comparison::transport(1, &a, I::ONE, &[I::ONE; N], &[I::ONE; N]).unwrap();
    assert!(b.end[0] >= 2_f64.exp() + 0.5 * 2_f64.exp_m1());
    a[0][0] = I::point(8.);
    assert!(comparison::transport(1, &a, I::ONE, &[I::ONE; N], &[I::ONE; N]).is_none());
}

#[test]
fn perturbed_polynomial_cannot_hide_a_constant_bias() {
    // x' = -100x/(1+x), candidate centred slightly away from the zero solution.
    let eq = model_decay(100.);
    let mut path = [[0.; M]; N];
    path[0][2] = 1e-6;
    let answer = eq.verify([I::ZERO; N], I::ZERO, I::ONE, &path).unwrap();
    assert!(answer.end[0].contains(0.) && answer.local > 1e-7);
    path[0][0] = f64::INFINITY;
    assert!(eq.verify([I::ZERO; N], I::ZERO, I::ONE, &path).is_none());
}

#[test]
fn independent_residual_samples_on_an_arbitrary_polynomial() {
    let eq = Equation {
        tape: vec![
            X(0),
            Clock(I::ONE, I::point(2.)),
            Fixed(I::ONE),
            Add(0, 2),
            Mul(0, 1),
            Div(4, 3),
        ],
        outputs: &[5],
    };
    let mut path = [[0.; M]; N];
    for (j, a) in path[0].iter_mut().enumerate() {
        *a = 0.01 * ((j + 3) as f64).sin();
    }
    let x = [I::point(2.5); N];
    let cert = eq
        .residual(x, I::point(0.75), I::point(0.5), &path)
        .unwrap();
    for j in 0..8192 {
        let angle = (j as f64 + 0.5) * std::f64::consts::PI / 8192.;
        let u = angle.cos();
        let t = 0.75 + 0.25 * (1. + u);
        let mut y = 2.5;
        let mut d = 0.;
        for (k, c) in (1..=M).zip(path[0]) {
            y += c * ((angle * k as f64).cos() - (-1_f64).powi(k as i32));
            d += c * k as f64 * (angle * k as f64).sin() / angle.sin();
        }
        let defect = 2. * d - 0.5 * (1. + 2. * t) * y / (1. + y);
        assert!(cert.range[0].contains(y));
        assert!(cert.error[0].upper() >= defect.abs());
    }
}
