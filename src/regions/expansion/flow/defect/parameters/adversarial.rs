//! Adversarial tests that call the parameter-box shortcut directly.
use super::super::{Segment, I, J};
use super::integrate;
use crate::regions::{
    affine::A,
    compiler::{Op::*, Program},
    Integration, Settings,
};

fn run(c: f64, variable_clock: bool, invalid: bool) -> Option<Vec<J>> {
    // At v=0 the nominal x=1/(1+t)^128 always avoids c>1. The signed
    // curvature of x(0)=1+v² can still put a pole inside the box.
    // 1/(1/(x-c))-(x-c) cancels formally wherever it is defined.
    let mut rhs = Program {
        ops: vec![
            State(0),
            Constant(c),
            Sub(0, 1),
            Constant(1.),
            Div(3, 2),
            Div(3, 4),
            Sub(5, 2),
            Time,
            Add(3, 7),
            Constant(-128.),
            Mul(9, 0),
            Div(10, 8),
            Add(11, 6),
        ],
        results: vec![12],
    };
    if invalid {
        rhs.ops.extend([Constant(-1.), Ln(13)]);
    }
    let at = Settings {
        scalar_duration: None,
        time: A::zero(),
        rates: vec![],
        covariates: vec![],
    };
    let v = [I::symmetric(0.5)];
    let segment = Segment {
        rhs: &rhs,
        params: &[],
        at: &at,
        v: &v,
        config: Integration {
            remainder_target: 1e-10,
            ..Default::default()
        },
    };
    let mut x = J::zero(1);
    x.value = I::ONE;
    x.curvature[0] = I::ONE;
    let mut clock = J::constant(I::ONE);
    if variable_clock {
        clock = J::zero(1);
        clock.value = I::ONE;
        clock.curvature[0] = I::point(f64::from_bits(1));
    }
    integrate(&segment, &[x], &J::constant(I::ZERO), &clock, &mut 0)
}

#[test]
fn a_box_only_pole_survives_rational_cancellation() {
    assert!(run(1.125, false, false).is_none());
    assert!(run(4., false, true).is_none());
    assert!(run(4., true, false).is_none());
    let y = run(4., false, false).unwrap();
    let exact = f64::from_bits((1023 - 128) << 52);
    assert!(y[0].value.contains(exact));
    for v in [-0.5, 0., 0.5] {
        assert!(y[0].range(&[I::point(v)]).contains(exact * (1. + v * v)));
    }
}

#[test]
fn shared_parameter_directions_preserve_a_nonlinear_transfer() {
    // x'=-2 r x² / (1 + (1+rt)x), y'=2 g x x'.
    // x(T)=1/(1+rT), y(T)=B+g(x(T)²−1).
    // r, g and the initial B all vary with the same signed displacements.
    let rhs = Program {
        ops: vec![
            State(0),
            Time,
            Parameter(0),
            Parameter(1),
            Constant(1.),
            Mul(1, 2),
            Add(4, 5),
            Mul(6, 0),
            Add(4, 7),
            Square(0),
            Constant(-2.),
            Mul(10, 2),
            Mul(11, 9),
            Div(12, 8),
            Constant(2.),
            Mul(14, 3),
            Mul(15, 0),
            Mul(16, 13),
        ],
        results: vec![13, 17],
    };
    let affine = |a: f64, b: f64, c: f64| {
        let mut y = J::zero(2);
        y.value = I::point(a);
        y.gradient[0] = I::point(b);
        y.gradient[1] = I::point(c);
        y
    };
    let params = [affine(127., 4., -2.), affine(-0.25, 0.125, 0.0625)];
    let mut b = affine(0.75, -0.25, 0.125);
    b.curvature[1] = I::point(0.25);
    let at = Settings {
        scalar_duration: None,
        time: A::zero(),
        rates: vec![],
        covariates: vec![],
    };
    let v = [I::symmetric(1. / 16.), I::symmetric(1. / 32.)];
    let segment = Segment {
        rhs: &rhs,
        params: &params,
        at: &at,
        v: &v,
        config: Integration {
            remainder_target: 1e-10,
            ..Default::default()
        },
    };
    let y = integrate(
        &segment,
        &[J::constant(I::ONE), b],
        &J::constant(I::ZERO),
        &J::constant(I::ONE),
        &mut 0,
    )
    .unwrap();
    let x0 = 1. / 128.;
    let square = x0 * x0;
    assert!(y[0].value.contains(x0));
    assert!(y[1].value.contains(0.75 - 0.25 * (square - 1.)));
    for (j, dr, dg, db) in [(0, 4., 0.125, -0.25), (1, -2., 0.0625, 0.125)] {
        let dx = -dr * square;
        let dy = db + dg * (square - 1.) - 0.5 * x0 * dx;
        assert!(y[0].gradient[j].contains(dx));
        assert!(y[1].gradient[j].contains(dy));
    }
    for p in [-1. / 16., 0., 1. / 16.] {
        for q in [-1. / 32., 0., 1. / 32.] {
            let u = [I::point(p), I::point(q)];
            let x = I::ONE / I::point(128. + 4. * p - 2. * q);
            let gain = I::point(-0.25 + 0.125 * p + 0.0625 * q);
            let initial = I::point(0.75 - 0.25 * p + 0.125 * q + 0.5 * p * q);
            let target = initial + gain * (x.square() - I::ONE);
            for (bound, truth) in [(y[0].range(&u), x), (y[1].range(&u), target)] {
                assert!(bound.contains(truth.lower()) && bound.contains(truth.upper()));
            }
        }
    }
}
// The exact flow is x(t)=p for p=1+v². An invalid expression
// multiplied by zero must still block the shortcut. Its input can meet
// the boundary only on the last clock tick, or away from the anchor.
fn safe_on_panel(
    boxed: bool,
    source: crate::regions::compiler::Op,
    limit: f64,
    shape: usize,
) -> bool {
    let mut p = J::constant(I::ONE);
    if boxed {
        p = J::zero(1);
        p.value = I::ONE;
        p.curvature[0] = I::ONE;
    }
    let at = Settings {
        scalar_duration: None,
        time: A::zero(),
        rates: vec![],
        covariates: vec![],
    };
    let mut rhs = Program {
        ops: vec![
            State(0),
            Parameter(0),
            Sub(0, 1),
            Constant(-32.),
            Mul(2, 3),
            Square(2),
            Add(4, 5),
            Constant(0.),
            Constant(1.),
            Constant(limit),
            source,
            Sub(9, 10),
        ],
        results: vec![],
    };
    match shape {
        0 => rhs.ops.extend([Ln(11), Exp(12)]),
        1 => rhs.ops.extend([Sqrt(11), Square(12)]),
        2 => rhs.ops.extend([Div(8, 11), Sin(12, 14), Cos(12, 13)]),
        3 => rhs
            .ops
            .extend([Constant(0.75), PowLog(11, 12), Mul(13, 12), Exp(14)]),
        _ => unreachable!(),
    }
    let end = rhs.ops.len();
    rhs.ops.extend([Mul(7, end - 1), Add(6, end)]);
    rhs.results.push(end + 1);
    let params = [p];
    let v = [I::symmetric(0.5)];
    let seg = Segment {
        rhs: &rhs,
        params: &params,
        at: &at,
        v: if boxed { &v } else { &[] },
        config: Integration {
            remainder_target: 1e-10,
            ..Default::default()
        },
    };
    let result = if boxed {
        integrate(
            &seg,
            &params,
            &J::constant(I::ZERO),
            &J::constant(I::ONE),
            &mut 0,
        )
    } else {
        super::super::integrate(&seg, &params, I::ZERO, I::ONE, &mut 0)
    };
    if let Some(y) = result {
        assert!(y[0].value.contains(1.));
        if boxed {
            assert!(y[0].range(&[I::point(0.5)]).contains(1.25));
        }
        return true;
    }
    false
}

#[test]
fn continuous_domains_include_the_terminal_clock_and_chart_faces() {
    for boxed in [false, true] {
        for shape in 0..4 {
            for source in [Time, State(0), Parameter(0)] {
                assert!(safe_on_panel(boxed, source, 4., shape));
            }
            // The logarithm and reciprocal have true terminal singularities.
            // Fractional powers and square roots need a negative input here.
            let cap = if shape == 1 || shape == 3 { 0.875 } else { 1. };
            assert!(!safe_on_panel(boxed, Time, cap, shape));
            if boxed {
                for source in [State(0), Parameter(0)] {
                    assert!(!safe_on_panel(true, source, 1.125, shape));
                }
            }
        }
    }
}

#[test]
fn parameter_sweep_replays_its_exact_work_limit() {
    // Smooth time-dependent rate, x(t) = (1 + t)^p for p near -32.
    let rhs = Program {
        ops: vec![
            State(0),
            Parameter(0),
            Time,
            Constant(1.),
            Add(2, 3),
            Mul(0, 1),
            Div(5, 4),
        ],
        results: vec![6],
    };
    let at = Settings {
        scalar_duration: None,
        time: A::zero(),
        rates: vec![],
        covariates: vec![],
    };
    let v = [I::symmetric(0.01)];
    let params = [J::parameter(-32., 0, 1)];
    let replay = |max_attempts| {
        let segment = Segment {
            rhs: &rhs,
            params: &params,
            at: &at,
            v: &v,
            config: Integration {
                max_attempts,
                ..Default::default()
            },
        };
        let mut attempts = 0;
        let result = integrate(
            &segment,
            &[J::constant(I::ONE)],
            &J::constant(I::ZERO),
            &J::constant(I::ONE),
            &mut attempts,
        );
        (result, attempts)
    };
    let (result, n) = replay(8192);
    assert!(result.as_ref().unwrap()[0].value.contains(2_f64.powi(-32)));
    assert!(n > 1);
    let (exact, charged) = replay(n);
    assert_eq!(exact, result);
    assert_eq!(charged, n);
    assert_eq!(replay(n - 1), (None, n - 1));
}
