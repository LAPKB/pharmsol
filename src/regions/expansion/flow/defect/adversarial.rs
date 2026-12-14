//! Exercise the shortcut itself. A successful generic fallback must not
//! mask a broken verifier in these tests.
use super::{comparison, Equation, Input::*, I, J, M, N};

#[test]
fn signed_clocked_transfer_covers_both_ends_of_the_input_interval() {
    // x' = -16 x / (1+t), y' = (c x - k y) / (1+t).
    // For T=1, x(T)=x0/2^16 and
    // y(T)=y0/2^k + c*x0*(2^-16 - 2^-k)/(k-16).
    // Both signs of c occur. The exact answers below are short dyadics.
    let rates = [16_u32, 17, 18, 20];
    let gains = [0., -4., 4., -4.];
    for n in 1..=N {
        let mut tape = vec![
            Clock(I::ONE, I::ONE),
            X(0),
            Fixed(I::point(-16.)),
            Mul(1, 2),
            Div(3, 0),
        ];
        let mut outputs = vec![4];
        let mut start = vec![J::constant(I::new(0.875, 1.125))];
        for i in 1..n {
            let k = tape.len();
            tape.extend([
                X(i),
                Fixed(I::point(-f64::from(rates[i]))),
                Mul(k, k + 1),
                Fixed(I::point(gains[i])),
                Mul(1, k + 3),
                Add(k + 2, k + 4),
                Div(k + 5, 0),
            ]);
            outputs.push(k + 6);
            start.push(J::constant(I::point(i as f64 - 2.)));
        }
        let eq = Equation {
            tape,
            outputs: &outputs,
        };
        let mut attempts = 0;
        let y = eq
            .integrate(&start, I::ZERO, I::ONE, 1e-10, 512, &mut attempts)
            .unwrap();
        assert!(attempts > 1);
        for x0 in [0.875, 1.125] {
            assert!(y[0].value.contains(x0 / 65536.));
            for i in 1..n {
                let b = 1. / f64::from(1u32 << rates[i]);
                let exact = (i as f64 - 2.) * b
                    + gains[i] * x0 * (1. / 65536. - b) / f64::from(rates[i] - 16);
                assert!(
                    y[i].value.contains(exact),
                    "{n} {i} {exact} {:?}",
                    y[i].value
                );
            }
        }
    }
}

#[test]
fn nonlinear_rational_field_with_exact_coupled_solution() {
    // x' = -32 x^2 / (1 + (1+16 t)x), x(0)=1, so x(t)=1/(1+16t).
    // The remaining channels move by a signed multiple of x(t)-1.
    for n in 1..=N {
        let mut tape = vec![
            X(0),
            Clock(I::ONE, I::point(16.)),
            Mul(0, 1),
            Fixed(I::ONE),
            Add(2, 3),
            Mul(0, 0),
            Fixed(I::point(-32.)),
            Mul(5, 6),
            Div(7, 4),
        ];
        let mut outputs = vec![8];
        let gains = [1., 0.125, -0.25, 0.0625];
        for &c in &gains[1..n] {
            let k = tape.len();
            tape.extend([Fixed(I::point(c)), Mul(k, 8)]);
            outputs.push(k + 1);
        }
        let eq = Equation {
            tape,
            outputs: &outputs,
        };
        let mut initial = vec![J::constant(I::ZERO); n];
        initial[0] = J::constant(I::ONE);
        let y = eq
            .integrate(&initial, I::ZERO, I::point(15. / 16.), 1e-10, 512, &mut 0)
            .unwrap();
        for i in 0..n {
            let target = initial[i].value.lower() - gains[i] * (15. / 16.);
            assert!(
                y[i].value.contains(target),
                "{n} {i} {target} {:?}",
                y[i].value
            );
        }
    }
}

#[test]
fn rational_cancellation_must_not_erase_a_pole_on_the_tube() {
    // Candidate p(t)=t appears exact after clearing denominators in
    // 1 + 1/(1/(p-c)) - (p-c). The original inner division can fail.
    let mut origin = [I::ZERO; N];
    origin[0] = I::symmetric(1. / 1024.);
    let mut path = [[0.; M]; N];
    path[0][0] = 0.5;
    for c in [0., 0.25, 1., 1. + 1. / 2048.] {
        let eq = Equation {
            tape: vec![
                X(0),
                Fixed(I::point(c)),
                Sub(0, 1),
                Fixed(I::ONE),
                Div(3, 2),
                Div(3, 4),
                Sub(5, 2),
                Add(6, 3),
            ],
            outputs: &[7],
        };
        // The last pole lies off the nominal trajectory but inside the
        // incoming uncertainty. Only the original tube check catches it.
        assert!(eq.residual(origin, I::ZERO, I::ONE, &path).is_some());
        assert!(eq.verify(origin, I::ZERO, I::ONE, &path).is_none());
    }
}

#[test]
fn discarded_overflow_and_degree_overflow_both_decline_the_shortcut() {
    let overflow = Equation {
        tape: vec![Fixed(I::ZERO), X(0), Fixed(I::point(f64::MAX)), Mul(1, 2)],
        outputs: &[0],
    };
    let mut initial = [I::ZERO; N];
    initial[0] = I::point(2.);
    assert!(overflow
        .verify(initial, I::ZERO, I::ONE, &[[0.; M]; N])
        .is_none());
    // Degree 16*M exceeds the 8*M cap, even with a tiny top coefficient.
    let power = Equation {
        tape: vec![X(0), Mul(0, 0), Mul(1, 1), Mul(2, 2), Mul(3, 3)],
        outputs: &[4],
    };
    let mut path = [[0.; M]; N];
    path[0][M - 1] = 1e-17;
    assert!(power.residual(initial, I::ZERO, I::ONE, &path).is_none());
}

#[test]
fn dissipative_component_can_reach_another_component_with_opposite_sign() {
    // The absolute-value comparison transfers mass at rate r. A unit
    // initial error and a unit source leave at most 2/r in component 0
    // at time one, since exp(-r) <= 1/r. The remainder reaches component 1.
    for k in [4, 16, 32, 48, 55] {
        let r = (1_u64 << k) as f64;
        let mut jac = [[I::ZERO; N]; N];
        jac[0][0] = I::point(-r);
        jac[1][0] = I::point(-r);
        let mut e = [I::ZERO; N];
        e[0] = I::ONE;
        let b = comparison::transport(2, &jac, I::ONE, &e, &e).unwrap();
        assert!(b.end[1] >= 2. - 2. / r);
        assert!(b.local[1] >= 1. - 1. / r);
        assert!(b.tube[1] >= b.end[1]);
    }
}
