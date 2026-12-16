//! Check the verifier directly, so an ordinary integration fallback
//! cannot mask a change in the comparison proof.
use super::{comparison, Equation, Input::*, I, J, N};

fn scale(k: i32) -> f64 {
    f64::from_bits(((1023 + k) as u64) << 52)
}

#[test]
fn signed_transfer_survives_extreme_dyadic_changes_of_state_units() {
    // M = [-r,0; r,0], e(0) = b = (1,0). Error mass = 1+t.
    // e_x(1) = 1/r+(1-1/r) exp(-r), e_y(1) = 2-e_x(1).
    // For r=16, 0 < exp(-r) < 2^-16, giving dyadic lower bounds.
    for k in [-500, -160, -80, 0, 80, 160, 500] {
        let s = scale(k);
        let mut jac = [[I::ZERO; N]; N];
        jac[0][0] = I::point(-16.);
        jac[1][0] = I::point(-16. * s);
        let mut source = [I::ZERO; N];
        source[0] = I::ONE;
        let bound = comparison::transport(2, &jac, I::ONE, &source, &source).unwrap();
        assert!(bound.end[0] >= 1. / 16.);
        assert!(bound.tube[1] < 2. * s);
        assert_eq!(bound.tube[1], bound.end[1]);
        assert!(bound.end[1] >= (2. - 1. / 16. - scale(-16)) * s);
        assert!(bound.local[1] >= (1. - 1. / 16.) * s);
        assert!(bound.tube[0] >= 1.);
        assert!(bound.tube[1] >= (2. - 1. / 16. - scale(-16)) * s);
    }
}

#[test]
fn diagonal_scaling_cannot_override_a_genuine_growth_limit() {
    for k in [-500, -40, 0, 40, 500] {
        let s = scale(k);
        let mut jac = [[I::ZERO; N]; N];
        jac[0][0] = I::point(-1.);
        jac[1][1] = I::point(-1.);
        jac[0][1] = I::point(8. * s);
        jac[1][0] = I::point(8. / s);
        // Similarity leaves the positive eigenvalue +7 unchanged.
        let source = [I::ONE; N];
        assert!(comparison::transport(2, &jac, I::ONE, &source, &source).is_none());
    }
}

#[test]
fn an_unreachable_state_gets_no_matrix_tail_from_another_channel() {
    let mut jac = [[I::ZERO; N]; N];
    jac[0][0] = I::point(-16.);
    let mut source = [I::ZERO; N];
    source[0] = I::point(scale(160));
    let out = comparison::transport(2, &jac, I::ONE, &source, &source).unwrap();
    assert_eq!(out.end[1], 0.);
    assert_eq!(out.local[1], 0.);
}

#[test]
fn coupled_nonlinear_path_has_the_same_physical_endpoint_after_rescaling() {
    // X=sx*x, Y=sy*y, x'=-32 x^2/(1+(1+16 t)x), y'=-x'/4.
    // x(t)=1/(1+16 t) and y(t)=1/4+(1-x(t))/4.
    for a in [-80, 0, 80] {
        for b in [-80, 0, 80] {
            let sx = scale(a);
            let sy = scale(b);
            let tape = vec![
                X(0),
                Fixed(I::point(sx)),
                Div(0, 1),
                Clock(I::ONE, I::point(16.)),
                Mul(2, 3),
                Fixed(I::ONE),
                Add(4, 5),
                Mul(2, 2),
                Fixed(I::point(-32.)),
                Mul(7, 8),
                Div(9, 6),
                Mul(1, 10),
                Fixed(I::point(-0.25 * sy)),
                Mul(12, 10),
            ];
            let eq = Equation {
                tape,
                outputs: &[11, 13],
            };
            let start = [J::constant(I::point(sx)), J::constant(I::point(0.25 * sy))];
            let mut attempts = 0;
            let y = eq
                .integrate(
                    &start,
                    I::ZERO,
                    I::point(15. / 16.),
                    1e-12,
                    512,
                    &mut attempts,
                )
                .unwrap();
            assert!(attempts <= 64, "{a} {b} {attempts}");
            for (j, s, exact) in [(0, sx, 1. / 16.), (1, sy, 0.25 + 15. / 64.)] {
                assert!(
                    y[j].value.contains(exact * s),
                    "{a} {b} {j} {:?}",
                    y[j].value
                );
                let physical = y[j].value / I::point(s);
                assert!(
                    physical.upper() - physical.lower() < 1e-8,
                    "{a} {b} {j} {physical:?}"
                );
            }
        }
    }
}

#[test]
fn disconnected_zero_error_does_not_inflate_a_nearby_pole() {
    // x'=-16x/(1+t), y'=0/(y+s). The second channel stays exactly
    // zero. The literal denominator must still be checked when s=0.
    for s in [scale(-500), scale(-80), 0.] {
        let eq = Equation {
            tape: vec![
                X(0),
                Fixed(I::point(-16.)),
                Mul(0, 1),
                Clock(I::ONE, I::ONE),
                Div(2, 3),
                X(1),
                Fixed(I::point(s)),
                Add(5, 6),
                Fixed(I::ZERO),
                Div(8, 7),
            ],
            outputs: &[4, 9],
        };
        let start = [J::constant(I::ONE), J::constant(I::ZERO)];
        let answer = eq.integrate(&start, I::ZERO, I::ONE, 1e-12, 512, &mut 0);
        if s == 0. {
            assert!(answer.is_none());
        } else {
            let end = answer.unwrap();
            assert!(end[0].value.contains(scale(-16)));
            assert_eq!(end[1].value, I::ZERO);
        }
    }
}

#[test]
fn homogeneous_disconnected_growth_requires_an_exact_zero_source() {
    let mut jac = [[I::ZERO; N]; N];
    jac[0][0] = I::point(-16.);
    jac[0][1] = I::point(32.);
    jac[1][1] = I::point(32.);
    let mut input = [I::ZERO; N];
    input[0] = I::ONE;
    let zero = [I::ZERO; N];
    let b = comparison::transport(2, &jac, I::ONE, &input, &zero).unwrap();
    assert_eq!(b.tube[1], 0.);
    jac[1][0] = I::point(f64::from_bits(1));
    assert!(comparison::transport(2, &jac, I::ONE, &input, &zero).is_none());
    jac[1][0] = I::ZERO;
    input[1] = I::point(f64::from_bits(1));
    assert!(comparison::transport(2, &jac, I::ONE, &input, &zero).is_none());
}

#[test]
fn a_damped_receiver_can_peak_before_the_endpoint() {
    // p' = [-16,0;16,-16] p, p(0) = (1,0).
    // p_2(t) = 16t exp(-16t), peaking at t=1/16.
    let mut jac = [[I::ZERO; N]; N];
    jac[0][0] = I::point(-16.);
    jac[1][0] = I::point(16.);
    jac[1][1] = I::point(-16.);
    let mut input = [I::ZERO; N];
    input[0] = I::ONE;
    let b = comparison::transport(2, &jac, I::ONE, &input, &[I::ZERO; N]).unwrap();
    assert!(b.tube[1] >= 1. / 3. && b.tube[1] < 1.01);
    assert!(b.end[1] < 0.001);
}
