use super::*;
use crate::regions::{affine::A, compiler::Op, Settings};

fn bits(x: I) -> [u64; 2] {
    [x.lower().to_bits(), x.upper().to_bits()]
}

fn coefficients(x: &J) -> Vec<[u64; 2]> {
    std::iter::once(x.value)
        .chain(x.gradient.iter().copied())
        .chain(x.curvature.iter().copied())
        .map(bits)
        .collect()
}

fn run(p: &Program, n: usize, order: usize, signed: bool, expect_success: bool) {
    for variable in [false, true] {
        run_with_clock(p, n, order, signed, expect_success, variable);
    }
}

fn run_with_clock(
    p: &Program,
    n: usize,
    order: usize,
    signed: bool,
    expect_success: bool,
    variable: bool,
) {
    let v = (0..n)
        .map(|j| I::new(-0.006, 0.001 * (j + 1) as f64))
        .collect::<Vec<_>>();
    let mut time = J::parameter(0.125, 0, n);
    time.gradient[0] = I::point(-0.2);
    let mut h = J::parameter(0.25, n - 1, n);
    h.curvature[0] = I::new(-0.003, 0.004);
    if !variable {
        h = J::constant(h.value);
    }
    let at = Settings {
        time: A::zero(),
        scalar_duration: None,
        rates: vec![I::point(0.02)],
        covariates: vec![(I::ONE, I::point(-0.02))],
    };
    let pars = [J::parameter(1.3, 0, n), J::parameter(0.75, n - 1, n)];
    let inp = Inputs {
        params: &pars,
        at: &at,
        time: &time,
        h: &h,
        nonnegative: &[],
    };
    let mut states = vec![J::parameter(0.72, 0, n), J::parameter(0.31, n - 1, n)];
    for j in 2..p.results.len() {
        states.push(J::parameter(0.4 + (j as f64) / 10., j % n, n));
    }
    for u in &mut states {
        for (i, c) in u.curvature.iter_mut().enumerate() {
            *c = I::point(((i + 1) as f64) / 200.);
        }
    }
    let count = if signed { states.len() } else { 0 };
    let delta = states[..count]
        .iter()
        .map(|u| u.map(|_| I::new(-1e-5, 1e-5)))
        .collect::<Vec<_>>();
    let packed = delta.iter().map(Jet::pack).collect::<Vec<_>>();
    let a = Algebra {
        v: &v,
        delta: &delta,
    };
    let fast = Inline::new(&v, &packed).unwrap();
    let direct = states.iter().enumerate().map(|(i, state)| {
        let mut transfer = vec![I::ZERO; count];
        if signed {
            transfer[i] = I::ONE;
        }
        Core {
            base: state.clone(),
            transfer,
        }
    });
    let inline = states.iter().enumerate().map(|(i, state)| {
        let mut core = Inline::jet(state);
        core.count = count;
        if signed {
            core.t[i] = I::ONE;
        }
        core
    });
    let expected = inp.run(p, direct, &a, order);
    let actual = inp.run_with(p, inline, &fast, order);
    assert_eq!(expected.is_some(), expect_success);
    assert_eq!(expected.is_some(), actual.is_some());
    if let (Some(expected), Some(actual)) = (expected, actual) {
        assert_eq!(expected.len(), actual.len());
        for (e, m) in expected.iter().zip(actual) {
            assert_eq!(e.len(), m.len());
            for (u, w) in e.iter().zip(m) {
                let t = w.core.unpack();
                assert_eq!(coefficients(&u.core.base), coefficients(&t.base));
                assert_eq!(
                    u.core
                        .transfer
                        .iter()
                        .copied()
                        .map(bits)
                        .collect::<Vec<_>>(),
                    t.transfer.into_iter().map(bits).collect::<Vec<_>>()
                );
                assert_eq!(coefficients(u.full()), coefficients(&w.full.unpack()));
                assert_eq!(bits(u.range()), bits(Inline::range(&w)));
            }
        }
    }
}

#[test]
fn full_taylor_columns_match_dynamic_at_every_degree() {
    use Op::*;
    let p = Program {
        ops: vec![
            State(0),
            State(1),
            Time,
            Parameter(0),
            Parameter(1),
            Constant(2.),
            Add(1, 5),
            Div(0, 6),
            Mul(7, 3),
            Square(7),
            Sin(2, 11),
            Cos(2, 10),
            Mul(10, 9),
            Sub(8, 12),
            Covariate(0),
            Mul(14, 13),
            PowLog(6, 4),
            Mul(16, 4),
            Exp(17),
            Sqrt(6),
            Div(19, 18),
            Ln(6),
            Sub(21, 20),
            Rate(0),
            Add(22, 23),
            Mul(11, 24),
        ],
        results: vec![15, 25],
    };
    for n in 1..=D {
        for order in [0, 1, 7] {
            for signed in [false, true] {
                run(&p, n, order, signed, true);
            }
        }
    }
}

#[test]
fn zero_multiplier_cannot_hide_a_branch_or_domain_failure() {
    use Op::*;
    for op in [Div(0, 4), Ln(4), Sqrt(4), Min(0, 3)] {
        let p = Program {
            ops: vec![
                State(0),
                State(1),
                Constant(0.),
                Constant(0.72),
                Sub(0, 3),
                op,
                Mul(2, 5),
            ],
            results: vec![6, 1],
        };
        for signed in [false, true] {
            run(&p, 3, 7, signed, false);
        }
    }
}

#[test]
fn storage_limits_only_select_the_arithmetic_backend() {
    let code = Program {
        ops: vec![Op::Constant(2.)],
        results: vec![0],
    };
    let clock = J::constant(I::ZERO);
    let at = Settings {
        time: A::zero(),
        scalar_duration: None,
        rates: vec![],
        covariates: vec![],
    };
    let inputs = Inputs {
        params: &[],
        at: &at,
        time: &clock,
        h: &clock,
        nonnegative: &[],
    };
    let state = vec![clock.clone(); S + 1];
    let v = vec![I::symmetric(0.1); D + 1];
    assert!(Inputs::compact(&code, &state[..S], &v[..D], 8));
    assert!(!Inputs::compact(&code, &[], &v[..D], MAX_ROWS + 1));
    let huge = [I::symmetric(f64::MAX)];
    for (x, radii) in [
        (&state[..S], &v[..]),
        (&state[..], &v[..D]),
        (&state[..S], &huge[..]),
    ] {
        assert!(!Inputs::compact(&code, x, radii, 0));
        assert_eq!(inputs.eval(&code, x, radii).unwrap()[0].value, I::point(2.));
    }
}

#[test]
fn unused_overflow_in_intermediate_cannot_be_cancelled() {
    use Op::*;
    let p = Program {
        ops: vec![
            State(0),
            State(1),
            Constant(f64::MAX),
            Square(2),
            Constant(0.),
            Mul(4, 3),
        ],
        results: vec![5, 1],
    };
    for signed in [false, true] {
        run(&p, D, 1, signed, false);
    }
}

#[test]
fn signed_transfer_can_use_every_state_and_parameter_channel() {
    use Op::*;
    let p = Program {
        ops: vec![
            State(0),
            State(1),
            State(2),
            State(3),
            Parameter(0),
            Parameter(1),
            Constant(2.),
            Add(1, 6),
            Div(3, 7),
            Mul(0, 4),
            Sub(8, 9),
            Sub(9, 1),
            Add(11, 2),
            Mul(2, 0),
            Mul(3, 5),
            Sub(13, 14),
            Div(14, 7),
            Sub(16, 0),
        ],
        results: vec![10, 12, 15, 17],
    };
    for n in [3, D] {
        for signed in [false, true] {
            run(&p, n, 12, signed, true);
        }
    }
}

#[test]
fn branch_and_ratio_consumers_keep_the_same_series() {
    use pharmsol_dsl::{AnalyzedBinaryOp as Binary, MathFunction as Math};
    use Op::*;
    let p = Program {
        ops: vec![
            State(0),
            State(1),
            Constant(1.0),
            Parameter(1),
            Compare(Binary::Gt, 0, 1),
            Select(4, 0, 1),
            Integral(Math::Floor, 0),
            Add(5, 6),
            Min(0, 1),
            Max(7, 8),
            HillRatio(9, 3),
            HillFraction(9, 10),
            Add(11, 2),
            Div(0, 12),
            Square(1),
            Sub(14, 13),
            Mul(15, 9),
            Sub(13, 16),
        ],
        results: vec![16, 17],
    };
    for n in [1, 3, D] {
        for order in [0, 1, 7] {
            for signed in [false, true] {
                run(&p, n, order, signed, true);
            }
        }
    }
}

#[test]
fn omitted_projections_still_reject_extreme_and_invalid_inputs() {
    use super::super::Need;
    let v = [I::point(1e120)];
    let a = Inline::new(&v, &[]).unwrap();
    let mut x = J::parameter(1., 0, 1);
    x.gradient[0] = I::point(1e200);
    for level in [Need::Core, Need::Jet, Need::Range] {
        let c = Inline::jet(&x);
        assert!(a.complete(c, level).is_none());
        assert!(a.with_anchor(c).is_none());
    }
    let v = [I::point(0.1)];
    let delta = [Jet::pack(&x)];
    let a = Inline::new(&v, &delta).unwrap();
    let mut c = Inline::constant(I::ONE);
    c.count = 1;
    c.t[0] = I::point(1e200);
    for level in [Need::Core, Need::Jet, Need::Range] {
        assert!(a.complete(c, level).is_none());
        assert!(a.with_anchor(c).is_none());
    }
    let a = Inline::new(&v, &[]).unwrap();
    let mut x = J::parameter(1., 0, 1);
    x.curvature[0] = I::INVALID;
    assert!(a.complete(Inline::jet(&x), Need::Core).is_none());
}

#[test]
fn moderate_cutoff_encloses_all_mixed_terms_at_the_limit() {
    use super::super::Need;
    let r = I::symmetric(SMALL);
    let v = [r; D];
    let x = Jet {
        a: r,
        b: [r; D],
        c: [r; H],
        n: D,
    };
    let delta = [x; S];
    let a = Inline::new(&v, &delta).unwrap();
    let c = Base {
        base: x,
        t: [r; S],
        count: S,
    };
    assert!(a.ordinary(&c));
    let full = a.finish(c).unwrap();
    let part = a.complete(c, Need::Jet).unwrap();
    assert_eq!(
        coefficients(&full.full.unpack()),
        coefficients(&part.full.unpack())
    );
    assert_eq!(bits(a.with_anchor(c).unwrap().1), bits(full.full.a));
    assert!(Inline::range(&full).is_valid());
}

#[test]
fn masked_domains_fail_even_in_the_unselected_arm() {
    use pharmsol_dsl::{AnalyzedBinaryOp as Binary, MathFunction as Math};
    use Op::*;
    for invalid in [
        Constant(f64::NAN),
        Constant(f64::INFINITY),
        PowLog(5, 3),
        PowLog(2, 3),
        Ln(2),
        Sqrt(5),
        Div(2, 2),
        Div(0, 5),
        HillRatio(5, 3),
        HillFraction(5, 3),
        Min(0, 4),
        Max(0, 4),
        Compare(Binary::Gt, 0, 4),
        Select(5, 0, 1),
        Integral(Math::Ceil, 5),
        Square(6),
        Exp(6),
    ] {
        // Force Core, Jet and Range on the invalid register.
        for consumer in [Add(2, 7), Mul(7, 2), Mul(2, 7)] {
            let p = Program {
                ops: vec![
                    State(0),
                    State(1),
                    Constant(0.),
                    Constant(1.),
                    Constant(0.72),
                    Sub(0, 4),
                    Constant(f64::MAX),
                    invalid,
                    consumer,
                    Select(3, 0, 8),
                ],
                results: vec![9, 1],
            };
            for order in [0, 1, 7] {
                for signed in [false, true] {
                    run(&p, D, order, signed, false);
                }
            }
        }
    }
}

#[test]
fn unselected_higher_coefficients_cannot_hide_overflow() {
    use Op::*;
    for hidden in [Mul(4, 0), Mul(0, 4)] {
        for consumer in [Add(2, 5), Mul(5, 2), Mul(2, 5)] {
            let p = Program {
                ops: vec![
                    State(0),
                    State(1),
                    Constant(0.),
                    Constant(1.),
                    Constant(1e308),
                    hidden,
                    consumer,
                    Constant(100.),
                    Mul(7, 0),
                    Select(3, 8, 6),
                ],
                results: vec![9, 1],
            };
            for signed in [false, true] {
                run(&p, D, 0, signed, true);
                run(&p, D, 2, signed, false);
            }
        }
    }
}

#[test]
fn only_an_identically_zero_tagged_base_has_a_power_endpoint() {
    use Op::*;
    let tagged = Program {
        ops: vec![State(0), Constant(0.5), PowLog(0, 1), Mul(2, 1), Exp(3)],
        results: vec![4],
    };
    let ordinary = Program {
        ops: vec![State(0), Ln(0)],
        results: vec![1],
    };
    let v = [I::symmetric(0.125); D];
    let zero = J::constant(I::ZERO);
    let at = Settings {
        time: A::zero(),
        scalar_duration: None,
        rates: vec![],
        covariates: vec![],
    };
    let a = Algebra { v: &v, delta: &[] };
    for duration in [I::ZERO, I::ONE] {
        let h = J::constant(duration);
        let inp = Inputs {
            params: &[],
            at: &at,
            time: &zero,
            h: &h,
            nonnegative: &[],
        };
        let mut curved = J::zero(D);
        curved.curvature[0] = I::ONE;
        for (u, is_zero) in [
            (J::zero(D), true),
            (J::parameter(0., D - 1, D), false),
            (curved, false),
        ] {
            for (p, allowed) in [
                (&tagged, is_zero && duration == I::ZERO),
                (&ordinary, false),
            ] {
                let direct = inp.run(p, std::iter::once(Core::from(u.clone())), &a, 0);
                let actual = inp.compact_eval(p, std::slice::from_ref(&u), &v);
                assert_eq!(direct.is_some(), allowed);
                assert_eq!(actual.is_some(), allowed);
                if let Some(y) = actual {
                    assert_eq!(y[0].value, I::ZERO);
                }
            }
        }
    }
}
