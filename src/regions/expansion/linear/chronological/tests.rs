use super::*;
use crate::regions::A;

// A(t) does not commute with A(0). Its columns sum to zero. A signed
// external source redistributes 2+3t without changing the total mass.
fn system(lambda: f64, forced: bool) -> Program {
    use Op::*;
    let ops = vec![
        Constant(0.),
        Time,
        Constant(0.25),
        Constant(0.125),
        Mul(1, 3),
        Add(2, 4),
        Constant(0.75),
        Sub(6, 4),
        Constant(lambda),
        Mul(8, 5),
        Mul(8, 7),
        Sub(0, 9),
        Sub(0, 10),
        Constant(2.),
        Constant(3.),
        Mul(14, 1),
        Add(13, 15),
        Sub(0, 16),
    ];
    let (b, c) = if forced { (16, 17) } else { (0, 0) };
    Program {
        ops,
        results: vec![11, 10, b, 9, 12, c],
    }
}
fn setting() -> Settings {
    Settings {
        scalar_duration: None,
        time: A::value(0.),
        rates: vec![],
        covariates: vec![],
    }
}
fn closed(lambda: f64, forced: bool, t: f64, x: f64, mass: f64) -> I {
    let l = I::point(lambda);
    let z = |t: I| {
        let p = I::point(mass) * (I::point(0.75) + I::point(0.125) * (l.reciprocal() - t));
        if forced {
            p + (I::point(2.) + I::point(3.) * t - I::point(3.) / l) / l
        } else {
            p
        }
    };
    z(I::point(t)) + (I::point(x) - z(I::ZERO)) * (-l * I::point(t)).exp()
}
#[test]
fn signed_source_and_a_noncommuting_pair() {
    for lambda in [0.125, 1., 2., 8., 32., 128., 512., 2048.] {
        for y in [true, false] {
            let field = system(lambda, y);
            assert!(candidate(&field, 2));
            for h in [0.001, 0.25, 1., 2.] {
                let x = [J::constant(I::point(1.)), J::constant(I::point(0.25))];
                let mut cost = 0;
                let answer = step(
                    &field,
                    &[],
                    &setting(),
                    I::ZERO,
                    I::point(h),
                    &x,
                    1e-10,
                    511,
                    &mut cost,
                )
                .unwrap_or_else(|| panic!("no enclosure k={lambda}, forced={y}, h={h}"));
                let first = closed(lambda, y, h, 1., 1.25);
                let mut max = 0f64;
                for (u, r) in answer.into_iter().zip([first, I::point(1.25) - first]) {
                    assert!(
                        u.value.is_valid()
                            && r.is_valid()
                            && u.value.lower() <= r.upper()
                            && r.lower() <= u.value.upper(),
                        "k={lambda}, source={y}, h={h}, {u:?} misses {r:?}"
                    );
                    max = max.max(u.value.upper() - u.value.lower());
                }
                if h == 2. {
                    eprintln!("k={lambda} forced={y} iterations={cost} width={max:e}");
                }
                assert!(max < 1e-5);
            }
        }
    }
}

#[test]
fn reject_invalid_domain_even_at_a_removable_pole() {
    use Op::*;
    let mut field = system(0.5, false);
    let k = field.ops.len();
    field
        .ops
        .extend([Constant(0.5), Sub(1, k), Div(k + 1, k + 1)]);
    field.results[2] = k + 2;
    let x = [J::constant(I::ONE), J::constant(I::ZERO)];
    let mut calls = 5;
    assert!(step(
        &field,
        &[],
        &setting(),
        I::ZERO,
        I::ONE,
        &x,
        1e-10,
        7,
        &mut calls
    )
    .is_none());
    assert_eq!(calls, 7);
    assert!(step(
        &field,
        &[],
        &setting(),
        I::ZERO,
        I::ONE,
        &x,
        1e-10,
        511,
        &mut calls
    )
    .is_none());
}

#[test]
fn polynomial_tail_charges_a_derivative_only_at_the_last_order() {
    let mut width = [0.; NCOEF];
    width[DEG] = 1e-12;
    let bound = tail(&width, I::point(0.125)).unwrap();
    assert!(bound >= 1.25e-13 && bound < 2e-13);
    width[DEG] = 0.;
    width[0] = 1.;
    let exp = tail(&width, I::point(0.125)).unwrap();
    let mut first = 1.;
    for i in 1..=DEG + 1 {
        first *= 0.125 / (i as f64);
    }
    assert!(exp >= first && exp < first * 1.01);
}

#[test]
fn conserved_total_remains_exact_in_a_stiff_signed_source() {
    // b=L*(t-1/2), -b. The augmented column vanishes at the
    // midpoint, changes sign and is as large as A near either end.
    let rate = 2f64.powi(30);
    let mut field = system(rate, true);
    field.ops[13] = Op::Constant(-0.5 * rate);
    field.ops[14] = Op::Constant(rate);
    assert!(conserved(&field, 2).is_some());
    let x = [J::constant(I::ONE), J::constant(I::point(0.25))];
    let mut count = 0;
    let y = step(
        &field,
        &[],
        &setting(),
        I::ZERO,
        I::ONE,
        &x,
        1e-10,
        1,
        &mut count,
    )
    .unwrap();
    assert_eq!(count, 1);
    let half = I::point(0.5);
    let r = I::point(rate);
    let extra = half - I::ONE / r + (half + I::ONE / r) * (-r).exp();
    let first = closed(rate, false, 1., 1., 1.25) + extra;
    for (got, reference) in y.iter().zip([first, I::point(1.25) - first]) {
        let v = got.value;
        assert!(reference.is_valid() && v.is_valid());
        assert!(
            v.lower() <= reference.lower() && reference.upper() <= v.upper(),
            "{v:?} {reference:?}"
        );
        assert!(v.upper() - v.lower() < 1e-10, "{v:?}");
    }
}

#[test]
fn conservation_must_be_symbolic_and_keep_every_domain_check() {
    use Op::*;
    let mut field = system(1., true);
    field.results[5] = 0;
    assert!(conserved(&field, 2).is_none());
    let mut field = system(1., true);
    let k = field.ops.len();
    field
        .ops
        .extend([Constant(f64::from_bits(1)), Sub(field.results[0], k)]);
    field.results[0] = k + 1;
    assert!(conserved(&field, 2).is_none());
    let mut field = system(1., true);
    let k = field.ops.len();
    field.ops.extend([
        Constant(0.5),
        Sub(1, k),
        Div(0, k + 1),
        Add(field.results[2], k + 2),
    ]);
    field.results[2] = k + 3;
    assert!(conserved(&field, 2).is_some());
    let x = [J::constant(I::ONE), J::constant(I::ZERO)];
    let mut count = 0;
    assert!(step(
        &field,
        &[],
        &setting(),
        I::ZERO,
        I::ONE,
        &x,
        1e-10,
        32,
        &mut count
    )
    .is_none());
}

#[test]
fn repeated_conservative_observations_do_not_wrap() {
    let rate = 2f64.powi(14);
    let field = system(rate, true);
    let mut x = vec![J::constant(I::ONE), J::constant(I::point(0.25))];
    let dt = 1. / 32.;
    let mut count = 0;
    for j in 0..32 {
        let t = f64::from(j) * dt;
        x = step(
            &field,
            &[],
            &setting(),
            I::point(t),
            I::point(dt),
            &x,
            1e-10,
            8192,
            &mut count,
        )
        .unwrap();
        let first = closed(rate, true, t + dt, 1., 1.25);
        for (u, r) in x.iter().zip([first, I::point(1.25) - first]) {
            let z = u.value;
            assert!(
                z.is_valid() && r.is_valid() && z.lower() <= r.upper() && z.upper() >= r.lower()
            );
            assert!(z.upper() - z.lower() < 1e-8, "sample {j}, {z:?}");
        }
    }
}

#[test]
fn triangular_pair_has_time_ordered_transfer_at_repeated_rates() {
    // x'=-k x, y'=(1+t)x-k y. The rates coincide exactly.
    use Op::*;
    let x = [J::constant(I::ONE), J::constant(I::point(0.25))];
    for k in [0.125, 1., 128., 2048.] {
        let field = Program {
            ops: vec![Constant(0.), Constant(1.), Time, Add(1, 2), Constant(-k)],
            results: vec![4, 0, 0, 3, 4, 0],
        };
        assert!(candidate(&field, 2));
        let mut count = 0;
        let y = step(
            &field,
            &[],
            &setting(),
            I::ZERO,
            I::ONE,
            &x,
            1e-10,
            511,
            &mut count,
        )
        .unwrap();
        let e = I::point(-k).exp();
        for (u, r) in y.iter().zip([e, e * I::point(1.75)]) {
            let v = u.value;
            assert!(
                r.is_valid() && v.is_valid() && r.lower() <= v.upper() && v.lower() <= r.upper()
            );
            assert!(v.upper() - v.lower() < 1e-8, "k={k}, {v:?}");
        }
    }
}
