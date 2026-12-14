//! Evaluate the stored coefficients by a different path. In particular
//! check the derivative of the mathematical function when a quotient
//! numerator, denominator and the time variable change simultaneously.
use super::{Fraction, Series, Unary, DEG, I};

fn at(p: &Series, x: I) -> I {
    let (mut y, mut z) = (I::ZERO, I::ZERO);
    for &a in p.0.iter().skip(1).rev() {
        (y, z) = (I::point(2.) * x * y - z + a, y);
    }
    p.0[0] + x * y - z
}
fn meet(a: I, b: I) {
    assert!(
        a.is_valid() && b.is_valid() && a.lower() <= b.upper() && b.lower() <= a.upper(),
        "{a:?}, {b:?}"
    );
}

#[test]
fn the_complete_chain_survives_compression_including_a_negative_denominator() {
    let p = I::point;
    let n = Series(vec![p(1.125), p(-0.03125), p(0.0625), p(-0.015625)]);
    let d = Series(vec![p(1.5), p(0.125), p(0.03125)]);
    let dn = Series(vec![p(0.125), p(-0.25), p(0.125)]);
    let dd = Series(vec![p(-0.25), p(0.0625)]);
    for sign in [p(-1.), I::ONE] {
        let term = Fraction {
            num: n.scaled(sign),
            den: d.scaled(sign),
        };
        for f in [Unary::Exp, Unary::Log, Unary::Sqrt, Unary::Sin, Unary::Cos] {
            let value = Fraction::new(term.series().unwrap().compose(f).unwrap());
            let slope = term.chain(f, &value, &dn, &dd).unwrap();
            for i in -32..=32 {
                let x = p(i as f64 / 32.);
                let a = at(&n, x);
                let b = at(&d, x);
                let c = f.value(a / b);
                let response = f.first(a / b, c);
                let change = sign * (b * at(&dn, x) - a * at(&dd, x)) / b.square();
                meet(at(&value.num, x), c);
                meet(at(&slope, x), response * change);
            }
        }
    }
}

#[test]
fn omitted_coefficients_remain_in_the_value_and_tail() {
    let mut p = vec![I::ONE; DEG + 7];
    p[0] = I::point(99.);
    let high = Series(p);
    let compressed = high.clone().compressed().unwrap();
    assert_eq!(compressed.0.len(), DEG + 1);
    let last = at(&compressed, I::ONE);
    assert!(last.contains(99. + (DEG + 6) as f64));
    let reciprocal = high.inverse().unwrap();
    for x in [-1., -0.125, 0., 0.125, 1.] {
        let q = I::point(x);
        meet(at(&high, q).reciprocal(), at(&reciprocal, q));
    }
}

#[test]
fn pole_crossings_and_an_uncertain_endpoint_decline() {
    for p in [
        Series(vec![I::ZERO, I::ONE]),
        Series(vec![I::new(0., 2.)]),
        Series(vec![I::new(-1., 0.), I::point(1e-8)]),
    ] {
        assert!(p.inverse().is_none());
        assert!(p.compose(Unary::Log).is_none());
        assert!(p.compose(Unary::Sqrt).is_none());
    }
    assert!(Series::new(I::point(1000.)).compose(Unary::Exp).is_none());
}
