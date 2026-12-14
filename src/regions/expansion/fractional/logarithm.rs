//! Directed logarithm for scalar screening and point replay tubes.
use super::I;
use std::sync::OnceLock;

pub(in super::super) fn enclose(x: I) -> I {
    if !x.is_valid() || x.lower() < f64::MIN_POSITIVE || !crate::regions::rounding_supported() {
        return x.ln();
    }
    let lo = endpoint(x.lower());
    if x.lower() == x.upper() {
        return lo;
    }
    I::new(lo.lower(), endpoint(x.upper()).upper())
}

fn endpoint(x: f64) -> I {
    static LN2: OnceLock<I> = OnceLock::new();
    // Positive normal input. Extract x=2^n m exactly, with 3/4<=m<3/2.
    let mut n = (x.to_bits() >> 52) as i32 - 1023;
    let mut m = f64::from_bits((x.to_bits() & ((1u64 << 52) - 1)) | 1f64.to_bits());
    if m >= 1.5 {
        m *= 0.5;
        n += 1;
    }
    let base = I::point(n as f64) * *LN2.get_or_init(|| I::point(2.).ln());
    if m == 1. {
        return base;
    }
    // m-1 is exact by Sterbenz. ln(m)=2 s P(s²) with s=(m-1)/(m+1).
    // P(t)=sum_{j>=0} t^j/(2j+1) is increasing on 0<=t<=.041.
    let s = I::point(m - 1.) / (I::point(m) + I::ONE);
    let t = s.square();
    debug_assert!(t.lower() >= 0. && t.upper() <= 0.041);
    // Through j=11 the tail is <= .041^12/(25 (1-.041)) < 2^-59.
    // Horner partials are <2, so the coefficient, product and addition
    // roundoff sum to <=3*2^-53/(1-.041) < 2^-51. Pad by 2^-50.
    let p = |v: f64| {
        (0..12)
            .rev()
            .fold(0., |y, j| 1. / ((2 * j + 1) as f64) + v * y)
    };
    const PAD: f64 = 4. * f64::EPSILON;
    let factor = I::new(
        (p(t.lower()) - PAD).next_down(),
        (p(t.upper()) + PAD).next_up(),
    );
    base + I::point(2.) * s * factor
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(x: f64) {
        let u = I::point(x);
        let directed = u.ln();
        let quick = enclose(u);
        assert!(
            quick.lower() <= directed.lower() && quick.upper() >= directed.upper(),
            "x={x:?}, log={quick:?}, MPFR={directed:?}"
        );
        assert!(quick.upper() - quick.lower() <= 1e-14 * (1. + directed.magnitude()));
    }

    #[test]
    fn directed_log_matches_mpfr_across_exponents_and_switches() {
        for exponent in 1..=2046u64 {
            let x = f64::from_bits(exponent << 52);
            for m in [
                1.,
                1.5_f64.next_down(),
                1.5,
                1.5_f64.next_up(),
                2.0_f64.next_down(),
            ] {
                check(m * x);
            }
        }
        for i in 0..2048 {
            check(0.75 + 0.75 * (i as f64) / 2048.);
        }
        check(f64::from_bits(1));
        check(f64::MIN_POSITIVE.next_down());
        assert_eq!(enclose(I::ONE), I::ZERO);
        assert!(!enclose(I::ZERO).is_valid());
        assert!(!enclose(I::new(-1., 1.)).is_valid());
        let whole = I::new(0.9, 1.1);
        let quick = enclose(whole);
        let directed = whole.ln();
        assert!(quick.lower() <= directed.lower() && quick.upper() >= directed.upper());
    }
}
