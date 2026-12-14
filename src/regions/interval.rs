//! Closed finite binary64 intervals. An invalid expression stays invalid.
//! Binary operations use one representable number of outward padding.
//! MPFR supplies directed bounds for the transcendental functions.
use std::ops::{Add, Div, Mul, Neg, Sub};
mod quick;

unsafe extern "C" {
    fn pharmsol_region_round(op: i32, x: f64, upper: i32) -> f64;
    fn pharmsol_region_ieee() -> i32;
}

/// Check the arithmetic environment of the calling thread.
pub fn rounding_supported() -> bool {
    // SAFETY: the C function has no arguments or user-owned state.
    unsafe { pharmsol_region_ieee() == 1 }
}

fn round(op: i32, x: f64, upper: bool) -> f64 {
    // SAFETY: value-only FFI with no pointers. The C wrapper initializes and
    // releases its own MPFR value on every path.
    unsafe { pharmsol_region_round(op, x, upper as i32) }
}

/// A closed interval. Arithmetic outside the finite domain returns an invalid
/// interval. Check `is_valid()` before using a result in a certificate.
/// Arithmetic requires [rounding_supported] on each worker throughout
/// the calculation. Do not change the floating-point environment or
/// the MPFR exponent range while evaluating an interval.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    // For nonzero finite binary64 values, the next larger number is
    // one bit pattern above for positive x and one below for negative
    // x. This includes the transition from ±the least subnormal to ±0.
    #[inline(always)]
    fn step<const UP: bool>(x: f64) -> f64 {
        debug_assert!(x.is_finite() && x != 0.);
        let bits = x.to_bits();
        let delta = ((bits as i64 >> 63) | 1) as u64;
        f64::from_bits(if UP {
            bits.wrapping_add(delta)
        } else {
            bits.wrapping_sub(delta)
        })
    }

    // Sums preserve endpoint order. Products take the extrema of all
    // four corners. Therefore this single pair of strict comparisons
    // rejects NaNs, infinities and any overflow from outward padding.
    // Products with a rounded zero need a separate sign check below.
    #[inline(always)]
    fn pad<const EXACT_ZERO: bool>(lo: f64, hi: f64) -> Self {
        if !(lo > -f64::MAX && hi < f64::MAX) {
            return Self::INVALID;
        }
        debug_assert!(lo <= hi && (EXACT_ZERO || (lo != 0. && hi != 0.)));
        Self {
            lo: if EXACT_ZERO && lo == 0. {
                0.
            } else {
                Self::step::<false>(lo)
            },
            hi: if EXACT_ZERO && hi == 0. {
                0.
            } else {
                Self::step::<true>(hi)
            },
        }
    }

    #[inline(never)]
    fn zero_product(self, r: Self, lo: f64, hi: f64) -> Self {
        // Multiplication can round a nonzero product to zero. Retain
        // the zero endpoint only when the signs prove the bound.
        let lo = if lo == 0. && ((self.lo >= 0. && r.lo >= 0.) || (self.hi <= 0. && r.hi <= 0.)) {
            0.
        } else {
            lo.next_down()
        };
        let hi = if hi == 0. && ((self.lo >= 0. && r.hi <= 0.) || (self.hi <= 0. && r.lo >= 0.)) {
            0.
        } else {
            hi.next_up()
        };
        Self::new(lo, hi)
    }

    pub const ZERO: Self = Self { lo: 0., hi: 0. };
    pub const ONE: Self = Self { lo: 1., hi: 1. };
    pub(crate) const INVALID: Self = Self {
        lo: f64::NAN,
        hi: f64::NAN,
    };

    #[inline]
    pub fn new(lo: f64, hi: f64) -> Self {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Self { lo, hi }
        } else {
            Self::INVALID
        }
    }
    #[inline]
    pub fn point(value: f64) -> Self {
        Self::new(value, value)
    }
    #[inline]
    pub fn is_valid(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
    #[inline]
    pub fn lower(self) -> f64 {
        self.lo
    }
    #[inline]
    pub fn upper(self) -> f64 {
        self.hi
    }
    #[inline]
    pub fn midpoint(self) -> f64 {
        self.lo.midpoint(self.hi)
    }
    #[inline]
    pub fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
    #[inline]
    pub fn contains(self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }
    pub(crate) fn interior(self, rhs: Self) -> bool {
        self.lo < rhs.lo && rhs.hi < self.hi
    }
    #[inline]
    pub fn hull(self, rhs: Self) -> Self {
        if !self.is_valid() || !rhs.is_valid() {
            return Self::INVALID;
        }
        Self::new(self.lo.min(rhs.lo), self.hi.max(rhs.hi))
    }
    #[inline]
    pub fn symmetric(radius: f64) -> Self {
        Self::new(-radius, radius)
    }
    pub fn exp(self) -> Self {
        if self == Self::ZERO {
            return Self::ONE;
        }
        self.increasing(0)
    }
    pub fn ln(self) -> Self {
        if self.lo <= 0.0 {
            return Self::INVALID;
        }
        if self == Self::ONE {
            return Self::ZERO;
        }
        self.increasing(1)
    }
    pub fn sqrt(self) -> Self {
        if self.lo < 0.0 {
            return Self::INVALID;
        }
        self.increasing(2)
    }
    pub fn pi() -> Self {
        Self::new(round(3, 0., false), round(3, 0., true))
    }
    fn increasing(self, op: i32) -> Self {
        if !self.is_valid() {
            return Self::INVALID;
        }
        Self::new(round(op, self.lo, false), round(op, self.hi, true))
    }
    // Both functions are 1-Lipschitz. Bound the exact image of a
    // midpoint and expand by the whole input radius, without assuming
    // monotonicity on a long interval or reducing large arguments by hand.
    fn circular(self, op: i32) -> Self {
        if !self.is_valid() {
            return Self::INVALID;
        }
        let m = self.midpoint();
        let delta = (self - Self::point(m)).magnitude();
        if delta >= 2. {
            return Self::new(-1., 1.);
        }
        let at = Self::new(round(op, m, false), round(op, m, true));
        let v = at + Self::symmetric(delta);
        if !v.is_valid() {
            return Self::INVALID;
        }
        Self::new(v.lo.max(-1.), v.hi.min(1.))
    }
    pub(crate) fn sin(self) -> Self {
        self.circular(5)
    }
    pub(crate) fn cos(self) -> Self {
        self.circular(6)
    }
    #[inline]
    pub fn square(self) -> Self {
        if !self.is_valid() || self == Self::ZERO || self == Self::ONE {
            return self;
        }
        let m = if self.contains(0.) {
            0.
        } else {
            self.lo.abs().min(self.hi.abs())
        };
        let z = self.magnitude();
        Self::new((m * m).next_down().max(0.), (z * z).next_up())
    }
    #[inline]
    pub fn reciprocal(self) -> Self {
        if !self.is_valid() || self.contains(0.0) {
            return Self::INVALID;
        }
        if self == Self::ONE || self == -Self::ONE {
            return self;
        }
        Self::new((1. / self.hi).next_down(), (1. / self.lo).next_up())
    }
    /// Log of the standard normal cumulative distribution function.
    /// Both endpoints are enclosed even for strongly censored readings.
    pub fn log_phi(self) -> Self {
        fn scalar(x: f64) -> Interval {
            if x >= -1024.0 {
                return Interval::point(x).increasing(4);
            }
            // Mills bounds phi(t)*t/(t^2+1) <= Phi(-t) <= phi(t)/t.
            // Avoid underflow even if erfc exceeds MPFR's exponent range.
            let t = Interval::point(-x);
            let log_pdf =
                -(t.square() + (Interval::point(2.) * Interval::pi()).ln()) * Interval::point(0.5);
            let hi = log_pdf - t.ln();
            let lo = hi - (Interval::ONE + t.square().reciprocal()).ln();
            Interval::new(lo.lo, hi.hi)
        }
        if !self.is_valid() {
            return Self::INVALID;
        }
        let l = scalar(self.lo);
        if self.lo == self.hi {
            return l;
        }
        Self::new(l.lo, scalar(self.hi).hi)
    }
}
impl Add for Interval {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        if self == Self::ZERO {
            return r;
        }
        if r == Self::ZERO {
            return self;
        }
        // Binary64 sums are multiples of the smallest subnormal.
        // Under gradual underflow, a rounded zero is therefore exact.
        let lo = self.lo + r.lo;
        let hi = self.hi + r.hi;
        Self::pad::<true>(lo, hi)
    }
}
impl Neg for Interval {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
}
impl Sub for Interval {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        self + (-r)
    }
}
impl Mul for Interval {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        // An invalid interval has two NaNs, which pass unchanged to
        // all four corner products and fail the final range check.
        // Guard identity and zero cases before returning early.
        if self.lo == self.hi {
            if r.lo.is_nan() {
                return Self::INVALID;
            }
            if self.lo == 0. {
                return Self::ZERO;
            }
            if self.lo == 1. {
                return r;
            }
            if self.lo == -1. {
                return -r;
            }
        }
        if r.lo == r.hi {
            if self.lo.is_nan() {
                return Self::INVALID;
            }
            if r.lo == 0. {
                return Self::ZERO;
            }
            if r.lo == 1. {
                return self;
            }
            if r.lo == -1. {
                return -self;
            }
        }
        let a = self.lo * r.lo;
        let b = self.lo * r.hi;
        let c = self.hi * r.lo;
        let d = self.hi * r.hi;
        let lo = a.min(b).min(c.min(d));
        let hi = a.max(b).max(c.max(d));
        if lo == 0. || hi == 0. {
            self.zero_product(r, lo, hi)
        } else {
            Self::pad::<false>(lo, hi)
        }
    }
}
impl Div for Interval {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self * rhs.reciprocal()
    }
}

#[cfg(test)]
mod tests {
    use super::{rounding_supported, Interval as I};
    #[test]
    fn padded_sums_and_products_preserve_the_ieee_reference() {
        fn compare(actual: I, reference: I) {
            assert_eq!(actual.is_valid(), reference.is_valid());
            if actual.is_valid() {
                let bits = |u: I| (u.lower().to_bits(), u.upper().to_bits());
                assert_eq!(bits(actual), bits(reference), "{actual:?} {reference:?}");
            } else {
                assert!(actual.lo.is_nan() && actual.hi.is_nan());
            }
        }
        fn sum(x: I, y: I) -> I {
            if x == I::ZERO {
                return y;
            }
            if y == I::ZERO {
                return x;
            }
            let (lo, hi) = (x.lo + y.lo, x.hi + y.hi);
            I::new(
                if lo == 0. { 0. } else { lo.next_down() },
                if hi == 0. { 0. } else { hi.next_up() },
            )
        }
        fn product(x: I, y: I) -> I {
            if !x.is_valid() || !y.is_valid() {
                return I::INVALID;
            }
            if x == I::ZERO {
                return I::ZERO;
            }
            if x == I::ONE {
                return y;
            }
            if x == -I::ONE {
                return -y;
            }
            if y == I::ZERO {
                return I::ZERO;
            }
            if y == I::ONE {
                return x;
            }
            if y == -I::ONE {
                return -x;
            }
            let ends = [x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi];
            let lo = ends.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let nonnegative = (x.lo >= 0. && y.lo >= 0.) || (x.hi <= 0. && y.hi <= 0.);
            let nonpositive = (x.lo >= 0. && y.hi <= 0.) || (x.hi <= 0. && y.lo >= 0.);
            I::new(
                if lo == 0. && nonnegative {
                    0.
                } else {
                    lo.next_down()
                },
                if hi == 0. && nonpositive {
                    0.
                } else {
                    hi.next_up()
                },
            )
        }
        let tiny = f64::from_bits(1);
        let edge = [
            -f64::MAX,
            (-f64::MAX).next_up(),
            -2.,
            -1.,
            -0.5,
            -f64::MIN_POSITIVE,
            -tiny,
            -0.,
            0.,
            tiny,
            f64::MIN_POSITIVE,
            0.5,
            1.,
            2.,
            f64::MAX.next_down(),
            f64::MAX,
        ];
        let mut cells = vec![I::INVALID, -I::INVALID];
        for &a in &edge {
            for &b in &edge {
                if a <= b {
                    cells.push(I::new(a, b))
                }
            }
        }
        let check = |x: I, y: I| {
            compare(x + y, sum(x, y));
            compare(x * y, product(x, y));
            compare(x - y, sum(x, -y));
        };
        for &x in &cells {
            for &y in &cells {
                check(x, y);
            }
        }
        let mut seed = 0x5ca1ab1e5abccdef;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if seed % 5 == 1 {
                edge[(seed >> 5) as usize % edge.len()]
            } else {
                f64::from_bits(seed)
            }
        };
        for _ in 0..100_000 {
            let [a, b, c, d] = std::array::from_fn(|_| random());
            let x = I::new(a.min(b), a.max(b));
            let y = I::new(c.min(d), c.max(d));
            check(x, y);
            check(x, -x);
            check(I::point(a), I::point(c));
        }
    }

    #[test]
    fn directed_extremes() {
        assert!(rounding_supported());
        let tiny = I::point(f64::from_bits(1));
        let half = tiny * I::point(0.5);
        assert!(half.contains(0.) && half.upper() > 0.);
        let small = I::point(-1000.).exp();
        assert_eq!(small.lower(), 0.);
        assert!(small.upper() > 0.);
        assert!(!(I::point(f64::MAX) * I::point(2.)).is_valid());
        for v in [
            I::ZERO.ln(),
            I::point(-1.).sqrt(),
            I::ONE / I::symmetric(0.1),
        ] {
            assert!(!(v * I::ZERO).is_valid());
            assert!(!v.hull(I::ONE).is_valid());
        }
        assert!(I::point(2.).ln().exp().contains(2.));
        assert!(I::pi().contains(std::f64::consts::PI));
    }
    #[test]
    fn exact_zero_endpoints_keep_all_underflow_signs() {
        let z = I::new(0., 1.);
        assert_eq!((z + z).lower(), 0.);
        assert_eq!((-z - z).upper(), 0.);
        assert_eq!((z * z).lower(), 0.);
        assert_eq!((-z * z).upper(), 0.);
        let tiny = f64::from_bits(1);
        let half = I::point(tiny) * I::point(0.25);
        assert_eq!(half, I::new(0., tiny));
        assert_eq!(-half, I::point(tiny) * I::point(-0.25));
        let crossing = I::symmetric(tiny) * I::point(tiny);
        assert_eq!(crossing, I::symmetric(tiny));
    }
    #[test]
    fn fast_products_match_four_corner_extrema_even_at_the_limits() {
        let q = f64::from_bits(1);
        let x = [
            -f64::MAX,
            -2.,
            -1.,
            -f64::MIN_POSITIVE,
            -q,
            -0.,
            0.,
            q,
            f64::MIN_POSITIVE,
            0.1,
            0.5,
            1.,
            2.,
            f64::MAX,
        ];
        let mut cells = vec![I::INVALID, I::new(1., 0.), I::point(f64::INFINITY)];
        for &a in &x {
            for &b in &x {
                if a <= b {
                    cells.push(I::new(a, b));
                }
            }
        }
        for &a in &cells {
            for &b in &cells {
                let v = a * b;
                if !a.is_valid() || !b.is_valid() {
                    assert!(!v.is_valid() && !(a + b).is_valid());
                    continue;
                }
                let corners = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if v.is_valid() {
                    assert!(v.contains(lo) && v.contains(hi));
                    assert!(v.lower() >= lo.next_down() && v.upper() <= hi.next_up());
                } else {
                    assert!(!lo.next_down().is_finite() || !hi.next_up().is_finite());
                }
            }
        }
    }

    #[test]
    fn stable_tail_and_central_region() {
        assert!(I::ZERO.log_phi().contains(-std::f64::consts::LN_2));
        for x in [-1e6, -1040., -40., -2., 1., 40.] {
            let v = I::point(x).log_phi();
            assert!(v.is_valid() && v.upper() <= 0.);
        }
        assert!(I::point(-40.).log_phi().contains(-804.6084420137538));
    }
}
