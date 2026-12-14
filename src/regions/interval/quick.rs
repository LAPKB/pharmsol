//! Optional directed exponential on a moderate range. No native libm
//! transcendental value is assumed to have a known error. The tables
//! are exact-input, directed-output MPFR enclosures, initialized once.
use super::{rounding_supported, Interval as I};
use std::sync::OnceLock;

struct Table {
    coarse: [I; 22],
    units: [I; 64],
    fractions: [I; 64],
}

static TABLE: OnceLock<Table> = OnceLock::new();

impl Table {
    fn new() -> Self {
        Self {
            coarse: std::array::from_fn(|i| I::point((i as f64 - 11.) * 64.).exp()),
            units: std::array::from_fn(|i| I::point(i as f64).exp()),
            fractions: std::array::from_fn(|i| I::point(i as f64 / 64.).exp()),
        }
    }

    #[inline]
    fn reduce(&self, x: f64) -> Reduced {
        // |x|<=700. Multiplication by 64 is exact. q/64 is a binary64
        // number and the residual is exact by Sterbenz's lemma: either
        // q=0 or |x|/|q/64| lies in [1/2,3/2]. Rounding a half away
        // from zero still gives |r|<=1/128. Arithmetic right shift and
        // masks give q=4096*m+64*j+k, m in [-11,10], j,k in [0,63].
        let q = (64. * x).round() as i32;
        let r = x - (q as f64) / 64.;
        debug_assert!(r.abs() <= 1. / 128.);
        let a = self.coarse[((q >> 12) + 11) as usize];
        let b = self.units[((q >> 6) & 63) as usize];
        let c = self.fractions[(q & 63) as usize];

        // P6(r)=sum_{k=0}^6 r^k/k!. Its omitted tail is at most
        // (1/128)^7 / (7! * (1-1/1024)) < 2^-60.
        //
        // The computed Horner partials have magnitude below 2 by
        // induction: |r|<=1/128 and each coefficient is at most 1.
        // On this range the absolute error of each rounded coefficient,
        // product and sum is <=2^-53, including subnormals. Errors at
        // deeper levels are attenuated by powers of |r|. Thus the total
        // error including the tail is < 3*2^-53/(1-1/128)+2^-60
        // < 2^-51. No assumption of exact multiply-add is needed.
        let mut p = 1. / 720.;
        p = 1. / 120. + r * p;
        p = 1. / 24. + r * p;
        p = 1. / 6. + r * p;
        p = 0.5 + r * p;
        p = 1. + r * p;
        p = 1. + r * p;
        Reduced { a, b, c, p }
    }
}

struct Reduced {
    a: I,
    b: I,
    c: I,
    p: f64,
}

// Every factor is strictly positive. Multiply in exponent order so
// intermediate partial exponents remain in [-704,701], comfortably
// inside the normal binary64 range. One outward ulp per operation
// encloses its exact value given the respective directed operands.
impl Reduced {
    const PAD: f64 = 2. * f64::EPSILON;
    #[inline]
    fn lower(&self) -> f64 {
        let v = (self.a.lo * self.b.lo).next_down();
        let v = (v * self.c.lo).next_down();
        (v * (self.p - Self::PAD).next_down()).next_down()
    }
    #[inline]
    fn upper(&self) -> f64 {
        let v = (self.a.hi * self.b.hi).next_up();
        let v = (v * self.c.hi).next_up();
        (v * (self.p + Self::PAD).next_up()).next_up()
    }
}

impl I {
    /// An outward enclosure of exp using a directed table and polynomial
    /// on [-700,700]. A small loss of precision buys faster repeated
    /// evaluations. Outside this range use the ordinary MPFR path.
    /// An unsupported arithmetic environment returns an invalid interval.
    /// No solver or floating-point environment settings are changed.
    #[inline]
    pub fn fast_exp(self) -> Self {
        if !self.is_valid() || !rounding_supported() {
            return Self::INVALID;
        }
        if self == I::ZERO {
            return Self::ONE;
        }
        if self.lo < -700. || self.hi > 700. {
            return self.exp();
        }
        let table = TABLE.get_or_init(Table::new);
        let left = table.reduce(self.lo);
        let hi = if self.lo == self.hi {
            left.upper()
        } else {
            table.reduce(self.hi).upper()
        };
        let result = Self::new(left.lower(), hi);
        if result.is_valid() {
            result
        } else {
            self.exp()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn check(x: f64) {
        let q = I::point(x);
        let reference = q.exp();
        let fast = q.fast_exp();
        assert!(
            fast.is_valid()
                && fast.lower() <= reference.lower()
                && fast.upper() >= reference.upper(),
            "x={x:?}, fast={fast:?}, directed MPFR={reference:?}"
        );
        let width = (fast.upper() - fast.lower()) / fast.lower();
        assert!(width < 1e-14, "x={x:?} relative width {width:e}");
    }

    #[test]
    fn adversarial_table_boundaries_and_extreme_residuals() {
        assert!(rounding_supported());
        assert_eq!(I::ZERO.fast_exp(), I::ONE);
        // All coarse transitions, all fine indices across the range and
        // both sides of exact half-grid ties, including negative inputs.
        let check_neighbours = |t: f64| {
            for x in [t.next_down(), t, t.next_up()] {
                if x.abs() <= 700. {
                    check(x);
                }
            }
        };
        for m in -10..=10 {
            for offset in [-1. / 128., 0., 1. / 128.] {
                check_neighbours(64. * (m as f64) + offset);
            }
        }
        for j in (-44800..=44800).step_by(31) {
            check_neighbours(j as f64 / 64.);
            check_neighbours((j as f64 + 0.5) / 64.);
        }
        for t in [
            -700.,
            700.,
            -f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            0.,
            -0.,
            f64::EPSILON,
            -f64::EPSILON,
        ] {
            check_neighbours(t);
        }
        for k in (-1009..=1009).step_by(5) {
            check_neighbours((k as f64) * std::f64::consts::LN_2);
        }
    }

    #[test]
    fn bounds_both_ends_and_preserves_mpfr_fallback() {
        let mut seed = 0x9e3779b97f4a7c15_u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            1400. * ((seed >> 11) as f64 / (1_u64 << 53) as f64) - 700.
        };
        for _ in 0..2048 {
            let (x, y) = (sample(), sample());
            check(x);
            let u = I::new(x.min(y), x.max(y));
            let (fast, reference) = (u.fast_exp(), u.exp());
            assert!(fast.lower() <= reference.lower() && fast.upper() >= reference.upper());
        }
        for u in [
            I::new(-745., 709.),
            I::point(-1e9),
            I::new(-700.00001, -699.),
            I::point(700_f64.next_up()),
        ] {
            assert_eq!(u.fast_exp(), u.exp());
        }
        for u in [I::INVALID, I::point(710.), I::point(1e9)] {
            assert!(!u.fast_exp().is_valid());
        }
    }

    #[test]
    #[ignore = "single-worker timing of 32768 point intervals, run with --ignored --nocapture"]
    fn repeated_exponential_cpu() {
        let points = (0..8192)
            .map(|k| I::point((k as f64 / 8192. - 0.5) * 1399.5))
            .collect::<Vec<_>>();
        black_box(points[0].fast_exp());
        for (name, op) in [("mpfr", I::exp as fn(I) -> I), ("table", I::fast_exp)] {
            let start = Instant::now();
            for _ in 0..4 {
                for &x in &points {
                    black_box(op(black_box(x)));
                }
            }
            eprintln!("{name} x32768 {:?}", start.elapsed());
        }
    }
}
