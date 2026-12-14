//! Let D=B-X be the positive deficiency after a nonzero pulse. A zero
//! pulse gives D identically zero and satisfies every linear row below.
//! All times in these arguments are positive ages since the pulse.
//!
//! First-order filtering preserves log concavity. If g'=v-kg starts at
//! zero and v is log-concave, g(t)/v(t) is the integral over 0<=s<=t of
//! exp(-ks)v(t-s)/v(t). Each ratio increases with t by log concavity.
//! Hence (log g)'=v/g-k decreases. Starting with an exponential gives the
//! result for E, the input to the inhibition. With f=log E, log q for
//! q=c E^h/(1+c E^h) is concave and increasing as a function of f, so
//! it too is concave in time. Filtering once more gives log-concave D.
//!
//! There is also a lower bound on log curvature. The m+1 pole simplex
//! formula E(t)=C t^m integral exp(-rt) dmu yields f''>=-m/t² by the
//! nonnegative tilted variance and f'<=m/t. Taking the slowest pole last
//! gives f'>=-lambda_min. Therefore, for gamma>=mh and eta>=h lambda_min,
//! (log q)''=h(1-q) f'' - h² q(1-q) f'²
//!          >= -gamma/t² - max(gamma/t,eta)²/4.
//! Now D(t)=B k t integral_0^1 exp(-kt(1-u)) q(tu) du. Differentiating
//! its log gives the weighted mean of u²(log q)''(tu), a nonnegative
//! variance and -1/t². Differentiation is valid away from t=0 since the
//! powers of u cancel the possible endpoint singularities (the tilted
//! variances involve rates bounded on the simplex). Thus
//! (log D)'' >= -(1+gamma)/t² - max(gamma/t,eta)²/4.
use super::{add, Cascade, Filter, Row, Sample, I};

pub(super) struct Triple {
    mid: usize,
    growth: I,
    recovery: I,
}

impl Triple {
    pub fn append(&self, rows: &mut Vec<Row>, turn: usize) {
        let j = self.mid;
        // On each monotone sampled limb let r=D_large/D_small>=1.
        // Log concavity gives D_mid>=D_small r^p. Lower bound r^p by
        // its chord on [1,exp(z)]. The common B cancels out exactly.
        let (large, small, g) = if turn > j {
            (j + 1, j - 1, self.growth)
        } else if turn < j {
            (j - 1, j + 1, self.recovery)
        } else {
            return; // D_mid is already at least both endpoints.
        };
        if g.lower() > 0. {
            add(
                rows,
                &[(j, I::ONE), (large, -g), (small, g - I::ONE)],
                I::ZERO,
            );
        }
    }
}

// A lower bound on (exp(p z)-1)/(exp(z)-1). Use a lower exponent p
// and an upper log ratio z. The derivative at exp(z) is a safe fallback
// when subtraction loses precision at very small z.
fn chord(p: I, z: I) -> I {
    if !p.is_valid() || !z.is_valid() || p.lower() <= 0. || z.upper() < 0. {
        return I::ZERO;
    }
    let p = I::point(p.lower().min(1.));
    let z = I::point(z.upper());
    let scale = (-(I::ONE - p) * z).fast_exp();
    let derivative = p * scale;
    let secant = scale * (I::ONE - (-p * z).fast_exp()) / (I::ONE - (-z).fast_exp());
    let mut lower = 0_f64;
    for bound in [derivative, secant] {
        if bound.is_valid() {
            lower = lower.max(bound.lower());
        }
    }
    I::point(lower.min(1.))
}

pub(super) fn prepare(
    rows: &mut Vec<Row>,
    samples: &[Sample],
    start: f64,
    filter: Filter,
    shape: Cascade,
) -> Vec<Triple> {
    let mut triples = vec![];
    let origin = I::point(start);
    let gamma = I::point(shape.growth);
    let eta = I::point(shape.recovery);
    let one = I::ONE;
    for (i, s) in samples.windows(3).enumerate() {
        if s[0].time <= start || s[0].time >= s[1].time || s[1].time >= s[2].time {
            continue;
        }
        let left = I::point(s[0].time);
        let mid = I::point(s[1].time);
        let right = I::point(s[2].time);
        let (x, y, z) = (left - origin, mid - origin, right - origin);
        let (a, b, span) = (mid - left, right - mid, right - left);
        let (p, w) = (a / span, b / span);
        let log_ratio = (z / x).ln();
        if x.lower() <= 0. || !p.is_valid() || !w.is_valid() || !log_ratio.is_valid() {
            continue;
        }
        // Time dilation gives D_3 <= (z/x)^(1+gamma) D_1.
        // Nonnegative forcing and the input ratio separately give
        // D_3 >= exp(-min(k_max,eta)*(z-x)) D_1.
        triples.push(Triple {
            mid: i + 1,
            growth: chord(p, (one + gamma) * log_ratio),
            recovery: chord(w, I::point(shape.recovery.min(filter.rate.upper())) * span),
        });

        // Integrate the lower curvature against the chord error.
        // A/t² contributes A*(log(y/x)-p log(z/x)) and a constant
        // C contributes C*a*b/2. If the two regimes cross, their sum
        // majorizes the maximum. Use the arithmetic mean to majorize
        // the resulting geometric interpolation of endpoint deficits.
        let log_gap = (y / x).ln() - p * log_ratio;
        let mut gap = (one + gamma) * log_gap;
        let first = eta * x;
        let last = eta * z;
        if !first.is_valid() || !last.is_valid() {
            continue;
        }
        if first.lower() <= shape.growth {
            gap = gap + I::point(0.25) * gamma.square() * log_gap;
        }
        if last.upper() >= shape.growth {
            gap = gap + I::point(0.125) * eta.square() * a * b;
        }
        if !gap.is_valid() {
            continue;
        }
        let c = (-I::point(gap.upper().max(0.))).fast_exp();
        if !c.is_valid() || c.lower() <= 0. {
            continue;
        }
        let c = I::point(c.lower().min(1.));
        // c D_2 <= w D_1 + p D_3. Use B=X_0 only for a pre-pulse
        // prediction. Otherwise the coefficient 1-c is nonnegative.
        let terms = [(i, w), (i + 1, -c), (i + 2, p), (0, c - one)];
        if samples[0].time <= start {
            add(rows, &terms, I::ZERO);
        } else {
            let rhs = (one - c) * I::point(filter.baseline.upper());
            if rhs.is_valid() {
                add(rows, &terms[..3], rhs);
            }
        }
    }
    triples
}
