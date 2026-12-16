//! Direct transitions for a generator with at most one edge on any
//! path. The off-diagonal multiplier is a *positive integral* even at
//! coincident rates. No division by a gap that may contain zero.
use super::{intersect, pairs, Entry, I, J};

const HALF: f64 = 0.5;

#[cfg(test)]
thread_local! {
    pub(super) static MPFR_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Keep site replay on directed MPFR. An AD patch already carries a
// nonzero remainder, so a few additional outward ulps are economical.
#[inline]
fn accelerate(v: &[I]) -> bool {
    #[cfg(test)]
    if MPFR_ONLY.get() {
        return false;
    }
    !v.is_empty()
}

#[inline]
fn exp(x: I, fast: bool) -> I {
    if fast {
        x.fast_exp()
    } else {
        x.exp()
    }
}

// For *any* finite y, q = x/exp(y) is positive and
//     y + 1 - 1/q <= log(x) <= y + q - 1.
// The native logarithm only proposes y. The directed exp enclosure and
// the inequalities prove both bounds independently of libm accuracy.
// Used for the Hölder envelope, whose endpoint ratio is away from 1.
fn log_ratio(x: I, fast: bool) -> I {
    if fast && x.is_valid() && x.lower() > 0. {
        let y = I::point(x.midpoint().ln());
        if y.is_valid() && y.magnitude() <= 700. {
            let q = x / y.fast_exp();
            if q.is_valid() && q.lower() >= 0.5 && q.upper() <= 2. {
                let lo = y + (I::ONE - q.reciprocal());
                let hi = y + (q - I::ONE);
                let bound = I::new(lo.lower(), hi.upper());
                if bound.is_valid() {
                    return bound;
                }
            }
        }
    }
    x.ln()
}

#[test]
fn log_correction_contains_directed_mpfr() {
    let check = |x: I| {
        let exact = x.ln();
        let faster = log_ratio(x, true);
        assert_eq!(log_ratio(x, false), exact);
        assert!(
            faster.contains(exact.lower()) && faster.contains(exact.upper()),
            "{x:?} -> {faster:?} vs {exact:?}"
        );
        assert!(
            faster.upper() - faster.lower() <= 2e-14 * exact.magnitude().max(1.),
            "{x:?} -> {faster:?}"
        );
    };
    for k in -1074..=1023 {
        let x = if k < -1022 {
            f64::from_bits(1 << (k + 1074))
        } else {
            f64::from_bits(((k + 1023) as u64) << 52)
        };
        check(I::point(x));
    }
    for x in [0.8, 1., 1.25, 4., 1e-300, 1e300] {
        check(I::point(x) / I::point(1.00001));
    }
    assert!(!log_ratio(I::new(-1., 1.), true).is_valid());
    assert!(!accelerate(&[]));
}

/// R(a,b) = ∫(1-s) exp((1-s)a+s b) ds on [0,1] is increasing in
/// both endpoints. Intersect the convex chord and Jensen bounds with
/// a divided difference when it is resolved.
fn exp_tail(a: I, b: I, fast: bool) -> Option<(I, I)> {
    let point = |u: f64, w: f64| -> Option<(I, I)> {
        let (u, w) = (I::point(u), I::point(w));
        let (eu, ew) = (exp(u, fast), exp(w, fast));
        let delta = w - u;
        let lo = I::point(HALF) * exp((I::point(2.) * u + w) / I::point(3.), fast);
        let hi = eu / I::point(3.) + ew / I::point(6.);
        if !lo.is_valid() || !hi.is_valid() {
            return None;
        }
        let safe = I::new(lo.lower(), hi.upper());
        let exact = (ew - eu * (I::ONE + delta)) / delta.square();
        let tail = if exact.is_valid() {
            intersect(safe, exact)
        } else {
            safe
        };
        let secant = (ew - eu) / delta;
        let envelope = eu.hull(ew);
        let slope = if secant.is_valid() {
            intersect(envelope, secant)
        } else {
            envelope
        };
        (tail.is_valid() && slope.is_valid()).then_some((tail, slope))
    };
    let lo = point(a.lower(), b.lower())?;
    let hi = point(a.upper(), b.upper())?;
    Some((
        I::new(lo.0.lower(), hi.0.upper()),
        I::new(lo.1.lower(), hi.1.upper()),
    ))
}

pub(super) fn exponential(x: &Entry, v: &[I]) -> Option<Entry> {
    let fast = accelerate(v);
    let y = exp(x.jet.value, fast);
    if !y.is_valid() {
        return None;
    }
    if x.d.is_empty() {
        return Some(Entry::scalar(y));
    }
    let mut result = x.jet.scale(y);
    result.value = y;
    let (r, first) = if x.jet.value == x.range {
        (I::point(HALF) * y, y)
    } else {
        exp_tail(x.jet.value, x.range, fast)?
    };
    for (k, (i, j)) in pairs(v.len()).enumerate() {
        let q = if i == j {
            x.d[i].square()
        } else {
            x.d[i] * x.d[j]
        };
        result.curvature[k] = result.curvature[k] + r * q;
    }
    let projected = if x.jet.value == x.range {
        y
    } else {
        exp(x.range, fast)
    };
    Entry::new(result, v, Some(projected))?.restrict(|j| first * x.d[j])
}

// Integrate r^m exp((1-r)u+r w) on [0,1], m=0,1,2. Orient the
// exponential so w<=u. Integration by parts is well conditioned away
// from coincidence. Near coincidence a common small Taylor series
// includes a uniform remainder <= 2*(1/2)^17/17! < 4.3e-20.
fn moments(u: f64, w: f64, fast: bool) -> Option<[I; 6]> {
    if !u.is_finite() || !w.is_finite() {
        return None;
    }
    let flip = u < w;
    let (a, b) = (I::point(u.max(w)), I::point(u.min(w)));
    let h = a - b;
    let ea = exp(a, fast);
    if !ea.is_valid() || !h.is_valid() {
        return None;
    }
    let [m0, m1, m2] = if h.upper() <= HALF {
        let integral = |m: usize| {
            let reciprocal = |n: usize| I::point(n as f64).reciprocal();
            if h == I::ZERO {
                return ea * reciprocal(m + 1);
            }
            let mut s = reciprocal(m + 17);
            for k in (0..16).rev() {
                s = reciprocal(m + k + 1) - h * s * reciprocal(k + 1);
            }
            ea * (s + I::symmetric(4.3e-20))
        };
        [integral(0), integral(1), integral(2)]
    } else {
        let eb = exp(b, fast);
        let m0 = (ea - eb) / h;
        let m1 = (m0 - eb) / h;
        let m2 = (I::point(2.) * m1 - eb) / h;
        [m0, m1, m2]
    };
    // D, D_u, D_w, D_uu, D_uw, D_ww.
    let mut values = [m0, m0 - m1, m1, m0 - I::point(2.) * m1 + m2, m1 - m2, m2];
    for x in &mut values {
        if !x.is_valid() || x.upper() < 0. {
            return None;
        }
        *x = I::new(x.lower().max(0.), x.upper());
    }
    if flip {
        values.swap(1, 2);
        values.swap(3, 5);
    }
    Some(values)
}

/// Both arguments enter the exponential with nonnegative weights.
/// This gives monotonicity and convexity of every mixed partial.
fn box_moments(a: I, b: I, fast: bool) -> Option<[I; 6]> {
    let lo = moments(a.lower(), b.lower(), fast)?;
    let hi = moments(a.upper(), b.upper(), fast)?;
    let all = std::array::from_fn(|k| I::new(lo[k].lower(), hi[k].upper()));
    all.iter().all(|x| x.is_valid()).then_some(all)
}

// Hölder: every positive moment F along the input chord satisfies
// F(s) <= A^(1-s) B^s for upper endpoint values A and B. Integrate
// this majorant over s with weight 1 or 1-s. Use the ordinary chord
// near equality. This avoids assigning a far endpoint's high curvature
// to the entire interval.
fn average(a: I, b: I, lower: f64, weighted: bool, fast: bool) -> I {
    let a = I::point(a.upper());
    let b = I::point(b.upper());
    let plain = if weighted {
        a / I::point(3.) + b / I::point(6.)
    } else {
        (a + b) * I::point(HALF)
    };
    let mut upper = plain.upper();
    if a.lower() > 0.
        && b.lower() > 0.
        && (a.lower() > b.lower() * 1.25 || b.lower() > a.lower() * 1.25)
    {
        let z = log_ratio(b / a, fast);
        let log_chord = if weighted {
            (b - a * (I::ONE + z)) / z.square()
        } else {
            (b - a) / z
        };
        if log_chord.is_valid() {
            upper = upper.min(log_chord.upper());
        }
    }
    I::new(lower, upper)
}

pub(super) fn divided_exp(x: &Entry, y: &Entry, v: &[I]) -> Option<Entry> {
    let (a, b) = (x.jet.value, y.jet.value);
    let fast = accelerate(v);
    let at = box_moments(a, b, fast)?;
    if x.d.is_empty() && y.d.is_empty() {
        return Some(Entry::scalar(at[0]));
    }
    let coincide = a == x.range && b == y.range;
    let projected = if coincide {
        at
    } else {
        box_moments(a.hull(x.range), b.hull(y.range), fast)?
    };
    let mut z = J::zero(v.len());
    z.axpy(at[1], &x.jet);
    z.axpy(at[2], &y.jet);
    z.value = at[0];
    // Integrate each Hessian entry along the input chord with weight
    // (1-s). Jensen gives a lower bound using the mean s=1/3.
    let mean = |a: I, b: I| (I::point(2.) * a + b) / I::point(3.);
    let mid = if coincide {
        at
    } else {
        moments(mean(a, x.range).lower(), mean(b, y.range).lower(), fast)?
    };
    let remainder = |k: usize| {
        let lower = I::point(HALF) * mid[k];
        average(at[k], projected[k], lower.lower(), true, fast)
    };
    let (r11, r12, r22) = (remainder(3), remainder(4), remainder(5));
    let coord = |p: &Entry, i: usize| p.d.get(i).copied().unwrap_or(I::ZERO);
    for (k, (i, j)) in pairs(v.len()).enumerate() {
        let (xi, xj, yi, yj) = (coord(x, i), coord(x, j), coord(y, i), coord(y, j));
        let xx = if i == j { xi.square() } else { xi * xj };
        let yy = if i == j { yi.square() } else { yi * yj };
        z.curvature[k] = z.curvature[k] + r11 * xx + r12 * (xi * yj + yi * xj) + r22 * yy;
    }
    // The contracted slope of this lift is the averaged gradient of D
    // dotted into the incoming slopes, by integration by parts.
    let dx = average(at[1], projected[1], projected[1].lower(), false, fast);
    let dy = average(at[2], projected[2], projected[2].lower(), false, fast);
    Entry::new(z, v, Some(projected[0]))?.restrict(|j| dx * coord(x, j) + dy * coord(y, j))
}

// m D(a,b) = (m-λ(a-b)) D(a,b) + λ (exp(a)-exp(b)).
// Fast-rate cancellation may disappear from direct interval products.
// Choose λ by a scaled projection of the gradients, then keep one
// complete lift. Never intersect two different curvature matrices.
pub(super) fn shifted(
    raw: Entry,
    m: &Entry,
    d: &Entry,
    (a, b): (&Entry, &Entry),
    (ea, eb): (&Entry, &Entry),
    v: &[I],
) -> Entry {
    let gradient =
        |x: &Entry, j: usize| x.jet.gradient.get(j).copied().unwrap_or(I::ZERO).midpoint();
    let (mut numer, mut denom) = (0., 0.);
    for (j, delta) in v.iter().enumerate() {
        let u = delta.magnitude();
        let coefficient = (gradient(a, j) - gradient(b, j)) * u;
        numer += coefficient * gradient(m, j) * u;
        denom += coefficient * coefficient;
    }
    let factor = numer / denom;
    if !factor.is_finite() || factor == 0. {
        return raw;
    }
    let lambda = I::point(factor);
    let alternative = || -> Option<Entry> {
        let mut r = m.jet.clone();
        r.axpy(-lambda, &a.jet);
        r.axpy(lambda, &b.jet);
        let reduced = Entry::new(r, v, None)?;
        let part = super::product(&reduced, d, v)?;
        let mut jet = part.jet.clone();
        jet.axpy(lambda, &ea.jet);
        jet.axpy(-lambda, &eb.jet);
        let range = intersect(raw.range, part.range + lambda * (ea.range - eb.range));
        let coord = |p: &Entry, j: usize| p.d.get(j).copied().unwrap_or(I::ZERO);
        Entry::new(jet, v, Some(range))?
            .restrict(|j| coord(&part, j) + lambda * (coord(ea, j) - coord(eb, j)))
    };
    let width = |x: &Entry| {
        let r = x.jet.range(v);
        r.upper() - r.lower()
    };
    alternative()
        .filter(|other| width(other) < width(&raw))
        .unwrap_or(raw)
}
