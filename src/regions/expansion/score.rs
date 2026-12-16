//! Re-price a subbox without solving the ODE again. Complete each
//! patient's conditional log likelihood before exponentiating.
use super::{
    algebra::{intersect, pairs},
    OdeExpansion as J, OdeScore, I,
};

#[derive(Debug)]
pub(super) struct Reading {
    pub z: J,
    pub observed: I,
    pub log_sd: Option<I>,
}

mod curvature;
mod tail;
pub(super) use curvature::contact;
pub(super) fn mills(x: I, log_norm: I) -> I {
    let point = |s: f64| {
        let q = I::point(s);
        let mut r = (I::point(-0.5) * q.square() - log_norm - q.log_phi()).exp();
        if s < 0. {
            // For a>0, a <= phi(-a)/Phi(-a) <= a + 1/a.
            let a = -q;
            let coarse = I::new(-s, (a + a.reciprocal()).upper());
            if !r.is_valid() {
                r = coarse;
            } else if coarse.is_valid() {
                r = intersect(r, coarse);
            }
        }
        r
    };
    if !x.is_valid() {
        return I::INVALID;
    }
    let lo = point(x.upper());
    if x.lower() == x.upper() {
        lo
    } else {
        I::new(lo.lower(), point(x.lower()).upper())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Scale {
    pub pivot: usize,
    pub anchor: I,
    pub range: I,
}
impl Reading {
    pub(super) fn log_term(&self, pivot: Option<I>, normalizer: I) -> I {
        let z = self.at(pivot);
        match self.log_sd {
            Some(sd) => I::point(-0.5) * z.square() - normalizer - sd,
            None => z.log_phi(),
        }
    }

    pub fn at(&self, pivot: Option<I>) -> I {
        if let Some(s) = pivot {
            self.observed + s * (self.z.value - self.observed)
        } else {
            self.z.value
        }
    }
    // A fitted normalized trajectory contributes z(s,w) = u + s*(Z(w)−u).
    // C_{i,pivot} = b_i/2 and the pure w curvature is multiplied by
    // the displaced s, not the center. Any pivot derivatives of the
    // normalized model are discarded because it was solved at V=1.
    fn lifted(&self, scale: Scale) -> J {
        let p = scale.pivot;
        let mut z = self.z.scale(scale.anchor);
        z.value = self.at(Some(scale.anchor));
        z.gradient[p] = self.z.value - self.observed;
        for (k, (i, j)) in pairs(z.gradient.len()).enumerate() {
            z.curvature[k] = if i == p && j == p {
                I::ZERO
            } else if i == p || j == p {
                I::point(0.5) * self.z.gradient[if i == p { j } else { i }]
            } else {
                scale.range * self.z.curvature[k]
            };
        }
        z
    }
}

// For any finite contact t, log phi(z) and log Phi(z) are bounded above
// by their tangents f(t) + f'(t)(z-t). Choose t numerically. Apply the
// directed tangent to the original residual polynomial, including the
// full curvature box. All observations still share a single displacement.
pub(super) fn tangent(rows: &[Reading], dx: &[f64], norm: I) -> Option<super::OdeLogContact> {
    let (mut log_peak, mut contact_squared) = (I::ZERO, I::ZERO);
    let mut out = J::zero(dx.len());
    for row in rows {
        let z = &row.z;
        let mut t = z.value.midpoint();
        for (&b, &u) in z.gradient.iter().zip(dx) {
            t += b.midpoint() * u;
        }
        for ((i, j), &a) in pairs(dx.len()).zip(&z.curvature) {
            t += a.midpoint() * dx[i] * dx[j] * if i == j { 1. } else { 2. };
        }
        if !t.is_finite() {
            return None;
        }
        let x = I::point(t);
        let (value, slope) = if let Some(log_sd) = row.log_sd {
            log_peak = log_peak - (norm + log_sd);
            contact_squared = contact_squared + x.square();
            (I::point(-0.5) * x.square() - (norm + log_sd), -x)
        } else {
            let pair = tail::range(x, norm);
            contact_squared = contact_squared - I::point(2.) * pair.0;
            pair
        };
        out.value = out.value + (value - slope * x);
        out.axpy(slope, z);
    }
    // A wide norm can disable the radial bound. The original log
    // tangent only needs its own coefficients.
    out.valid().then_some(super::OdeLogContact {
        tangent: out,
        log_peak,
        contact_squared,
    })
}

pub(super) fn score(
    rows: &[Reading],
    v: &[I],
    normalizer: I,
    scale: Option<Scale>,
    shift: Option<&[I]>,
) -> Option<OdeScore> {
    let mut log = J::zero(v.len());
    let mut bound = I::ZERO;
    for row in rows {
        let lifted = scale.map(|s| row.lifted(s));
        let orig = lifted.as_ref().unwrap_or(&row.z);
        let centered = shift.map(|m| {
            let b = orig.slopes(m);
            let mut jet = orig.clone();
            jet.value = orig.value + orig.change(m, &b);
            for (g, p) in jet.gradient.iter_mut().zip(b) {
                *g = I::point(2.) * p - *g;
            }
            jet
        });
        let z = centered.as_ref().unwrap_or(orig);
        let d = z.slopes(v);
        let range = z.value + z.change(v, &d);
        let a = z.value;
        let half = I::point(-0.5);
        let (value, first, second, direct) = if let Some(log_sd) = row.log_sd {
            let c = normalizer + log_sd;
            (half * a.square() - c, -a, half, half * range.square() - c)
        } else {
            // Extremize the exact integral remainder coefficient at
            // the two ordered pairs of anchor and response endpoints.
            curvature::expand(a, range, normalizer)
        };
        bound = bound + direct;
        log.value = log.value + value;
        for (u, &g) in log.gradient.iter_mut().zip(&z.gradient) {
            *u = *u + first * g;
        }
        // For T=z-a=g'v+v'Cv=d'v, both T²=(d'v)² and
        // T²=(g'v)²+(T+g'v)v'Cv are exact. The latter preserves
        // low-dimensional curvature in a nearly flat chart. Select ONE
        // whole matrix per reading. Entrywise intersections are unsound.
        let first_form = |k: usize, i: usize, j: usize| {
            let dd = if i == j { d[i].square() } else { d[i] * d[j] };
            first * z.curvature[k] + second * dd
        };
        let mut alternate = false;
        let mut slope = I::ZERO;
        if v.len() >= 3 && z.curvature.iter().any(|&p| p != I::ZERO) {
            let t = z
                .gradient
                .iter()
                .zip(v)
                .fold(I::ZERO, |s, (&x, &y)| s + x * y);
            slope = first + second * (t + z.change(v, &d));
            let (mut width_one, mut width_two) = (0., 0.);
            for (k, (i, j)) in pairs(v.len()).enumerate() {
                let cost = |c: I| {
                    (c.upper() - c.lower())
                        * v[i].magnitude()
                        * v[j].magnitude()
                        * if i == j { 1. } else { 2. }
                };
                width_one += cost(first_form(k, i, j));
                let gg = if i == j {
                    z.gradient[i].square()
                } else {
                    z.gradient[i] * z.gradient[j]
                };
                width_two += cost(slope * z.curvature[k] + second * gg);
            }
            alternate = width_two < width_one;
        }
        for (k, (i, j)) in pairs(v.len()).enumerate() {
            let c = if alternate {
                let gg = if i == j {
                    z.gradient[i].square()
                } else {
                    z.gradient[i] * z.gradient[j]
                };
                slope * z.curvature[k] + second * gg
            } else {
                first_form(k, i, j)
            };
            log.curvature[k] = log.curvature[k] + c;
        }
    }
    bound = intersect(bound, log.range(v));
    if log.valid() && bound.is_valid() {
        Some(OdeScore { log, bound })
    } else {
        None
    }
}
