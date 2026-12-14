//! For the normalized inputs u_j=1/(1+H_j/C_j), a bound
//! H_a/C_a <= R H_b/C_b gives u_a >= f(u_b) with
//! f(z)=p z/(1-(1-p)z), 0<p<=min(1,1/R). This nonnegative convex
//! minorant survives a common first-order filter by Jensen, including
//! the atom of weight exp(-kt) on the initial normalized value one.
//! Hence X_a >= (B_a/B_b) B_b f(X_b/B_b), with unknown baselines B.
//! Here X includes the patient's positive output scaling.
use super::{positive, Age, Sample, I};

#[derive(Clone, Copy)]
pub(super) struct Proof {
    p: I,
    scale: I,
    baseline: I,
}
impl Proof {
    pub(super) fn group_shape(self) -> (I, I, I) {
        (self.p, self.scale, self.baseline)
    }
    pub fn new(input: I, scale: I, baseline: I) -> Option<Self> {
        let p = I::point(input.upper().max(1.)).reciprocal();
        Some(Self {
            p: I::point(positive(p)?.lower()),
            scale,
            baseline,
        })
    }

    fn cut(&self, x: &Sample, y: &Sample, b: f64) -> Option<Term> {
        // Choose a tangent near the weighted nearest point on the
        // boundary, using b only as a guess. Any z in [0,1] is valid.
        let c = I::ONE - self.p;
        let h = I::point(self.scale.lower()) * self.p;
        let m = h.midpoint();
        let mut lo = 0.;
        let mut hi = (y.y.midpoint() / b).clamp(0., 1.);
        if self.p == I::ONE {
            hi = 0.;
        } else {
            for _ in 0..16 {
                let z = hi.midpoint(lo);
                let d = 1. - c.midpoint() * z;
                let slope = x.variance.midpoint() * d.powi(3) * (b * z - y.y.midpoint())
                    + y.variance.midpoint() * m * (b * m * z - d * x.y.midpoint());
                if slope < 0. {
                    lo = z;
                } else {
                    hi = z;
                }
            }
        }
        // For D=1-(1-p)z the perspective tangent, multiplied by D²,
        // is h X_b - D² X_a <= h(1-p)z² B_b. Use the lower scale in
        // the nonnegative function BEFORE taking its tangent.
        let z = I::point(hi);
        let d = I::ONE - c * z;
        Term::pair(y, x, h, d.square(), h * c * z.square())
    }
}

// For disjoint readings a,b under h X_a - k X_b <= r B, the cost is
// at least (h y_a-k y_b-r B)_+²/[2(h² sigma_a²+k² sigma_b²)].
// The same expression without the positive part handles a baseline
// equality. No baseline observation is used twice.
struct Term {
    obs: I,
    variance: I,
    r: I,
    equality: bool,
}
impl Term {
    fn pair(a: &Sample, b: &Sample, h: I, k: I, r: I) -> Option<Self> {
        let obs = h * a.y - k * b.y;
        let variance = positive(h.square() * a.variance + k.square() * b.variance)?;
        (obs.is_valid() && r.is_valid()).then_some(Self {
            obs,
            variance,
            r,
            equality: false,
        })
    }

    fn baseline(x: &Sample, scale: I) -> Self {
        Self {
            obs: x.y,
            variance: x.variance,
            r: scale,
            equality: true,
        }
    }

    fn lambda(&self, b: f64) -> f64 {
        let z = (self.obs.midpoint() - self.r.midpoint() * b) / self.variance.midpoint();
        if self.equality {
            z
        } else {
            z.max(0.)
        }
    }
    fn score(&self, b: f64) -> f64 {
        self.lambda(b).powi(2) * self.variance.midpoint()
    }
}

// A one-dimensional convex search only chooses multipliers. For any
// nonnegative lambda (unrestricted on equalities), lambda*(obs-r B)
// - lambda²*variance/2 is a valid lower bound. Sum the coefficients
// BEFORE minimizing over B. Directed evaluation covers all true scales.
fn verify(terms: &[Term], baseline: I) -> Option<f64> {
    let (mut lo, mut hi) = (baseline.lower(), baseline.upper());
    for _ in 0..20 {
        let b = hi.midpoint(lo);
        let sign = terms
            .iter()
            .map(|t| t.lambda(b) * t.r.midpoint())
            .sum::<f64>();
        if sign > 0. {
            lo = b;
        } else {
            hi = b;
        }
    }
    let mut constant = I::ZERO;
    let mut slope = I::ZERO;
    for t in terms {
        let l = I::point(t.lambda(hi));
        if !l.is_valid() || (!t.equality && l.lower() < 0.) {
            return None;
        }
        constant = constant + l * t.obs - I::point(0.5) * l.square() * t.variance;
        slope = slope + l * t.r;
    }
    let bound = constant - slope * baseline;
    bound.is_valid().then_some(bound.lower().max(0.))
}

pub(super) fn gain(
    a: &[Sample],
    b: &[Sample],
    comparisons: &[(usize, usize, I, Proof)],
) -> Option<f64> {
    let proof = comparisons.first()?.3;
    let mut terms = vec![];
    // At most one anchor per trajectory. The remaining pre-dose rows
    // are not consumed by this bound. The legacy matching remains valid.
    for (samples, scale) in [(a, proof.scale), (b, I::ONE)] {
        if let Some(x) = samples.iter().find(|x| x.age == Age::Baseline) {
            terms.push(Term::baseline(x, scale));
        }
    }
    let mut num = 0.;
    let mut den = 0.;
    for t in &terms {
        let w = t.r.midpoint() / t.variance.midpoint();
        num += w * t.obs.midpoint();
        den += w * t.r.midpoint();
    }
    let base = proof.baseline;
    let guess = if den > 0. && (num / den).is_finite() {
        (num / den).clamp(base.lower(), base.upper())
    } else {
        base.upper()
    };
    let mut candidates = vec![];
    for &(i, j, ratio, h) in comparisons {
        let (x, y) = (&a[i], &b[j]);
        if x.age == Age::Baseline || x.age != y.age || h.baseline != base || h.scale != proof.scale
        {
            continue;
        }
        // Either old inequality or a new tangent, never both for one
        // pair. Directed validation does not depend on these rankings.
        let cuts = [
            Term::pair(x, y, I::ONE, I::point(ratio.upper()), I::ZERO),
            Term::pair(y, x, I::point(ratio.lower()), I::ONE, I::ZERO),
            h.cut(x, y, guess),
        ];
        let best = cuts
            .into_iter()
            .flatten()
            .map(|t| (t.score(guess), t))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((score, term)) = best {
            if score > 0. {
                candidates.push((score, i, j, term));
            }
        }
    }
    candidates.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (mut left, mut right) = (vec![false; a.len()], vec![false; b.len()]);
    for (_, i, j, term) in candidates {
        if !left[i] && !right[j] {
            left[i] = true;
            right[j] = true;
            terms.push(term);
        }
    }
    verify(&terms, base)
}
