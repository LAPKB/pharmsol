//! A single impulse through linear filters is a scalar gain times
//! t^(n-1) times the integral of exp(-t lambda.u) on the unit simplex.
//! In a ratio at the same age the power of t cancels. Interpolate lambda
//! from patient b to a. With delta=lambda_b-lambda_a, the derivative of
//! the log integral is t sum_i delta_i E[u_i], under the tilted density.
//! The fractions u_i sum to one. Each pole cannot own the whole age.
use super::{positive, I};
use crate::regions::expansion::linear::moment;

struct Pole {
    rates: I,
    delta: I,
}
pub(super) struct Linear {
    gain: I,
    poles: Vec<Pole>,
}

impl Linear {
    pub fn new() -> Self {
        Self {
            gain: I::ONE,
            poles: vec![],
        }
    }

    pub fn push(&mut self, ratio: I, a: I, b: I, delta: I) -> Option<()> {
        self.gain = positive(self.gain * ratio)?;
        self.poles.push(Pole {
            rates: a.hull(b),
            delta,
        });
        Some(())
    }

    // Condition on all coordinates but i,j. With s=u_i+u_j, u_i/s has
    // density proportional to exp(c x), c=t s (lambda_j-lambda_i).
    // For c<=0 its mean is <=1/2. For c>0 the mean is
    // 1/(1-exp(-c))-1/c <= (1+c)/(2+c), by exp(c)>=1+c+c^2/2.
    // Thus E[u_j]>=E[u_i]/(1+C_ij) even after averaging, where C_ij
    // bounds max(0,c) at every age and along the full interpolation.
    fn share(&self, index: usize, elapsed: I) -> Option<I> {
        let i = &self.poles[index];
        let mut weight = I::ONE;
        for (j, other) in self.poles.iter().enumerate() {
            if j != index {
                let c = (other.rates - i.rates) * elapsed;
                if !c.is_valid() {
                    return None;
                }
                weight = weight + (I::ONE + I::point(c.upper().max(0.))).reciprocal();
            }
        }
        let bound = positive(weight.reciprocal())?;
        Some(I::new(0., bound.upper().min(1.)))
    }

    // Simultaneous for all ages in [0,T], including the age-zero limit
    // when both states are zero. Intersect the coordinate bounds with
    // the convex hull from sum u_i=1. Keep the original result on error.
    pub fn ratio(&self, time: f64, original: I) -> Option<I> {
        let elapsed = I::point(time);
        let mut sum = I::ZERO;
        let mut hull = I::ZERO;
        for (i, pole) in self.poles.iter().enumerate() {
            if pole.delta != I::ZERO {
                sum = sum + pole.delta * self.share(i, elapsed)?;
                hull = hull.hull(pole.delta);
            }
        }
        let slope = intersect(sum, hull)?;
        let bound = self.gain * (elapsed * slope).fast_exp();
        positive(intersect(bound, original)?)
    }

    // At ONE fixed positive age, use positive lower bounds on pole
    // shares too. As in the signed convolution, conditioning on U_i
    // gives a nonincreasing conditional mean for U_j, j!=i. Therefore
    // d E[U_i]/d x_j = Cov(U_i,U_j) <= 0 for tilt nodes
    // x_j = time (λ_i-λ_j), x_i=0. Duplicating the zero node integrates
    // U_i exactly. Each interval below covers the full interpolation
    // between the two patients' rate vectors. This bound is NOT for
    // averaging over earlier ages in the terminal filter.
    fn fixed_share(&self, i: usize, time: I) -> Option<I> {
        let n = self.poles.len();
        if n > 8 {
            return None;
        }
        let mut upper = [I::ZERO; 9];
        let mut lower = upper;
        for (j, pole) in self.poles.iter().enumerate() {
            if j == i {
                continue;
            }
            let x = (self.poles[i].rates - pole.rates) * time;
            if !x.is_valid() {
                return None;
            }
            lower[j] = I::point(x.lower());
            upper[j] = I::point(x.upper());
        }
        let share = |nodes: &[I]| Some(moment(&nodes[..=n])? / moment(&nodes[..n])?);
        let a = share(&upper)?;
        let b = share(&lower)?;
        if !a.is_valid() || !b.is_valid() {
            return None;
        }
        intersect(I::new(a.lower(), b.upper()), I::new(0., 1.))
    }

    pub fn fixed_ratio(&self, time: I, original: I) -> Option<I> {
        let mut sum = I::ZERO;
        for (i, pole) in self.poles.iter().enumerate() {
            if pole.delta != I::ZERO {
                sum = sum + pole.delta * self.fixed_share(i, time)?;
            }
        }
        positive(intersect(self.gain * (time * sum).fast_exp(), original)?)
    }
}

fn intersect(a: I, b: I) -> Option<I> {
    if !a.is_valid() || !b.is_valid() {
        return None;
    }
    let c = I::new(a.lower().max(b.lower()), a.upper().min(b.upper()));
    c.is_valid().then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_age_ratio_keeps_the_earlier_age_bound_separate() {
        let mut poles = Linear::new();
        for (a, b) in [(0.125, 0.25), (0.5, 0.5)] {
            poles
                .push(I::ONE, I::point(a), I::point(b), I::point(b - a))
                .unwrap();
        }
        let full = poles.ratio(3., I::new(0.1, 10.)).unwrap();
        let fixed = poles.fixed_ratio(I::point(3.), full).unwrap();
        assert!(
            full.contains(1.) && fixed.lower() > 1.1,
            "{full:?} {fixed:?}"
        );
        let f = |k: f64| ((-3. * k).exp() - (-1.5_f64).exp()) / (0.5 - k);
        assert!(fixed.contains(f(0.125) / f(0.25)));
    }
}
