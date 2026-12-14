//! Common signed slope terms for the ordered poles after the first.
//!
//! Write D_i = E_v[S_i] - E_u[S_i] for the increase in expected
//! simplex dwell time on moving from age u to v. These are minus the
//! pole derivatives of the log-exposure increment. Their sum is v-u.
//! For any pair let T=S_i+S_j. Its law shifts stochastically right
//! with age. For at least three poles the density is proportional to
//! f_pair(T) f_rest(age-T), with log-concave f_rest. Its likelihood
//! ratio therefore increases in T. With two poles T is the age itself.
//!
//! If i is the faster pole, δ=λ_i-λ_j>=0, then conditional on T the
//! mean S_i is 1/δ-T/(exp(δ T)-1), or T/2 at equality. Its derivative
//! g(δ T) decreases from 1/2, since the sign of g'(x) for x>0 is that
//! of (2-x)exp(x)-(2+x), whose second derivative is -x exp(x).
//! Thus E[S_i|T]-g(v δ_max)T is increasing for both age distributions.
//! Consequently D_i >= g(v δ_max)(D_i+D_j). The slower of any pair
//! also has the larger increase. Summing upper bounds on all D_j as
//! multiples of D_i gives a directed lower bound for D_i itself.
use super::I;

fn derivative(age: I, fast: f64, slow: f64) -> Option<I> {
    let v = age * (I::point(fast) - I::point(slow));
    if !v.is_valid() || v.upper() < 0. || v.upper() >= 40. {
        return None;
    }
    let x = I::point(v.upper());
    let e = (-x).fast_exp();
    let g = (x - I::ONE + e) * e / (I::ONE - e).square();
    // g(x) >= exp(-x)/2 follows by differentiating
    // 2x-3+4exp(-x)-exp(-2x), zero at x=0 with derivative >=0.
    let safe = I::point(0.5) * e;
    if !safe.is_valid() || safe.lower() <= 0. {
        return None;
    }
    Some(I::point(if g.is_valid() {
        safe.lower().max(g.lower())
    } else {
        safe.lower()
    }))
}

pub(super) fn increase(age: I, dt: I, floors: &[f64], i: usize, high: f64) -> I {
    let mut total = I::point((floors.len() - i) as f64);
    for &low in &floors[..i] {
        let Some(g) = derivative(age, high, low) else {
            return I::ZERO;
        };
        total = total + (g.reciprocal() - I::ONE);
    }
    let bound = dt / total;
    if bound.is_valid() {
        I::point(bound.lower().max(0.))
    } else {
        I::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_rate_gaps_and_large_separations_use_conservative_limits() {
        let age = I::point(2.);
        let g = |q| derivative(age, q, 0.5).map_or(0., |x| x.lower());
        assert_eq!(g(0.5), 0.5);
        assert!(g(0.5_f64.next_up()) > 0.499999999999);
        for x in [0.125_f64, 0.25, 1., 2., 5., 12., 32.] {
            let exact = ((x - 1.) * x.exp() + 1.) / x.exp_m1().powi(2);
            let d = g(0.5 + x / 2.);
            assert!(d <= exact + 1e-14 && d >= exact - 1e-13, "{x} {d} {exact}");
        }
        assert_eq!(g(30.), 0.);
        for n in 2..=9 {
            let l = vec![0.5; n];
            for i in 1..n {
                let b = increase(age, I::ONE, &l, i, 0.5);
                assert!(b.lower() <= 1. / n as f64 && b.lower() + 1e-15 >= 1. / n as f64);
            }
        }
    }
}
