//! Directed time-varying transfer on any acyclic affine graph.
//! Augment the state by a constant one. Each path of length m has an
//! ordered integral with m transfer factors and a diagonal exponential
//! integrated over a unit m-simplex. Signed edges are allowed. A cyclic
//! graph, an unresolved coefficient or an overflow declines this shortcut.
//! Certified compartmental feedback then has a separate stochastic flow.
use super::{Program, Settings, I};
use crate::regions::{series::Inputs, A};

const MAX: usize = 8;
const DEGREE: usize = 16;

// Divided difference of the exponential. For close nodes subtract their
// minimum. The integral of the kth Taylor term is the complete homogeneous
// symmetric polynomial h_k of the offsets, divided by (k+m)!.
fn cluster<const FAST: bool>(x: &[f64]) -> Option<I> {
    let m = x.len() - 1;
    let mut volume = I::ONE;
    for j in 2..=m {
        volume = volume / I::point(j as f64);
    }
    let a = I::point(x[0]);
    let first = exp_term(x[0]);
    if x[0] == x[m] {
        return Some(first * volume);
    }
    // All coefficients are nonnegative after shifting the minimum.
    // Directed fused operations avoid a full interval multiplication
    // and division at every term. The Horner coefficients are scaled
    // by m! until the final multiply. With spread <= 0.51 the omitted
    // tail relative to exp(min)/m! is <= exp(.51)*.51^17/17! < 2^-60.
    let spread = I::point(x[m]) - a;
    if !spread.is_valid() || spread.upper() > 0.51 {
        return None;
    }
    // Approximate only well-conditioned clusters. Normalize by
    // exp(min)/m! so the Taylor sum lies in [1, exp(0.51)].
    if FAST && m <= 4 {
        let mut h = [0_f64; DEGREE + 1];
        h[0] = 1.;
        for &u in &x[1..] {
            if u == x[0] {
                continue;
            }
            let delta = u - x[0];
            for j in 1..=DEGREE {
                h[j] = delta.mul_add(h[j - 1], h[j]);
            }
        }
        let mut v = h[DEGREE];
        for j in (1..=DEGREE).rev() {
            v = h[j - 1] + v / ((m + j) as f64);
        }
        // All terms are nonnegative. At most m+4*DEGREE=68
        // rounded operations contribute multiplicatively on any path:
        // m+k homogeneous updates, k differences, 2k Horner steps.
        // Each difference is exact if subnormal. Gradual underflow
        // contributes < 2^-1000 after expansion of the recurrence.
        // exp(.51)*((1+2^-53)^68-1) + tail < 2^-45. See (150).
        const _: () = assert!(DEGREE == 16);
        let pad = 2f64.powi(-45);
        let b = first * volume * I::new((v - pad).next_down().max(1.), (v + pad).next_up());
        return b.is_valid().then_some(b);
    }
    let mut lo = [0_f64; DEGREE + 1];
    let mut hi = lo;
    lo[0] = 1.;
    hi[0] = 1.;
    for &u in &x[1..] {
        if u == x[0] {
            continue;
        }
        let d = I::point(u) - a;
        for k in 1..=DEGREE {
            lo[k] = d
                .lower()
                .max(0.)
                .mul_add(lo[k - 1], lo[k])
                .next_down()
                .max(0.);
            hi[k] = d.upper().mul_add(hi[k - 1], hi[k]).next_up();
        }
    }
    let mut left = lo[DEGREE];
    let mut right = hi[DEGREE];
    for j in (1..=DEGREE).rev() {
        let den = (m + j) as f64;
        left = (lo[j - 1] + (left / den).next_down().max(0.))
            .next_down()
            .max(0.);
        right = (hi[j - 1] + (right / den).next_up()).next_up();
    }
    // Final sum >= 1. One extra ulp covers the omitted positive tail.
    let bound = first * volume * I::new(left, right.next_up());
    bound.is_valid().then_some(bound)
}

fn exp_term(x: f64) -> I {
    // exp(-746) < 2^-1074. The value 746 is greater than
    // 1074*0.694, with log(2)<0.694 by a positive series.
    if x <= -746. {
        I::new(0., f64::from_bits(1))
    } else {
        I::point(x).fast_exp()
    }
}
pub(in super::super) fn moment(nodes: &[I]) -> Option<I> {
    enclose::<false>(nodes)
}
/// The direct circuit trades a small absolute padding on the normalized
/// integral for one FMA per term. Keep the ordinary site replay unchanged.
pub(super) fn circuit_moment(nodes: &[I]) -> Option<I> {
    enclose::<true>(nodes)
}
fn enclose<const FAST: bool>(nodes: &[I]) -> Option<I> {
    if nodes.is_empty() || nodes.len() > MAX + 1 || nodes.iter().any(|r| !r.is_valid()) {
        return None;
    }
    let mut lo = [0.; MAX + 1];
    let mut hi = lo;
    for (j, &z) in nodes.iter().enumerate() {
        lo[j] = z.lower();
        hi[j] = z.upper();
    }
    let a = simplex::<FAST>(lo, nodes.len() - 1)?;
    let b = if lo == hi {
        a
    } else {
        simplex::<FAST>(hi, nodes.len() - 1)?
    };
    let r = I::new(a.lower(), b.upper());
    r.is_valid().then_some(r)
}
fn simplex<const FAST: bool>(mut z: [f64; MAX + 1], m: usize) -> Option<I> {
    z[..=m].sort_unstable_by(f64::total_cmp);
    if m > 0 && z[m] - z[0] <= 0.5 {
        return cluster::<FAST>(&z[..=m]);
    }
    let mut table = [I::ZERO; MAX + 1];
    for i in 0..=m {
        table[i] = exp_term(z[i]);
    }
    for k in 1..=m {
        for j in 0..=m - k {
            let d = I::point(z[j + k]) - I::point(z[j]);
            if !d.is_valid() {
                return None;
            }
            let r = if d.lower() >= 0.5 {
                (table[j + 1] - table[j]) / d
            } else {
                cluster::<FAST>(&z[j..=j + k])?
            };
            if !r.is_valid() {
                return None;
            }
            table[j] = I::new(r.lower().max(0.), r.upper());
        }
    }
    let ans = table[0];
    ans.is_valid().then_some(ans)
}

struct Paths<'a> {
    rates: &'a [I],
    n: usize,
    h: I,
    lo: [f64; MAX + 1],
    hi: [f64; MAX + 1],
    sum: Vec<I>,
}
impl Paths<'_> {
    fn walk(&mut self, src: usize, m: usize, seen: u32, factor: I) -> Option<()> {
        if seen & (1 << src) != 0 || !factor.is_valid() {
            return None;
        }
        let d = if src == self.n {
            I::ZERO
        } else {
            self.rates[src * (self.n + 2)]
        };
        let z = self.h * d;
        if !z.is_valid() {
            return None;
        }
        self.lo[m] = z.lower();
        self.hi[m] = z.upper();
        if src < self.n {
            let a = simplex::<false>(self.lo, m)?;
            let b = simplex::<false>(self.hi, m)?;
            let value = factor * I::new(a.lower(), b.upper());
            self.sum[src] = self.sum[src] + value;
            if !self.sum[src].is_valid() {
                return None;
            }
        }
        let visited = seen | (1 << src);
        for dst in 0..self.n {
            if src == dst {
                continue;
            }
            let rate = self.rates[dst * (self.n + 1) + src];
            if rate != I::ZERO {
                self.walk(dst, m + 1, visited, factor * self.h * rate)?;
            }
        }
        Some(())
    }
}

pub(in super::super) fn transfer(
    code: &Program,
    params: &[A],
    at: &Settings,
    time: I,
    h: I,
    x: &[I],
    memory: &mut super::feedback::Memory,
) -> Option<Vec<I>> {
    let incoming = memory.total;
    if let Some(y) = piece(code, params, at, time, h, x, memory) {
        return Some(y);
    }
    memory.total = incoming;
    // A broad interval can lose a positive denominator, e.g.
    // (1-z)*a + z*b for z drifting from 0 to 1. Try two closed
    // subslabs. Both must pass the original domain and flow checks.
    if !h.is_valid()
        || h.lower() <= 0.
        || (at.covariates.iter().all(|&(_, b)| b == I::ZERO)
            && !code.ops.iter().any(|op| matches!(op, super::Op::Time)))
    {
        return None;
    }
    let half = h * I::point(0.5);
    let result = piece(code, params, at, time, half, x, memory)
        .and_then(|middle| piece(code, params, at, time + half, half, &middle, memory));
    if result.is_none() {
        memory.total = incoming;
    }
    result
}

fn piece(
    code: &Program,
    params: &[A],
    at: &Settings,
    time: I,
    h: I,
    x: &[I],
    memory: &mut super::feedback::Memory,
) -> Option<Vec<I>> {
    let n = x.len();
    if n == 0
        || n > MAX
        || !time.is_valid()
        || !h.is_valid()
        || h.lower() < 0.
        || code.results.len() != n * (n + 1)
    {
        return None;
    }
    let slab = A::constant(time + I::new(0., h.upper()));
    if !slab.valid() {
        return None;
    }
    let inputs = Inputs {
        parameters: params,
        time: slab,
        rates: &at.rates,
        covariates: &at.covariates,
    };
    let values = code.evaluate(&[], &inputs)?;
    let rates = values.iter().map(A::range).collect::<Vec<_>>();
    if rates.iter().any(|r| !r.is_valid()) {
        return None;
    }
    let mut state = Paths {
        rates: &rates,
        n,
        h,
        lo: [0.; MAX + 1],
        hi: [0.; MAX + 1],
        sum: vec![I::ZERO; n],
    };
    // Visit even a numerically empty compartment. Its outgoing path
    // may reveal a cycle invalidating the finite expansion.
    for (i, u) in x.iter().copied().chain([I::ONE]).enumerate() {
        if state.walk(i, 0, 0, u).is_none() {
            return super::feedback::transfer(code, &inputs, &rates, h, x, memory);
        }
    }
    memory.total = None;
    Some(state.sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quick_clusters_cover_the_stepwise_directed_polynomial() {
        let mut seed = 3517201_u64;
        for m in 1..=4 {
            for i in 0..4096 {
                let base = [0., -0.125, -746., -0.5, -700., 0., 3.25, 700.][i % 8];
                let width = [
                    0.,
                    0.5,
                    0.5_f64.next_down(),
                    0.51_f64.next_down(),
                    0.125,
                    1e-14,
                    1e-280,
                    f64::MIN_POSITIVE,
                    f64::from_bits(29),
                ][i % 9];
                let mut z = [base; 5];
                for u in &mut z[1..=m] {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *u += width * ((seed >> 11) as f64) * 2f64.powi(-53);
                }
                if i % 2 == 0 {
                    z[m] = base + width.min(0.5);
                }
                z[..=m].sort_unstable_by(f64::total_cmp);
                let direct = cluster::<false>(&z[..=m]).unwrap();
                let fast = cluster::<true>(&z[..=m]).unwrap();
                // The exact normalized polynomial is at least one.
                let floor = cluster::<false>(&[base; 5][..=m]).unwrap().lower();
                assert!(
                    fast.lower() <= direct.lower().max(floor) && direct.upper() <= fast.upper(),
                    "{m} {z:?}: {direct:?}, {fast:?}"
                );
                let mut poles = z[..=m].iter().map(|&u| I::point(u)).collect::<Vec<_>>();
                poles.push(I::point(base + 3.75));
                poles.reverse();
                let x = moment(&poles).unwrap();
                let y = circuit_moment(&poles).unwrap();
                assert!(x.lower() <= y.upper() && y.lower() <= x.upper());
            }
        }
        // A broad interval requires the divided difference recurrence.
        assert!(cluster::<true>(&[-1., 0.]).is_none());
    }
    #[test]
    fn confluent_separated_and_signed_diagonals() {
        for (u, v) in [
            (-1., -1.),
            (-5., -4.99999999999),
            (-2., 0.),
            (0., 2.),
            (-1e10, 0.),
            (-6., -6.5),
        ] {
            let mut z = [0.; MAX + 1];
            z[0] = u;
            z[1] = v;
            let ans = simplex::<false>(z, 1).unwrap();
            let exact = if u == v {
                u.exp()
            } else if (v - u).abs() < 0.1 {
                u.exp() * (v - u).exp_m1() / (v - u)
            } else {
                (v.exp() - u.exp()) / (v - u)
            };
            assert!((ans.midpoint() - exact).abs() <= 1e-12 * exact.abs());
            assert!(ans.lower() >= 0.);
        }
        let z = [0.; MAX + 1];
        let mut vol = 1.;
        for m in 1..=MAX {
            vol /= m as f64;
            assert!(simplex::<false>(z, m).unwrap().contains(vol));
        }
    }
}
