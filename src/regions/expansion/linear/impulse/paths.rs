//! Frozen response at an observed state j. In the Laplace resolvent,
//! eliminate the input vertex i after collecting its diagonal return:
//! G[j,i] = G[i,i] sum_{k != i} A[k,i] G_without_i[j,k].
//! Iteration gives all simple input-to-j paths, each weighted by the
//! product of its rates. Each visited vertex contributes its diagonal
//! return in the current principal submatrix. Detailed balance on the
//! returning components makes every such return a probability mixture
//! of decaying exponentials. With m edges their convolution equals t^m
//! times a positive exponential mixture of mass 1/m!. Only the first
//! return contains the varying central loss. Different lengths retain
//! separate age powers and a common normalization per readout state.
use super::{nonnegative, valid, OdeImpulseInput, OdeImpulseReading, Program, I};
use std::collections::BTreeMap;

struct Graph {
    // At most 32 states. Rates are indexed by [source][destination].
    rates: Vec<Vec<I>>,
    symbols: Vec<Vec<usize>>,
    next: Vec<Vec<usize>>,
    reach: Vec<u32>,
}
impl Graph {
    fn new(n: usize, code: &Program, ids: &[usize], v: &[I]) -> Option<Self> {
        let mut rates = vec![vec![I::ZERO; n]; n];
        let mut symbols = vec![vec![0; n]; n];
        let mut next = vec![vec![]; n];
        let mut reach = (0..n).map(|i| 1u32 << i).collect::<Vec<_>>();
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let k = code.results[j * (n + 1) + i];
                let r = nonnegative(v[k])?;
                if r.upper() > 0. {
                    rates[i][j] = r;
                    symbols[i][j] = ids[k];
                    next[i].push(j);
                    reach[i] |= 1 << j;
                }
            }
        }
        for k in 0..n {
            let from_k = reach[k];
            for r in &mut reach {
                if *r & (1 << k) != 0 {
                    *r |= from_k;
                }
            }
        }
        Some(Self {
            rates,
            symbols,
            next,
            reach,
        })
    }

    // On each possible returning component, prove the cycle products
    // are identical as formal multisets of shared rate expressions.
    // Equal interval ranges alone never establish an identity. At a
    // zero parameter a component may split. A positive directed cycle
    // still has a positive reverse cycle by that SAME product identity.
    // The proof survives deletion of any vertices.
    fn reversible_returns(&self, root: usize) -> Option<()> {
        let mut potential = vec![None; self.next.len()];
        for seed in 0..self.next.len() {
            if self.reach[root] & (1 << seed) == 0 || potential[seed].is_some() {
                continue;
            }
            potential[seed] = Some(BTreeMap::<usize, i32>::new());
            let mut queue = vec![seed];
            while let Some(i) = queue.pop() {
                for &j in &self.next[i] {
                    if self.reach[j] & (1 << i) == 0 {
                        continue; // one-way exit, never part of a return
                    }
                    if self.rates[j][i] == I::ZERO {
                        return None;
                    }
                    let mut trial = potential[i].as_ref()?.clone();
                    *trial.entry(self.symbols[i][j]).or_default() += 1;
                    *trial.entry(self.symbols[j][i]).or_default() -= 1;
                    trial.retain(|_, count| *count != 0);
                    match &potential[j] {
                        Some(old) if *old != trial => return None,
                        Some(_) => (),
                        None => {
                            potential[j] = Some(trial);
                            queue.push(j);
                        }
                    }
                }
            }
        }
        Some(())
    }

    // Every simple path has at most n-1 transfers. Count all walks up
    // to this length that do not return to the input or immediately
    // reverse an edge. On trees and DAGs this is exact. On cyclic
    // networks extra walks only enlarge the mass caps and the set of
    // age powers enclosed by the common history bounds. All destinations
    // are handled together with O(n^2) memory and O(n^4) work.
    fn masses(&self, root: usize) -> Vec<Vec<I>> {
        let n = self.next.len();
        let mut out = vec![vec![I::ZERO; n]; n];
        let mut current = vec![vec![I::ZERO; n]; n];
        for &j in &self.next[root] {
            current[root][j] = self.rates[root][j];
            out[j][1] = self.rates[root][j];
        }
        let mut next = vec![vec![I::ZERO; n]; n];
        // Depth indexes a column and the factorial divisor. The inner
        // walk updates several different rows of this same column.
        #[allow(clippy::needless_range_loop)]
        for depth in 2..n {
            let mut active = false;
            for row in &mut next {
                row.fill(I::ZERO);
            }
            for (prev, row) in current.iter().enumerate() {
                for &i in &self.next[prev] {
                    let v = row[i];
                    if v == I::ZERO {
                        continue;
                    }
                    for &j in &self.next[i] {
                        if j == root || j == prev {
                            continue;
                        }
                        let w = (v * self.rates[i][j]) / I::point(depth as f64);
                        next[i][j] = next[i][j] + w;
                        out[j][depth] = out[j][depth] + w;
                        active = true;
                    }
                }
            }
            if !active {
                break;
            }
            std::mem::swap(&mut current, &mut next);
        }
        out
    }
}

struct Profile {
    power: u32,
    extra: Vec<(u32, f64)>,
    mass: I,
}

fn profile(weights: &[I], ages: &mut [f64]) -> Profile {
    let Some(p) = weights.iter().position(|&w| w != I::ZERO) else {
        return Profile {
            power: 1,
            extra: Vec::new(),
            mass: I::ZERO,
        };
    };
    let mut result = Profile {
        power: p as u32,
        extra: Vec::new(),
        mass: weights[p],
    };
    if !weights[p + 1..].iter().any(|&v| v != I::ZERO) {
        return result;
    }
    // An arbitrary positive binary64 normalization is valid. Choose
    // it once per state and store the very same value for both the
    // mass products and the reciprocal scaling of the dose histories.
    ages.sort_unstable_by(f64::total_cmp);
    let scale = ages
        .get(ages.len() / 2)
        .copied()
        .unwrap_or(1.)
        .clamp(2f64.powi(-20), 2f64.powi(20));
    let mut factor = 1.;
    for (m, &w) in weights.iter().enumerate().skip(p + 1) {
        factor *= scale;
        if w != I::ZERO {
            result.mass = result.mass + I::point(factor) * w;
            result.extra.push((m as u32, factor));
        }
    }
    result
}

pub(super) fn classify(
    root: usize,
    n: usize,
    code: &Program,
    ids: &[usize],
    rows: &mut [Vec<OdeImpulseReading>],
) -> Option<bool> {
    // Every validated off-diagonal is parameter-only. One propagated
    // trace therefore suffices for ALL patients and observation times.
    let Some(v) = rows.iter().flatten().find_map(|r| r.past.as_deref()) else {
        // Only zero-age inputs. No off-site response can have arrived.
        // Keep the conservative dilation with no graph to inspect.
        return Some(true);
    };
    let graph = Graph::new(n, code, ids, v)?;
    graph.reversible_returns(root)?;
    let masses = graph.masses(root);
    let mut ages = vec![vec![]; n];
    for r in rows.iter().flatten() {
        let oldest = r
            .inputs
            .iter()
            .map(|u| match u {
                OdeImpulseInput::Bolus { age, .. } => age.upper(),
                OdeImpulseInput::Infusion { old, .. } => old.upper(),
            })
            .fold(0., f64::max);
        if oldest.is_finite() && oldest > 0. {
            ages[r.state].push(oldest);
        }
    }
    let profiles = masses
        .iter()
        .zip(&mut ages)
        .map(|(w, t)| profile(w, t))
        .collect::<Vec<_>>();
    for r in rows.iter_mut().flatten().filter(|r| r.state != root) {
        let data = &profiles[r.state];
        r.power = data.power;
        r.extra_powers.clone_from(&data.extra);
        r.mass_upper = valid(data.mass * r.gain).map_or(f64::INFINITY, I::upper);
    }
    Some(
        graph.next[root]
            .iter()
            .any(|&j| graph.reach[j] & (1 << root) != 0),
    )
}
