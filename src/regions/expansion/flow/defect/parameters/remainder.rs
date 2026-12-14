//! Write L(v)=X(0)+DX(0)v for the exact first-order trajectory.
//! The field on L has finite quadratic coefficients G_ij, supplied by
//! the regular anchored algebra. The difference X(v)−L(v) then solves
//! a linear inhomogeneous equation with Jacobian averaged over the line
//! from L(v) to X(v). A single Jacobian enclosure on a verified tube
//! works for every channel and every displacement in the requested box.
use super::{comparison, pairs, Family, I, J, N};

use super::super::super::super::{linear, Op, Program};

// Cancel only exact syntactically repeated terms in the field sum.
// All original operations remain live and are checked by the Jacobian.
fn sum(code: &Program, mask: usize, ids: &[usize]) -> Option<Vec<(usize, i32)>> {
    if code.results.len() < 2 {
        return None;
    }

    let mut count = vec![0_i32; ids.len()];
    for (i, &k) in code.results.iter().enumerate() {
        if mask & (1 << i) != 0 {
            let id = ids[k];
            count[id] = count[id].checked_add(1)?;
        }
    }
    let mut terms = Vec::new();
    for k in (0..count.len()).rev() {
        let c = count[k];
        if c == 0 {
            continue;
        }
        let mut put = |a: usize, s: i32| -> Option<()> {
            let j = ids[a];
            if j >= k {
                return None;
            }
            count[j] = count[j].checked_add(c.checked_mul(s)?)?;
            Some(())
        };
        use Op::*;
        match code.ops[k] {
            Add(i, j) => {
                put(i, 1)?;
                put(j, 1)?;
            }
            Sub(i, j) => {
                put(i, 1)?;
                put(j, -1)?;
            }
            Mul(i, j) if matches!(code.ops[i], Constant(1.)) => put(j, 1)?,
            Mul(i, j) | Div(i, j) if matches!(code.ops[j], Constant(1.)) => put(i, 1)?,
            Mul(i, j) if matches!(code.ops[i], Constant(-1.)) => put(j, -1)?,
            Mul(i, j) | Div(i, j) if matches!(code.ops[j], Constant(-1.)) => put(i, -1)?,
            _ => terms.push((k, c)),
        }
    }
    Some(terms)
}

use super::super::Vector;
const SETS: usize = 1 << N;
type Deck = [I; SETS];

pub(super) struct Plan {
    rows: Vec<Vec<(usize, i32)>>,
    source: Program,
    map: Vec<Vec<(usize, i32)>>,
}
impl Plan {
    pub(super) fn new(p: &Program) -> Option<Self> {
        if !(2..=N).contains(&p.results.len()) {
            return None;
        }
        let ids = linear::representatives(p);
        let mut rows = Vec::new();
        let mut map = Vec::new();
        let mut source = p.clone();
        for mask in 0..(1 << p.results.len()) {
            let row = sum(p, mask, &ids)?;
            let indices = row
                .iter()
                .map(|&(j, c)| {
                    let k = source
                        .results
                        .iter()
                        .position(|&i| i == j)
                        .unwrap_or_else(|| {
                            source.results.push(j);
                            source.results.len() - 1
                        });
                    (k, c)
                })
                .collect();
            rows.push(row);
            map.push(indices);
        }
        Some(Self { rows, source, map })
    }
}

fn meet(a: I, b: I) -> Option<I> {
    if !a.is_valid() || !b.is_valid() {
        return None;
    }
    let v = I::new(a.lower().max(b.lower()), a.upper().min(b.upper()));
    v.is_valid().then_some(v)
}

struct Channel {
    initial: Vector<I>,
    force: Vector<I>,
    scale: I,
    old: Deck,
    source: Deck,
}

use super::super::Matrix;

fn subset(s: usize, b: usize) -> bool {
    s & b == s
}
fn bit(s: usize, j: usize) -> bool {
    s & (1 << j) != 0
}

struct Relations {
    n: usize,
    weights: [Vector<I>; SETS],
    phi: Vec<Deck>,
    blocks: Vec<usize>,
    complete: bool,
}
fn directed(x: f64) -> f64 {
    if x.is_finite() {
        x.next_up()
    } else {
        f64::NAN
    }
}
#[inline]
fn diff(a: f64, b: f64) -> f64 {
    if a == b {
        0.
    } else {
        directed(a - b)
    }
}
#[inline]
fn addmul(a: f64, b: f64, c: f64) -> f64 {
    if a == 0. || b == 0. {
        c
    } else {
        directed(a.mul_add(b, c))
    }
}
impl Relations {
    fn new(n: usize, h: I, jac: &Matrix<I>, sums: &[Vector<I>]) -> Option<Self> {
        if !(2..=N).contains(&n) || !h.is_valid() || h.lower() <= 0. {
            return None;
        }
        let m = 1usize << n;
        if sums.len() != m
            || sums
                .iter()
                .any(|row| row[..n].iter().any(|x| !x.is_valid()))
            || jac[..n]
                .iter()
                .any(|row| row[..n].iter().any(|x| !x.is_valid()))
        {
            return None;
        }
        let mut blocks = Vec::new();
        for b in (1..m).rev() {
            if b.is_power_of_two() || blocks.iter().any(|&a| subset(b, a)) {
                continue;
            }
            let bad = (0..n).any(|j| {
                bit(b, j)
                    && (sums[b][j].upper() > 0.
                        || (0..n).any(|i| i != j && bit(b, i) && jac[i][j].lower() < 0.))
            });
            if !bad {
                blocks.push(b);
            }
            if b == m - 1 && !bad {
                break;
            }
        }
        let complete = *blocks.first()? == m - 1;
        let phi = Vec::new();
        let mut weights = [[I::ZERO; N]; SETS];
        for s in 1..m {
            if !blocks.iter().any(|&a| subset(s, a)) {
                continue;
            }
            for j in 0..n {
                let wr = sums[s][j] * h;
                if !wr.is_valid() {
                    return None;
                }
                let r = if bit(s, j) { -wr } else { wr };
                weights[s][j] = r;
            }
        }
        let mut all = Self {
            weights,
            phi,
            n,
            blocks,
            complete,
        };
        for &b in &all.blocks {
            all.phi.push(all.compute_phi(b)?);
        }
        Some(all)
    }
    fn compute_phi(&self, b: usize) -> Option<Deck> {
        let mut phi = [I::ZERO; SETS];
        for (s, slot) in phi[..=b].iter_mut().enumerate().skip(1) {
            if !subset(s, b) {
                continue;
            }
            let mut omega = I::ZERO;
            for j in 0..self.n {
                if !bit(b, j) {
                    continue;
                }
                let hi = self.weights[s][j].upper();
                if hi < 0. {
                    return None;
                }
                omega = omega + I::point(hi);
            }
            if !omega.is_valid() {
                return None;
            }
            let q = if omega == I::ZERO {
                I::ONE
            } else if omega.upper() < 1e-8 {
                I::new((1. - 0.5 * omega.upper()).next_down().max(0.), 1.)
            } else {
                (I::ONE - (-omega).exp()) / omega
            };
            if !q.is_valid() || q.lower() < 0. {
                return None;
            }
            *slot = q;
        }
        Some(phi)
    }
    fn advance(
        &self,
        ch: &Channel,
        direct: Option<&comparison::Bound>,
        iterations: usize,
    ) -> Option<(Deck, Deck)> {
        let n = self.n;
        let m = 1usize << n;
        let mut tube = [I::ZERO; SETS];
        let mut endpoint = [I::ZERO; SETS];
        if let Some(b) = direct {
            for s in 1..m {
                let j = s.trailing_zeros() as usize;
                tube[s] = tube[s ^ (1 << j)] + I::symmetric(b.tube[j]);
                if !self.complete {
                    endpoint[s] = endpoint[s ^ (1 << j)] + I::symmetric(b.end[j]);
                }
            }
        } else if !self.complete {
            return None;
        }
        for (&block, phi) in self.blocks.iter().zip(&self.phi) {
            let mut source = ch.source;
            if !self.complete {
                let d = direct?;
                for (s, entry) in source[..m].iter_mut().enumerate().skip(1) {
                    if !subset(s, block) {
                        continue;
                    }
                    for j in 0..n {
                        if !bit(block, j) {
                            *entry = *entry + I::symmetric(d.tube[j]) * self.weights[s][j];
                        }
                    }
                    if !entry.is_valid() {
                        return None;
                    }
                }
            }
            let hull = |z: &Deck| {
                (1..m)
                    .filter(|&s| subset(s, block))
                    .fold(I::ZERO, |a, s| a.hull(z[s]))
            };
            let full = hull(&ch.old) + hull(&source);
            if !full.is_valid() {
                return None;
            }
            for s in 1..m {
                if !subset(s, block) {
                    continue;
                }
                tube[s] = if direct.is_some() {
                    meet(full, tube[s])?
                } else {
                    full
                };
                endpoint[s] = if self.complete {
                    tube[s]
                } else {
                    meet(tube[s], endpoint[s])?
                };
            }
            for _ in 0..iterations {
                for s in (1..m).rev() {
                    if !subset(s, block) {
                        continue;
                    }
                    let old = ch.old[s];
                    let end = |positive: bool| -> f64 {
                        let orient = |x: I| if positive { x.upper() } else { -x.lower() };
                        let b = orient(old);
                        let here = orient(tube[s]);
                        let mut d = orient(source[s]);
                        for j in 0..n {
                            if !bit(block, j) {
                                continue;
                            }
                            let a = self.weights[s][j];
                            if a.upper() == 0. {
                                continue;
                            }
                            let other = orient(tube[s ^ (1 << j)]);
                            d = if other >= here {
                                addmul(a.upper(), diff(other, b), d)
                            } else {
                                addmul(
                                    a.lower().max(0.),
                                    diff(other, here),
                                    addmul(a.upper(), diff(here, b), d),
                                )
                            };
                        }
                        addmul(
                            if d >= 0. {
                                phi[s].upper()
                            } else {
                                phi[s].lower()
                            },
                            d,
                            b,
                        )
                    };
                    let z = I::new(-end(false), end(true));
                    endpoint[s] = meet(endpoint[s], z)?;
                    tube[s] = meet(tube[s], old.hull(z))?;
                }
            }
        }
        if let Some(b) = direct {
            for j in 0..n {
                endpoint[1 << j] = meet(endpoint[1 << j], I::symmetric(b.end[j]))?;
            }
        }
        Some((endpoint, tube))
    }
}

impl Family<'_> {
    pub(super) fn remainder(
        &self,
        x: &[J],
        time: I,
        h: I,
        linear: &[J],
        end: &mut [J],
        carry: &super::Carry,
    ) -> Option<super::Carry> {
        let seg = self.segment;
        let v = seg.v;
        let n = x.len();
        let m = 1usize << n;
        let p = self.balance.as_ref();
        let iterations = 3;
        let data = super::chart::chart(seg, p.map_or(seg.rhs, |p| &p.source), linear, time, &[])?;
        if data.len() < n {
            return None;
        }
        let mut baseline = [I::ZERO; N];
        let mut margin = [0.; N];
        let mut channels = Vec::with_capacity(v.len() * (v.len() + 1) / 2);
        let mut error = [I::ZERO; N];
        for (k, (i, j)) in pairs(v.len()).enumerate() {
            let mut initial = [I::ZERO; N];
            let mut force = [I::ZERO; N];
            let scale = I::point(v[i].magnitude())
                * I::point(v[j].magnitude())
                * I::point(if i == j { 1. } else { 2. });
            if !scale.is_valid() {
                return None;
            }
            for a in 0..n {
                let c = x[a].curvature.get(k).copied().unwrap_or(I::ZERO);
                let g = h * data[a].0.curvature.get(k).copied().unwrap_or(I::ZERO);
                if !c.is_valid() || !g.is_valid() {
                    return None;
                }
                initial[a] = c;
                force[a] = g;
                error[a] = error[a] + scale * I::point(c.magnitude());
            }
            let mut old = [I::ZERO; SETS];
            let mut source = [I::ZERO; SETS];
            if let Some(plan) = p {
                for s in 1..m {
                    let j = s.trailing_zeros() as usize;
                    old[s] = old[s ^ (1 << j)] + initial[j];
                    source[s] = source[s ^ (1 << j)] + force[j];
                    if let Some(prev) = carry.0.get(k * m + s) {
                        old[s] = meet(old[s], *prev)?;
                    }
                    let z = plan.map[s].iter().fold(I::ZERO, |y, &(id, c)| {
                        y + I::point(f64::from(c))
                            * data[id].0.curvature.get(k).copied().unwrap_or(I::ZERO)
                    });
                    source[s] = meet(source[s], h * z)?;
                }
            }
            let absolute = |a: I| I::point(a.magnitude());
            channels.push(Channel {
                initial: initial.map(absolute),
                force: force.map(absolute),
                scale,
                old,
                source,
            });
        }
        for i in 0..n {
            baseline[i] = linear[i].range(v);
            if !baseline[i].is_valid() || !error[i].is_valid() {
                return None;
            }
            margin[i] = (error[i].upper() * 1.5)
                .max(1e-10 * baseline[i].magnitude())
                .max(f64::MIN_POSITIVE);
        }
        let mut pass = Vec::new();
        for _ in 0..6 {
            let mut range = baseline;
            for i in 0..n {
                range[i] = range[i] + I::symmetric(margin[i]);
                if !range[i].is_valid() {
                    return None;
                }
            }
            let (mut region, positive) = self.regional.inward(time, &range, &carry.1)?;
            for i in 0..n {
                region[i] = region[i].hull(baseline[i]);
            }
            let (jac, rates) = self
                .regional
                .jacobian_sum(time, &region, p.map(|a| &a.rows[..]))?;
            let proof = rates.and_then(|r| Relations::new(n, h, &jac, &r));
            let op = if channels.len() > 2 * n {
                comparison::Basis::new(n, &jac, h)
            } else {
                None
            };
            let mut tube = [I::ZERO; N];
            pass.clear();
            for (k, ch) in channels.iter().enumerate() {
                let bound = op
                    .as_ref()
                    .and_then(|b| b.apply(&ch.initial, &ch.force))
                    .or_else(|| comparison::transport(n, &jac, h, &ch.initial, &ch.force));
                if let Some(r) = &proof {
                    let (e, b) = r.advance(ch, bound.as_ref(), iterations)?;
                    pass.extend_from_slice(&e[..m]);
                    for a in 0..n {
                        tube[a] = tube[a] + ch.scale * I::point(b[1 << a].magnitude());
                        end[a].curvature[k] = e[1 << a];
                    }
                } else {
                    let b = bound?;
                    for a in 0..n {
                        tube[a] = tube[a] + ch.scale * I::point(b.tube[a]);
                        end[a].curvature[k] = I::symmetric(b.end[a]);
                    }
                }
            }
            let mut closed = true;
            for i in 0..n {
                if !tube[i].is_valid() {
                    return None;
                }
                if tube[i].upper() >= margin[i] {
                    margin[i] = 1.25 * tube[i].upper();
                    closed = false;
                }
            }
            if closed {
                return Some((pass, positive));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subset_sums(n: usize, values: &Vector<I>) -> Deck {
        let mut sums = [I::ZERO; SETS];
        for s in 1..1usize << n {
            let j = s.trailing_zeros() as usize;
            sums[s] = sums[s ^ (1 << j)] + values[j];
        }
        sums
    }
    fn matrix_sums(n: usize, a: &Matrix<I>) -> Vec<Vector<I>> {
        let columns: [Deck; N] = std::array::from_fn(|j| subset_sums(n, &a.map(|r| r[j])));
        (0..1usize << n).map(|s| columns.map(|c| c[s])).collect()
    }
    fn channel(n: usize, y: [f64; N], f: [f64; N]) -> Channel {
        Channel {
            initial: y.map(|v| I::point(v.abs())),
            force: f.map(|v| I::point(v.abs())),
            scale: I::ONE,
            old: subset_sums(n, &y.map(I::point)),
            source: subset_sums(n, &f.map(I::point)),
        }
    }
    #[test]
    fn overlapping_blocks_use_their_own_external_forcing() {
        // Constant trajectory y = (1,-2,3) on two admissible blocks.
        // On the shared middle coordinate, the incoming terms from the
        // omitted states are 1/4 and 3, respectively.
        let a = [
            [-1., 2., -3., 0.],
            [1., -3., 4., 0.],
            [-2., 1., -4., 0.],
            [0.; N],
        ]
        .map(|r| r.map(I::point));
        let sums = matrix_sums(3, &a);
        let rel = Relations::new(3, I::point(0.25), &a, &sums).unwrap();
        assert_eq!(rel.blocks, vec![0b110, 0b011]);
        let ch = channel(3, [1., -2., 3., 0.], [3.5, -4.75, 4., 0.]);
        assert!(rel.advance(&ch, None, 3).is_none());
        let magnitude = [1., 2., 3., 0.];
        let direct = comparison::Bound {
            end: magnitude,
            tube: magnitude,
            local: [0.; N],
        };
        let (end, tube) = rel.advance(&ch, Some(&direct), 3).unwrap();
        for s in 0..8 {
            for z in [end[s], tube[s]] {
                assert!(
                    z.lower() <= ch.old[s].lower() && z.upper() >= ch.old[s].upper(),
                    "subset {s}"
                );
            }
        }
        assert!(Relations::new(3, I::new(-1., 1.), &a, &sums).is_none());
    }
    #[test]
    fn zero_transfer_rate_and_signed_sources() {
        let a = [[I::ZERO; N]; N];
        let rel = Relations::new(2, I::ONE, &a, &matrix_sums(2, &a)).unwrap();
        assert!(rel.complete);
        for f in [[0.; N], [2., -3., 0., 0.]] {
            let ch = channel(2, [-2., 1., 0., 0.], f);
            let (end, tube) = rel.advance(&ch, None, 3).unwrap();
            for s in 1..4 {
                assert_eq!(rel.phi[0][s], I::ONE);
                let target = ch.old[s].lower() + ch.source[s].lower();
                assert!(end[s].lower() <= target && target <= end[s].upper());
                assert!(end[s].upper() - end[s].lower() < 1e-12);
                assert!(tube[s].lower() <= ch.old[s].lower().min(target));
                assert!(tube[s].upper() >= ch.old[s].upper().max(target));
            }
        }
    }
    #[test]
    fn remove_only_exact_unit_factors_from_transfer_sums() {
        use Op::*;
        for c in [1., 1_f64.next_up()] {
            let p = Program {
                ops: vec![
                    State(0),
                    Constant(c),
                    Constant(-1.),
                    Mul(0, 1),
                    Div(3, 1),
                    Mul(2, 0),
                ],
                results: vec![4, 5],
            };
            assert_eq!(Plan::new(&p).unwrap().rows[3].is_empty(), c == 1.);
        }
    }
}
