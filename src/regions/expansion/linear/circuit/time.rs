//! Weighted moments for a drifting acyclic affine field.
//!
//! The ordinary graph encloses the field on each calendar segment.
//! Here time differentiation recovers the first integral correction on
//! each subpanel. The resulting program contains only ordinary circuit
//! instructions. Differentiate that integral representation in parameters
//! with the weighted jet rule. Each integral weight used for a coefficient
//! enclosure is positive and independent of those parameters.
//!
//! A rate can vanish at the parameter anchor while its parameter
//! derivatives vary with the transfer time. Decide which rates can vary
//! from the program, never from a sampled rate.
use super::{Op, Program, Settings, I};

#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Zero,
    Fixed,
    Varying,
}

pub(super) fn varying(field: &Program, at: &Settings) -> Option<Vec<bool>> {
    use Motion::*;
    let mut m = Vec::with_capacity(field.ops.len());
    let fixed = |x: I| if x == I::ZERO { Zero } else { Fixed };
    for &op in &field.ops {
        let any = |a: usize, b: usize| {
            if m[a] == Varying || m[b] == Varying {
                Varying
            } else {
                Fixed
            }
        };
        m.push(match op {
            Op::Time => Varying,
            Op::Covariate(j) => {
                let &(a, b) = at.covariates.get(j)?;
                if b == I::ZERO {
                    fixed(a)
                } else {
                    Varying
                }
            }
            Op::Rate(i) => fixed(*at.rates.get(i)?),
            Op::Constant(c) => fixed(I::point(c)),
            Op::Parameter(_) => Fixed,
            Op::Mul(a, b) if m[a] == Zero || m[b] == Zero => Zero,
            Op::Div(a, _) if m[a] == Zero => Zero,
            Op::Add(a, b) | Op::Sub(a, b) if m[a] == Zero && m[b] == Zero => Zero,
            Op::Mul(a, b) | Op::Div(a, b) | Op::Add(a, b) | Op::Sub(a, b) => any(a, b),
            Op::Square(i) | Op::Sqrt(i) => m[i],
            Op::Exp(i) | Op::Ln(i) | Op::PowLog(i, _) => any(i, i),
            _ => return None,
        });
    }
    Some(field.results.iter().map(|&i| m[i] == Varying).collect())
}

use super::{Builder, Id, Inst, Inst::*, DIM};
// Time Taylor coefficients x, d/dt x and half d²/dt² x.
#[derive(Clone, Copy)]
struct Coeff {
    x: Id,
    d: Id,
    c: Id,
}
#[derive(Clone, Copy)]
struct Node {
    // Integrated diagonal and the enclosure of h² d/dt a(t).
    z: Id,
    slope: Id,
    // For one edge at normalized time tau, the weighted slope lies
    // in drift + (2 tau - 1) bend. See the triangular integral below.
    drift: Id,
    bend: Id,
}
#[derive(Clone, Copy)]
struct Edge {
    // Transfer h g at the center, on the whole panel, and h² g'.
    mid: Id,
    whole: Id,
    drift: Id,
}

impl Builder {
    pub(super) fn timed(
        &mut self,
        field: &Program,
        at: &Settings,
        time: I,
        h: I,
        source: &[Id],
        panels: usize,
    ) -> Option<Vec<Id>> {
        if !time.is_valid() || !h.is_valid() || h.lower() < 0. {
            return None;
        }
        if !varying(field, at)?.contains(&true) {
            return self.advance(field, at, time, h, source);
        }
        // The extra correction coefficients can depend on residence
        // fractions, so use the weighted derivative rule even when all
        // original off-diagonal entries happen to be time independent.
        self.varying_gains = true;
        self.varying_rates = true;
        let live = field.slice(&field.results);
        let dt = h / I::point(panels as f64);
        if !dt.is_valid() {
            return None;
        }
        let mut x = source.to_vec();
        for j in 0..panels {
            let begin = time + I::point(j as f64) * dt;
            // Preserve all original domain checks on the whole panel.
            // Quotient rewriting leaves some instructions with no
            // readout descendants. Their derivatives are not needed.
            self.program(field, at, &[], begin + I::new(0., dt.upper()))?;
            x = self.panel(&live, at, begin, dt, &x)?;
        }
        Some(x)
    }

    fn panel(
        &mut self,
        field: &Program,
        at: &Settings,
        time: I,
        h: I,
        source: &[Id],
    ) -> Option<Vec<Id>> {
        // A nonnegative true duration is an input invariant. Intersection
        // with that domain also covers a rounded zero from the division.
        let h = I::new(h.lower().max(0.), h.upper());
        if !time.is_valid() || !h.is_valid() {
            return None;
        }
        let center = time + h * I::point(0.5);
        let slab = time + I::new(0., h.upper());
        if !center.is_valid() || !slab.is_valid() {
            return None;
        }
        let mid = self.clock_derivative(field, at, center)?;
        let whole = self.clock_derivative(field, at, slab)?;
        let n = source.len();
        if mid.len() != n * (n + 1) || whole.len() != mid.len() {
            return None;
        }
        let zero = self.push(Inst::number(I::ZERO))?;
        let one = self.push(Inst::number(I::ONE))?;
        let dt = self.push(Inst::number(h))?;
        let dt2 = self.push(Inst::number(h.square()))?;
        let cubic = self.push(Inst::number(h.square() * h / I::point(12.)))?;
        let signed = self.push(Inst::number(I::new(-0.5, 0.5) * h.square() * h))?;
        let sixth = self.push(Inst::number(h.square() * h / I::point(3.)))?;
        let empty = Node {
            z: zero,
            slope: zero,
            drift: zero,
            bend: zero,
        };
        let off = Edge {
            mid: zero,
            whole: zero,
            drift: zero,
        };
        let mut diag = [empty; DIM + 1];
        let mut edges = vec![Vec::<(usize, Edge)>::new(); n + 1];
        for (k, (&mc, &Coeff { x: range, d, c })) in mid.iter().zip(&whole).enumerate() {
            let center = mc.x;
            if self.literals[range] == I::ZERO {
                continue;
            }
            let (i, j) = (k / (n + 1), k % (n + 1));
            let slope = self.push(Mul(dt2, d))?;
            if i == j {
                // The linear-in-time term integrates to zero about
                // the midpoint. The remaining positive weight integrates
                // to 1/12 on the second Taylor coefficient a''/2.
                let base = self.push(Mul(dt, center))?;
                let error = self.push(Mul(cubic, c))?;
                let z = self.push(Add(base, error))?;
                // The average of a' below has triangular density with
                // mode tau. For U,V independent uniform on [0,1] let
                // T=(1-tau)min(U,V)+tau max(U,V). Then T has this law,
                // E(T-1/2)=(2 tau-1)/6 and E|T-1/2| <= 1/4 by convexity.
                // Expand a' about the midpoint and keep that signed
                // first moment. The residual uses 2(c-c_mid) because
                // c is a''/2. All averages include their endpoints.
                let at = self.push(Mul(dt2, mc.d))?;
                let shift = self.push(Sub(c, mc.c))?;
                let rem = self.push(Mul(signed, shift))?;
                let drift = self.push(Add(at, rem))?;
                let bend = self.push(Mul(sixth, mc.c))?;
                diag[i] = Node {
                    z,
                    slope,
                    drift,
                    bend,
                };
            } else {
                // Tag only a whole occurrence that is structurally an
                // independent, constant transfer parameter. A varying
                // gain may agree with P at its midpoint.
                let (p, r) = match (self.ops[range], self.ops[center]) {
                    (P(a), P(b)) if a == b && self.literals[d] == I::ZERO => {
                        let role = self.push(Gain(a))?;
                        (role, role)
                    }
                    _ => (center, range),
                };
                let edge = Edge {
                    mid: self.push(Mul(dt, p))?,
                    whole: self.push(Mul(dt, r))?,
                    drift: slope,
                };
                edges[j].push((i, edge));
            }
        }
        let mut sum = vec![zero; n];
        let mut work = Vec::new();
        for (i, u) in source.iter().copied().chain([one]).enumerate() {
            work.push((i, 0usize, u, [empty; DIM + 1], [off; DIM], 0usize));
        }
        while let Some((i, mask, u, mut nodes, mut gains, count)) = work.pop() {
            if mask & (1 << i) != 0 {
                return None;
            }
            *nodes.get_mut(count)? = diag[i];
            if i < n && self.literals[u] != I::ZERO {
                let factor = if count == 0 {
                    self.push(Exp(nodes[0].z))?
                } else {
                    self.path(&nodes[..=count], &gains[..count])?
                };
                let term = self.push(Mul(u, factor))?;
                sum[i] = self.push(Add(sum[i], term))?;
            }
            // Validate structural paths even from exactly empty states.
            for &(j, edge) in &edges[i] {
                *gains.get_mut(count)? = edge;
                work.push((j, mask | (1 << i), u, nodes, gains, count + 1));
            }
        }
        Some(sum)
    }

    fn weighted(&mut self, f: Id, nodes: &[Node], repeated: &[usize]) -> Option<Id> {
        if self.literals[f] == I::ZERO {
            return Some(f);
        }
        let mut ids = [0; DIM + 1];
        let n = nodes.len() + repeated.len();
        let zero = self.push(Inst::number(I::ZERO))?;
        ids.fill(zero);
        for (out, node) in ids
            .get_mut(..n)?
            .iter_mut()
            .zip(nodes.iter().chain(repeated.iter().map(|&i| &nodes[i])))
        {
            *out = node.z;
        }
        ids[..n].sort_unstable();
        let m = self.push(Moment(ids, n))?;
        // jet.rs differentiates the whole product as one integral.
        self.push(Mul(f, m))
    }

    // Write tau_j for the transfer time after stage j in normalized
    // coordinates. Replace each diagonal integral by its panel mean.
    // The difference in the exponent is
    //   B = sum_j b_j tau_j (1-tau_j),
    //   b_j in h² [a'_{j+1} - a'_j]/2.
    // Indeed the running integral minus tau times the full integral
    // is -h² times the integral of a' against min(s,tau)(1-max(s,tau)),
    // of mass tau(1-tau)/2. No division at the endpoints is necessary.
    // Use e^B=1+B ∫_0^1 e^{tB} dt, retaining an extra term for one
    // transfer. Every tau(1-tau) is a sum of products u_l u_r of
    // residence fractions straddling a transfer.
    fn path(&mut self, nodes: &[Node], gains: &[Edge]) -> Option<Id> {
        let n = nodes.len();
        let m = gains.len();
        if m == 0 || m + 1 != n || m > DIM {
            return None;
        }
        let zero = self.push(Inst::number(I::ZERO))?;
        let one = self.push(Inst::number(I::ONE))?;
        let half = self.push(Inst::number(I::point(0.5)))?;
        let quarter = self.push(Inst::number(I::new(0., 0.25)))?;
        let mut suffix = [one; DIM + 1];
        for j in (0..m).rev() {
            suffix[j] = self.push(Mul(gains[j].mid, suffix[j + 1]))?;
        }
        let mut full = one;
        let mut exponent = zero;
        let mut delta = [zero; DIM];
        let mut b = [zero; DIM];
        for (j, &g) in gains.iter().enumerate() {
            // Telescope the product about its midpoint factors. The
            // jth coefficient multiplies (tau_j - 1/2), with no division
            // by a possibly zero or sign-changing gain.
            let before = self.push(Mul(full, g.drift))?;
            delta[j] = self.push(Mul(before, suffix[j + 1]))?;
            full = self.push(Mul(full, g.whole))?;
            let diff = self.push(Sub(nodes[j + 1].slope, nodes[j].slope))?;
            b[j] = self.push(Mul(half, diff))?;
            let e = self.push(Mul(quarter, b[j]))?;
            exponent = self.push(Add(exponent, e))?;
        }
        if n + 2 > DIM + 1 {
            let scale = self.push(Exp(exponent))?;
            let error = self.push(Mul(full, scale))?;
            // A long path still fits its original integral but has
            // insufficient repeated-node slots for all corrections.
            return self.weighted(error, nodes, &[]);
        }
        // The entire positive integral phi1(B) is itself a moment.
        // This avoids division at B=0 and uses both signs of B.
        let mut args = [zero; DIM + 1];
        args[1] = exponent;
        let phi = if n == 2 {
            one
        } else {
            self.push(Moment(args, 2))?
        };
        let error = self.push(Mul(full, phi))?;
        let mut sum = self.weighted(suffix[0], nodes, &[])?;
        if delta[..m].iter().any(|&v| self.literals[v] != I::ZERO) {
            for i in 0..n {
                let mut slope = zero;
                for (j, &v) in delta[..m].iter().enumerate() {
                    slope = self.push(if j >= i { Add(slope, v) } else { Sub(slope, v) })?;
                }
                let factor = self.push(Mul(half, slope))?;
                let term = self.weighted(factor, nodes, &[i])?;
                sum = self.push(Add(sum, term))?;
            }
        }
        if n == 2 {
            // e^B = 1+B+B² phi2(B), phi2(B)=J_2(0,0,B).
            // Here B=b u0 u1. The repeated moments insert
            // u0² u1² / (2! 2!) into the positive weight.
            let phi2 = self.push(Moment(args, 3))?;
            let bsq = self.push(Square(b[0]))?;
            let mult = self.push(Inst::number(I::point(4.)))?;
            let c = self.push(Mul(full, bsq))?;
            let c = self.push(Mul(c, mult))?;
            let c = self.push(Mul(c, phi2))?;
            let q = self.weighted(c, nodes, &[0, 0, 1, 1])?;
            sum = self.push(Add(sum, q))?;
            // The one-transfer trend has signed coefficient
            // (bend_1-bend_0) u0 u1 (u0-u1)/2. Tripling a node
            // inserts u_i²/2. Leave any varying gain *inside* each
            // integral before subtracting the two resulting bounds.
            let shift = self.push(Sub(nodes[1].bend, nodes[0].bend))?;
            let trend = self.push(Mul(full, shift))?;
            let a = self.weighted(trend, nodes, &[0, 0, 1])?;
            let b0 = self.weighted(trend, nodes, &[0, 1, 1])?;
            let diff = self.push(Sub(a, b0))?;
            sum = self.push(Add(sum, diff))?;
            // Use the refined constant component only in the first
            // power of B. B² above needs the full slope interval.
            let shift = self.push(Sub(nodes[1].drift, nodes[0].drift))?;
            b[0] = self.push(Mul(half, shift))?;
        }
        for left in 0..m {
            let mut factor = zero;
            for right in left + 1..n {
                factor = self.push(Add(factor, b[right - 1]))?;
                let w = self.push(Mul(error, factor))?;
                let term = self.weighted(w, nodes, &[left, right])?;
                sum = self.push(Add(sum, term))?;
            }
        }
        Some(sum)
    }

    // Keep an explicit (1-f) x in a form accepted by mixed_rate, even
    // for a signed derivative x and even when f=1.
    fn weighted_slope(&mut self, left: Id, right: Id) -> Option<Id> {
        for (q, x) in [(left, right), (right, left)] {
            if let Sub(one, f) = self.ops[q] {
                if self.literals[one] == I::ONE
                    && matches!(self.ops[f], P(_))
                    && self.literals[x] != I::ZERO
                {
                    let zero = self.push(Inst::number(I::ZERO))?;
                    return self.push(Blend(f, x, zero));
                }
            }
        }
        self.push(Mul(left, right))
    }

    // Differentiate the lowered field before specializing the clock.
    // All nonconstant covariates are affine on this event interval.
    fn clock_derivative(&mut self, p: &Program, at: &Settings, time: I) -> Option<Vec<Coeff>> {
        let zero = self.push(Inst::number(I::ZERO))?;
        let one = self.push(Inst::number(I::ONE))?;
        let two = self.push(Inst::number(I::point(2.)))?;
        let half = self.push(Inst::number(I::point(0.5)))?;
        let mut r = Vec::<Coeff>::with_capacity(p.ops.len());
        let fixed = |x: Id| Coeff {
            x,
            d: zero,
            c: zero,
        };
        for &op in &p.ops {
            let a = match op {
                Op::Time => Coeff {
                    x: self.push(Inst::number(time))?,
                    d: one,
                    c: zero,
                },
                Op::Rate(i) => fixed(self.push(Inst::number(*at.rates.get(i)?))?),
                Op::Covariate(i) => {
                    let &(u, v) = at.covariates.get(i)?;
                    Coeff {
                        x: self.push(Inst::number(u + time * v))?,
                        d: self.push(Inst::number(v))?,
                        c: zero,
                    }
                }
                Op::Parameter(i) => fixed(self.push(P(i))?),
                Op::Constant(c) => fixed(self.push(Inst::number(I::point(c)))?),
                Op::Add(a, b) | Op::Sub(a, b) => {
                    let make = if matches!(op, Op::Add(..)) { Add } else { Sub };
                    Coeff {
                        x: self.push(make(r[a].x, r[b].x))?,
                        d: self.push(make(r[a].d, r[b].d))?,
                        c: self.push(make(r[a].c, r[b].c))?,
                    }
                }
                Op::Mul(a, b) => {
                    let (u, v) = (r[a], r[b]);
                    let x = self.push(Mul(u.x, v.x))?;
                    let l = self.weighted_slope(u.d, v.x)?;
                    let g = self.weighted_slope(u.x, v.d)?;
                    let d = self.push(Add(l, g))?;
                    let l = self.weighted_slope(u.c, v.x)?;
                    let g = self.weighted_slope(u.x, v.c)?;
                    let t = self.push(Add(l, g))?;
                    let mix = self.push(Mul(u.d, v.d))?;
                    Coeff {
                        x,
                        d,
                        c: self.push(Add(t, mix))?,
                    }
                }
                Op::Div(a, b) => {
                    let (u, v) = (r[a], r[b]);
                    let x = self.push(Div(u.x, v.x))?;
                    let nonzero = |j| self.literals[j] != I::ZERO;
                    if [u.d, u.c, v.d, v.c].into_iter().any(nonzero) {
                        let t = self.push(Mul(x, v.d))?;
                        let m = self.push(Sub(u.d, t))?;
                        let d = self.push(Div(m, v.x))?;
                        let t = self.push(Mul(x, v.c))?;
                        let m = self.push(Sub(u.c, t))?;
                        let t = self.push(Mul(d, v.d))?;
                        let n = self.push(Sub(m, t))?;
                        Coeff {
                            x,
                            d,
                            c: self.push(Div(n, v.x))?,
                        }
                    } else {
                        fixed(x)
                    }
                }
                Op::Ln(i) | Op::PowLog(i, _) => {
                    let u = r[i];
                    let x = self.push(Ln(u.x))?;
                    if self.literals[u.d] == I::ZERO && self.literals[u.c] == I::ZERO {
                        fixed(x)
                    } else {
                        let d = self.push(Div(u.d, u.x))?;
                        let t = self.push(Square(d))?;
                        let t = self.push(Mul(half, t))?;
                        let y = self.push(Div(u.c, u.x))?;
                        Coeff {
                            x,
                            d,
                            c: self.push(Sub(y, t))?,
                        }
                    }
                }
                Op::Sqrt(i) => {
                    let u = r[i];
                    let x = self.push(Sqrt(u.x))?;
                    if self.literals[u.d] == I::ZERO && self.literals[u.c] == I::ZERO {
                        fixed(x)
                    } else {
                        let den = self.push(Mul(two, x))?;
                        let d = self.push(Div(u.d, den))?;
                        let q = self.push(Square(d))?;
                        let y = self.push(Sub(u.c, q))?;
                        Coeff {
                            x,
                            d,
                            c: self.push(Div(y, den))?,
                        }
                    }
                }
                Op::Exp(i) => {
                    let u = r[i];
                    let x = self.push(Exp(u.x))?;
                    let t = self.push(Square(u.d))?;
                    let y = self.push(Mul(half, t))?;
                    let z = self.push(Add(u.c, y))?;
                    Coeff {
                        x,
                        d: self.push(Mul(x, u.d))?,
                        c: self.push(Mul(x, z))?,
                    }
                }
                Op::Square(i) => {
                    let u = r[i];
                    let t = self.push(Mul(two, u.x))?;
                    let y = self.push(Mul(t, u.c))?;
                    let q = self.push(Square(u.d))?;
                    Coeff {
                        x: self.push(Square(u.x))?,
                        d: self.push(Mul(t, u.d))?,
                        c: self.push(Add(y, q))?,
                    }
                }
                _ => return None,
            };
            r.push(a);
        }
        p.results.iter().map(|&i| r.get(i).copied()).collect()
    }
}
