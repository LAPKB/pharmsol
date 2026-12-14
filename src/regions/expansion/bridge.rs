//! First step through a fractional power of a zero source.
//!
//! Use this only for a power whose arguments are upstream of every
//! equation it affects. The upstream solution is unique on its own.
//! The downstream system then sees a known continuous forcing and must
//! have a regular field in its own states. In particular a zero source
//! alone never licenses following the zero solution of x' = sqrt(x).
use super::{
    super::compiler::{Op, Program},
    algebra::{pairs, Algebra, Core, Unary},
    flow::{Segment, Step},
    series::Inputs,
    I, J,
};

fn zero(x: &J) -> bool {
    x.value == I::ZERO && x.gradient.iter().chain(&x.curvature).all(|c| *c == I::ZERO)
}

// A genuine DSL power or square root of u, max(u,0), or either divided
// by a positive scale. Do not repair an explicit log(0) or invent a floor.
struct Power {
    target: usize,
    argument: usize,
    exponent: Option<usize>, // None denotes the implicit 1/2 of sqrt.
    source: usize,
    scale: Option<usize>,
    clamped: bool,
}
impl Power {
    fn parse(rhs: &Program, j: usize) -> Option<Self> {
        let ops = &rhs.ops;
        let (target, argument, exponent) = match ops[j] {
            Op::Sqrt(base) => (j, base, None),
            Op::PowLog(base, e)
                if matches!(ops.get(j + 1), Some(Op::Mul(l, p)) if *l == j && *p == e)
                    && matches!(ops.get(j + 2), Some(Op::Exp(i)) if *i == j + 1) =>
            {
                (j + 2, base, Some(e))
            }
            _ => return None,
        };
        let mut base = argument;
        let mut scale = None;
        let mut clamped = false;
        loop {
            match ops[base] {
                Op::Div(i, j) if scale.is_none() => {
                    scale = Some(j);
                    base = i;
                }
                Op::Max(i, j) if !clamped => {
                    if matches!(ops[i], Op::Constant(0.)) {
                        base = j;
                    } else if matches!(ops[j], Op::Constant(0.)) {
                        base = i;
                    } else {
                        return None;
                    }
                    clamped = true;
                }
                Op::State(source) => {
                    return Some(Self {
                        target,
                        argument,
                        exponent,
                        source,
                        scale,
                        clamped,
                    })
                }
                _ => return None,
            }
        }
    }

    fn split(&self, rhs: &Program, param: usize) -> Option<(Vec<bool>, Program, Program)> {
        // Fixed point of graph reachability, including indirect feedback
        // through state derivatives. A state may influence an earlier op.
        let mut influenced = vec![false; rhs.ops.len()];
        influenced[self.target] = true;
        loop {
            let mut changed = false;
            for (j, &op) in rhs.ops.iter().enumerate() {
                if influenced[j] {
                    continue;
                }
                let depends = match op {
                    Op::Time
                    | Op::Parameter(_)
                    | Op::Rate(_)
                    | Op::Covariate(_)
                    | Op::Constant(_) => false,
                    Op::State(s) => influenced[rhs.results[s]],
                    Op::Ln(i) | Op::Exp(i) | Op::Square(i) | Op::Sin(i, _) | Op::Cos(i, _) => {
                        influenced[i]
                    }
                    Op::Add(i, k)
                    | Op::Sub(i, k)
                    | Op::Mul(i, k)
                    | Op::Div(i, k)
                    | Op::Min(i, k)
                    | Op::Max(i, k)
                    | Op::PowLog(i, k) => influenced[i] || influenced[k],
                    // Leave extra switches and singular derivatives to a
                    // different verifier. They need their own regularity proof.
                    Op::Select(..)
                    | Op::Integral(..)
                    | Op::Compare(..)
                    | Op::HillRatio(..)
                    | Op::HillFraction(..)
                    | Op::Sqrt(..) => return None,
                };
                if depends {
                    influenced[j] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Check the entire original argument, including any divisor.
        // Only the chosen root itself may refer to a singular derivative.
        if influenced[self.argument]
            || self.exponent.is_some_and(|e| influenced[e])
            || !matches!(rhs.ops[0], Op::Constant(0.))
        {
            return None;
        }
        let down = rhs
            .results
            .iter()
            .map(|&j| influenced[j])
            .collect::<Vec<_>>();
        let roots = rhs
            .results
            .iter()
            .map(|&j| if influenced[j] { 0 } else { j })
            .collect::<Vec<_>>();
        let up = rhs.slice(&roots);
        let mut forced = rhs.clone();
        forced.ops[self.target] = Op::Parameter(param);
        let forced = forced.slice(&rhs.results);
        // Any other fractional powers must be state-independent. Their
        // domains will be checked over the complete slab during evaluation.
        for &op in &forced.ops {
            if let Op::PowLog(i, k) = op {
                if rhs
                    .slice(&[i, k])
                    .ops
                    .iter()
                    .any(|op| matches!(op, Op::State(_)))
                {
                    return None;
                }
            }
        }
        Some((down, up, forced))
    }
}

// For normalized time s in [0,1] and u=-m log s, s^(m p) = exp(-u p).
// Uniform derivative bounds follow by maximizing u^k exp(-u p), k=1,2.
// They also hold at s=0 by continuity. The rational constants use e>8/3.
fn time_factor(p: &J, v: &[I]) -> Option<J> {
    let a = I::point(p.range(v).lower());
    if !a.is_valid() || a.lower() <= 0. {
        return None;
    }
    let first = I::new(-(I::point(0.375) / a).upper(), 0.);
    let second = I::new(0., (I::point(0.28125) / a.square()).upper());
    let mut result = p.scale(first);
    result.value = I::new(0., 1.);
    let d = p.slopes(v);
    for (c, (i, j)) in result.curvature.iter_mut().zip(pairs(d.len())) {
        *c = *c + second * if i == j { d[i].square() } else { d[i] * d[j] };
    }
    result.valid().then_some(result)
}

// If u(0)=...=u^(m-1)(0)=0, write u(s)=s^m Q(s). The coefficient
// u^(m)/m! over the tube encloses Q by Taylor's integral remainder
// with common nonnegative unit-mass weight m(1-z)^(m-1).
fn factor(
    up: &Segment<'_>,
    state: usize,
    x: &[J],
    time: &J,
    broad: &Inputs<'_>,
    tube: &[J],
) -> Option<J> {
    let a = Algebra {
        v: up.v,
        delta: &[],
    };
    let start = Inputs { time, ..*broad };
    // Two derivatives cover a source reached through one intermediate
    // state. Higher orders are needed only if all of these are zero.
    let mut degree = 2;
    let m = loop {
        let initial = start.run(up.rhs, x.iter().cloned().map(Core::from), &a, degree)?;
        if let Some(j) = initial[state].iter().position(|t| !zero(t.full())) {
            break j;
        }
        if degree == up.config.order {
            return None;
        }
        degree = up.config.order;
    };
    if m == 0 {
        return None;
    }
    let whole = broad.run(up.rhs, tube.iter().cloned().map(Core::from), &a, m)?;
    Some(whole[state][m].full().clone())
}

fn powered(q: J, c: J, p: J, v: &[I]) -> Option<J> {
    let a = Algebra { v, delta: &[] };
    let den = a.finish(Core::from(c))?;
    let x = a.finish(a.quotient(Core::from(q), &den)?)?;
    let ln = a.finish(a.unary(Unary::Log, &x)?)?;
    let temporal = a.finish(Core::from(time_factor(&p, v)?))?;
    let mut scaled = Core::constant(I::ZERO);
    scaled.product(I::ONE, &ln, &a.finish(Core::from(p))?);
    let z = a.finish(a.unary(Unary::Exp, &a.finish(scaled)?)?)?;
    let mut r = Core::constant(I::ZERO);
    r.product(I::ONE, &temporal, &z);
    Some(a.finish(r)?.into_jet())
}

pub(super) fn attempt(
    seg: &Segment<'_>,
    x: &[J],
    positive: &[bool],
    time: &J,
    h: &J,
) -> Option<Step> {
    let v = seg.v;
    let power = (0..seg.rhs.ops.len())
        .filter_map(|j| Power::parse(seg.rhs, j))
        .find(|z| {
            let src = &x[z.source];
            zero(src)
                || (z.clamped
                    && (src.range(v).upper() < 0. || (v.is_empty() && src.value.contains(0.))))
        })?;
    let (down, upstream, driven) = power.split(seg.rhs, seg.params.len())?;
    let up = Segment {
        rhs: &upstream,
        ..*seg
    };
    let mut slab = time.clone();
    slab.axpy(I::new(0., 1.), h);
    let tube = up.tube(x, positive, &slab, h)?;
    let broad = Inputs {
        params: up.params,
        at: up.at,
        time: &slab,
        h,
        nonnegative: &tube.positive,
    };
    let roots = power
        .exponent
        .into_iter()
        .chain(power.scale)
        .collect::<Vec<_>>();
    let meta = seg.rhs.slice(&roots);
    let mut arguments = broad.eval(&meta, &tube.end, v)?.into_iter();
    // On the proved nonnegative path sqrt(s^m Q) = s^(m/2) sqrt(Q).
    // This identity requires no derivative of sqrt at the initial zero.
    let p = match power.exponent {
        Some(_) => arguments.next()?,
        None => J::constant(I::point(0.5)),
    };
    let c = match power.scale {
        Some(_) => arguments.next()?,
        None => J::constant(I::ONE),
    };
    if !(p.range(v).lower() > 0. && c.range(v).lower() > 0.) {
        return None;
    }
    let src = power.source;
    let u = tube.end[src].range(v);
    let still = broad.eval(&upstream, x, v)?.iter().all(zero);
    let force = if (still && zero(&x[src])) || (power.clamped && u.upper() < 0.) {
        J::constant(I::ZERO)
    } else if v.is_empty() && power.clamped {
        // For scalar replay the upstream tube alone is sufficient.
        let upper = I::point(u.upper()) / c.value;
        let top = (upper.ln() * p.value).exp();
        if !top.is_valid() {
            return None;
        }
        J::constant(I::new(0., top.upper()))
    } else {
        let q = factor(&up, src, x, time, &broad, &tube.end)?;
        let range = q.range(v);
        if power.clamped && range.upper() < 0. {
            J::constant(I::ZERO)
        } else if range.lower() > 0. {
            powered(q, c, p, v)?
        } else {
            // No sign can be asserted for this slab. Subdivide.
            return None;
        }
    };
    let constant_zero = zero(&force);
    let mut params = seg.params.to_vec();
    params.push(force);
    let forced = Segment {
        rhs: &driven,
        params: &params,
        ..*seg
    };
    if constant_zero {
        // An identically zero drive needs no startup penalty. Preserve
        // exact zeros before the first dose on stationary upstream blocks.
        let mut answer = forced.step(x, positive, time, h)?;
        if still {
            for (i, &affected) in down.iter().enumerate() {
                if !affected {
                    answer.end[i] = x[i].clone();
                    answer.positive[i] = positive[i];
                }
            }
        }
        return Some(answer);
    }
    // The true forcing varies in s. Use a single integral image for the
    // driven states. Never differentiate a frozen drive as if constant.
    let enclosure = forced.tube(x, positive, &slab, h)?;
    let input = Inputs {
        params: &params,
        nonnegative: &[],
        ..broad
    };
    let rhs = input.eval(&driven, &enclosure.end, v)?;
    let a = Algebra { v, delta: &[] };
    let dt = a.finish(Core::from(h.clone()))?;
    let mut next = x.to_vec();
    for (i, &affected) in down.iter().enumerate() {
        if !affected {
            continue;
        }
        let mut dz = Core::constant(I::ZERO);
        dz.product(I::ONE, &dt, &a.finish(Core::from(rhs[i].clone()))?);
        let mut increment = a.finish(dz)?.into_jet();
        increment.dense(v.len());
        let mut small = true;
        increment.visit(&x[i], |r, u| {
            small &= r.upper() - r.lower() <= seg.config.remainder_target * u.magnitude().max(1.);
            r
        });
        if !small {
            return None;
        }
        next[i].axpy(I::ONE, &increment);
        if !next[i].valid() || !next[i].range(v).is_valid() {
            return None;
        }
    }
    let mut result = up.step(x, positive, time, h)?;
    for (i, &affected) in down.iter().enumerate() {
        if affected {
            result.end[i] = std::mem::replace(&mut next[i], J::constant(I::ZERO));
            result.positive[i] = result.end[i].range(v).lower() >= 0.;
        }
    }
    Some(result)
}
