//! Integer homogeneity on the compiled instruction graph. The same
//! traversal constructs linear constraints in unknown parameter degrees
//! and replays each proposed assignment with checked scalar arithmetic.
use super::{Lag, OdeScale, Op, RegionalModel};
use pharmsol_dsl::AnalyzedBinaryOp as Binary;

enum Scope<'a> {
    SinglePair,
    AllOutputs,
    Group(&'a [usize]),
}

fn walk<D: Clone>(
    model: &RegionalModel,
    scope: Scope,
    zero: D,
    variable: impl Fn(usize) -> D,
    combine: impl Fn(&D, &D, bool) -> Option<D>,
    mut require: impl FnMut(&D, i32) -> Option<()>,
) -> Option<()> {
    let e = &model.equations;
    if e.info.analytical.is_some() || e.outputs.results.is_empty() {
        return None;
    }
    let lag = match &e.lag {
        Lag::Dynamic(p) => Some(p),
        Lag::Fixed(_) => None,
    };
    // A projection may also scale unobserved states. The additional
    // variables come after all parameters in the linear system.
    let retained = match scope {
        Scope::Group(slots) => Some(slots),
        _ => None,
    };
    let state = |j| variable(e.info.parameters.len() + j);
    if retained.is_some() {
        // Fixed dose amounts and infusion inputs must still enter with
        // degree zero. All lags and bioavailabilities are checked below.
        for route in &e.info.routes {
            require(&state(route.destination_offset), 0)?;
        }
    }
    let programs = [
        (&e.init, true, false),
        (&e.rhs, true, false),
        (&e.outputs, false, true),
    ]
    .into_iter()
    .chain(lag.map(|p| (p, false, false)))
    .chain(e.bioavailability.as_ref().map(|p| (p, false, false)));
    for (p, field, output) in programs {
        let literal_zero = |j| matches!(p.ops[j], Op::Constant(0.));
        let mut d: Vec<D> = Vec::with_capacity(p.ops.len());
        for &op in &p.ops {
            let power = match op {
                // Single-pair profiling accepts a smaller expression language
                // than the general scaling and response-group proofs.
                Op::Select(..)
                | Op::Compare(..)
                | Op::Integral(..)
                | Op::HillRatio(..)
                | Op::HillFraction(..)
                    if matches!(scope, Scope::SinglePair) =>
                {
                    return None
                }
                Op::State(i) if retained.is_some() => state(i),
                Op::Time | Op::State(_) | Op::Covariate(_) | Op::Rate(_) | Op::Constant(_) => {
                    zero.clone()
                }
                Op::Parameter(i) => variable(i),
                Op::Mul(a, b) => combine(&d[a], &d[b], false)?,
                Op::Div(a, b) => combine(&d[a], &d[b], true)?,
                Op::Square(a) => combine(&d[a], &d[a], false)?,
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b)
                | Op::Select(_, a, b)
                | Op::Compare(
                    Binary::Eq
                    | Binary::NotEq
                    | Binary::Lt
                    | Binary::LtEq
                    | Binary::Gt
                    | Binary::GtEq,
                    a,
                    b,
                ) => {
                    if let Op::Select(t, _, _) = op {
                        require(&d[t], 0)?;
                    }
                    // A positive common factor preserves comparisons,
                    // ties and min/max. A literal zero admits any degree.
                    if !literal_zero(a) && !literal_zero(b) {
                        require(&combine(&d[a], &d[b], true)?, 0)?;
                    }
                    if matches!(op, Op::Compare(..)) {
                        zero.clone()
                    } else {
                        d[if literal_zero(a) { b } else { a }].clone()
                    }
                }
                Op::Ln(a)
                | Op::Exp(a)
                | Op::Sqrt(a)
                | Op::Sin(a, _)
                | Op::Cos(a, _)
                | Op::Integral(_, a) => {
                    require(&d[a], 0)?;
                    zero.clone()
                }
                Op::PowLog(a, b) | Op::Compare(Binary::And | Binary::Or, a, b) => {
                    require(&d[a], 0)?;
                    require(&d[b], 0)?;
                    zero.clone()
                }
                // The sign of dose is unchanged. For positive dose the
                // ratio is E50/dose, otherwise it is the constant one.
                Op::HillRatio(a, b) => {
                    require(&combine(&d[a], &d[b], true)?, 0)?;
                    zero.clone()
                }
                Op::HillFraction(_, f) => d[f].clone(),
                Op::Compare(..) => return None,
            };
            d.push(power);
        }
        for (i, &j) in p.results.iter().enumerate() {
            if field && retained.is_some() {
                // A zero initial condition or field admits every degree.
                if !literal_zero(j) {
                    require(&combine(&d[j], &state(i), true)?, 0)?;
                }
            } else {
                let keep = output && retained.is_none_or(|slots| slots.contains(&i));
                require(&d[j], if keep { -1 } else { 0 })?;
            }
        }
    }
    Some(())
}

fn combine(a: i32, b: i32, subtract: bool) -> Option<i32> {
    if subtract {
        a.checked_sub(b)
    } else {
        a.checked_add(b)
    }
}

fn replay(model: &RegionalModel, scope: Scope, variable: impl Fn(usize) -> i32) -> bool {
    walk(
        model,
        scope,
        0,
        variable,
        |&a, &b, sub| combine(a, b, sub),
        |&x, wanted| (x == wanted).then_some(()),
    )
    .is_some()
}

pub(super) fn single_pair(model: &RegionalModel, scale: &OdeScale) -> bool {
    let partner = if scale.ratio { 1 } else { -1 };
    replay(model, Scope::SinglePair, |i| {
        i32::from(i == scale.pivot) + partner * i32::from(scale.paired == Some(i))
    })
}

pub(super) fn verified(model: &RegionalModel, weights: &[i32]) -> bool {
    weights.len() == model.parameters().len() && replay(model, Scope::AllOutputs, |i| weights[i])
}

// Incremental echelon form of A d = b. At most one row per parameter.
// Only exact, checked integer arithmetic is needed for these small
// systems. An overflow can forfeit a shortcut but never prove a map.
struct System {
    rows: Vec<Option<Vec<i128>>>,
    used: Vec<bool>,
}

impl System {
    fn insert(&mut self, a: &[i32], b: i32) -> Option<()> {
        if a.iter().all(|&x| x == 0) {
            return (b == 0).then_some(());
        }
        for (used, &x) in self.used.iter_mut().zip(a) {
            *used |= x != 0;
        }
        let mut row = a
            .iter()
            .copied()
            .chain([b])
            .map(i128::from)
            .collect::<Vec<_>>();
        for (j, pivot) in self.rows.iter_mut().enumerate() {
            let scale = row[j];
            if scale == 0 {
                continue;
            }
            let Some(basis) = pivot else {
                *pivot = Some(row);
                return Some(());
            };
            let mut u = scale.checked_abs()?;
            let mut v = basis[j].checked_abs()?;
            while v != 0 {
                (u, v) = (v, u % v);
            }
            for (x, &y) in row[j..].iter_mut().zip(&basis[j..]) {
                *x = x
                    .checked_mul(basis[j] / u)?
                    .checked_sub(y.checked_mul(scale / u)?)?;
            }
        }
        (row[self.rows.len()] == 0).then_some(())
    }

    fn solve(&self, seed: Option<(usize, i32)>) -> Option<Vec<i32>> {
        let n = self.rows.len();
        let mut weights = vec![0; n];
        if let Some((j, x)) = seed {
            weights[j] = x;
        }
        for (j, line) in self.rows.iter().enumerate().rev() {
            let Some(row) = line else {
                continue;
            };
            let mut rhs = row[n];
            for (&a, &b) in row[j + 1..n].iter().zip(&weights[j + 1..]) {
                rhs = rhs.checked_sub(a.checked_mul(i128::from(b))?)?;
            }
            if rhs.checked_rem(row[j])? != 0 {
                return None;
            }
            let w = rhs.checked_div(row[j])?;
            if !(-1..=1).contains(&w) {
                return None;
            }
            weights[j] = w as i32;
        }
        Some(weights)
    }
}

fn constraints(model: &RegionalModel, domain: &[(f64, f64)], scope: Scope) -> Option<System> {
    let n = match scope {
        Scope::Group(_) => domain.len().checked_add(model.equations.info.state_len)?,
        _ => domain.len(),
    };
    let unit = |i: usize| {
        let mut d = vec![0; n];
        d[i] = 1;
        d
    };
    let mut system = System {
        rows: vec![None; n],
        used: vec![false; n],
    };
    for (i, &(l, _)) in domain.iter().enumerate() {
        if l <= 0. {
            system.insert(&unit(i), 0)?;
        }
    }
    walk(
        model,
        scope,
        vec![0; n],
        unit,
        |a, b, sub| a.iter().zip(b).map(|(&x, &y)| combine(x, y, sub)).collect(),
        |d, target| system.insert(d, target),
    )?;
    Some(system)
}

pub(super) fn candidates(model: &RegionalModel, domain: &[(f64, f64)]) -> Option<Vec<Vec<i32>>> {
    let n = domain.len();
    let system = constraints(model, domain, Scope::AllOutputs)?;
    // Choose zero for all free variables, then try changing just one
    // participating free variable. This is at most 1+2n solves. It may
    // miss a valid assignment, but does not enumerate ternary tuples.
    let probes = (0..n)
        .filter(|&j| system.used[j] && system.rows[j].is_none())
        .flat_map(|j| [-1, 1].map(|x| Some((j, x))));
    Some(
        std::iter::once(None)
            .chain(probes)
            .filter_map(|seed| system.solve(seed))
            .filter(|w| w.contains(&1) && verified(model, w))
            .collect(),
    )
}

// Allow hidden states to scale while preserving all nonselected outputs.
pub(super) fn projection_weights(
    model: &RegionalModel,
    domain: &[(f64, f64)],
    kept_outputs: &[usize],
) -> Option<Vec<i32>> {
    let weights = constraints(model, domain, Scope::Group(kept_outputs))?.solve(None)?;
    // Replay the signs and every graph identity independently of the
    // linear solve. Free directions may forfeit this shortcut.
    if domain
        .iter()
        .zip(&weights)
        .any(|(&(l, _), &w)| w != 0 && l <= 0.)
    {
        return None;
    }
    replay(model, Scope::Group(kept_outputs), |i| weights[i])
        .then(|| weights[..domain.len()].to_vec())
}
