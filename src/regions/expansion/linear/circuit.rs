//! Compile a fixed event calendar and an acyclic affine field into
//! straight-line interval arithmetic. Parameters may enter nonlinearly.
//! Every transfer is integrated over its ordered simplex. A time-dependent
//! coefficient is enclosed over the whole panel on which it is used.
//! Cache instructions and *constant* bounds, never a point trajectory.
use super::super::{
    bands::{Band, OdeBands},
    check_arithmetic, validate, Action, Plan, RegionalModel, Result, Unresolved,
};
use super::{affine_field, paths, Op, Program, Settings, I};
use crate::regions::schedule::CertifiedDuration;
use std::collections::HashMap;

mod affine;
mod contrast;
mod jet;
mod quotient;
mod time;
pub use affine::AffineReadout;
type Id = usize;
// Up to six physical nodes and one affine source. Reserve two extra
// repeated arguments for second derivatives of a simplex integral.
const DIM: usize = 6;
const LIMIT: usize = 1 << 20;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Inst {
    Literal(u64, u64),
    P(usize),
    Gain(usize),
    Add(Id, Id),
    Sub(Id, Id),
    Mul(Id, Id),
    Div(Id, Id),
    Square(Id),
    Ln(Id),
    Exp(Id),
    Sqrt(Id),
    Blend(Id, Id, Id),
    // f + (rho-f)*x, with rho a transformed parameter.
    Mixed(Id, Id, usize),
    Moment([Id; DIM + 1], usize),
}
use Inst::*;
impl Inst {
    fn number(x: I) -> Self {
        Literal(x.lower().to_bits(), x.upper().to_bits())
    }
    fn val(self) -> Option<I> {
        if let Literal(a, b) = self {
            Some(I::new(f64::from_bits(a), f64::from_bits(b)))
        } else {
            None
        }
    }
    fn eval(self, params: &[(f64, f64)], v: &[I], physical: Option<I>) -> Option<I> {
        let out = match self {
            Literal(..) => self.val()?,
            P(j) | Gain(j) => I::new(params[j].0, params[j].1),
            Add(i, j) => v[i] + v[j],
            Sub(i, j) => v[i] - v[j],
            Mul(i, j) => v[i] * v[j],
            Div(i, j) => v[i] / v[j],
            Blend(q, i, j) => {
                // For any fixed x,y the blend (1-t)x+t y is affine
                // in t, even if the relaxed x and y depend on t.
                let at = |t: I| (I::ONE - t) * v[i] + t * v[j];
                at(I::point(v[q].lower())).hull(at(I::point(v[q].upper())))
            }
            Mixed(f, x, k) => {
                let r = I::new(params[k].0, params[k].1);
                let at = |a: I| r * a + (I::ONE - a) * v[f];
                let affine = at(I::point(v[x].lower())).hull(at(I::point(v[x].upper())));
                if let Some(h) = physical {
                    let z = h * v[x];
                    let face = |g: I| g + (I::ONE - g) * z;
                    let by_rate = face(I::point(v[f].lower())).hull(face(I::point(v[f].upper())));
                    if !affine.is_valid() || !by_rate.is_valid() {
                        return None;
                    }
                    I::new(
                        affine.lower().max(by_rate.lower()),
                        affine.upper().min(by_rate.upper()),
                    )
                } else {
                    affine
                }
            }
            Square(i) => v[i].square(),
            Ln(i) => v[i].ln(),
            Exp(i) => v[i].fast_exp(),
            Sqrt(i) => v[i].sqrt(),
            Moment(ids, n) => {
                let mut a = [I::ZERO; DIM + 1];
                for j in 0..n {
                    a[j] = v[ids[j]];
                }
                paths::circuit_moment(&a[..n])?
            }
        };
        out.is_valid().then_some(out)
    }
}
/// Immutable fixed-calendar program. If the structure is not supported
/// compilation declines, leaving the ordinary integrator available.
pub struct OdeCircuit {
    d: usize,
    ops: Vec<Inst>,
    rows: Vec<Vec<(Id, Band)>>,
    // Signed varying gains must stay inside the integral when differentiating.
    varying_gains: bool,
    varying_rates: bool,
}
/// Stored instruction intervals for guiding a split after the
/// population price has identified the important patients.
pub struct OdeTrace<'a> {
    circuit: &'a OdeCircuit,
    values: Vec<I>,
    cell: Vec<(f64, f64)>,
}
impl OdeCircuit {
    /// Number of scalar instructions after specialization to the calendar.
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    /// At least one advance has a coefficient that may vary over time.
    /// This is a compilation hint, independent of the current anchor.
    pub fn has_time_variation(&self) -> bool {
        self.varying_rates
    }
    fn values(&self, cell: &[(f64, f64)]) -> Option<Vec<I>> {
        let mut v = Vec::with_capacity(self.len());
        for &op in &self.ops {
            v.push(op.eval(cell, &v, None)?);
        }
        Some(v)
    }
    /// Prove that multiplying one positive parameter by t>0 leaves
    /// some readings invariant and divides all other readings by t.
    /// The returned mask in event order identifies the latter group.
    /// This proof is deliberately conservative, including domain
    /// operations whose value is masked by zero in a later operation.
    pub fn reciprocal_group(&self, axis: usize) -> Option<Vec<Vec<bool>>> {
        self.group(axis, false)
    }
    /// Factor an off-diagonal gain out of a subset of readouts. For
    /// axis g >= 0, multiply exactly the marked readings of the returned
    /// circuit by g. Other occurrences, including elimination effects
    /// of the very same parameter, are left in the normalized circuit.
    pub fn separate_transfer(&self, axis: usize) -> Option<(Vec<Vec<bool>>, Self)> {
        let mask = self.group(axis, true)?;
        let ops = self
            .ops
            .iter()
            .map(|&op| match op {
                Gain(j) if j == axis => Inst::number(I::ONE),
                _ => op,
            })
            .collect();
        Some((
            mask,
            Self {
                d: self.d,
                ops,
                rows: self.rows.clone(),
                varying_gains: self.varying_gains,
                varying_rates: self.varying_rates,
            },
        ))
    }
    fn group(&self, axis: usize, transfer: bool) -> Option<Vec<Vec<bool>>> {
        if axis >= self.d {
            return None;
        }
        let mut w = Vec::<i32>::with_capacity(self.len());
        for &op in &self.ops {
            let degree = match op {
                P(i) => i32::from(i == axis && !transfer),
                Gain(i) => i32::from(i == axis),
                Literal(..) => 0,
                Add(i, j) | Sub(i, j) if w[i] == w[j] => w[i],
                // A zero literal has every degree. Negative signed gains
                // enter the timed expansion as Sub(zero, transfer).
                Add(i, j) | Sub(i, j) if self.ops[i].val() == Some(I::ZERO) => w[j],
                Add(i, j) | Sub(i, j) if self.ops[j].val() == Some(I::ZERO) => w[i],
                Mul(i, j) => w[i].checked_add(w[j])?,
                Div(i, j) if !transfer || w[j] == 0 => w[i].checked_sub(w[j])?,
                Blend(k, i, j) if w[k] == 0 && w[i] == w[j] => w[i],
                Mixed(f, x, k) if axis != k && w[f] == 0 && w[x] == 0 => 0,
                Square(i) => w[i].checked_mul(2)?,
                Ln(i) | Exp(i) | Sqrt(i) if w[i] == 0 => 0,
                Moment(v, n) if v[..n].iter().all(|&i| w[i] == 0) => 0,
                _ => return None,
            };
            w.push(degree);
        }
        let mut mask = Vec::new();
        let mut seen = [false; 2];
        for pat in &self.rows {
            let mut row = Vec::new();
            for &(i, _) in pat {
                let mark = if transfer { 1 } else { -1 };
                if w[i] != 0 && w[i] != mark {
                    return None;
                }
                seen[usize::from(w[i] == mark)] = true;
                row.push(w[i] == mark);
            }
            mask.push(row);
        }
        (seen == [true, true]).then_some(mask)
    }
    /// Measured readings only, with the density normalizer present.
    pub fn all_measured(&self) -> bool {
        self.rows
            .iter()
            .flatten()
            .all(|(_, r)| r.log_sd.is_some() && r.censor == crate::Censor::None)
    }
    /// Return a circuit in which coordinate H means rho=f+(1-f)H.
    /// No inverse is needed. This is valid for H>0 and also at f=1.
    /// All dependent values must either be homogeneous in H or enter
    /// exactly one of the checked affine blends. For every physical
    /// point, the original and the transformed *real* readouts agree.
    pub fn mixed_rate(&self, h: usize, f: usize) -> Option<Self> {
        if h >= self.d || f >= self.d || h == f {
            return None;
        }
        let mut degree = Vec::<i32>::with_capacity(self.len());
        let mut ops = self.ops.clone();
        let mut gated = vec![];
        let mut used = false;
        for (k, &op) in self.ops.iter().enumerate() {
            let w = match op {
                P(j) if j == h => {
                    ops[k] = Inst::number(I::ONE);
                    1
                }
                Gain(j) if j == h => return None,
                P(_) | Gain(_) | Literal(..) => 0,
                Add(i, j) | Sub(i, j) if degree[i] == degree[j] => degree[i],
                Add(i, j) | Sub(i, j) if self.ops[i].val() == Some(I::ZERO) => degree[j],
                Add(i, j) | Sub(i, j) if self.ops[j].val() == Some(I::ZERO) => degree[i],
                Mul(i, j) => degree[i].checked_add(degree[j])?,
                Div(i, j) => degree[i].checked_sub(degree[j])?,
                Square(i) => degree[i].checked_mul(2)?,
                Ln(i) | Exp(i) | Sqrt(i) if degree[i] == 0 => 0,
                Moment(v, n) if v[..n].iter().all(|&j| degree[j] == 0) => 0,
                Blend(t, i, j)
                    if matches!(self.ops[t],P(a) if a==f)
                        && degree[i] == 1
                        && self.ops[j].val() == Some(I::ONE) =>
                {
                    ops[k] = Mixed(t, i, h);
                    used = true;
                    0
                }
                Blend(t, i, j)
                    if matches!(self.ops[t],P(a) if a==f)
                        && degree[i] == 1
                        && self.ops[j].val() == Some(I::ZERO) =>
                {
                    gated.push((k, i));
                    0
                }
                Blend(t, i, j) if degree[t] == 0 && degree[i] == degree[j] => degree[i],
                _ => return None,
            };
            degree.push(w);
        }
        if !used || self.rows.iter().flatten().any(|&(i, _)| degree[i] != 0) {
            return None;
        }
        let mut rows = self.rows.clone();
        if !gated.is_empty() {
            // Time derivatives also contain (1-f) H A'. On the
            // transformed domain this is exactly (rho-f) A', even
            // for signed A' and at f=1. Avoid f+(rho-f)A' minus f.
            if ops.len() > LIMIT - 3 {
                return None;
            }
            let mut shifted = Vec::with_capacity(ops.len() + 3);
            shifted.extend([P(h), P(f), Sub(0, 1)]);
            shifted.extend(ops.into_iter().map(|ins| ins.shifted(3)));
            for (k, i) in gated {
                shifted[k + 3] = Mul(i + 3, 2);
            }
            for (i, _) in rows.iter_mut().flatten() {
                *i += 3;
            }
            ops = shifted;
        }
        Some(Self {
            d: self.d,
            ops,
            rows,
            varying_gains: self.varying_gains,
            varying_rates: self.varying_rates,
        })
    }
    /// Compute the same bands and an unverified split priority. Trace
    /// normalized prediction uncertainty back to the parameters. This
    /// vector is never used to certify a sign or exclude a parameter.
    pub fn guided_bands(&self, bounds: &[(f64, f64)]) -> Result<(OdeBands, Vec<f64>)> {
        validate(bounds, self.d)?;
        let v = self
            .values(bounds)
            .ok_or_else(|| Unresolved("transfer circuit overflow or domain".into()))?;
        let rows = self
            .rows
            .iter()
            .map(|pat| {
                pat.iter()
                    .map(|&(i, r)| Band {
                        prediction: v[i],
                        ..r
                    })
                    .collect()
            })
            .collect();
        Ok((OdeBands { rows }, self.priorities(bounds, &v, |_, _| 1.)))
    }
    /// Return trajectory intervals and the information needed to
    /// prioritize later splits without evaluating the graph again.
    pub fn trace(&self, bounds: &[(f64, f64)]) -> Result<(OdeBands, OdeTrace<'_>)> {
        validate(bounds, self.d)?;
        let v = self
            .values(bounds)
            .ok_or_else(|| Unresolved("transfer circuit overflow or domain".into()))?;
        let rows = self
            .rows
            .iter()
            .map(|pat| {
                pat.iter()
                    .map(|&(i, r)| Band {
                        prediction: v[i],
                        ..r
                    })
                    .collect()
            })
            .collect();
        Ok((
            OdeBands { rows },
            OdeTrace {
                circuit: self,
                values: v,
                cell: bounds.to_vec(),
            },
        ))
    }
    /// For a circuit from [Self::mixed_rate], restrict the bands to
    /// the feasible points rho = f + (1-f) H with H in the specified
    /// original interval. No clipping is applied to an ordinary jet,
    /// whose Taylor line may leave this feasible set.
    pub fn mixed_trace(&self, bounds: &[(f64, f64)], h: I) -> Result<(OdeBands, OdeTrace<'_>)> {
        validate(bounds, self.d)?;
        if !h.is_valid() || h.lower() <= 0. {
            return Err(Unresolved("invalid mixed-rate interval".into()));
        }
        let mut v = Vec::with_capacity(self.len());
        for &op in &self.ops {
            let z = op
                .eval(bounds, &v, Some(h))
                .ok_or_else(|| Unresolved("mixed-rate interval or domain".into()))?;
            v.push(z);
        }
        let rows = self
            .rows
            .iter()
            .map(|pat| {
                pat.iter()
                    .map(|&(i, r)| Band {
                        prediction: v[i],
                        ..r
                    })
                    .collect()
            })
            .collect();
        Ok((
            OdeBands { rows },
            OdeTrace {
                circuit: self,
                values: v,
                cell: bounds.to_vec(),
            },
        ))
    }
    fn priorities(
        &self,
        cell: &[(f64, f64)],
        v: &[I],
        importance: impl FnMut(usize, usize) -> f64,
    ) -> Vec<f64> {
        self.pressure(cell, v, importance).0
    }
    fn pressure(
        &self,
        cell: &[(f64, f64)],
        v: &[I],
        mut importance: impl FnMut(usize, usize) -> f64,
    ) -> (Vec<f64>, f64) {
        let mut w = vec![0.; v.len()];
        let width = |i: Id| (v[i].upper() - v[i].lower()).max(0.);
        for (i, pat) in self.rows.iter().enumerate() {
            for (j, &(k, r)) in pat.iter().enumerate() {
                let z = width(k) / (v[k].magnitude() + 0.1 * r.y.abs() + 1. / r.inv_sd.midpoint());
                w[k] += z.min(2.) * importance(i, j).max(0.);
            }
        }
        let mut pressure = vec![0.; self.d];
        let mut clock = 0.;
        for (k, &op) in self.ops.iter().enumerate().rev() {
            let u = w[k];
            if !(u.is_finite() && u > 0.) {
                continue;
            }
            let mut split = |i: Id, j: Id, a: f64, b: f64| {
                let t = a + b;
                if t > 0. && t.is_finite() {
                    w[i] += u * (a / t);
                    w[j] += u * (b / t);
                }
            };
            match op {
                P(j) | Gain(j) => pressure[j] += u,
                Literal(..) => {
                    if width(k) > 0. {
                        clock += u;
                    }
                }
                Add(i, j) | Sub(i, j) => split(i, j, width(i), width(j)),
                Mul(i, j) | Div(i, j) => split(
                    i,
                    j,
                    width(i) * v[j].magnitude(),
                    width(j) * v[i].magnitude(),
                ),
                Ln(i) | Exp(i) | Sqrt(i) | Square(i) => w[i] += u,
                Blend(t, i, j) => {
                    let x = width(i) * (I::ONE - v[t]).magnitude();
                    let y = width(j) * v[t].magnitude();
                    let z = width(t) * (v[i] - v[j]).magnitude();
                    let sum = x + y + z;
                    if sum > 0. && sum.is_finite() {
                        w[i] += u * x / sum;
                        w[j] += u * y / sum;
                        w[t] += u * z / sum;
                    }
                }
                Mixed(f, x, k) => {
                    let r = I::new(cell[k].0, cell[k].1);
                    let a = (r.upper() - r.lower()) * v[x].magnitude();
                    let b = width(f) * (I::ONE - v[x]).magnitude();
                    let c = width(x) * (r - v[f]).magnitude();
                    let d = a + b + c;
                    if d > 0. && d.is_finite() {
                        pressure[k] += u * (a / d);
                        w[f] += u * (b / d);
                        w[x] += u * (c / d);
                    }
                }
                Moment(idx, n) => {
                    let args = &idx[..n];
                    let m = args
                        .iter()
                        .map(|&i| v[i].upper())
                        .fold(f64::NEG_INFINITY, f64::max);
                    let amount = |j| width(j) / (n as f64 + (m - v[j].upper()));
                    let tot = args.iter().map(|&j| amount(j)).sum::<f64>();
                    if tot > 0. && tot.is_finite() {
                        for &j in args {
                            w[j] += u * amount(j) / tot;
                        }
                    }
                }
            }
        }
        let total = clock + pressure.iter().sum::<f64>();
        let share = if self.varying_rates && total > 0. && total.is_finite() {
            clock / total
        } else {
            0.
        };
        (pressure, share)
    }
    /// Outward solution bands, in cohort and event order.
    pub fn bands(&self, bounds: &[(f64, f64)]) -> Result<OdeBands> {
        validate(bounds, self.d)?;
        let v = self
            .values(bounds)
            .ok_or_else(|| Unresolved("transfer circuit overflow or domain".into()))?;
        let rows = self
            .rows
            .iter()
            .map(|pat| {
                pat.iter()
                    .map(|&(i, r)| Band {
                        prediction: v[i],
                        ..r
                    })
                    .collect()
            })
            .collect();
        Ok(OdeBands { rows })
    }
}
impl OdeTrace<'_> {
    /// Heuristic split scores only. The callback receives the patient
    /// index and that patient's reading index, both starting at zero.
    pub fn priorities(&self, importance: impl FnMut(usize, usize) -> f64) -> Vec<f64> {
        self.circuit
            .priorities(&self.cell, &self.values, importance)
    }
    /// Parameter priorities and the estimated share attributable to
    /// interval constants rather than parameter leaves. These include
    /// time and covariate drift as well as fixed data and roundoff.
    /// The share is zero on a structurally time-independent graph.
    /// A large share suggests trying `RegionalModel::ode_circuit_panels`.
    /// This heuristic must never be used to eliminate a candidate.
    pub fn priorities_with_time(
        &self,
        importance: impl FnMut(usize, usize) -> f64,
    ) -> (Vec<f64>, f64) {
        self.circuit.pressure(&self.cell, &self.values, importance)
    }
}
#[derive(Default)]
struct Builder {
    ops: Vec<Inst>,
    literals: Vec<I>,
    index: HashMap<Inst, Id>,
    varying_gains: bool,
    varying_rates: bool,
}
impl Builder {
    fn blend(&self, a: Id, b: Id) -> Option<Inst> {
        let Mul(left, right) = self.ops[a] else {
            return None;
        };
        let split = |neg: Id, x: Id| {
            let Sub(one, q) = self.ops[neg] else {
                return None;
            };
            if self.literals[one] != I::ONE || !matches!(self.ops[q], P(_)) {
                return None;
            }
            let y = match self.ops[b] {
                _ if b == q => one,
                Mul(p, z) if p == q => z,
                Mul(z, p) if p == q => z,
                _ => return None,
            };
            Some(Blend(q, x, y))
        };
        split(left, right).or_else(|| split(right, left))
    }
    fn push(&mut self, mut op: Inst) -> Option<Id> {
        if let Some(&j) = self.index.get(&op) {
            return Some(j);
        }
        let fixed = |i: Id| self.literals[i].is_valid();
        let zero = |i: Id| self.literals[i] == I::ZERO;
        let one = |i: Id| self.literals[i] == I::ONE;
        // Already-emitted domains are still checked, even when a
        // subsequent multiplication has an exact zero factor.
        match op {
            Add(i, j) if zero(i) => return Some(j),
            Add(i, j) | Sub(i, j) if zero(j) => return Some(i),
            Mul(i, j) if zero(i) || one(j) => return Some(i),
            Mul(i, j) if zero(j) || one(i) => return Some(j),
            Div(i, j) if one(j) => return Some(i),
            _ => {}
        }
        if let Add(a, b) = op {
            if let Some(blend) = self.blend(a, b).or_else(|| self.blend(b, a)) {
                return self.push(blend);
            }
        }
        if let Sub(a, b) = op {
            if let Sub(z, c) = self.ops[a] {
                if self.literals[z] == I::ZERO {
                    if let Some(blend) = self.blend(c, b).or_else(|| self.blend(b, c)) {
                        let k = self.push(blend)?;
                        return self.push(Sub(z, k));
                    }
                }
            }
        }
        let constant = match op {
            Literal(..) => true,
            P(_) | Gain(_) | Blend(..) | Mixed(..) => false,
            Add(i, j) | Sub(i, j) | Mul(i, j) | Div(i, j) => fixed(i) && fixed(j),
            Square(i) | Ln(i) | Exp(i) | Sqrt(i) => fixed(i),
            Moment(v, n) => v[..n].iter().all(|&j| fixed(j)),
        };
        let v = if constant {
            let v = op.eval(&[], &self.literals, None)?;
            op = Inst::number(v);
            if let Some(&j) = self.index.get(&op) {
                return Some(j);
            }
            v
        } else {
            I::INVALID
        };
        let j = self.ops.len();
        if j >= LIMIT {
            return None;
        }
        self.ops.push(op);
        self.literals.push(v);
        self.index.insert(op, j);
        Some(j)
    }
    fn program(&mut self, p: &Program, at: &Settings, state: &[Id], time: I) -> Option<Vec<Id>> {
        let mut v = Vec::<Id>::with_capacity(p.ops.len());
        for &op in &p.ops {
            let ins = match op {
                Op::State(i) => {
                    v.push(*state.get(i)?);
                    continue;
                }
                Op::Time => Inst::number(time),
                Op::Rate(i) => Inst::number(*at.rates.get(i)?),
                Op::Covariate(i) => {
                    let &(a, b) = at.covariates.get(i)?;
                    Inst::number(a + b * time)
                }
                Op::Parameter(i) => P(i),
                Op::Constant(c) => Inst::number(I::point(c)),
                Op::Add(a, b) => Add(v[a], v[b]),
                Op::Sub(a, b) => Sub(v[a], v[b]),
                Op::Mul(a, b) => Mul(v[a], v[b]),
                Op::Div(a, b) => Div(v[a], v[b]),
                Op::Ln(a) | Op::PowLog(a, _) => Ln(v[a]),
                Op::Exp(a) => Exp(v[a]),
                Op::Square(a) => Square(v[a]),
                Op::Sqrt(a) => Sqrt(v[a]),
                _ => return None,
            };
            v.push(self.push(ins)?);
        }
        p.results.iter().map(|&j| v.get(j).copied()).collect()
    }
    fn advance(
        &mut self,
        field: &Program,
        at: &Settings,
        time: I,
        h: I,
        source: &[Id],
    ) -> Option<Vec<Id>> {
        if !time.is_valid() || !h.is_valid() || h.lower() < 0. {
            return None;
        }
        let n = source.len();
        let rates = self.program(field, at, &[], time + I::new(0., h.upper()))?;
        let varying = time::varying(field, at)?;
        self.varying_rates |= varying.contains(&true);
        let zero = self.push(Inst::number(I::ZERO))?;
        let one = self.push(Inst::number(I::ONE))?;
        let duration = self.push(Inst::number(h))?;
        let mut diag = vec![zero; n + 1];
        let mut edges = vec![Vec::<(usize, Id)>::new(); n + 1];
        for (k, c) in rates.into_iter().enumerate() {
            if self.literals[c] == I::ZERO {
                continue;
            }
            let (i, j) = (k / (n + 1), k % (n + 1));
            self.varying_gains |= i != j && varying[k];
            // Label an independent off-diagonal occurrence. It has
            // the same value as P on an ordinary circuit.
            let c = match self.ops[c] {
                P(a) if i != j => self.push(Gain(a))?,
                _ => c,
            };
            let scaled = self.push(Mul(duration, c))?;
            if i == j {
                diag[j] = scaled;
            } else {
                edges[j].push((i, scaled));
            }
        }
        let mut sum = vec![zero; n];
        // Traverse also the structural paths whose *initial mass*
        // vanishes, so feedback can never disappear at a zero state.
        let mut work = Vec::new();
        for (i, u) in source.iter().copied().chain([one]).enumerate() {
            work.push((i, 0usize, u, [zero; DIM + 1], 0usize));
        }
        while let Some((i, mask, u, mut nodes, count)) = work.pop() {
            if mask & (1 << i) != 0 {
                return None;
            }
            nodes[count] = diag[i];
            if i < n && self.literals[u] != I::ZERO {
                let factor = if count == 0 {
                    self.push(Exp(nodes[0]))?
                } else {
                    let mut args = nodes;
                    args[..=count].sort_unstable();
                    self.push(Moment(args, count + 1))?
                };
                // Keep the moment on the right. When gains vary, jet.rs
                // differentiates this product as one weighted integral.
                let term = self.push(Mul(u, factor))?;
                sum[i] = self.push(Add(sum[i], term))?;
            }
            for &(j, c) in &edges[i] {
                let w = self.push(Mul(u, c))?;
                work.push((j, mask | (1 << i), w, nodes, count + 1));
            }
        }
        Some(sum)
    }
}
impl RegionalModel {
    /// Compile without requiring user-supplied rate or response bounds.
    /// No continuous state feedback, moving events or stochastic terms.
    pub fn ode_circuit(&self) -> Result<Option<OdeCircuit>> {
        check_arithmetic()?;
        Ok(self.build_circuit(None))
    }
    /// Use weighted time corrections and the specified number of
    /// subpanels on each varying segment of a fixed event calendar.
    /// Constant segments still use one transfer. As with `ode_circuit`,
    /// unsupported structure or a circuit-size limit returns `None`.
    /// The ordinary circuit may still succeed if a time derivative
    /// requires stricter domains. Compare valid bounds when available.
    pub fn ode_circuit_panels(&self, panels: usize) -> Result<Option<OdeCircuit>> {
        check_arithmetic()?;
        if !(1..=4096).contains(&panels) {
            return Err(super::super::Invalid(
                "expected 1 to 4096 circuit subpanels".into(),
            ));
        }
        Ok(self.build_circuit(Some(panels)))
    }
    fn build_circuit(&self, panels: Option<usize>) -> Option<OdeCircuit> {
        let eq = &self.equations;
        if eq.info.analytical.is_some() || !(1..=DIM).contains(&eq.info.state_len) {
            return None;
        }
        let mut b = Builder::default();
        let field = quotient::factor(affine_field(&eq.rhs)?);
        let zero = vec![b.push(Inst::number(I::ZERO))?; eq.info.state_len];
        let mut rows = Vec::new();
        for (_, plans) in &self.subjects {
            let mut pat = vec![];
            for p in plans {
                let Plan::Fixed(t) = p else { return None };
                let mut x = b.program(&eq.init, &t.initial, &zero, t.initial.time.range())?;
                if x.len() != zero.len() {
                    return None;
                }
                for action in &t.actions {
                    match action {
                        Action::Bolus {
                            state,
                            amount,
                            at,
                            input,
                        } => {
                            let mut dose = b.push(Inst::number(I::point(*amount)))?;
                            if let Some(p) = &eq.bioavailability {
                                let bio = b.program(p, at, &zero, at.time.range())?;
                                dose = b.push(Mul(dose, *bio.get(*input)?))?;
                            }
                            x[*state] = b.push(Add(x[*state], dose))?;
                        }
                        Action::Advance(at, to) => {
                            let h = match at.scalar_duration {
                                Some(CertifiedDuration::Fixed(h)) => h,
                                None => to.range() - at.time.range(),
                                _ => return None,
                            };
                            x = if let Some(n) = panels {
                                b.timed(&field, at, at.time.range(), h, &x, n)?
                            } else {
                                b.advance(&field, at, at.time.range(), h, &x)?
                            };
                        }
                        Action::Score {
                            at,
                            output,
                            y,
                            inv_sd,
                            log_sd,
                            censor,
                        } => {
                            let v = b.program(&eq.outputs, at, &x, at.time.range())?;
                            pat.push((
                                *v.get(*output)?,
                                Band {
                                    y: *y,
                                    prediction: I::ZERO,
                                    inv_sd: *inv_sd,
                                    log_sd: *log_sd,
                                    censor: *censor,
                                },
                            ));
                        }
                        Action::Analytical(..) => return None,
                    }
                }
            }
            rows.push(pat);
        }
        Some(OdeCircuit {
            d: self.parameters().len(),
            ops: b.ops,
            rows,
            varying_gains: b.varying_gains,
            varying_rates: b.varying_rates,
        })
    }
}
