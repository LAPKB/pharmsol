//! Positive compartment systems with reversible returns, allowing
//! an arbitrary nonnegative time-varying
//! loss at the sole input state. All exchange and other loss coefficients
//! must be constant in time and common across subjects at fixed parameters.
//! Readout gains and input amounts can differ by subject and by event.
//!
//! At constant central loss, the return kernel is a convex mixture of
//! decaying exponentials. Positive diagonal scaling symmetrizes each
//! returning component. Nonpositive column sums locate all eigenvalues
//! in the closed left half-plane. For any supported output the simple-path
//! formula gives a sum of age powers times positive exponential mixtures.
//! With a varying loss, positivity permits comparison with bracketing
//! constant-loss kernels. No time homogeneity is assumed of the actual flow.
//!
//! A nonlinear central loss may depend on the states. Include each entire
//! input slab in the cumulative dose bound before enclosing the field.
//! At a zero state the vector field points inward. Nonpositive column
//! sums bound the derivative of total mass by the exogenous input. Thus
//! the nonnegative simplex bounded by cumulative delivery is invariant.
//! Along any trajectory the certified central loss is an admissible
//! time-varying coefficient, never a shared state across patients.
use super::super::validate;
use super::{affine_field, affine_map, feedback::representatives, Op, Program, Settings, I};
use crate::{
    regions::{check_arithmetic, Action, Plan, RegionalModel, Result, Timeline},
    Censor,
};
mod nonlinear;
mod order;
mod paths;
mod relative;
mod shape;
use relative::{combine, direct, nonnegative, union, valid, Formula};
pub use shape::OdePulseShape;

/// Nonnegative inputs, expressed in backwards age at one observation.
/// An infusion contributes between its younger and older ages. A varying
/// rate is enclosed pointwise on the full piece.
#[derive(Clone, Copy, Debug)]
pub enum OdeImpulseInput {
    /// A discrete dose, including an initial amount.
    Bolus { age: I, amount: I },
    /// A single interval between fixed calendar events.
    Infusion { young: I, old: I, rate: I },
}
// A restricted hull beginning at a later exposure. This can only improve
// the constant-loss comparison on *those* inputs. Earlier contributions
// retain the hull over the entire causal history, including any feedback.
#[derive(Clone)]
struct Recent {
    start: usize,
    killing: I,
    past: Vec<I>,
}
// Pick one split without using assay outcomes. The zero-rate transform
// of the recent input suggests how much a tighter dilation might help.
// This floating-point comparison affects the choice of suffix only.
fn recent_trace(
    recent: &std::collections::VecDeque<Recent>,
    inputs: &[OdeImpulseInput],
    q: Option<I>,
) -> Option<Recent> {
    let q = q?;
    if q.upper() <= 0. {
        return None;
    }
    let score = |r: &Recent| {
        let a = if r.killing.lower() > 0. {
            q.lower() / r.killing.lower()
        } else {
            1.
        };
        let b = r.killing.upper() / q.upper();
        let mass = inputs[r.start..]
            .iter()
            .map(|u| match *u {
                OdeImpulseInput::Bolus { amount, .. } => amount.midpoint(),
                OdeImpulseInput::Infusion { young, old, rate } => {
                    rate.midpoint() * (old.midpoint() - young.midpoint()).max(0.)
                }
            })
            .sum::<f64>();
        mass * (2. - a * a - b * b)
    };
    recent
        .iter()
        .rev()
        .max_by(|a, b| score(a).total_cmp(&score(b)))
        .cloned()
}
/// One physical reading. Assay values and limits have their original sign.
pub struct OdeImpulseReading {
    /// Index of the state whose amount is measured.
    pub state: usize,
    /// First power of backwards age, normalized with factor one. Zero at
    /// the input. Also enclose every power returned by extra_powers().
    /// A zero response may use any positive power.
    pub power: u32,
    extra_powers: Vec<(u32, f64)>,
    /// Raw assay value or censoring limit.
    pub y: f64,
    /// Inverse standard deviation, fixed by the observed assay.
    pub inv_sd: I,
    /// Log standard deviation for an uncensored result.
    pub log_sd: Option<I>,
    /// Original direction.
    pub censor: Censor,
    /// Causal history in this occasion, prior to this score action.
    pub inputs: Vec<OdeImpulseInput>,
    /// Nonnegative multiplicative output coefficient, before assay scaling.
    pub gain: I,
    /// Full hull over the causal history. Zero when no time has elapsed.
    pub killing: I,
    /// Spectral mass including readout gain and normalized path transfer
    /// products divided by the factorial of the path length.
    /// Positive infinity means no useful finite bound is available.
    pub mass_upper: f64,
    /// All exponential rates for any constant loss between zero and
    /// killing.upper(), including all convolution rates. Infinite if
    /// there was no causal panel before this reading.
    pub decay_upper: f64,
    multiplier: usize,
    read: Vec<I>,
    past: Option<Vec<I>>,
    recent: Option<Recent>,
    /// An established scalar comparison principle on every causal panel.
    pub ordered: bool,
}
impl OdeImpulseReading {
    /// Additional (power, factor) pairs for a readout with mixed path
    /// lengths. For each, divide the corresponding age-weighted dose
    /// transform by factor. The spectral mass cap includes that factor.
    /// Empty for a tree. The first power is in the power field.
    pub fn extra_powers(&self) -> &[(u32, f64)] {
        &self.extra_powers
    }

    /// Index in inputs where the restricted causal history begins.
    pub fn recent_start(&self) -> Option<usize> {
        self.recent.as_ref().map(|r| r.start)
    }
    fn period(&self, recent: bool) -> Option<(I, Option<&[I]>)> {
        if recent {
            let r = self.recent.as_ref()?;
            Some((r.killing, Some(&r.past)))
        } else {
            Some((self.killing, self.past.as_deref()))
        }
    }
}
type Key = (usize, usize);
/// Compiled structural comparison on a single physical box. Matching
/// state indices refer to the same impulse kernel apart from central loss.
pub struct OdeImpulseCone {
    field: Formula,
    output: Formula,
    loss: Vec<(usize, i32)>,
    rows: Vec<Vec<OdeImpulseReading>>,
    input_feedback: bool,
}
impl OdeImpulseCone {
    /// False proves there is no possible return to the input state
    /// after a transfer out, at any shared point in this box. The
    /// corresponding frozen input kernel is a single exponential.
    pub fn input_feedback(&self) -> bool {
        self.input_feedback
    }

    /// Subject order, then score order, including both censor directions.
    pub fn readings(&self) -> &[Vec<OdeImpulseReading>] {
        &self.rows
    }

    fn pair(&self, a: Key, b: Key) -> Option<(&OdeImpulseReading, &OdeImpulseReading)> {
        let get = |(i, j): Key| self.rows.get(i)?.get(j);
        let (x, y) = (get(a)?, get(b)?);
        (x.state == y.state).then_some((x, y))
    }
    /// For (patient, score) indices a,b, enclose factors l,h with
    /// l gain_b <= gain_a <= h gain_b under one common parameter vector.
    pub fn gain_ratio(&self, a: Key, b: Key) -> Option<I> {
        if !crate::regions::rounding_supported() {
            return None;
        }
        let (x, y) = self.pair(a, b)?;
        let raw = direct(x.gain, y.gain);
        if x.multiplier != y.multiplier {
            return raw;
        }
        combine(raw, self.output.relative(x.multiplier, &x.read, &y.read))
    }
    /// As for gain_ratio, but compare *all* prior time pairs, including
    /// two different times of a single subject. The definition uses
    /// inequalities, so a common zero needs no division by zero.
    pub fn killing_ratio(&self, a: Key, b: Key) -> Option<I> {
        if !crate::regions::rounding_supported() {
            return None;
        }
        self.killing(a, b, None)
    }
    fn killing(&self, a: Key, b: Key, state: Option<I>) -> Option<I> {
        self.period_killing(a, b, false, false, state)
    }
    /// Compare all time pairs on the selected causal histories. A true
    /// flag restricts only that side to the suffix after recent_start.
    pub fn recent_killing_ratio(
        &self,
        a: Key,
        b: Key,
        recent_a: bool,
        recent_b: bool,
    ) -> Option<I> {
        if !crate::regions::rounding_supported() {
            return None;
        }
        self.period_killing(a, b, recent_a, recent_b, None)
    }
    fn period_killing(
        &self,
        a: Key,
        b: Key,
        recent_a: bool,
        recent_b: bool,
        state: Option<I>,
    ) -> Option<I> {
        let (x, y) = self.pair(a, b)?;
        let (qx, u) = x.period(recent_a)?;
        let (qy, v) = y.period(recent_b)?;
        let raw = direct(qx, qy);
        let refined = (|| {
            let u = u?;
            let v = v?;
            let mut result = None;
            for &(k, c) in &self.loss {
                if c <= 0 {
                    return None;
                }
                if u[k] == I::ZERO && v[k] == I::ZERO {
                    continue;
                }
                union(&mut result, self.field.scaled(k, u, v, state)?)?;
            }
            result
        })();
        combine(raw, refined)
    }
}

// Compute -Σᵢ Aᵢⱼ by shared symbolic identities, never by assuming that
// equal intervals denote the same coefficient. Retain the uncancelled
// expressions so that a later two-subject ratio can share their parameters.
fn remaining(p: &Program, n: usize, j: usize, ids: &[usize]) -> Option<Vec<(usize, i32)>> {
    let mut m = vec![0_i32; p.ops.len()];
    for &k in p.results.iter().skip(j).step_by(n + 1) {
        let t = ids[k];
        m[t] = m[t].checked_sub(1)?;
    }
    let sign = |k: usize| match p.ops[k] {
        Op::Constant(1.) => Some(1),
        Op::Constant(-1.) => Some(-1),
        _ => None,
    };
    let mut terms = vec![];
    for k in (0..m.len()).rev() {
        let c = m[k];
        if c == 0 {
            continue;
        }
        let mut add = |j: usize, s: i32| {
            let u = ids[j];
            if u >= k {
                return None;
            }
            m[u] = m[u].checked_add(c.checked_mul(s)?)?;
            Some(())
        };
        match p.ops[k] {
            Op::Constant(0.) => (),
            Op::Add(a, b) => {
                add(a, 1)?;
                add(b, 1)?;
            }
            Op::Sub(a, b) => {
                add(a, 1)?;
                add(b, -1)?;
            }
            Op::Mul(a, b) if sign(a).is_some() => add(b, sign(a)?)?,
            Op::Mul(a, b) | Op::Div(a, b) if sign(b).is_some() => add(a, sign(b)?)?,
            _ => terms.push((k, c)),
        }
    }
    Some(terms)
}

struct Detector<'a> {
    root: usize,
    n: usize,
    nonlinear: bool,
    params: &'a [I],
    field: &'a Formula,
    output: &'a Formula,
    initial: &'a Formula,
    bio: Option<&'a Formula>,
    losses: &'a [Vec<(usize, i32)>],
}

fn instant(at: &Settings) -> Option<f64> {
    let s = valid(at.time.range())?;
    (s.lower() == s.upper()).then_some(s.lower())
}
fn age(t: f64, s: f64) -> Option<I> {
    if t < s {
        return None;
    }
    if t == s {
        return Some(I::ZERO);
    }
    nonnegative(I::point(t) - I::point(s))
}
enum Exposure {
    Discrete(f64, I),
    Continuous(f64, f64, I),
}
impl Exposure {
    fn at(&self, t: f64) -> Option<OdeImpulseInput> {
        Some(match *self {
            Self::Discrete(s, amount) => OdeImpulseInput::Bolus {
                age: age(t, s)?,
                amount,
            },
            Self::Continuous(s, e, rate) => OdeImpulseInput::Infusion {
                young: age(t, e)?,
                old: age(t, s)?,
                rate,
            },
        })
    }
}
impl Detector<'_> {
    fn slab(&self, v: &[I]) -> Option<(I, I, f64)> {
        let mut decay = 0f64;
        let n = self.n;
        let mut rate = I::ZERO;
        let mut killing = I::ZERO;
        for (i, row) in self.field.code.results.chunks_exact(n + 1).enumerate() {
            let forcing = nonnegative(v[row[n]])?;
            if i == self.root {
                rate = forcing;
            } else if forcing != I::ZERO {
                return None;
            }
            for (j, &k) in row[..n].iter().enumerate() {
                if i == self.root && i == j {
                    continue;
                }
                if !self.field.shared[k] {
                    return None;
                }
                if i != j {
                    nonnegative(v[k])?;
                }
            }
            let loss = nonnegative(
                self.losses[i]
                    .iter()
                    .fold(I::ZERO, |z, &(k, c)| z + I::point(f64::from(c)) * v[k]),
            )?;
            if i == self.root {
                killing = loss;
            }
            // Gershgorin on column i. The absolute column sum is loss
            // plus twice the sum of rates out of this state.
            let mut norm = loss;
            for j in 0..n {
                if j != i {
                    let a = nonnegative(v[self.field.code.results[j * (n + 1) + i]])?;
                    norm = norm + I::point(2.) * a;
                }
            }
            decay = decay.max(valid(norm)?.upper());
        }
        Some((rate, killing, decay))
    }

    fn occasion(&self, t: &Timeline, out: &mut Vec<OdeImpulseReading>) -> Option<()> {
        if !t.lag_clocks.is_empty() {
            return None;
        }
        let mut time = instant(&t.initial)?;
        let mut exposures = Vec::new();
        let mut delivered = I::ZERO;
        let initial = self
            .initial
            .evaluate(self.params, &t.initial, I::point(time))?;
        for (j, &k) in self.initial.code.results.iter().enumerate() {
            let amount = nonnegative(initial[k])?;
            if amount != I::ZERO {
                if j != self.root {
                    return None;
                }
                exposures.push(Exposure::Discrete(time, amount));
                if self.nonlinear {
                    delivered = valid(delivered + amount)?;
                }
            }
        }
        let mut past: Option<Vec<I>> = None;
        let mut recent = std::collections::VecDeque::<Recent>::new();
        const WINDOWS: usize = 8;
        let mut losses = None;
        let mut decay = 0f64;
        for action in &t.actions {
            match action {
                Action::Analytical(..) => return None,
                Action::Bolus {
                    state,
                    amount,
                    at,
                    input,
                } => {
                    if instant(at)? != time {
                        return None;
                    }
                    let mut dose = I::point(*amount);
                    if let Some(b) = self.bio {
                        let x = b.evaluate(self.params, at, I::point(time))?;
                        dose = dose * x[*b.code.results.get(*input)?];
                    }
                    if nonnegative(dose)? != I::ZERO {
                        if *state != self.root {
                            return None;
                        }
                        exposures.push(Exposure::Discrete(time, dose));
                        if self.nonlinear {
                            delivered = valid(delivered + dose)?;
                        }
                    }
                }
                Action::Advance(at, to) => {
                    if at.scalar_duration.is_some() || instant(at)? != time {
                        return None;
                    }
                    let stop = valid(to.range())?;
                    if stop.lower() != stop.upper() {
                        return None;
                    }
                    let end = stop.lower();
                    let span = valid(I::new(time, end))?;
                    let state = if self.nonlinear {
                        // The offset is state-independent by construction.
                        // Include this ENTIRE infusion panel before proving
                        // positivity and the column sums on its state box.
                        let origin = self.field.on_box(self.params, at, span, Some(I::ZERO))?;
                        let idx = self.field.code.results[self.root * (self.n + 1) + self.n];
                        let u = nonnegative(origin[idx])?;
                        delivered = valid(delivered + u * age(end, time)?)?;
                        Some(I::new(0., delivered.upper()))
                    } else {
                        None
                    };
                    let v = self.field.on_box(self.params, at, span, state)?;
                    let (rate, q, d) = self.slab(&v)?;
                    if time < end && rate != I::ZERO {
                        exposures.push(Exposure::Continuous(time, end, rate));
                    }
                    if time < end && !exposures.is_empty() {
                        // At most eight candidate starts are retained. The
                        // most recent injection starts a suffix *before*
                        // the current advance. Every later slab updates
                        // its hull, including periods with zero input.
                        let start = exposures.len() - 1;
                        for r in &mut recent {
                            r.killing = valid(r.killing.hull(q))?;
                            for (a, &b) in r.past.iter_mut().zip(&v) {
                                *a = valid(a.hull(b))?;
                            }
                        }
                        if start > 0 && recent.back().is_none_or(|r| r.start != start) {
                            if recent.len() == WINDOWS {
                                recent.pop_front();
                            }
                            recent.push_back(Recent {
                                start,
                                killing: q,
                                past: v.clone(),
                            });
                        }
                        union(&mut losses, q)?;
                        decay = decay.max(d);
                        if let Some(ref mut h) = past {
                            for (a, b) in h.iter_mut().zip(v) {
                                *a = valid(a.hull(b))?;
                            }
                        } else {
                            past = Some(v);
                        }
                    }
                    time = end;
                }
                Action::Score {
                    at,
                    output,
                    y,
                    inv_sd,
                    log_sd,
                    censor,
                } => {
                    if instant(at)? != time {
                        return None;
                    }
                    let read = self.output.evaluate(self.params, at, I::point(time))?;
                    let row = self
                        .output
                        .code
                        .results
                        .chunks_exact(self.n + 1)
                        .nth(*output)?;
                    if read[row[self.n]] != I::ZERO {
                        return None;
                    }
                    let mut states = row[..self.n]
                        .iter()
                        .enumerate()
                        .filter(|&(_, &k)| read[k] != I::ZERO);
                    let (state, &multiplier) = states.next()?;
                    if states.next().is_some() {
                        return None;
                    }
                    let gain = nonnegative(read[multiplier])?;
                    let decay_upper = if past.is_some() { decay } else { f64::INFINITY };
                    let mass_upper = if state == self.root {
                        gain.upper()
                    } else {
                        // Filled from the common graph after all panels pass.
                        f64::INFINITY
                    };
                    let inputs = exposures
                        .iter()
                        .map(|u| u.at(time))
                        .collect::<Option<Vec<_>>>()?;
                    let suffix = recent_trace(&recent, &inputs, losses);
                    out.push(OdeImpulseReading {
                        state,
                        power: u32::from(state != self.root),
                        extra_powers: Vec::new(),
                        y: *y,
                        inv_sd: valid(*inv_sd)?,
                        log_sd: *log_sd,
                        censor: *censor,
                        inputs,
                        gain,
                        killing: losses.unwrap_or(I::ZERO),
                        mass_upper,
                        decay_upper,
                        multiplier,
                        read,
                        past: past.clone(),
                        recent: suffix,
                        ordered: self.n == 1
                            && (!self.nonlinear
                                || past.as_deref().is_some_and(|v| {
                                    order::monotone(self.field, v, &self.losses[self.root])
                                })),
                    });
                }
            }
        }
        Some(())
    }
}
impl RegionalModel {
    /// Verify common exchange, the return kernels and central loss directly
    /// from the equations and calendars. Unsupported graphs return None.
    /// Every returned readout uses exactly one age power.
    pub fn ode_impulse_cone(&self, bounds: &[(f64, f64)]) -> Result<Option<OdeImpulseCone>> {
        Ok(self.ode_path_impulse_cone(bounds)?.filter(|c| {
            c.readings()
                .iter()
                .flatten()
                .all(|r| r.extra_powers().is_empty())
        }))
    }
    /// Also allow mixed path lengths to each readout. Clients must
    /// enclose the normalized transforms for ALL extra_powers() as
    /// well as the first power. No sampled trajectory is used.
    pub fn ode_path_impulse_cone(&self, bounds: &[(f64, f64)]) -> Result<Option<OdeImpulseCone>> {
        check_arithmetic()?;
        validate(bounds, self.parameters().len())?;
        Ok(self.impulse_cone(bounds))
    }
    fn impulse_cone(&self, bounds: &[(f64, f64)]) -> Option<OdeImpulseCone> {
        let eq = &self.equations;
        let n = eq.info.state_len;
        if eq.info.analytical.is_some() || !(1..=32).contains(&n) {
            return None;
        }
        let (program, nonlinear) = match affine_field(&eq.rhs) {
            Some(p) => (p, false),
            None => (nonlinear::factor(&eq.rhs)?, true),
        };
        let field = Formula::from(program)?;
        let output = Formula::from(affine_map(&eq.outputs, n)?)?;
        let initial = Formula::from(eq.init.clone())?;
        let bio = match &eq.bioavailability {
            None => None,
            Some(b) => Some(Formula::from(b.clone())?),
        };
        let params = bounds
            .iter()
            .map(|&(a, b)| I::new(a, b))
            .collect::<Vec<_>>();
        let ids = representatives(&field.code);
        let losses = (0..n)
            .map(|j| remaining(&field.code, n, j, &ids))
            .collect::<Option<Vec<_>>>()?;
        for root in 0..n {
            let d = Detector {
                root,
                n,
                nonlinear,
                params: &params,
                field: &field,
                output: &output,
                initial: &initial,
                bio: bio.as_ref(),
                losses: &losses,
            };
            let rows = self
                .subjects
                .iter()
                .map(|(_, plans)| {
                    let mut out = vec![];
                    for plan in plans {
                        let Plan::Fixed(t) = plan else {
                            return None;
                        };
                        d.occasion(t, &mut out)?;
                    }
                    Some(out)
                })
                .collect::<Option<Vec<_>>>();
            if let Some(mut rows) = rows {
                let Some(input_feedback) = paths::classify(root, n, &field.code, &ids, &mut rows)
                else {
                    continue;
                };
                return Some(OdeImpulseCone {
                    field,
                    output,
                    rows,
                    input_feedback,
                    loss: losses[root].clone(),
                });
            }
        }
        None
    }
}
