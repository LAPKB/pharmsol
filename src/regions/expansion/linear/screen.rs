//! Direct affine enclosures on a box. If the off-diagonal graph of the
//! augmented generator has no walk of length two, each transition has at
//! most one transfer. Superpose delayed inputs at the actual sample times.
//! No smoothness assumption is needed at an observation/dose crossing.
use super::super::bands::{Band, OdeBands};
use super::{coefficients, edge, intersect, Entry, Matrix, Op, Program, Settings, I};
use crate::regions::{
    compiler::{Equations, Lag},
    schedule::{covariate_pieces, CertifiedDuration, EventList, FrozenAssays},
    Action, Plan, RegionalModel, Timeline, A,
};
use crate::simulator::equation::model::Step;
use crate::Occasion;
use std::collections::HashMap;

// Keep exact differences (in particular sample minus nominal dose) when
// representable. Otherwise retain outward padding. The validated caller
// has already checked round-to-nearest and gradual underflow.
fn difference(x: f64, y: f64) -> I {
    let (a, b) = if x.abs() >= y.abs() { (x, -y) } else { (-y, x) };
    let z = a + b;
    if z - a == b {
        I::point(z)
    } else {
        I::point(x) - I::point(y)
    }
}

// A signed parameter alias is a structural fact, not equality of two
// numeric ranges. Recognize, for example, a transfer equal to minus the
// source diagonal after the affine compiler inserts factors of one.
fn signed_parameter(p: &Program, mut j: usize) -> Option<(usize, bool)> {
    let mut minus = false;
    loop {
        let lit = |i: usize, k| matches!(p.ops[i],Op::Constant(u) if u == k);
        j = match p.ops[j] {
            Op::Parameter(i) => return Some((i, minus)),
            Op::Add(a, b) | Op::Sub(a, b) if lit(b, 0.) => a,
            Op::Add(a, b) if lit(a, 0.) => b,
            Op::Sub(a, b) if lit(a, 0.) => {
                minus = !minus;
                b
            }
            Op::Mul(a, b) | Op::Div(a, b) if lit(b, 1.) || lit(b, -1.) => {
                minus ^= lit(b, -1.);
                a
            }
            Op::Mul(a, b) if lit(a, 1.) || lit(a, -1.) => {
                minus ^= lit(a, -1.);
                b
            }
            _ => return None,
        };
    }
}

struct Diagonal {
    rate: I,
    argument: I,
    low: I,
    high: I,
    value: I,
}
impl Diagonal {
    fn new(rate: I, h: I) -> Option<Self> {
        let mut argument = rate * h;
        if !argument.is_valid() {
            return None;
        }
        if rate.upper() <= 0. {
            argument = I::new(argument.lower(), argument.upper().min(0.));
        }
        let low = I::point(argument.lower()).fast_exp();
        let high = if argument.lower() == argument.upper() {
            low
        } else {
            I::point(argument.upper()).fast_exp()
        };
        let value = I::new(low.lower(), high.upper());
        value.is_valid().then_some(Self {
            rate,
            argument,
            low,
            high,
            value,
        })
    }
}

// D(a,b) = integral_0^1 exp((1-s)a + s b) ds is increasing in each
// argument. Form the divided difference only at fixed endpoints, even
// when the two rate intervals overlap. At equality D(a,a) = exp(a).
fn divided(a: f64, b: f64, ea: I, eb: I) -> Option<I> {
    if a == b {
        return Some(ea);
    }
    let x = I::point(a);
    let y = I::point(b);
    // At near coincidence use the shared, validated moment expansion.
    if (a - b).abs() < 1e-4 {
        return Some(edge::divided_exp(&Entry::scalar(x), &Entry::scalar(y), &[])?.range);
    }
    let quotient = (ea - eb) / (x - y);
    let envelope = ea.hull(eb);
    let z = if quotient.is_valid() {
        intersect(envelope, quotient)
    } else {
        envelope
    };
    z.is_valid().then_some(z)
}

// Shared source loss. Put x = -b h, y = -a h, p = 1-exp(-x).
// S=x D(-y,-x)=exp(-y)-exp(-x)+y D(-y,-x) decreases in y.
// Its p derivative is 1-y ∫(1-u) exp((x-y)u) du, decreasing in x.
// Therefore the minimum in x is at an endpoint, and every tangent in
// p majorizes the whole curve. Allowing x and y to vary independently
// enlarges the box even when their duration is the same.
fn transported(a: &Diagonal, b: &Diagonal, left: I, right: I) -> Option<I> {
    let (u, v) = (a.argument.lower(), a.argument.upper());
    let (l, h) = (b.argument.lower(), b.argument.upper());
    let first = I::point(-l) * left;
    let last = I::point(-h) * divided(u, h, a.low, b.high)?;
    if !first.is_valid() || !last.is_valid() {
        return None;
    }
    let lower = first.lower().min(last.lower()).max(0.);
    let mut upper = (I::ONE - b.value).upper().min(1.);
    let mut tangent = |z: f64, ez: I, d: I| {
        // D_b(a,b)=(D(a,b)-exp(b))/(a-b), including D_b(a,a)=exp(a)/2.
        // When exp(b) underflows, retain the previous enclosure.
        let db = if (v - z).abs() < 1e-4 {
            I::point(0.5) * a.high.hull(ez)
        } else {
            (d - ez) / (I::point(v) - I::point(z))
        };
        let slope = I::ONE + I::point(v) * db / ez;
        let top = I::point(-z) * d + slope * (ez - b.value);
        if top.is_valid() {
            upper = upper.min(top.upper());
        }
        slope
    };
    let high_x = tangent(l, b.low, divided(v, l, a.high, b.low)?);
    let low_x = tangent(h, b.high, right);
    if high_x.upper() < 0. && low_x.lower() > 0. {
        // Select a contact near the peak. Ordinary arithmetic affects
        // only the choice of point, never the tangent or its evaluation.
        let (mut lo, mut hi) = (l, h);
        for _ in 0..14 {
            let z = lo.midpoint(hi);
            let t = v - z;
            let r = if t.abs() < 1e-5 {
                0.5 + t / 6.
            } else {
                (t.exp_m1() - t) / (t * t)
            };
            if 1. + v * r < 0. {
                lo = z;
            } else {
                hi = z;
            }
        }
        let z = lo.midpoint(hi);
        let ez = I::point(z).fast_exp();
        if let Some(d) = divided(v, z, a.high, ez) {
            tangent(z, ez, d);
        }
    }
    let bound = I::new(lower, upper);
    bound.is_valid().then_some(bound)
}

fn transfer(a: &Diagonal, b: &Diagonal, m: I, h: I, shared: bool) -> Option<I> {
    let l = divided(a.argument.lower(), b.argument.lower(), a.low, b.low)?;
    let r = divided(a.argument.upper(), b.argument.upper(), a.high, b.high)?;
    let mut integral = h * I::new(l.lower(), r.upper());
    // Retain the common h in (exp(a h)-exp(b h))/(a-b) as well.
    let alternate = (a.value - b.value) / (a.rate - b.rate);
    if alternate.is_valid() {
        integral = intersect(integral, alternate);
    }
    if !integral.is_valid() {
        return None;
    }
    let mut out = m * integral;
    if shared {
        // m = -b. Then m H = exp(a h)-exp(b h)-a H.
        out = intersect(out, a.value - b.value - a.rate * integral);
        if a.rate.upper() <= 0. && b.rate.upper() <= 0. {
            out = intersect(out, transported(a, b, l, r)?);
        }
    }
    out.is_valid().then_some(out)
}

// Each field is bound to one parameter box and one piece's coefficients.
// The cache key is the full duration interval. The matrix bound depends
// on no nominal time, input history or choice of parameter midpoint.
struct Field {
    rates: Vec<I>,
    covariates: Vec<(I, I)>,
    diagonal: Vec<I>,
    edges: Vec<(usize, usize, I, bool)>,
    forced: bool,
    memo: HashMap<(u64, u64), Vec<I>>,
}
impl Field {
    fn new(code: &Program, n: usize, at: &Settings, params: &[A]) -> Option<Self> {
        // A time-dependent field is never cached as stationary. The
        // chronological path/signed forcing bound handles the full slab.
        if at.covariates.iter().any(|&(_, b)| b != I::ZERO)
            || code.ops.iter().any(|op| matches!(op, Op::Time))
        {
            return None;
        }
        let values = code.evaluate(&[], &at.inputs(params))?;
        let mut graph = Matrix::zeros(n + 1);
        let mut diagonal = vec![I::ZERO; n + 1];
        let mut edges = Vec::new();
        let mut forced = false;
        for (k, v) in values.iter().enumerate() {
            let (i, j) = (k / (n + 1), k % (n + 1));
            let c = v.range();
            if !c.is_valid() {
                return None;
            }
            if i == j {
                diagonal[i] = c;
            } else if c != I::ZERO {
                graph.data[k] = Some(Entry::scalar(c));
                let shared = j < n
                    && signed_parameter(code, code.results[k]).is_some_and(|(p, s)| {
                        signed_parameter(code, code.results[j * (n + 1) + j]) == Some((p, !s))
                    });
                edges.push((i, j, c, shared));
                forced |= j == n;
            }
        }
        if !graph.single_edges() {
            return None;
        }
        Some(Self {
            rates: at.rates.clone(),
            covariates: at.covariates.clone(),
            diagonal,
            edges,
            forced,
            memo: HashMap::new(),
        })
    }
    fn matrix(&mut self, h: I) -> Option<&[I]> {
        if !h.is_valid() || h.lower() < 0. {
            return None;
        }
        let key = (h.lower().to_bits(), h.upper().to_bits());
        let n = self.diagonal.len() - 1;
        if self.memo.len() >= if n <= 8 { 512 } else { 32 } {
            self.memo.clear();
        }
        let slot = match self.memo.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => return Some(e.into_mut()),
            std::collections::hash_map::Entry::Vacant(e) => e,
        };
        let d = self
            .diagonal
            .iter()
            .map(|&a| Diagonal::new(a, h))
            .collect::<Option<Vec<_>>>()?;
        let mut matrix = vec![I::ZERO; n * (n + 1)];
        for i in 0..n {
            matrix[i * (n + 1) + i] = d[i].value;
        }
        for &(i, j, m, shared) in &self.edges {
            matrix[i * (n + 1) + j] = transfer(&d[i], &d[j], m, h, shared)?;
        }
        Some(slot.insert(matrix))
    }
    fn advance(&mut self, x: &[I], h: I) -> Option<Vec<I>> {
        let n = x.len();
        if h == I::ZERO || !self.forced && x.iter().all(|&u| u == I::ZERO) {
            return Some(x.to_vec());
        }
        self.matrix(h)?
            .chunks_exact(n + 1)
            .map(|row| {
                let y = row.iter().zip(x).fold(row[n], |v, (&m, &z)| v + m * z);
                y.is_valid().then_some(y)
            })
            .collect()
    }
}

// Use the original expression evaluator, including every live denominator
// and its domain checks. Time and state are interval constants here.
fn evaluate(p: &Program, params: &[A], at: &Settings, x: &[I]) -> Option<Vec<I>> {
    let state = x.iter().map(|&u| A::constant(u)).collect::<Vec<_>>();
    p.evaluate(&state, &at.inputs(params))?
        .iter()
        .map(|u| {
            let z = u.range();
            z.is_valid().then_some(z)
        })
        .collect()
}

struct Screen<'a> {
    model: &'a RegionalModel,
    code: &'a Program,
    params: Vec<A>,
    zero: Vec<I>,
    field: Option<Field>,
    memory: super::feedback::Memory,
    readout: Vec<I>,
}

/// Immutable, model-local input metadata. Observation SDs and normalizers
/// are those of Action::at_step, fixed once for the lifetime of the model.
/// No state, lag value or transition evaluated on a box is stored here.
pub(in crate::regions) struct AffinePlan {
    code: Program,
    moving: Vec<Vec<Prepared>>,
}

struct Prepared {
    origin: Option<I>,
    base: Settings,
    doses: Vec<Action>,
    samples: Vec<Action>,
    offsets: Vec<I>,
    simple_lag: bool,
}

impl AffinePlan {
    pub(in crate::regions) fn compile(
        eq: &Equations,
        subjects: &[(usize, Vec<Plan>)],
        errors: &FrozenAssays,
    ) -> Option<Self> {
        if eq.info.analytical.is_some() || !(1..=32).contains(&eq.info.state_len) {
            return None;
        }
        // Superposition around a moving dose currently requires a
        // stationary field. Fixed calendars may enclose explicit time
        // just as they enclose linearly interpolated covariates.
        let code = match &eq.lag {
            Lag::Fixed(_) => super::affine_field(&eq.rhs)?,
            Lag::Dynamic(_) => coefficients(&eq.rhs)?,
        };
        let mut moving = vec![];
        if let Lag::Dynamic(lag) = &eq.lag {
            // Only shortcut a lag calculation when *all* live operations
            // are parameter/constant loads. Never skip a domain check.
            let simple = lag
                .ops
                .iter()
                .all(|op| matches!(op, Op::Constant(_) | Op::Parameter(_)));
            let nominal = Lag::Fixed(vec![0.; eq.info.route_len]);
            for (_, plans) in subjects {
                let mut prepared = Vec::with_capacity(plans.len());
                for plan in plans {
                    let Plan::Moving(occ) = plan else { return None };
                    prepared.push(Prepared::new(eq, occ, errors, &nominal, simple)?);
                }
                moving.push(prepared);
            }
        }
        Some(Self { code, moving })
    }
}

impl Prepared {
    fn new(
        eq: &Equations,
        occ: &Occasion,
        errors: &FrozenAssays,
        nominal: &Lag,
        simple_lag: bool,
    ) -> Option<Self> {
        let info = &eq.info;
        // Resolve labels and obtain the recorded (pre-lag) times only.
        // This does not sort events or choose a realized event order.
        let events = EventList::resolve(info, nominal, &[], occ).ok()?;
        if !events.infusions.is_empty() || events.steps.is_empty() {
            return None;
        }
        for label in &info.covariates {
            let c = occ.covariates().get_covariate(&label.name)?;
            let obs = c.observations();
            let (_, v) = *obs.first()?;
            if obs.iter().any(|&(_, u)| u != v) {
                return None;
            }
        }
        let cov = covariate_pieces(info, occ, 0.).ok()?;
        if cov.iter().any(|&(_, b)| b != I::ZERO) {
            return None;
        }
        let at = |time| Settings {
            scalar_duration: None,
            time: A::value(time),
            rates: vec![I::ZERO; info.route_len],
            covariates: cov.clone(),
        };
        let mut origin = None;
        let mut doses = vec![];
        let mut samples = vec![];
        for step in events.steps {
            let time = step.time();
            if !time.is_finite() {
                return None;
            }
            if matches!(step, Step::Observation { .. }) {
                // A missing observation can still set the time origin.
                origin = Some(origin.map_or(time, |u: f64| u.min(time)));
            }
            match Action::at_step(info, step, errors, |_| Ok(at(time))).ok()? {
                Some(a @ Action::Bolus { .. }) => doses.push(a),
                Some(a @ Action::Score { .. }) => samples.push(a),
                None => (),
                _ => return None,
            }
        }
        // Keep memory linear on very long histories. The same directed
        // differences are recomputed on demand beyond this cache limit.
        let mut offsets = vec![];
        if samples.len().saturating_mul(doses.len()) <= 4096 {
            for sample in &samples {
                let Action::Score { at: s, .. } = sample else {
                    return None;
                };
                for dose in &doses {
                    let Action::Bolus { at: d, .. } = dose else {
                        return None;
                    };
                    offsets.push(difference(s.time.a.lower(), d.time.a.lower()));
                }
            }
        }
        Some(Self {
            origin: origin.map(I::point),
            base: at(0.),
            doses,
            samples,
            offsets,
            simple_lag,
        })
    }
}

impl RegionalModel {
    pub(in crate::regions) fn affine_bands(&self, bounds: &[(f64, f64)]) -> Option<OdeBands> {
        let plan = self.affine_plan.as_ref()?;
        let n = self.equations.info.state_len;
        let mut s = Screen {
            model: self,
            code: &plan.code,
            params: bounds
                .iter()
                .map(|&(l, h)| A::constant(I::new(l, h)))
                .collect(),
            zero: vec![I::ZERO; n],
            field: None,
            memory: super::feedback::Memory::default(),
            readout: Vec::with_capacity(self.equations.outputs.ops.len()),
        };
        let mut rows = Vec::with_capacity(self.subjects.len());
        for (i, (_, plans)) in self.subjects.iter().enumerate() {
            let mut patient = vec![];
            for (j, p) in plans.iter().enumerate() {
                match p {
                    Plan::Fixed(t) => s.fixed(t, &mut patient)?,
                    Plan::Moving(_) => s.moving(plan.moving.get(i)?.get(j)?, &mut patient)?,
                }
            }
            rows.push(patient);
        }
        Some(OdeBands { rows })
    }
}

impl Screen<'_> {
    fn field(&mut self, at: &Settings) -> Option<&mut Field> {
        if !self
            .field
            .as_ref()
            .is_some_and(|f| f.rates == at.rates && f.covariates == at.covariates)
        {
            self.field = Some(Field::new(self.code, self.zero.len(), at, &self.params)?);
        }
        self.field.as_mut()
    }
    fn dose(&self, a: &Action) -> Option<(usize, I)> {
        let Action::Bolus {
            state,
            amount,
            at,
            input,
        } = a
        else {
            return None;
        };
        let mut dose = I::point(*amount);
        if let Some(bio) = &self.model.equations.bioavailability {
            dose = dose * evaluate(bio, &self.params, at, &self.zero)?[*input];
        }
        dose.is_valid().then_some((*state, dose))
    }
    // Arithmetic readouts need only one reusable interval per operation.
    // Inspect all live operands even when the observed output does not
    // use every instruction. The full evaluator handles other expressions.
    fn read(&mut self, at: &Settings, x: &[I], output: usize) -> Option<I> {
        let p = &self.model.equations.outputs;
        let v = &mut self.readout;
        v.clear();
        for &op in &p.ops {
            let t = match op {
                Op::Constant(c) => I::point(c),
                Op::State(j) => *x.get(j)?,
                Op::Parameter(j) => self.params.get(j)?.a,
                Op::Rate(j) => *at.rates.get(j)?,
                Op::Time => at.time.range(),
                Op::Covariate(j) => {
                    let &(a, b) = at.covariates.get(j)?;
                    if b == I::ZERO {
                        a
                    } else {
                        a + b * at.time.range()
                    }
                }
                Op::Add(i, j) => v[i] + v[j],
                Op::Sub(i, j) => v[i] - v[j],
                Op::Mul(i, j) => v[i] * v[j],
                Op::Div(i, j) => v[i] / v[j],
                Op::Square(i) => v[i].square(),
                _ => return evaluate(p, &self.params, at, x)?.get(output).copied(),
            };
            if !t.is_valid() {
                return None;
            }
            v.push(t);
        }
        v.get(*p.results.get(output)?).copied()
    }

    fn score(&mut self, a: &Action, x: &[I]) -> Option<Band> {
        let Action::Score {
            at,
            output,
            y,
            inv_sd,
            log_sd,
            censor,
        } = a
        else {
            return None;
        };
        let prediction = self.read(at, x, *output)?;
        Some(Band {
            y: *y,
            prediction,
            inv_sd: *inv_sd,
            log_sd: *log_sd,
            censor: *censor,
        })
    }
    fn fixed(&mut self, t: &Timeline, rows: &mut Vec<Band>) -> Option<()> {
        self.memory.total = None;
        let mut x = evaluate(
            &self.model.equations.init,
            &self.params,
            &t.initial,
            &self.zero,
        )?;
        for a in &t.actions {
            match a {
                Action::Bolus { .. } => {
                    let (j, dose) = self.dose(a)?;
                    x[j] = x[j] + dose;
                    self.memory.total =
                        self.memory.total.map(|m| m + dose).filter(|m| m.is_valid());
                    if !x[j].is_valid() {
                        return None;
                    }
                }
                Action::Advance(at, to) => {
                    let h = match at.scalar_duration {
                        Some(CertifiedDuration::Fixed(h)) => h,
                        None => to.range() - at.time.range(),
                        _ => return None,
                    };
                    if !h.is_valid() || h.lower() <= 0. {
                        return None;
                    }
                    x = if let Some(y) = self.field(at).and_then(|f| f.advance(&x, h)) {
                        self.memory.total = None;
                        y
                    } else {
                        super::paths::transfer(
                            self.code,
                            &self.params,
                            at,
                            at.time.range(),
                            h,
                            &x,
                            &mut self.memory,
                        )?
                    };
                }
                Action::Score { .. } => rows.push(self.score(a, &x)?),
                Action::Analytical(..) => return None,
            }
        }
        Some(())
    }
    // Each realized solution is the trajectory from initialization plus
    // independent responses to the bolus jumps. Their parameter values
    // can remain correlated. Hull with zero when delivery is optional.
    fn moving(&mut self, plan: &Prepared, rows: &mut Vec<Band>) -> Option<()> {
        let eq = &self.model.equations;
        let Lag::Dynamic(lag) = &eq.lag else {
            return None;
        };
        let mut at = Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: plan.base.rates.clone(),
            covariates: plan.base.covariates.clone(),
        };
        let mut origin = plan.origin;
        let mut doses = Vec::with_capacity(plan.doses.len());
        for action in &plan.doses {
            let Action::Bolus {
                state,
                amount,
                at: source,
                input,
            } = action
            else {
                return None;
            };
            let delay = if plan.simple_lag {
                match lag.ops[lag.results[*input]] {
                    Op::Parameter(j) => self.params.get(j)?.a,
                    Op::Constant(c) => I::point(c),
                    _ => return None,
                }
            } else {
                evaluate(lag, &self.params, source, &self.zero)?[*input]
            };
            let nominal = source.time.a.lower();
            let time = I::new(
                difference(nominal, -delay.lower()).lower(),
                difference(nominal, -delay.upper()).upper(),
            );
            if !time.is_valid() {
                return None;
            }
            origin = Some(match origin {
                None => time,
                Some(start) => I::new(
                    time.lower().min(start.lower()),
                    time.upper().min(start.upper()),
                ),
            });
            let mut dose = I::point(*amount);
            if let Some(bio) = &eq.bioavailability {
                at.time = A::constant(time);
                dose = dose * evaluate(bio, &self.params, &at, &self.zero)?[*input];
            }
            if !dose.is_valid() {
                return None;
            }
            doses.push((nominal, delay, *state, dose));
        }
        let start = origin?;
        at.time = A::constant(start);
        let x0 = evaluate(&eq.init, &self.params, &at, &self.zero)?;
        self.field(&at)?;
        rows.reserve(plan.samples.len());
        for (i, sample) in plan.samples.iter().enumerate() {
            let Action::Score { at: reading, .. } = sample else {
                return None;
            };
            let time = reading.time.a.lower();
            let elapsed = I::point(time) - start;
            if !elapsed.is_valid() || elapsed.upper() < 0. {
                return None;
            }
            let field = self.field.as_mut()?;
            let mut x = field.advance(&x0, I::new(elapsed.lower().max(0.), elapsed.upper()))?;
            for (k, &(nominal, delay, j, dose)) in doses.iter().enumerate() {
                let offset = if plan.offsets.is_empty() {
                    difference(time, nominal)
                } else {
                    plan.offsets[i * doses.len() + k]
                };
                // Preserve a true zero at a slab endpoint. In particular
                // [tie, later] consists entirely of predose samples.
                let h = I::new(
                    difference(offset.lower(), delay.upper()).lower(),
                    difference(offset.upper(), delay.lower()).upper(),
                );
                if !h.is_valid() {
                    return None;
                }
                if h.upper() <= 0. {
                    continue;
                }
                let t = field.matrix(I::new(h.lower().max(0.), h.upper()))?;
                for (u, row) in x.iter_mut().zip(t.chunks_exact(self.zero.len() + 1)) {
                    let jump = dose * row[j];
                    *u = *u
                        + if h.lower() > 0. {
                            jump
                        } else {
                            jump.hull(I::ZERO)
                        };
                    if !u.is_valid() {
                        return None;
                    }
                }
            }
            rows.push(self.score(sample, &x)?);
        }
        Some(())
    }
}
