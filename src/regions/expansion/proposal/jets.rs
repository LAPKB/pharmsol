//! One contiguous register bank, one row per compiled instruction.
//! Inputs and arithmetic constant over a schedule piece are evaluated
//! only at its left endpoint. No allocation in the Runge–Kutta stages.
use super::{Invalid, Op, Program, Result, Settings, Unsupported};

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub d: usize,
    pub size: usize,
}

impl Layout {
    pub fn new(dim: usize, order: usize) -> Result<Self> {
        let d = if order == 0 { 0 } else { dim };
        let mut size = d + 1;
        if order == 2 {
            size += d
                .checked_mul(size)
                .ok_or_else(|| Invalid("too many ODE channels".into()))?
                / 2;
        }
        Ok(Self { d, size })
    }

    // The triangular loop is hot for every nonlinear operation in each
    // stage. Keep the two contiguous row indices visible to the compiler.
    #[inline(always)]
    pub(super) fn second(self, mut apply: impl FnMut(usize, usize, usize)) {
        let mut k = 1 + self.d;
        if k < self.size {
            for i in 1..=self.d {
                for j in i..=self.d {
                    apply(k, i, j);
                    k += 1;
                }
            }
        }
    }

    pub fn accumulate(self, total: &mut [f64], x: &[f64], value: f64, g: f64, h: f64) {
        total[0] += value;
        for k in 1..self.size {
            total[k] += g * x[k];
        }
        self.second(|k, i, j| {
            total[k] += h * x[i] * x[j];
        });
    }

    #[inline(always)]
    pub(super) fn pair(self, i: usize, j: usize) -> usize {
        let (p, q) = (i.min(j) - 1, i.max(j) - 1);
        1 + self.d + p * (2 * self.d + 1 - p) / 2 + q - p
    }
}

// A fixed register has exactly one producing instruction. If a parameter
// is absent from that instruction's dependency set, its derivative and
// every Hessian entry touching it stay at the original zero. This applies
// to the state-independent affine coefficient tape, never to a state.
const SCALAR: u8 = 0;
const DENSE: u8 = 1;
const SPARSE: u8 = 2;
#[derive(Clone, Copy)]
struct Channels<const MODE: u8> {
    layout: Layout,
    mask: u64,
}

impl<const MODE: u8> Channels<MODE> {
    #[inline(always)]
    fn first(self, mut f: impl FnMut(usize)) {
        if MODE == SPARSE {
            let mut m = self.mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize + 1;
                f(p);
                m &= m - 1;
            }
        } else if MODE != SCALAR {
            for p in 1..=self.layout.d {
                f(p);
            }
        }
    }

    #[inline(always)]
    fn second(self, mut f: impl FnMut(usize, usize, usize)) {
        if MODE == SPARSE {
            if self.layout.size <= 1 + self.layout.d {
                return;
            }
            let mut m = self.mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize + 1;
                let start = self.layout.pair(p, p);
                let mut n = m;
                while n != 0 {
                    let q = n.trailing_zeros() as usize + 1;
                    f(start + q - p, p, q);
                    n &= n - 1;
                }
                m &= m - 1;
            }
        } else if MODE != SCALAR {
            self.layout.second(f);
        }
    }

    #[inline(always)]
    fn terms(self, mut f: impl FnMut(usize)) {
        if MODE == SPARSE {
            self.first(&mut f);
            self.second(|k, _, _| f(k));
        } else if MODE != SCALAR {
            for i in 1..self.layout.size {
                f(i);
            }
        }
    }

    #[inline(always)]
    fn unary(self, y: &mut [f64], x: &[f64], value: f64, g: f64, h: f64) {
        y[0] = value;
        self.first(|k| y[k] = g * x[k]);
        self.second(|k, i, j| y[k] = g * x[k] + h * x[i] * x[j]);
    }

    #[inline(always)]
    fn product(self, y: &mut [f64], a: &[f64], b: &[f64]) {
        y[0] = a[0] * b[0];
        self.first(|k| y[k] = a[k] * b[0] + a[0] * b[k]);
        self.second(|k, i, j| y[k] = (a[k] * b[0] + a[0] * b[k]) + (a[i] * b[j] + a[j] * b[i]));
    }

    #[inline(always)]
    fn quotient(self, y: &mut [f64], a: &[f64], b: &[f64]) {
        y[0] = a[0] / b[0];
        self.first(|i| y[i] = (a[i] - y[0] * b[i]) / b[0]);
        self.second(|k, i, j| y[k] = (a[k] - y[0] * b[k] - y[i] * b[j] - y[j] * b[i]) / b[0]);
    }
}

// Only the genuine DSL power and square root can start at zero. Check
// reachability through derivative equations as well as local arithmetic.
// In particular x' = sqrt(x) must not quietly use the zero solution.
#[derive(Clone, Copy)]
struct Startup {
    state: usize,
    scale: Option<usize>,
}

impl Startup {
    fn find(p: &Program, init: &Program, mut base: usize, target: usize) -> Option<Self> {
        let mut roots = vec![target];
        let mut seen = vec![false; p.ops.len()];
        while let Some(i) = roots.pop() {
            if std::mem::replace(&mut seen[i], true) {
                if i == target {
                    return None;
                }
                continue;
            }
            match p.ops[i] {
                Op::State(s) => roots.push(p.results[s]),
                Op::Ln(i)
                | Op::Exp(i)
                | Op::Square(i)
                | Op::Sin(i, _)
                | Op::Cos(i, _)
                | Op::Sqrt(i) => roots.push(i),
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b)
                | Op::HillRatio(a, b)
                | Op::HillFraction(a, b)
                | Op::PowLog(a, b) => roots.extend([a, b]),
                Op::Parameter(_) | Op::Time | Op::Constant(_) | Op::Rate(_) | Op::Covariate(_) => {}
                _ => return None,
            }
        }
        let mut scale = None;
        let mut clamped = false;
        loop {
            match p.ops[base] {
                Op::Div(i, j) if scale.is_none() => {
                    scale = Some(j);
                    base = i;
                }
                Op::Max(i, j) if !clamped => {
                    clamped = true;
                    base = if matches!(p.ops[i], Op::Constant(0.)) {
                        j
                    } else if matches!(p.ops[j], Op::Constant(0.)) {
                        i
                    } else {
                        return None;
                    };
                }
                Op::State(state) if matches!(init.ops[init.results[state]], Op::Constant(0.)) => {
                    return Some(Self { state, scale });
                }
                _ => return None,
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Step {
    index: usize,
    sources: u64,
    op: Op,
    startup: Option<Startup>,
    // Original base for the Exp in the tagged Exp(Mul(PowLog,p)).
    power: Option<usize>,
}

// Exact algebraic zeros in the incoming state can justify a stationary
// pre-dose interval. Remove any coordinate whose derivative need not
// vanish on that coordinate face, repeating until the set is invariant.
// Parameter values at the trial site (e.g. p=0 in p^4) are never a
// reason to mark a coordinate zero. The normal evaluation still checks
// domains and the separate startup test still excludes root feedback.
#[derive(Clone)]
struct Inactive<'a> {
    field: &'a Program,
    initial: Vec<bool>,
    held: Vec<bool>,
    zero: Vec<bool>,
}

impl<'a> Inactive<'a> {
    fn new(field: &'a Program, init: &Program) -> Self {
        let initial = init
            .results
            .iter()
            .map(|&j| matches!(init.ops[j], Op::Constant(0.)))
            .collect::<Vec<_>>();
        Self {
            field,
            held: initial.clone(),
            initial,
            zero: vec![false; field.ops.len()],
        }
    }

    fn advance(&mut self, at: &Settings) {
        while self.held.iter().any(|&v| v) {
            for (j, &op) in self.field.ops.iter().enumerate() {
                let z = &self.zero;
                self.zero[j] = match op {
                    Op::Constant(c) => c == 0.,
                    Op::Rate(i) => at.rates[i] == super::super::I::ZERO,
                    Op::State(i) => self.held[i],
                    Op::Add(a, b) | Op::Sub(a, b) | Op::Max(a, b) | Op::Min(a, b) => z[a] && z[b],
                    Op::Mul(a, b) => z[a] || z[b],
                    Op::Div(a, _) | Op::Square(a) | Op::Sin(a, _) => z[a],
                    _ => false,
                };
            }
            let mut changed = false;
            for (keep, &j) in self.held.iter_mut().zip(&self.field.results) {
                if *keep && !self.zero[j] {
                    *keep = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}

// Bit 63 also covers states, time and any covariate beyond the first
// 63. Keep that bit live on every piece. Recompute the small instruction
// list only when a different combination of covariates starts moving.
const ALWAYS: u64 = 1u64 << 63;

#[derive(Clone, Default)]
struct Filter {
    key: u64,
    steps: Vec<Step>,
    outputs: Vec<usize>,
}
impl Filter {
    fn select(&mut self, varying: &[Step], at: &Settings, results: &[usize]) {
        let key = at
            .covariates
            .iter()
            .take(63)
            .enumerate()
            .fold(ALWAYS, |bits, (i, &(_, b))| {
                if b == super::super::I::ZERO {
                    bits
                } else {
                    bits | (1u64 << i)
                }
            });
        if key != self.key {
            self.steps.clear();
            self.steps
                .extend(varying.iter().filter(|s| s.sources & key != 0).copied());
            self.outputs.clear();
            for (j, &k) in results.iter().enumerate() {
                if self.steps.iter().any(|s| s.index == k) {
                    self.outputs.push(j);
                }
            }
            self.key = key;
        }
    }
}

#[derive(Clone)]
pub(super) struct Tape<'a> {
    layout: Layout,
    results: &'a [usize],
    regs: Vec<f64>,
    masks: Vec<u64>,
    filter: Option<Filter>,
    fixed: Vec<Step>,
    varying: Vec<Step>,
    zero_sources: Vec<usize>,
    inactive: Option<Inactive<'a>>,
}

impl<'a> Tape<'a> {
    pub fn new(
        p: &'a Program,
        site: &[f64],
        layout: Layout,
        init: Option<&Program>,
        moving_cov: bool,
    ) -> Result<Self> {
        Self::build(p, site, layout, init, moving_cov, true)
    }

    // The local stage Jacobian has its own independent coordinate
    // system. No physical parameter may seed a state basis direction.
    pub(super) fn state_jacobian(
        p: &'a Program,
        site: &[f64],
        n: usize,
        moving_cov: bool,
    ) -> Result<Self> {
        Self::build(p, site, Layout::new(n, 1)?, None, moving_cov, false)
    }

    fn build(
        p: &'a Program,
        site: &[f64],
        layout: Layout,
        init: Option<&Program>,
        moving_cov: bool,
        seed_parameters: bool,
    ) -> Result<Self> {
        let n = layout.size;
        let count = p
            .ops
            .len()
            .checked_mul(n)
            .ok_or_else(|| Invalid("ODE register overflow".into()))?;
        let mut regs = vec![0.; count];
        let mut live = vec![0u64; p.ops.len()];
        let mut fixed = Vec::new();
        let mut varying = Vec::new();
        let mut zero_sources = Vec::new();
        for (index, &op) in p.ops.iter().enumerate() {
            let mut startup = None;
            let mut power = None;
            let dynamic = match op {
                Op::Constant(v) => {
                    regs[index * n] = v;
                    continue;
                }
                Op::Parameter(k) => {
                    regs[index * n] = site[k];
                    if seed_parameters && layout.d > 0 {
                        regs[index * n + 1 + k] = 1.;
                    }
                    continue;
                }
                Op::State(_) | Op::Time => ALWAYS,
                Op::Rate(_) => 0,
                Op::Covariate(i) => {
                    if moving_cov {
                        1u64 << i.min(63)
                    } else {
                        0
                    }
                }
                Op::PowLog(base, e) => {
                    if !matches!(p.ops.get(index+1), Some(Op::Mul(i,j)) if *i==index && *j==e)
                        || !matches!(p.ops.get(index+2),Some(Op::Exp(i)) if *i==index+1)
                    {
                        return Err(Unsupported("unrecognized power lowering".into()));
                    }
                    startup = init.and_then(|m| Startup::find(p, m, base, index + 2));
                    live[base] | live[e]
                }
                Op::Sqrt(a) => {
                    startup = init.and_then(|m| Startup::find(p, m, a, index));
                    live[a]
                }
                Op::Exp(a) => {
                    if index >= 2 {
                        if let Op::PowLog(base, _) = p.ops[index - 2] {
                            power = Some(base);
                        }
                    }
                    live[a]
                }
                Op::Ln(a) | Op::Square(a) | Op::Sin(a, _) | Op::Cos(a, _) => live[a],
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b)
                | Op::HillRatio(a, b)
                | Op::HillFraction(a, b) => live[a] | live[b],
                Op::Select(..) | Op::Compare(..) | Op::Integral(..) => {
                    return Err(Unsupported("discontinuous ODE proposal expression".into()));
                }
            };
            if let Some(s) = startup {
                zero_sources.push(s.state);
            }
            live[index] = dynamic;
            let step = Step {
                index,
                sources: dynamic,
                op,
                startup,
                power,
            };
            if dynamic != 0 {
                varying.push(step);
            } else {
                fixed.push(step);
            }
        }
        let inactive = init
            .filter(|_| layout.d != 0 && !zero_sources.is_empty())
            .map(|m| Inactive::new(p, m));
        Ok(Self {
            layout,
            results: &p.results,
            regs,
            masks: vec![],
            filter: None,
            fixed,
            varying,
            zero_sources,
            inactive,
        })
    }

    pub fn sparsify(&mut self, p: &Program) {
        self.filter = Some(Filter::default());
        if !(4..=64).contains(&self.layout.d) {
            return;
        }
        let mut masks = Vec::with_capacity(p.ops.len());
        for &op in &p.ops {
            let bits = match op {
                Op::Constant(_) | Op::Rate(_) | Op::Time | Op::Covariate(_) => 0,
                Op::Parameter(j) => 1u64 << j,
                Op::Exp(i)
                | Op::Ln(i)
                | Op::Sqrt(i)
                | Op::Square(i)
                | Op::Sin(i, _)
                | Op::Cos(i, _) => masks[i],
                Op::Add(i, j)
                | Op::Sub(i, j)
                | Op::Mul(i, j)
                | Op::Div(i, j)
                | Op::Max(i, j)
                | Op::Min(i, j)
                | Op::PowLog(i, j)
                | Op::HillFraction(i, j)
                | Op::HillRatio(i, j) => masks[i] | masks[j],
                _ => return,
            };
            masks.push(bits);
        }
        self.masks = masks;
    }
    pub fn axes(&self, result: usize) -> u64 {
        self.masks
            .get(self.results[result])
            .copied()
            .unwrap_or(u64::MAX)
    }

    pub fn restricted(&self, layout: Layout, channels: &[usize]) -> Self {
        let mut tape = self.clone();
        tape.layout = layout;
        tape.regs = self
            .regs
            .chunks_exact(self.layout.size)
            .flat_map(|row| channels.iter().map(|&i| row[i]))
            .collect();
        for m in &mut tape.masks {
            let old = *m;
            *m = 0;
            for (p, &i) in channels[1..1 + layout.d].iter().enumerate() {
                if old & (1u64 << (i - 1)) != 0 {
                    *m |= 1u64 << p;
                }
            }
        }
        tape
    }

    pub fn reset(&mut self) {
        if let Some(q) = &mut self.inactive {
            q.held.copy_from_slice(&q.initial);
        }
    }
    pub fn jump(&mut self, state: usize) {
        if let Some(q) = &mut self.inactive {
            q.held[state] = false;
        }
    }

    pub fn read(&self, result: usize) -> &[f64] {
        let n = self.layout.size;
        let j = self.results[result] * n;
        &self.regs[j..j + n]
    }

    pub fn read_all(&self, out: &mut [f64]) {
        for (k, z) in out.chunks_exact_mut(self.layout.size).enumerate() {
            z.copy_from_slice(self.read(k));
        }
    }

    pub fn at(&mut self, at: &Settings, state: &[f64]) -> Result<()> {
        if let Some(q) = &mut self.inactive {
            q.advance(at);
        }
        if let Some(filter) = &mut self.filter {
            filter.select(&self.varying, at, self.results);
        }
        let t = at.time.range().midpoint();
        if run::<DENSE>(&self.fixed, self.layout, &mut self.regs, at, t, state, &[])
            && run::<DENSE>(
                &self.varying,
                self.layout,
                &mut self.regs,
                at,
                t,
                state,
                &[],
            )
        {
            Ok(())
        } else {
            Err(Unsupported(
                "singular or nonfinite ODE proposal expression".into(),
            ))
        }
    }

    // Only for the affine coefficient program. The program itself is
    // independent of states, and a covariate may move on one piece and
    // stay fixed on another.
    pub fn autonomous(&self) -> bool {
        self.filter
            .as_ref()
            .map_or(&self.varying, |p| &p.steps)
            .is_empty()
    }

    pub fn stage(&mut self, at: &Settings, t: f64, state: &[f64], out: &mut [f64]) -> bool {
        let steps = self.filter.as_ref().map_or(&self.varying, |p| &p.steps);
        let ok = if self.layout.size == 1 {
            run::<SCALAR>(steps, self.layout, &mut self.regs, at, t, state, &[])
        } else if self.masks.is_empty() {
            run::<DENSE>(steps, self.layout, &mut self.regs, at, t, state, &[])
        } else {
            run::<SPARSE>(
                steps,
                self.layout,
                &mut self.regs,
                at,
                t,
                state,
                &self.masks,
            )
        };
        if !ok {
            return false;
        }
        // The affine solver seeds all four matrices at the start of
        // each piece. Only the time-varying outputs need overwriting.
        if let Some(filter) = &self.filter {
            let s = self.layout.size;
            for &i in &filter.outputs {
                let row = self.read(i);
                if !row.iter().all(|u| u.is_finite()) {
                    return false;
                }
                out[i * s..(i + 1) * s].copy_from_slice(row);
            }
            true
        } else {
            self.read_all(out);
            out.iter().all(|u| u.is_finite())
        }
    }

    // A flat second jet is insufficient evidence that a persistent zero
    // under a fractional root is independent of the parameters.
    pub fn flat_root(&self, x: &[f64], y: &[f64]) -> bool {
        self.inactive.as_ref().is_some_and(|q| {
            self.zero_sources.iter().any(|&s| {
                let i = s * self.layout.size;
                !q.held[s] && x[i] == 0. && y[i] == 0.
            })
        })
    }
}

fn run<const MODE: u8>(
    steps: &[Step],
    layout: Layout,
    regs: &mut [f64],
    at: &Settings,
    t: f64,
    state: &[f64],
    masks: &[u64],
) -> bool {
    let n = if MODE == SCALAR { 1 } else { layout.size };
    for &Step {
        index,
        op,
        startup,
        power,
        ..
    } in steps
    {
        let layout = Channels::<MODE> {
            layout,
            mask: if MODE == SPARSE { masks[index] } else { 0 },
        };
        let (prior, rest) = regs.split_at_mut(index * n);
        let y = &mut rest[..n];
        let arg = |k: usize| &prior[k * n..(k + 1) * n];
        match op {
            Op::State(i) => y.copy_from_slice(&state[i * n..(i + 1) * n]),
            Op::Time => y[0] = t,
            Op::Rate(i) => y[0] = at.rates[i].midpoint(),
            Op::Covariate(i) => {
                let (a, b) = at.covariates[i];
                y[0] = a.midpoint() + t * b.midpoint();
            }
            Op::Add(i, j) | Op::Sub(i, j) => {
                let (a, b) = (arg(i), arg(j));
                if matches!(op, Op::Add(..)) {
                    y[0] = a[0] + b[0];
                    layout.terms(|k| y[k] = a[k] + b[k]);
                } else {
                    y[0] = a[0] - b[0];
                    layout.terms(|k| y[k] = a[k] - b[k]);
                }
            }
            Op::Mul(i, j) => layout.product(y, arg(i), arg(j)),
            Op::Div(i, j) => layout.quotient(y, arg(i), arg(j)),
            Op::Min(i, j) | Op::Max(i, j) => {
                let (a, b) = (arg(i), arg(j));
                if a[0] == b[0] && a != b {
                    return false;
                }
                let first = if matches!(op, Op::Min(..)) {
                    a[0] < b[0]
                } else {
                    a[0] > b[0]
                };
                y.copy_from_slice(if first { a } else { b });
            }
            Op::HillRatio(i, j) if arg(i)[0] > 0. && arg(j)[0] > 0. => {
                layout.quotient(y, arg(j), arg(i))
            }
            Op::HillRatio(i, _) if arg(i)[0] < 0. => {
                y.fill(0.);
                y[0] = 1.;
            }
            Op::HillFraction(i, j) => {
                if arg(i)[0] > 0. {
                    y.copy_from_slice(arg(j));
                } else {
                    y.fill(0.);
                }
            }
            Op::PowLog(i, _) | Op::Sqrt(i) if arg(i)[0] == 0. => {
                let Some(rule) = startup else { return false };
                if arg(i)[1..].iter().any(|x| *x != 0.)
                    || rule.scale.is_some_and(|k| arg(k)[0] <= 0.)
                    || matches!(op,Op::PowLog(_,e) if arg(e)[0]<=0.)
                {
                    return false;
                }
                // The tagged zero is consumed only by its matching Exp.
                y.fill(0.);
            }
            Op::Exp(_) if power.is_some_and(|i| arg(i)[0] == 0.) => y.fill(0.),
            Op::Ln(i)
            | Op::PowLog(i, _)
            | Op::Sqrt(i)
            | Op::Exp(i)
            | Op::Square(i)
            | Op::Sin(i, _)
            | Op::Cos(i, _) => {
                let a = arg(i);
                let x = a[0];
                let (v, g, h) = match op {
                    Op::Ln(_) | Op::PowLog(..) => {
                        let r = x.recip();
                        (x.ln(), r, -r * r)
                    }
                    Op::Exp(_) => {
                        let v = x.exp();
                        (v, v, v)
                    }
                    Op::Square(_) => (x * x, 2. * x, 2.),
                    Op::Sqrt(_) => {
                        let v = x.sqrt();
                        (v, 0.5 / v, -0.25 / (x * v))
                    }
                    Op::Sin(..) => {
                        let (s, c) = x.sin_cos();
                        (s, c, -s)
                    }
                    Op::Cos(..) => {
                        let (s, c) = x.sin_cos();
                        (c, -s, -c)
                    }
                    _ => unreachable!(),
                };
                layout.unary(y, a, v, g, h);
            }
            _ => return false,
        }
        if !y[0].is_finite() {
            return false;
        }
    }
    true
}
