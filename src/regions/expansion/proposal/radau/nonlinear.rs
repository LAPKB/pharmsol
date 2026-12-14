//! Proposal-only Radau IIA for a stiff non-affine segment.
//!
//! The extra tape has identity seeds on the states and zero seeds on
//! the physical parameters. Newton solves for all stage values. At
//! convergence the same LU factors serve every parameter direction,
//! including the complete second derivative of the discrete stages.
//! There is no implicit differentiation of the adaptive step controller.
#[cfg(test)]
use super::super::rk::{ATOL, RTOL};
use super::super::{rk::Amplitudes, Op, Program};
use super::{derivative, Layout, Lu, Settings, Tape, C, MAX_STATES, S};

#[derive(Clone)]
pub(in super::super) struct Nonlinear<'a> {
    n: usize,
    layout: Layout,
    jac: Tape<'a>,
    input: Vec<f64>,
    field: Vec<f64>,
    matrix: Lu,
    d: [[f64; S + 1]; S],
    template: Vec<f64>,
    stage: Vec<f64>,
    rhs: Vec<f64>,
    scratch: Vec<f64>,
    scale: Amplitudes,
}

impl<'a> Nonlinear<'a> {
    pub(in super::super) fn new(
        p: &'a Program,
        site: &[f64],
        layout: Layout,
        varying: bool,
    ) -> Option<Box<Self>> {
        let n = p.results.len();
        if !(1..=MAX_STATES).contains(&n)
            || p.ops.iter().any(|op| {
                matches!(
                    op,
                    Op::Compare(..)
                        | Op::Select(..)
                        | Op::Integral(..)
                        | Op::Min(..)
                        | Op::Max(..)
                        | Op::HillFraction(..)
                        | Op::HillRatio(..)
                )
            })
        {
            return None;
        }
        let jac = Tape::state_jacobian(p, site, n, varying).ok()?;
        let d = derivative();
        let stride = n * layout.size;
        let mut template = vec![0.; n * S * n * S];
        for i in 0..S {
            for j in 0..S {
                for a in 0..n {
                    template[(i * n + a) * S * n + j * n + a] = d[i][j + 1];
                }
            }
        }
        let mut input = vec![0.; n * (n + 1)];
        for i in 0..n {
            input[i * (n + 2) + 1] = 1.;
        }
        Some(Box::new(Self {
            n,
            layout,
            jac,
            input,
            field: vec![0.; n * (n + 1)],
            matrix: Lu::new(S * n),
            d,
            template,
            stage: vec![0.; stride * S],
            rhs: vec![0.; stride * S],
            scratch: vec![0.; 4 * stride],
            scale: Amplitudes::new(stride, layout.size),
        }))
    }

    // Only a dispatch estimate. The diagonal and reciprocal pairs do
    // not depend on arbitrary changes in the units of the states.
    fn rate(&mut self, at: &Settings, x: &[f64]) -> Option<f64> {
        let n = self.n;
        for i in 0..n {
            self.input[i * (n + 1)] = x[i * self.layout.size];
        }
        self.jac.at(at, &self.input).ok()?;
        let mut stiff = 0f64;
        for a in 0..n {
            let row = self.jac.read(a);
            stiff = stiff.max(row[1 + a].abs());
            for b in 0..a {
                stiff = stiff.max(row[1 + b].abs().sqrt() * self.jac.read(b)[1 + a].abs().sqrt());
            }
        }
        stiff.is_finite().then_some(stiff)
    }

    fn step(
        &mut self,
        field: &mut Tape<'_>,
        at: &Settings,
        x: &[f64],
        t: f64,
        h: f64,
        y: &mut [f64],
    ) -> bool {
        let n = self.n;
        let m = self.layout.size;
        let stride = n * m;
        self.stage.fill(0.);
        for i in 0..S {
            for a in 0..n {
                self.stage[(i * n + a) * m] = x[a * m];
            }
        }
        for iteration in 0..8 {
            self.matrix.a.copy_from_slice(&self.template);
            for (i, &c) in C.iter().enumerate() {
                for a in 0..n {
                    self.input[a * (n + 1)] = self.stage[(i * n + a) * m];
                }
                if !self.jac.stage(at, t + c * h, &self.input, &mut self.field) {
                    return false;
                }
                for a in 0..n {
                    let r = i * n + a;
                    let f = &self.field[a * (n + 1)..];
                    // D_0 plus D_stages has zero row sum. Subtract the
                    // initial state before multiplying to preserve a
                    // constant solution even after large scale changes.
                    let mut b = h * f[0];
                    for j in 0..S {
                        b -= self.d[i][1 + j] * (self.stage[(j * n + a) * m] - x[a * m]);
                    }
                    self.rhs[r * m] = b;
                    for k in 0..n {
                        self.matrix.a[r * S * n + i * n + k] -= h * f[1 + k];
                    }
                }
            }
            if !self.matrix.solve_first(&mut self.rhs, m, false) {
                return false;
            }
            let mut size = 0f64;
            for r in 0..n * S {
                let dx = self.rhs[r * m];
                if !dx.is_finite() {
                    return false;
                }
                let j = (r % n) * m;
                let norm = self.stage[r * m].abs().max(x[j].abs()).max(dx.abs());
                let scale = self.scale.scale(j, norm);
                size = size.max(dx.abs() / scale);
            }
            // An unchanged starting guess is acceptable only for a
            // zero increment. Otherwise take a Newton step even when
            // the entire state lies below the absolute tolerance.
            if size == 0. || (iteration > 0 && size <= 0.001) {
                // At each order set the unknown channel of the stage to
                // zero in f. This removes J*S from the RHS exactly. The
                // second pass includes both mixed derivatives and the
                // state-state term via the already solved first channels.
                let middle = 1 + self.layout.d;
                for (start, end) in [(1, middle), (middle, m)] {
                    if start == end {
                        continue;
                    }
                    for (i, &c) in C.iter().enumerate() {
                        let row = i * stride..(i + 1) * stride;
                        if !field.stage(at, t + c * h, &self.stage[row.clone()], &mut self.rhs[row])
                        {
                            return false;
                        }
                        for a in 0..n {
                            for j in start..end {
                                let k = (i * n + a) * m + j;
                                self.rhs[k] = h * self.rhs[k] - self.d[i][0] * x[a * m + j];
                            }
                        }
                    }
                    self.matrix.apply(&mut self.rhs, m, start, end);
                    for r in 0..S * n {
                        let j = r * m + start..r * m + end;
                        if self.rhs[j.clone()].iter().any(|v| !v.is_finite()) {
                            return false;
                        }
                        self.stage[j.clone()].copy_from_slice(&self.rhs[j]);
                    }
                }
                y.copy_from_slice(&self.stage[(S - 1) * stride..]);
                return !field.flat_root(x, y) && y.iter().all(|v| v.is_finite());
            }
            for r in 0..n * S {
                self.stage[r * m] += self.rhs[r * m];
                if !self.stage[r * m].is_finite() {
                    return false;
                }
            }
        }
        false
    }

    // Continue a stiff segment from a cheap explicit prefix when useful.
    // Carry scales across the handoff so that an already decayed fast
    // mode does not request the same relative accuracy again at zero.
    pub(in super::super) fn prepare(
        &mut self,
        at: &Settings,
        x: &[f64],
        duration: f64,
        room: usize,
    ) -> Option<f64> {
        if room < 8 {
            return None;
        }
        let rate = self.rate(at, x)?;
        if rate * duration < 256. {
            return None;
        }
        self.scale.reset(x);
        Some(rate)
    }

    pub(in super::super) fn start_from(&mut self, amplitudes: &Amplitudes) {
        self.scale.clone_from(amplitudes);
    }

    pub(in super::super) fn finish_into(&mut self, amplitudes: &mut Amplitudes) {
        std::mem::swap(&mut self.scale, amplitudes);
    }

    // Only the suffix is retried if the implicit solver declines.
    // The total attempt limit still includes every rejected prefix.
    pub(in super::super) fn try_advance(
        &mut self,
        field: &mut Tape<'_>,
        x: &mut [f64],
        at: &Settings,
        span: (f64, f64, f64),
        attempts: &mut usize,
        limit: usize,
    ) -> bool {
        let (offset, duration, start) = span;
        let room = limit.saturating_sub(*attempts);
        if room < 4 {
            return false;
        }
        let end = *attempts + (room / 2).min(256);
        let mut mem = std::mem::take(&mut self.scratch);
        let (state, rest) = mem.split_at_mut(x.len());
        let (coarse, rest) = rest.split_at_mut(x.len());
        let (half, fine) = rest.split_at_mut(x.len());
        state.copy_from_slice(x);
        let mut t = 0.;
        let mut h = start.min(duration);
        let origin = at.time.range().midpoint() + offset;
        let mut failed = 0;
        let mut complete = false;
        while *attempts < end && t + h > t && h.is_finite() {
            *attempts += 1;
            let q = origin + t;
            let ok = self.step(field, at, state, q, h, coarse)
                && self.step(field, at, state, q, 0.5 * h, half)
                && self.step(field, at, half, q + 0.5 * h, 0.5 * h, fine);
            let mut error = if ok { 0f64 } else { f64::INFINITY };
            if ok {
                for (j, &v) in state.iter().enumerate() {
                    let norm = v.abs().max(fine[j].abs()).max(coarse[j].abs());
                    let scale = self.scale.scale(j, norm);
                    error = error.max((fine[j] - coarse[j]).abs() / (4. * scale));
                }
            }
            let mut factor = (0.85 * error.powf(-0.125)).clamp(0.125, 5.);
            if error <= 1. {
                state.copy_from_slice(fine);
                self.scale.observe(half);
                self.scale.observe(fine);
                if h >= duration - t {
                    complete = true;
                    break;
                }
                t += h;
                if t >= duration {
                    complete = true;
                    break;
                }
                if failed > 0 {
                    factor = factor.min(1.);
                }
                failed = 0;
            } else {
                failed += 1;
                if failed >= 8 {
                    break;
                }
            }
            h = (h * factor).min(duration - t);
        }
        if complete {
            x.copy_from_slice(state);
        }
        self.scratch = mem;
        complete
    }
}

#[cfg(test)]
mod regression {
    use super::Op::*;
    use super::*;
    use crate::regions::affine::A;
    fn run(
        p: &Program,
        theta: &[f64],
        layout: Layout,
        x: &mut [f64],
        limit: usize,
    ) -> (bool, usize) {
        let at = Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: vec![],
            covariates: vec![],
        };
        let mut field = Tape::new(p, theta, layout, None, false).unwrap();
        field.at(&at, x).unwrap();
        let mut solver = Nonlinear::new(p, theta, layout, false).unwrap();
        let mut cost = 0;
        let Some(rate) = solver.prepare(&at, x, 1., limit) else {
            return (false, 0);
        };
        let ok = solver.try_advance(&mut field, x, &at, (0., 1., 1. / rate), &mut cost, limit);
        (ok, cost)
    }
    #[test]
    // Rescaling a tiny compartment cannot leave a true washout unchanged.
    fn tiny_units() {
        let field = Program {
            ops: vec![
                State(0),
                Constant(-1024.),
                Constant(1.),
                Add(0, 2),
                Mul(0, 1),
                Div(4, 3),
            ],
            results: vec![5],
        };
        for order in 0..3 {
            for power in [0, -5, -9, -11, -13, -14, -15, -19] {
                let layout = Layout::new(1, order).unwrap();
                let u = 10_f64.powi(power);
                let mut x = vec![u; layout.size];
                if order == 2 {
                    x[2] = 0.;
                }
                let (ok, cost) = run(&field, &[1.], layout, &mut x, 8192);
                assert!(ok && cost > 0);
                assert!(
                    x.iter().all(|z| z.abs() / u < 1e-8),
                    "{order} {power} {x:?}"
                );
            }
        }
    }
    #[test]
    // x′=−r q(t)x², x(0)=b. Each receiver follows y′=2gxx′.
    // Endpoint x=b/(1+br∫q), y=y₀+g(x²−b²). Differentiate exactly.
    fn stage_jets() {
        let mut worst = 0f64;
        let mut total = 0;
        for n in 1..=4 {
            for clock in [false, true] {
                for order in [0, 1, 2] {
                    for r in [256., 4096., 65536.] {
                        let d = n + 1;
                        let l = Layout::new(d, order).unwrap();
                        let mut p = Program {
                            ops: vec![
                                State(0),
                                Parameter(1),
                                Square(0),
                                Mul(1, 2),
                                Constant(-1.),
                                Mul(3, 4),
                            ],
                            results: vec![5],
                        };
                        if clock {
                            p.ops.extend([Time, Constant(1.), Add(6, 7), Mul(5, 8)]);
                            p.results[0] = 9;
                        }
                        let mut par = vec![1.375, r];
                        let mut x = vec![0.; n * l.size];
                        x[0] = par[0];
                        if order > 0 {
                            x[1] = 1.;
                        }
                        for j in 1..n {
                            let k = p.ops.len();
                            par.push(-0.2 * (j as f64));
                            p.ops.extend([
                                Parameter(j + 1),
                                Constant(2.),
                                Mul(k, k + 1),
                                Mul(k + 2, 0),
                                Mul(k + 3, p.results[0]),
                            ]);
                            p.results.push(k + 4);
                            x[j * l.size] = 1. + j as f64;
                        }
                        let mut original = x.clone();
                        let (ok, cost) = run(&p, &par, l, &mut original, 8);
                        if !ok {
                            assert_eq!(original, x);
                            assert!(cost <= 4);
                        }
                        let (ok, cost) = run(&p, &par, l, &mut x, 8192);
                        assert!(
                            ok && cost > 0,
                            "n={n}, r={r}, clock={clock}, order={order} cost={cost}"
                        );
                        let b = par[0];
                        let q = if clock { 1.5 } else { 1. };
                        let den = 1. + b * r * q;
                        let y = b / den;
                        let mut grad = vec![0.; d];
                        grad[0] = 1. / (den * den);
                        grad[1] = -q * y * y;
                        let mut h = vec![vec![0.; d]; d];
                        h[0][0] = -2. * q * r / den.powi(3);
                        h[0][1] = -2. * q * b / den.powi(3);
                        h[1][1] = 2. * q * q * y.powi(3);
                        let mut expected = vec![0.; n * l.size];
                        for j in 0..n {
                            let f = if j == 0 { 0. } else { par[j + 1] };
                            let diff = y * y - b * b;
                            let dv = |i: usize| 2. * y * grad[i] - if i == 0 { 2. * b } else { 0. };
                            let unit = |i: usize| if i == j + 1 { 1. } else { 0. };
                            let row = &mut expected[j * l.size..(j + 1) * l.size];
                            row[0] = if j == 0 { y } else { 1. + j as f64 + f * diff };
                            if order > 0 {
                                for i in 0..d {
                                    row[1 + i] = if j == 0 {
                                        grad[i]
                                    } else {
                                        f * dv(i) + unit(i) * diff
                                    };
                                }
                            }
                            if order == 2 {
                                let mut k = d + 1;
                                for i in 0..d {
                                    for a in i..d {
                                        let d2 = 2. * (grad[i] * grad[a] + y * h[i][a])
                                            - if i == 0 && a == 0 { 2. } else { 0. };
                                        row[k] = if j == 0 {
                                            h[i][a]
                                        } else {
                                            f * d2 + unit(i) * dv(a) + unit(a) * dv(i)
                                        };
                                        k += 1;
                                    }
                                }
                            }
                        }
                        for (i, (a, b)) in x.iter().zip(&expected).enumerate() {
                            let err = (a - b).abs() / (ATOL + RTOL * b.abs());
                            worst = worst.max(err);
                            assert!(err<8.,"n={n} r={r} clock={clock} order={order} cost={cost} i={i} actual={a} true={b}");
                            total += 1;
                        }
                    }
                }
            }
        }
        assert!(total > 800 && worst < 8.);
    }
}
