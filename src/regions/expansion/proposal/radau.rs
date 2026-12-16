//! Proposal-only four-stage right Radau collocation. Affine steps use
//! a direct solve. A stiff nonlinear suffix uses Newton iterations.
//! Solve for stage *values*. The derivative of the interpolation
//! polynomial at a stage involves all stage values, but the parameter
//! derivatives of the matrix occur only in its diagonal state blocks.
//! One small LU factorization therefore serves all jet channels.
use super::{rk::Amplitudes, Layout, Op, Result, Settings, Tape, Unresolved};

mod map;
mod nonlinear;
pub(super) use map::Family;
pub(super) use nonlinear::Nonlinear;

pub(super) const MAX_STATES: usize = 4;
const S: usize = 4;
const C: [f64; S] = [
    0.08858795951270395,
    0.4094668644407347,
    0.7876594617608471,
    1.,
];

fn derivative() -> [[f64; S + 1]; S] {
    // Barycentric differentiation on the left endpoint and the four
    // shifted roots of P4-P3. The last stage is the step endpoint.
    let mut x = [0.; S + 1];
    x[1..].copy_from_slice(&C);
    let mut w = [1.; S + 1];
    for i in 0..=S {
        for j in 0..=S {
            if j != i {
                w[i] /= x[i] - x[j];
            }
        }
    }
    let mut d = [[0.; S + 1]; S];
    for i in 1..=S {
        for j in 0..=S {
            if j != i {
                let b = w[j] / (w[i] * (x[i] - x[j]));
                d[i - 1][j] = b;
                d[i - 1][i] -= b;
            }
        }
    }
    d
}

#[derive(Clone)]
struct Lu {
    n: usize,
    a: Vec<f64>,
    piv: Vec<usize>,
}
impl Lu {
    fn new(n: usize) -> Self {
        Self {
            n,
            a: vec![0.; n * n],
            piv: vec![0; n],
        }
    }
    #[inline]
    fn solve_first(&mut self, rhs: &mut [f64], size: usize, reuse: bool) -> bool {
        match self.n {
            4 => self.solve::<4>(rhs, size, reuse),
            8 => self.solve::<8>(rhs, size, reuse),
            12 => self.solve::<12>(rhs, size, reuse),
            16 => self.solve::<16>(rhs, size, reuse),
            _ => unreachable!(),
        }
    }
    fn solve<const N: usize>(&mut self, rhs: &mut [f64], size: usize, reuse: bool) -> bool {
        if !reuse && !self.factor::<N>() {
            return false;
        }
        if size == 1 {
            self.apply_first::<N>(rhs, 1);
        } else {
            self.apply_first::<N>(rhs, size);
        }
        true
    }
    #[inline(always)]
    fn factor<const N: usize>(&mut self) -> bool {
        let n = N;
        for i in 0..n {
            let mut j = i;
            for k in i + 1..n {
                if self.a[k * n + i].abs() > self.a[j * n + i].abs() {
                    j = k;
                }
            }
            if !self.a[j * n + i].is_normal() {
                return false;
            }
            self.piv[i] = j;
            if j != i {
                for k in 0..n {
                    self.a.swap(i * n + k, j * n + k);
                }
            }
            let (top, rest) = self.a.split_at_mut((i + 1) * n);
            let pivot = &top[i * n..];
            for row in rest.chunks_exact_mut(n) {
                let a = row[i] / pivot[i];
                row[i] = a;
                if a != 0. {
                    for k in i + 1..n {
                        row[k] -= a * pivot[k];
                    }
                }
            }
        }
        true
    }
    // A single strided right hand side for the primal solution. This
    // also handles a scalar-only request without building slice pairs.
    #[inline(always)]
    fn apply_first<const N: usize>(&self, rhs: &mut [f64], size: usize) {
        let n = N;
        for i in 0..n {
            let j = self.piv[i];
            if j != i {
                rhs.swap(i * size, j * size);
            }
        }
        for i in 0..n {
            let mut x = rhs[i * size];
            for (j, &a) in self.a[i * n..i * n + i].iter().enumerate() {
                x -= a * rhs[j * size];
            }
            rhs[i * size] = x;
        }
        for i in (0..n).rev() {
            let mut x = rhs[i * size];
            for (j, &a) in self.a[i * n + i + 1..(i + 1) * n].iter().enumerate() {
                x -= a * rhs[(i + 1 + j) * size];
            }
            rhs[i * size] = x / self.a[i * n + i];
        }
    }

    // Entries k in [from,to) hold independent right hand sides in
    // row-major order. Swap only these channels, never a solved one.
    fn apply(&self, rhs: &mut [f64], size: usize, from: usize, to: usize) {
        let n = self.n;
        for i in 0..n {
            let j = self.piv[i];
            if j != i {
                for k in from..to {
                    rhs.swap(i * size + k, j * size + k);
                }
            }
        }
        let eliminate = |dst: &mut [f64], row: &[f64], solved: &[f64]| {
            for (&a, src) in row.iter().zip(solved.chunks_exact(size)) {
                if a != 0. {
                    for (u, &v) in dst.iter_mut().zip(&src[from..to]) {
                        *u -= a * v;
                    }
                }
            }
        };
        for i in 0..n {
            let (top, rest) = rhs.split_at_mut(i * size);
            eliminate(&mut rest[from..to], &self.a[i * n..i * n + i], top);
        }
        for i in (0..n).rev() {
            let (part, rest) = rhs.split_at_mut((i + 1) * size);
            let dst = &mut part[i * size + from..i * size + to];
            eliminate(dst, &self.a[i * n + i + 1..(i + 1) * n], rest);
            let diag = self.a[i * n + i];
            for u in dst {
                *u /= diag;
            }
        }
    }
}

// A kink in a pruned direction can still matter at a tie. Neither
// reduced coordinates nor the Newton fallback may cross such a test.
fn nonsmooth(op: &Op) -> bool {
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
}

#[derive(Clone)]
pub(super) struct Collocation<M, const NEWTON: bool> {
    method: M,
    layout: Layout,
    n: usize,
    d: [[f64; S + 1]; S],
    matrix: Lu,
    template: Vec<f64>,
    buffer: Vec<f64>,
    pub(super) amplitudes: Amplitudes,
    rhs: Vec<f64>,
}

impl<M, const NEWTON: bool> Collocation<M, NEWTON> {
    fn new_system(n: usize, layout: Layout, method: M) -> Self {
        let d = derivative();
        let mut template = vec![0.; S * n * S * n];
        for i in 0..S {
            for j in 0..S {
                for a in 0..n {
                    template[(i * n + a) * S * n + j * n + a] = d[i][j + 1];
                }
            }
        }
        let stride = n * layout.size;
        Self {
            method,
            layout,
            n,
            d,
            template,
            matrix: Lu::new(S * n),
            buffer: vec![0.; (3 + usize::from(NEWTON)) * stride],
            amplitudes: Amplitudes::new(stride, layout.size),
            rhs: vec![0.; S * stride],
        }
    }

    // One full step and two half steps estimate the local error.
    // Use divisors below 2^7-1 to allow for loss of order.
    // Newton may decline the suffix, so it works on a private copy
    // and uses a more conservative error test and rejection limit.
    fn integrate(
        &mut self,
        x: &mut [f64],
        (origin, duration, start): (f64, f64, f64),
        attempts: &mut usize,
        limit: usize,
        stationary: bool,
        mut step: impl FnMut(&mut Self, &[f64], f64, f64, &mut [f64], bool) -> bool,
    ) -> bool {
        let mut buffer = std::mem::take(&mut self.buffer);
        let width = x.len();
        let (state, work) = if NEWTON {
            let (copy, work) = buffer.split_at_mut(width);
            copy.copy_from_slice(x);
            (copy, work)
        } else {
            (&mut *x, &mut buffer[..])
        };
        let (coarse, rest) = work.split_at_mut(width);
        let (half, fine) = rest.split_at_mut(width);
        let mut elapsed = 0.;
        let mut h = start.min(duration);
        let mut failed = 0usize;
        let mut complete = false;
        while *attempts < limit && h.is_finite() && elapsed + h > elapsed {
            *attempts += 1;
            let mut err = 0_f64;
            if !stationary {
                let t = origin + elapsed;
                if !step(self, state, t, h, coarse, false)
                    || !step(self, state, t, h * 0.5, half, false)
                    || !step(self, half, t + h * 0.5, h * 0.5, fine, true)
                {
                    err = f64::INFINITY;
                } else {
                    for (j, &v) in state.iter().enumerate() {
                        let mut norm = v.abs().max(fine[j].abs());
                        let delta = fine[j] - coarse[j];
                        if NEWTON {
                            norm = norm.max(coarse[j].abs());
                        } else {
                            self.amplitudes.pilot(j, norm, delta);
                        }
                        let scale = self.amplitudes.scale(j, norm);
                        let divisor = if NEWTON { 4. } else { 16. };
                        err = err.max(delta.abs() / (divisor * scale));
                    }
                }
            }
            let mut growth = if stationary {
                5.
            } else {
                (0.85 * err.powf(-0.125)).clamp(if NEWTON { 0.125 } else { 0.1 }, 5.)
            };
            if err <= 1. {
                if !stationary {
                    self.amplitudes.observe(half);
                    self.amplitudes.observe(fine);
                    state.copy_from_slice(fine);
                }
                if h >= duration - elapsed {
                    complete = true;
                    break;
                }
                elapsed += h;
                if elapsed >= duration {
                    complete = true;
                    break;
                }
                if failed > 0 {
                    growth = growth.min(1.);
                }
                failed = 0;
            } else {
                failed += 1;
                if NEWTON && failed >= 8 {
                    break;
                }
            }
            h = (h * growth).min(duration - elapsed);
        }
        if NEWTON && complete {
            x.copy_from_slice(&buffer[..width]);
        }
        self.buffer = buffer;
        complete
    }
}

#[derive(Clone)]
struct Affine<'a> {
    field: Tape<'a>,
    autonomous: bool,
    coefficients: Vec<f64>,
}

impl Affine<'_> {
    // Visit nonconstant entries of the stage matrices in row order.
    // Both derivative solves use the same mapping from A_ab to the
    // RHS row a and stage state b, in units of scalar-channel offsets.
    #[inline]
    fn derivatives(&self, n: usize, s: usize, mut visit: impl FnMut(usize, usize, u64, &[f64])) {
        for i in 0..S * n {
            let row = if self.autonomous { i % n } else { i };
            for j in 0..n {
                let bits = self.field.axes((i % n) * (n + 1) + j);
                if bits != 0 {
                    let k = (row * (n + 1) + j) * s;
                    visit(
                        i * s,
                        (i / n * n + j) * s,
                        bits,
                        &self.coefficients[k..k + s],
                    );
                }
            }
        }
    }
}

type Radau<'a> = Collocation<Affine<'a>, false>;
impl<'a> Radau<'a> {
    fn new(field: Tape<'a>, layout: Layout, n: usize) -> Self {
        let method = Affine {
            field,
            autonomous: false,
            coefficients: vec![0.; S * n * (n + 1) * layout.size],
        };
        Self::new_system(n, layout, method)
    }

    fn step(
        &mut self,
        at: &Settings,
        x: &[f64],
        t: f64,
        h: f64,
        out: &mut [f64],
        reuse: bool,
    ) -> bool {
        let method = &mut self.method;
        let (n, s) = (self.n, self.layout.size);
        let width = (n + 1) * s;
        if !reuse {
            self.matrix.a.copy_from_slice(&self.template);
        }
        for (i, &c) in C.iter().enumerate() {
            let offset = if method.autonomous { 0 } else { i * n * width };
            let mat = &mut method.coefficients[offset..offset + n * width];
            if !method.autonomous && !method.field.stage(at, t + c * h, &[], mat) {
                return false;
            }
            for a in 0..n {
                let row = i * n + a;
                let b = &mat[a * width + n * s..(a + 1) * width];
                let r = &mut self.rhs[row * s..(row + 1) * s];
                for k in 0..s {
                    r[k] = h * b[k] - self.d[i][0] * x[a * s + k];
                }
                if !reuse {
                    let u = &mut self.matrix.a[row * S * n..(row + 1) * S * n];
                    for j in 0..n {
                        u[i * n + j] -= h * mat[a * width + j * s];
                    }
                }
            }
        }
        if !self.matrix.solve_first(&mut self.rhs, s, reuse) {
            return false;
        }
        // For each matrix entry A_ab, its scalar value is already in
        // the factored matrix. Add (dA_ab) X_b to the derivative RHS.
        // A zero dependency mask means no such term. A single bit leaves
        // only that gradient and its diagonal Hessian coefficient.
        let end = 1 + self.layout.d;
        if end > 1 {
            method.derivatives(n, s, |dst, src, bits, a| {
                let u = h * self.rhs[src];
                if bits.is_power_of_two() {
                    let p = bits.trailing_zeros() as usize + 1;
                    self.rhs[dst + p] += a[p] * u;
                    if s > end {
                        let k = self.layout.pair(p, p);
                        self.rhs[dst + k] += a[k] * u;
                    }
                } else {
                    for (dst, &v) in self.rhs[dst + 1..dst + s].iter_mut().zip(&a[1..]) {
                        *dst += v * u;
                    }
                }
            });
            self.matrix.apply(&mut self.rhs, s, 1, end);
        }
        // The two cross terms d_p A_ab d_q X_b + d_q A_ab d_p X_b
        // need the solved gradients. When A_ab has only one active
        // direction p, visit the touching pairs once and double p=p.
        if s > end {
            method.derivatives(n, s, |dst, src, bits, a| {
                if bits.is_power_of_two() {
                    let p = bits.trailing_zeros() as usize + 1;
                    for q in 1..end {
                        let k = self.layout.pair(p, q);
                        let v = a[p] * self.rhs[src + q];
                        self.rhs[dst + k] += h * if q == p { v + v } else { v };
                    }
                } else {
                    self.layout.second(|k, p, q| {
                        self.rhs[dst + k] +=
                            h * (a[p] * self.rhs[src + q] + a[q] * self.rhs[src + p]);
                    });
                }
            });
            self.matrix.apply(&mut self.rhs, s, end, s);
        }
        out.copy_from_slice(&self.rhs[(S - 1) * n * s..]);
        out.iter().all(|v| v.is_finite())
    }

    pub fn advance(
        &mut self,
        x: &mut [f64],
        at: &Settings,
        duration: f64,
        attempts: &mut usize,
        limit: usize,
    ) -> Result<()> {
        let origin = at.time.range().midpoint();
        if !duration.is_finite() || duration <= 0. || !origin.is_finite() {
            return Err(Unresolved("implicit ODE spacing".into()));
        }
        let method = &mut self.method;
        method.field.at(at, &[])?;
        method.autonomous = method.field.autonomous();
        let width = self.n * (self.n + 1) * self.layout.size;
        let (mat, stages) = method.coefficients.split_at_mut(width);
        method.field.read_all(mat);
        if !mat.iter().all(|v| v.is_finite()) {
            return Err(Unresolved("nonfinite collocation coefficients".into()));
        }
        if !method.autonomous {
            for next in stages.chunks_exact_mut(width) {
                next.copy_from_slice(mat);
            }
        }
        self.amplitudes.observe(x);
        // For a completely zero autonomous system (all requested jets
        // included) every final pivot is positive, so each endpoint is
        // +0. Preserve the same mesh and every work/precision check.
        let stationary = method.autonomous && x.iter().chain(mat.iter()).all(|v| v.to_bits() == 0);
        let complete = self.integrate(
            x,
            (origin, duration, 1.),
            attempts,
            limit,
            stationary,
            |solver, x, t, h, out, last| {
                // Both half-step matrices coincide only for an autonomous field.
                solver.step(at, x, t, h, out, last && solver.method.autonomous)
            },
        );
        if complete {
            Ok(())
        } else {
            Err(Unresolved("implicit ODE step or precision limit".into()))
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn zero_collocation_solves_end_at_positive_zero() {
        use super::super::{Kind, Op, Program};
        use super::{Layout, Radau, Settings, Tape, MAX_STATES, S};
        use crate::regions::A;

        let at = Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: Vec::new(),
            covariates: Vec::new(),
        };
        for n in 1..=MAX_STATES {
            let code = Program {
                // Cancellation keeps a live one-bit derivative mask for d=6.
                ops: vec![Op::Parameter(0), Op::Sub(0, 0)],
                results: vec![1; n * (n + 1)],
            };
            for (dim, order) in [(1, 0), (1, 1), (2, 2), (6, 2)] {
                let layout = Layout::new(dim, order).unwrap();
                let mut tape =
                    Tape::new(&code, &vec![0.; dim], layout, Kind::Affine, false).unwrap();
                tape.at(&at, &[]).unwrap();
                let mut r = Radau::new(tape, layout, n);
                let width = n * (n + 1) * layout.size;
                r.method.field.read_all(&mut r.method.coefficients[..width]);
                r.method.autonomous = true;
                let x = vec![0.; n * layout.size];
                let mut y = vec![f64::NAN; x.len()];
                // Call the unspecialized step directly. Include underflow
                // of a half step and both factored and reused systems.
                for h in [0., f64::from_bits(1), 0.125, 1., 5., f64::MAX] {
                    for reuse in [false, true] {
                        y.fill(f64::NAN);
                        assert!(r.step(&at, &x, 0., h, &mut y, reuse));
                        for j in (S - 1) * n..S * n {
                            assert!(r.matrix.a[j * (S * n + 1)] > 0.);
                        }
                        assert!(y.iter().all(|v| v.to_bits() == 0));
                    }
                }
            }
        }
    }

    #[test]
    fn exact_interpolation_of_powers() {
        for (i, row) in super::derivative().iter().enumerate() {
            for k in 0..=super::S as i32 {
                let est = row
                    .iter()
                    .zip(std::iter::once(0_f64).chain(super::C))
                    .map(|(&a, t)| a * t.powi(k))
                    .sum::<f64>();
                let actual = k as f64 * super::C[i].powi(k - 1);
                assert!((est - actual).abs() < 2e-13);
            }
        }
    }
}
