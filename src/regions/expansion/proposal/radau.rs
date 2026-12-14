//! Proposal-only four-stage right Radau collocation for time-dependent
//! affine systems. No system names, state ordering or signs are assumed.
//! Solve for stage *values*. The derivative of the interpolation
//! polynomial at a stage involves all stage values, but the parameter
//! derivatives of the matrix occur only in its diagonal state blocks.
//! One small LU factorization therefore serves all jet channels.
use super::{rk::Amplitudes, Layout, Result, Settings, Tape, Unresolved};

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
        for i in 0..n {
            let (top, rest) = rhs.split_at_mut(i * size);
            let dst = &mut rest[from..to];
            for (j, src) in top.chunks_exact(size).enumerate() {
                let a = self.a[i * n + j];
                if a != 0. {
                    for (u, &v) in dst.iter_mut().zip(&src[from..to]) {
                        *u -= a * v;
                    }
                }
            }
        }
        for i in (0..n).rev() {
            let (part, rest) = rhs.split_at_mut((i + 1) * size);
            let dst = &mut part[i * size + from..i * size + to];
            for (j, src) in rest.chunks_exact(size).enumerate() {
                let a = self.a[i * n + i + 1 + j];
                if a != 0. {
                    for (u, &v) in dst.iter_mut().zip(&src[from..to]) {
                        *u -= a * v;
                    }
                }
            }
            let diag = self.a[i * n + i];
            for u in dst {
                *u /= diag;
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Radau<'a> {
    field: Tape<'a>,
    layout: Layout,
    n: usize,
    d: [[f64; S + 1]; S],
    matrix: Lu,
    template: Vec<f64>,
    autonomous: bool,
    buffer: Vec<f64>,
    amplitudes: Amplitudes,
    coefficients: Vec<f64>,
    rhs: Vec<f64>,
}
impl<'a> Radau<'a> {
    pub fn new(field: Tape<'a>, layout: Layout, n: usize) -> Self {
        let d = derivative();
        let mut template = vec![0.; S * n * S * n];
        for i in 0..S {
            for j in 0..S {
                for a in 0..n {
                    template[(i * n + a) * S * n + j * n + a] = d[i][j + 1];
                }
            }
        }
        Self {
            field,
            layout,
            n,
            d,
            template,
            autonomous: false,
            buffer: vec![0.; 3 * n * layout.size],
            amplitudes: Amplitudes::new(n * layout.size, layout.size),
            matrix: Lu::new(S * n),
            coefficients: vec![0.; S * n * (n + 1) * layout.size],
            rhs: vec![0.; S * n * layout.size],
        }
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
        let (n, s) = (self.n, self.layout.size);
        let width = (n + 1) * s;
        if !reuse {
            self.matrix.a.copy_from_slice(&self.template);
        }
        for (i, &c) in C.iter().enumerate() {
            let offset = if self.autonomous { 0 } else { i * n * width };
            let mat = &mut self.coefficients[offset..offset + n * width];
            if !self.autonomous && !self.field.stage(at, t + c * h, &[], mat) {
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
            for i in 0..S * n {
                let m = if self.autonomous { i % n } else { i };
                for j in 0..n {
                    let bits = self.field.axes((i % n) * (n + 1) + j);
                    if bits == 0 {
                        continue;
                    }
                    let a = &self.coefficients[m * width + j * s..m * width + (j + 1) * s];
                    let u = h * self.rhs[(i / n * n + j) * s];
                    if bits.is_power_of_two() {
                        let p = bits.trailing_zeros() as usize + 1;
                        self.rhs[i * s + p] += a[p] * u;
                        if s > end {
                            let k = self.layout.pair(p, p);
                            self.rhs[i * s + k] += a[k] * u;
                        }
                    } else {
                        for (dst, &v) in self.rhs[i * s + 1..(i + 1) * s].iter_mut().zip(&a[1..]) {
                            *dst += v * u;
                        }
                    }
                }
            }
            self.matrix.apply(&mut self.rhs, s, 1, end);
        }
        // The two cross terms d_p A_ab d_q X_b + d_q A_ab d_p X_b
        // need the solved gradients. When A_ab has only one active
        // direction p, visit the touching pairs once and double p=p.
        if s > end {
            for i in 0..S * n {
                let m = if self.autonomous { i % n } else { i };
                for j in 0..n {
                    let bits = self.field.axes((i % n) * (n + 1) + j);
                    if bits == 0 {
                        continue;
                    }
                    let a = &self.coefficients[m * width + j * s..m * width + (j + 1) * s];
                    let u = (i / n * n + j) * s;
                    if bits.is_power_of_two() {
                        let p = bits.trailing_zeros() as usize + 1;
                        for q in 1..end {
                            let k = self.layout.pair(p, q);
                            let v = a[p] * self.rhs[u + q];
                            self.rhs[i * s + k] += h * if q == p { v + v } else { v };
                        }
                    } else {
                        self.layout.second(|k, p, q| {
                            self.rhs[i * s + k] +=
                                h * (a[p] * self.rhs[u + q] + a[q] * self.rhs[u + p]);
                        });
                    }
                }
            }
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
        self.field.at(at, &[])?;
        self.autonomous = self.field.autonomous();
        let width = self.n * (self.n + 1) * self.layout.size;
        let (mat, stages) = self.coefficients.split_at_mut(width);
        self.field.read_all(mat);
        if !mat.iter().all(|v| v.is_finite()) {
            return Err(Unresolved("nonfinite collocation coefficients".into()));
        }
        if !self.autonomous {
            for next in stages.chunks_exact_mut(width) {
                next.copy_from_slice(mat);
            }
        }
        let mut buffer = std::mem::take(&mut self.buffer);
        let result = self.integrate(at, duration, x, attempts, limit, &mut buffer);
        self.buffer = buffer;
        result
    }

    fn integrate(
        &mut self,
        at: &Settings,
        duration: f64,
        x: &mut [f64],
        attempts: &mut usize,
        limit: usize,
        buffer: &mut [f64],
    ) -> Result<()> {
        let origin = at.time.range().midpoint();
        let (coarse, rest) = buffer.split_at_mut(x.len());
        let (half, fine) = rest.split_at_mut(x.len());
        let mut elapsed = 0.;
        self.amplitudes.observe(x);
        let mut h = duration.min(1.);
        let mut rejected = false;
        while elapsed < duration {
            if *attempts >= limit || h <= 0. || !h.is_finite() || elapsed + h <= elapsed {
                return Err(Unresolved("implicit ODE step or precision limit".into()));
            }
            *attempts += 1;
            let t = origin + elapsed;
            // The two half-step systems are identical on autonomous
            // pieces. Only the right hand sides change on the second.
            let ok = self.step(at, x, t, h, coarse, false)
                && self.step(at, x, t, h * 0.5, half, false)
                && self.step(at, half, t + h * 0.5, h * 0.5, fine, self.autonomous);
            let mut err = if ok { 0f64 } else { f64::INFINITY };
            if ok {
                // Step doubling is a local guide only. Use a smaller
                // divisor than 2^7-1 to allow for loss of order.
                for (j, &v) in x.iter().enumerate() {
                    let norm = v.abs().max(fine[j].abs());
                    self.amplitudes.pilot(j, norm, fine[j] - coarse[j]);
                    let den = self.amplitudes.scale(j, norm);
                    err = err.max((fine[j] - coarse[j]).abs() / (16. * den));
                }
            }
            let mut growth = (0.85 * err.powf(-0.125)).clamp(0.1, 5.);
            if err <= 1. {
                self.amplitudes.observe(half);
                self.amplitudes.observe(fine);
                x.copy_from_slice(fine);
                if h >= duration - elapsed {
                    break;
                }
                elapsed += h;
                if rejected {
                    growth = growth.min(1.);
                }
                rejected = false;
            } else {
                rejected = true;
            }
            h = (h * growth).min(duration - elapsed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
