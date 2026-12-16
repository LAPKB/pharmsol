//! Untrusted polynomial proposal. Collocation uses ordinary arithmetic.
//! Its residual and its error amplification are both verified elsewhere.
use super::{Equation, Input, Matrix, Path, Vector, I, M, N};
use std::sync::OnceLock;
mod parameters;

#[derive(Clone, Copy)]
struct Jet {
    v: f64,
    d: Vector<f64>,
}
impl Jet {
    fn constant(x: f64) -> Self {
        Self { v: x, d: [0.; N] }
    }
    fn scaled(self, b: Self, x: f64, y: f64, v: f64) -> Self {
        Self {
            v,
            d: std::array::from_fn(|i| self.d[i] * x + b.d[i] * y),
        }
    }
}

struct Node {
    c: f64,
    basis: [f64; M],
    der: [f64; M],
}
fn nodes() -> &'static [Node; M] {
    static DATA: OnceLock<[Node; M]> = OnceLock::new();
    DATA.get_or_init(|| {
        std::array::from_fn(|i| {
            let u = -((i + 1) as f64 * std::f64::consts::PI / M as f64).cos();
            let mut node = Node {
                c: 0.5 * (1. + u),
                basis: [0.; M],
                der: [0.; M],
            };
            let (mut prev, mut next) = (1., u);
            let (mut dprev, mut dnext) = (0., 1.);
            for k in 0..M {
                node.basis[k] = next + if k % 2 == 0 { 1. } else { -1. };
                node.der[k] = dnext;
                (dprev, dnext) = (dnext, 2. * next + 2. * u * dnext - dprev);
                (prev, next) = (next, 2. * u * next - prev);
            }
            node
        })
    })
}

fn solve(a: &mut [f64], b: &mut [f64]) -> Option<()> {
    solve_many(a, &mut [b])
}

// All directions use one collocation matrix. Pivot decisions depend on
// the matrix alone. Apply each row operation to all right-hand sides in
// the original order, then back-substitute the columns independently.
fn solve_many<B: AsMut<[f64]>>(a: &mut [f64], right: &mut [B]) -> Option<()> {
    let n = right.first_mut()?.as_mut().len();
    if a.len() != n.checked_mul(n)? || right.iter_mut().any(|b| b.as_mut().len() != n) {
        return None;
    }
    for j in 0..n {
        let mut p = j;
        for i in j + 1..n {
            if a[i * n + j].abs() > a[p * n + j].abs() {
                p = i;
            }
        }
        if p != j {
            for k in j..n {
                a.swap(p * n + k, j * n + k);
            }
            for b in right.iter_mut() {
                b.as_mut().swap(j, p);
            }
        }
        let pivot = a[j * n + j];
        if pivot == 0. || !pivot.is_finite() {
            return None;
        }
        let (rows, tail) = a.split_at_mut((j + 1) * n);
        let row = &rows[j * n..];
        for (i, v) in tail.chunks_exact_mut(n).enumerate() {
            let q = v[j] / pivot;
            if q == 0. {
                continue;
            }
            for (dst, &x) in v[j + 1..].iter_mut().zip(&row[j + 1..]) {
                *dst -= q * x;
            }
            for column in right.iter_mut() {
                let b = column.as_mut();
                b[i + j + 1] -= q * b[j];
            }
        }
    }
    for column in right {
        let b = column.as_mut();
        for i in (0..n).rev() {
            let mut rem = b[i];
            for k in i + 1..n {
                rem -= a[i * n + k] * b[k];
            }
            b[i] = rem / a[i * n + i];
            if !b[i].is_finite() {
                return None;
            }
        }
    }
    Some(())
}

fn dot(x: &[f64; M], y: &[f64; M]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
impl Equation<'_> {
    fn field(
        &self,
        t: f64,
        x: &Vector<f64>,
        v: &mut Vec<Jet>,
    ) -> Option<(Vector<f64>, Matrix<f64>)> {
        use Input::*;
        v.clear();
        for &op in &self.tape {
            let item = match op {
                Fixed(c) => Jet::constant(c.midpoint()),
                Clock(a, b) => Jet::constant(a.midpoint() + t * b.midpoint()),
                X(i) => {
                    let mut y = Jet::constant(x[i]);
                    y.d[i] = 1.;
                    y
                }
                Add(i, j) => v[i].scaled(v[j], 1., 1., v[i].v + v[j].v),
                Sub(i, j) => v[i].scaled(v[j], 1., -1., v[i].v - v[j].v),
                Mul(i, j) => v[i].scaled(v[j], v[j].v, v[i].v, v[i].v * v[j].v),
                Div(i, j) => {
                    let z = v[i].v / v[j].v;
                    v[i].scaled(v[j], 1. / v[j].v, -z / v[j].v, z)
                }
                Smooth(f, i) => {
                    let (z, g) = super::numerical(f, v[i].v);
                    Jet {
                        v: z,
                        d: v[i].d.map(|w| w * g),
                    }
                }
            };
            if !item.v.is_finite() {
                return None;
            }
            v.push(item);
        }
        let mut out = [0.; N];
        let mut jac = [[0.; N]; N];
        for (i, &j) in self.outputs.iter().enumerate() {
            out[i] = v[j].v;
            jac[i] = v[j].d;
        }
        Some((out, jac))
    }
    pub(super) fn solve(&self, start: Vector<I>, t: f64, h: f64) -> Option<Path> {
        if !t.is_finite() || !(h.is_finite() && h > 0.) {
            return None;
        }
        let n = self.outputs.len();
        let base = start.map(|x| x.midpoint());
        let d = n * M;
        let mut a = vec![0.; d * d];
        let mut b = vec![0.; d];
        let mut tape = Vec::with_capacity(self.tape.len());
        let mut path = [[0.; M]; N];
        for _ in 0..9 {
            for (k, node) in nodes().iter().enumerate() {
                let x = std::array::from_fn(|i| base[i] + dot(&path[i], &node.basis));
                let (y, jac) = self.field(t + h * node.c, &x, &mut tape)?;
                for i in 0..n {
                    let row = k * n + i;
                    b[row] = 0.5 * h * y[i] - dot(&path[i], &node.der);
                    let dest = &mut a[row * d..(row + 1) * d];
                    for j in 0..n {
                        let scale = 0.5 * h * jac[i][j];
                        for (m, z) in dest[j * M..(j + 1) * M].iter_mut().enumerate() {
                            *z = if i == j { node.der[m] } else { 0. } - scale * node.basis[m];
                        }
                    }
                }
            }
            solve(&mut a, &mut b)?;
            let mut size = 0_f64;
            for i in 0..n {
                // A tiny choice of state unit should not make the
                // first Newton correction look like convergence.
                let mut change = 0_f64;
                let mut scale = base[i].abs().max(f64::MIN_POSITIVE);
                for (p, &delta) in path[i].iter_mut().zip(&b[i * M..]) {
                    *p += delta;
                    change = change.max(delta.abs());
                    scale = scale.max(p.abs());
                }
                size = size.max(change / scale);
            }
            if size <= 2e-14 {
                return Some(path);
            }
        }
        None
    }
}
