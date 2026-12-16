//! Trial sensitivities at the same nodes as the nominal polynomial.
//! These columns need not solve the discretized equations accurately.
//! The proof uses continuous residuals of the actual chosen polynomials.
use super::super::parameters::Column;
use super::{dot, nodes, solve_many, Equation, Input, Path, M, N};

impl Equation<'_> {
    pub(in super::super) fn directions(
        &self,
        t: f64,
        h: f64,
        base: [f64; N],
        path: &Path,
        columns: &[Column],
    ) -> Option<Vec<Path>> {
        use Input::*;
        let n = self.outputs.len();
        let size = M * n;
        let mut a = vec![0.; size * size];
        let mut right = vec![vec![0.; size]; columns.len()];
        let mut temp = Vec::with_capacity(self.tape.len());
        let mut d = vec![0.; self.tape.len()];
        for (k, node) in nodes().iter().enumerate() {
            let x = std::array::from_fn(|i| base[i] + dot(&path[i], &node.basis));
            let (_, jac) = self.field(t + h * node.c, &x, &mut temp)?;
            for (i, r) in jac.iter().take(n).enumerate() {
                let row = k * n + i;
                let dst = &mut a[row * size..(row + 1) * size];
                for (j, &z) in r.iter().take(n).enumerate() {
                    let g = 0.5 * h * z;
                    for (l, dest) in dst[j * M..(j + 1) * M].iter_mut().enumerate() {
                        *dest = if i == j { node.der[l] } else { 0. } - g * node.basis[l];
                    }
                }
            }
            // The new polynomial varies around the incoming sensitivity,
            // so the RHS includes J_x times that initial displacement.
            for (col, b) in columns.iter().zip(&mut right) {
                for (l, &op) in self.tape.iter().enumerate() {
                    d[l] = match op {
                        Fixed(_) => col.fixed[l].midpoint(),
                        Clock(..) => 0.,
                        X(i) => col.initial[i].midpoint(),
                        Add(i, j) => d[i] + d[j],
                        Sub(i, j) => d[i] - d[j],
                        Mul(i, j) => d[i] * temp[j].v + temp[i].v * d[j],
                        Div(i, j) => (d[i] - temp[l].v * d[j]) / temp[j].v,
                        Smooth(f, i) => super::super::numerical(f, temp[i].v).1 * d[i],
                    };
                }
                for (i, &j) in self.outputs.iter().enumerate() {
                    b[k * n + i] = 0.5 * h * d[j];
                }
            }
        }
        solve_many(&mut a, &mut right)?;
        let mut out = Vec::with_capacity(columns.len());
        for b in &right {
            let mut y = [[0.; M]; N];
            for (i, slopes) in b.chunks_exact(M).enumerate() {
                y[i].copy_from_slice(slopes);
            }
            out.push(y);
        }
        Some(out)
    }
}
