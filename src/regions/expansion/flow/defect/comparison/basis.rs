//! Bound all quadratic channels by the positive response to basis
//! vectors. Each comparison here is for the same Jacobian enclosure.
//! The supremum of a positive sum is no larger than the sum of the
//! separate suprema. A failed basis proof permits direct transport.
use super::{transport, Bound, Matrix, Vector, I, N};

pub(in super::super) struct Basis {
    initial: Vec<Bound>,
    force: Vec<Bound>,
}
impl Basis {
    pub(in super::super) fn new(n: usize, jac: &Matrix<I>, h: I) -> Option<Self> {
        let mut initial = Vec::with_capacity(n);
        let mut force = Vec::with_capacity(n);
        let zero = [I::ZERO; N];
        for i in 0..n {
            let mut x = zero;
            x[i] = I::ONE;
            initial.push(transport(n, jac, h, &x, &zero)?);
            force.push(transport(n, jac, h, &zero, &x)?);
        }
        Some(Self { initial, force })
    }
    pub(in super::super) fn apply(&self, r: &Vector<I>, d: &Vector<I>) -> Option<Bound> {
        let mut out = Bound {
            tube: [0.; N],
            end: [0.; N],
            local: [0.; N],
        };
        for i in 0..self.initial.len() {
            let mut tube = I::ZERO;
            let mut end = I::ZERO;
            let mut local = I::ZERO;
            for (j, (p, q)) in self.initial.iter().zip(&self.force).enumerate() {
                if !(r[j].is_valid() && d[j].is_valid() && r[j].lower() >= 0. && d[j].lower() >= 0.)
                {
                    return None;
                }
                let term = I::point(q.end[i]) * d[j];
                local = local + term;
                end = end + I::point(p.end[i]) * r[j] + term;
                tube = tube + I::point(p.tube[i]) * r[j] + I::point(q.tube[i]) * d[j];
            }
            if !(end.is_valid() && tube.is_valid() && local.is_valid()) {
                return None;
            }
            out.end[i] = end.upper();
            out.tube[i] = tube.upper();
            out.local[i] = local.upper();
        }
        Some(out)
    }
}
