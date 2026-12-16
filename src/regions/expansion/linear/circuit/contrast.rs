//! Exact affine pullback for repeated differences of parameters.
//! An algebraic option, with no numerical rank or approximate alias tests.
use super::{HashMap, Id, Inst, Inst::*, OdeCircuit};

impl Inst {
    // Shift instruction references only. Parameter indices, including
    // the chart coordinate in Mixed, are independent of this prefix.
    pub(super) fn shifted(self, prefix: usize) -> Self {
        let at = |i: Id| i + prefix;
        match self {
            Literal(..) | P(_) | Gain(_) => self,
            Add(i, j) => Add(at(i), at(j)),
            Sub(i, j) => Sub(at(i), at(j)),
            Mul(i, j) => Mul(at(i), at(j)),
            Div(i, j) => Div(at(i), at(j)),
            Ln(i) => Ln(at(i)),
            Exp(i) => Exp(at(i)),
            Square(i) => Square(at(i)),
            Sqrt(i) => Sqrt(at(i)),
            Blend(t, i, j) => Blend(at(t), at(i), at(j)),
            Mixed(f, x, k) => Mixed(at(f), at(x), k),
            Moment(mut items, n) => {
                for p in &mut items[..n] {
                    *p = at(*p);
                }
                Moment(items, n)
            }
        }
    }
}

impl OdeCircuit {
    /// Suggest a signed contrast among a given set of free axes.
    /// The count orders candidates, it plays no part in the proof.
    pub fn contrast_pair(&self, free: &[usize]) -> Option<(usize, usize)> {
        let mut count = HashMap::<(usize, usize), usize>::new();
        for &op in &self.ops {
            if let Sub(i, j) = op {
                if let (P(a), P(b)) = (self.ops[i], self.ops[j]) {
                    if a != b && free.contains(&a) && free.contains(&b) {
                        *count.entry((a, b)).or_default() += 1;
                    }
                }
            }
        }
        count
            .into_iter()
            .max_by_key(|&(pair, k)| (k, pair))
            .map(|(pair, _)| pair)
    }
    /// Coordinate a becomes delta, b remains t. The full preimage
    /// (delta+t,t) must still be constrained to the original domain.
    /// The pullback remains valid on larger rectangular extensions.
    pub fn contrast(&self, a: usize, b: usize) -> Option<Self> {
        if a >= self.d || b >= self.d || a == b || self.len() > super::LIMIT - 3 {
            return None;
        }
        let at = |i: Id| i + 3;
        let mut ops = Vec::with_capacity(self.len() + 3);
        ops.extend([P(a), P(b), Literal(0, 0)]);
        // Do not assume the same two parameter values are independent
        // in a division or any operation not explicitly recognized.
        let mut used = false;
        for &op in &self.ops {
            let ins = match op {
                P(k) | Gain(k) if k == a => Add(0, 1),
                Sub(i, j) if self.ops[i] == P(a) && self.ops[j] == P(b) => {
                    used = true;
                    P(a)
                }
                Sub(i, j) if self.ops[i] == P(b) && self.ops[j] == P(a) => {
                    used = true;
                    Sub(2, 0)
                }
                Mixed(_, _, k) if k == a => return None,
                _ => op.shifted(3),
            };
            ops.push(ins);
        }
        if !used {
            return None;
        }
        let rows = self
            .rows
            .iter()
            .map(|pat| pat.iter().map(|&(i, r)| (at(i), r)).collect())
            .collect();
        Some(Self {
            d: self.d,
            ops,
            rows,
            varying_gains: self.varying_gains,
            varying_rates: self.varying_rates,
        })
    }
}
