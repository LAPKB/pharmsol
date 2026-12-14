//! Exact rewriting of quotients before specializing the clock. In an
//! interval of time, identical covariate occurrences have the same value
//! at any *one* evaluation time. Two distinct covariates can enclose to
//! identical intervals. Match syntax here, never folded interval values.
//!
//! exp(t p)/exp(t q) = exp(t(p-q)),  exp(a log x)/x = exp((a-1)log x).
//! The latter still evaluates log x, which proves strict positivity.
use super::{Op, Program};
use std::collections::HashMap;
use Op::*;
type Id = usize;

fn key(op: Op, ids: &[usize]) -> Option<(u8, u64, u64)> {
    let pack = |k, i: usize, j: usize| (k, i as u64, j as u64);
    Some(match op {
        Constant(c) => (0, c.to_bits(), 0),
        Parameter(i) => pack(1, i, 0),
        Time => pack(2, 0, 0),
        State(i) => pack(3, i, 0),
        Rate(i) => pack(4, i, 0),
        Covariate(i) => pack(5, i, 0),
        Add(i, j) => pack(6, ids[i], ids[j]),
        Sub(i, j) => pack(7, ids[i], ids[j]),
        Mul(i, j) => pack(8, ids[i], ids[j]),
        Div(i, j) => pack(9, ids[i], ids[j]),
        Ln(i) => pack(10, ids[i], 0),
        Sqrt(i) => pack(11, ids[i], 0),
        Square(i) => pack(12, ids[i], 0),
        Exp(i) => pack(13, ids[i], 0),
        PowLog(i, j) => pack(14, ids[i], ids[j]),
        _ => return None,
    })
}
struct Writer {
    ops: Vec<Op>,
    id: Vec<Id>,
    map: HashMap<(u8, u64, u64), Id>,
}
impl Writer {
    fn push(&mut self, op: Op) -> Option<Id> {
        let k = key(op, &self.id)?;
        if let Some(&j) = self.map.get(&k) {
            return Some(j);
        }
        let j = self.ops.len();
        self.ops.push(op);
        self.id.push(j);
        self.map.insert(k, j);
        Some(j)
    }
    fn terms(&self, first: Id) -> Option<Vec<Id>> {
        let mut stack = vec![first];
        let mut out = vec![];
        while let Some(i) = stack.pop() {
            if out.len() + stack.len() > 24 {
                return None;
            }
            match self.ops[i] {
                Mul(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                _ => out.push(i),
            }
        }
        Some(out)
    }
    fn product(&mut self, row: &[Id]) -> Option<Id> {
        let Some((&first, rest)) = row.split_first() else {
            return self.push(Constant(1.));
        };
        rest.iter().try_fold(first, |k, &j| self.push(Mul(k, j)))
    }
    fn divided(&mut self, left: Id, right: Id) -> Option<Id> {
        let Exp(x) = self.ops[left] else {
            return None;
        };
        let Mul(l, r) = self.ops[x] else {
            return None;
        };
        for (c, a) in [(l, r), (r, l)] {
            if let Exp(y) = self.ops[right] {
                if let Mul(u, v) = self.ops[y] {
                    let b = if c == u {
                        Some(v)
                    } else if c == v {
                        Some(u)
                    } else {
                        None
                    };
                    if let Some(b) = b {
                        let e = self.push(Sub(a, b))?;
                        let z = self.push(Mul(c, e))?;
                        return self.push(Exp(z));
                    }
                }
            }
            if matches!(self.ops[c],Ln(k)|PowLog(k,_) if k==right) {
                let one = self.push(Constant(1.))?;
                let e = self.push(Sub(a, one))?;
                let z = self.push(Mul(c, e))?;
                return self.push(Exp(z));
            }
        }
        None
    }
    fn quotient(&mut self, i: Id, j: Id) -> Option<Id> {
        let mut p = self.terms(i)?;
        let mut q = self.terms(j)?;
        let mut changed = false;
        for term in &mut p {
            if let Some((k, y)) = q
                .iter()
                .enumerate()
                .find_map(|(k, &t)| Some((k, self.divided(*term, t)?)))
            {
                *term = y;
                q.remove(k);
                changed = true;
            }
        }
        if !changed {
            return None;
        }
        let (p, q) = (self.product(&p)?, self.product(&q)?);
        self.push(Div(p, q))
    }
}
pub(super) fn factor(p: Program) -> Program {
    let optimize = || -> Option<Program> {
        let mut v = Writer {
            ops: vec![],
            id: vec![],
            map: HashMap::new(),
        };
        let mut new = Vec::with_capacity(p.ops.len());
        for &op in &p.ops {
            let ins = match op {
                Add(i, j) => Add(new[i], new[j]),
                Sub(i, j) => Sub(new[i], new[j]),
                Mul(i, j) => Mul(new[i], new[j]),
                Div(i, j) => {
                    if let Some(rewritten) = v.quotient(new[i], new[j]) {
                        new.push(rewritten);
                        continue;
                    }
                    Div(new[i], new[j])
                }
                Square(i) => Square(new[i]),
                Exp(i) => Exp(new[i]),
                Ln(i) => Ln(new[i]),
                Sqrt(i) => Sqrt(new[i]),
                PowLog(i, j) => PowLog(new[i], new[j]),
                Parameter(_) | Time | Covariate(_) | Rate(_) | Constant(_) | State(_) => op,
                _ => return None,
            };
            new.push(v.push(ins)?);
        }
        let results = p.results.iter().map(|&j| new[j]).collect();
        // Keep all pre-existing domain checks, including original
        // factors. Replacing a denominator exp(y) is safe since exp
        // is strictly positive on all finite real arguments.
        Some(Program {
            ops: v.ops,
            results,
        })
    };
    optimize().unwrap_or(p)
}
