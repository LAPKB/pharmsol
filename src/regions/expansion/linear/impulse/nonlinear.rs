//! Factor F(x,t) = A(x,t)x + b(t) on the nonnegative orthant.
//! The original operands remain in the tape, including denominators
//! discarded by a zero coefficient. A factor can be an arbitrary valid
//! state expression. The detector later requires that every entry of A
//! except the central diagonal is time-independent and patient-shared.
use super::{Op, Program};

fn push(ops: &mut Vec<Op>, op: Op) -> usize {
    let id = ops.len();
    ops.push(op);
    id
}

// The representation of an expression is a row of n coefficients plus
// a state-independent offset. A missing row is allowed only as a raw
// multiplier or denominator, never as a row of the final field.
pub(super) fn factor(rhs: &Program) -> Option<Program> {
    use Op::*;
    let n = rhs.results.len();
    // Track which equations need a row from each expression. A mixed
    // product such as (q*z)*x in dx should be assigned to column x,
    // where its state dependence is admissible, in either operand order.
    // These masks choose a factorization only. All coefficient, sign
    // and domain checks still run on the resulting field.
    let mut users = vec![0u32; rhs.ops.len()];
    for (j, &k) in rhs.results.iter().enumerate() {
        users[k] |= 1u32.checked_shl(j as u32)?;
    }
    for k in (0..rhs.ops.len()).rev() {
        let mask = users[k];
        match rhs.ops[k] {
            Add(i, j) | Sub(i, j) | Mul(i, j) => {
                users[i] |= mask;
                users[j] |= mask;
            }
            Div(i, _) | Square(i) => users[i] |= mask,
            _ => (),
        }
    }
    let mut ops = rhs.ops.clone();
    let one = push(&mut ops, Constant(1.));
    let zero = push(&mut ops, Constant(0.));
    let mut free = Vec::<bool>::new();
    let mut rows = Vec::<Option<Vec<usize>>>::new();
    for (k, &op) in rhs.ops.iter().enumerate() {
        let independent = match op {
            Constant(_) | Parameter(_) | Rate(_) | Covariate(_) | Time => true,
            State(i) if i < n => false,
            Add(i, j)
            | Sub(i, j)
            | Mul(i, j)
            | Div(i, j)
            | Min(i, j)
            | Max(i, j)
            | PowLog(i, j) => free[i] && free[j],
            Square(i) | Exp(i) | Ln(i) => free[i],
            // Do not assume local Lipschitz continuity at a square-root
            // singularity in a state variable.
            Sqrt(i) if free[i] => true,
            _ => return None,
        };
        free.push(independent);
        let mut unit = vec![zero; n + 1];
        if independent {
            if !matches!(op, Constant(0.)) {
                unit[n] = k;
            }
            rows.push(Some(unit));
            continue;
        }
        let row = |i: usize| rows[i].as_deref();
        let pure = |i: usize| row(i).is_some_and(|r| r[n] == zero);
        let make = |ops: &mut Vec<Op>, i: usize, j: usize, divide: bool| -> Option<Vec<usize>> {
            if !free[j] && !pure(i) {
                return None;
            }
            Some(
                row(i)?
                    .iter()
                    .map(|&u| {
                        if u == zero {
                            zero
                        } else if divide {
                            push(ops, Div(u, j))
                        } else if u == one {
                            j
                        } else {
                            push(ops, Mul(u, j))
                        }
                    })
                    .collect(),
            )
        };
        let term = (|| {
            Some(match op {
                State(i) => {
                    unit[i] = one;
                    unit
                }
                Add(i, j) | Sub(i, j) => row(i)?
                    .iter()
                    .zip(row(j)?)
                    .map(|(&a, &b)| {
                        if b == zero {
                            a
                        } else if matches!(op, Sub(..)) {
                            push(&mut ops, Sub(a, b))
                        } else if a == zero {
                            b
                        } else {
                            push(&mut ops, Add(a, b))
                        }
                    })
                    .collect(),
                Mul(i, j) => {
                    let diagonal = |u| {
                        row(u).is_some_and(|r| {
                            let target = users[k].trailing_zeros() as usize;
                            users[k].is_power_of_two()
                                && r[target] != zero
                                && r.iter().enumerate().all(|(l, &v)| l == target || v == zero)
                        })
                    };
                    let (a, b) = if diagonal(j) && !diagonal(i) {
                        (j, i)
                    } else {
                        (i, j)
                    };
                    make(&mut ops, a, b, false).or_else(|| make(&mut ops, b, a, false))?
                }
                Div(i, j) => make(&mut ops, i, j, true)?,
                Square(i) => make(&mut ops, i, i, false)?,
                Max(i, j) => match (rhs.ops[i], rhs.ops[j]) {
                    (State(_), Constant(0.)) => row(i)?.to_vec(),
                    (Constant(0.), State(_)) => row(j)?.to_vec(),
                    _ => return None,
                },
                _ => return None,
            })
        })();
        rows.push(term);
    }
    let mut results = Vec::with_capacity(n * (n + 1));
    for &k in &rhs.results {
        results.extend_from_slice(rows[k].as_ref()?);
    }
    Some(Program { ops, results })
}
