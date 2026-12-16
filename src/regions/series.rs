//! Normalized time coefficients (derivative divided by factorial). The
//! same recurrence is used at the left endpoint and on the entire tube.
use super::{
    affine::A,
    compiler::{Op, Program},
    Interval as I,
};

/// Smooth inputs between consecutive event boundaries. A covariate is
/// intercept + slope * time on the open segment, extended to its endpoints.
pub(super) struct Inputs<'a> {
    pub time: A,
    pub parameters: &'a [A],
    pub rates: &'a [I],
    pub covariates: &'a [(I, I)],
}

use pharmsol_dsl::{AnalyzedBinaryOp as Binary, MathFunction as Math};

type SeriesTable = Vec<Vec<A>>;

// Tests are evaluated on a whole interval. A static, undecided test may
// take either branch. During smooth integration we require one fixed
// branch on the enclosing tube and all Taylor coefficients beyond order
// zero vanish for the test itself.
pub(super) fn compare(op: Binary, x: I, y: I) -> Option<I> {
    if !x.is_valid() || !y.is_valid() {
        return None;
    }
    let same = x.lower() == x.upper() && x == y;
    let apart = x.upper() < y.lower() || y.upper() < x.lower();
    let (yes, no) = match op {
        Binary::Eq => (same, apart),
        Binary::NotEq => (apart, same),
        Binary::Lt => (x.upper() < y.lower(), x.lower() >= y.upper()),
        Binary::LtEq => (x.upper() <= y.lower(), x.lower() > y.upper()),
        Binary::Gt => (x.lower() > y.upper(), x.upper() <= y.lower()),
        Binary::GtEq => (x.lower() >= y.upper(), x.upper() < y.lower()),
        Binary::And => (x == I::ONE && y == I::ONE, x == I::ZERO || y == I::ZERO),
        Binary::Or => (x == I::ONE || y == I::ONE, x == I::ZERO && y == I::ZERO),
        _ => return None,
    };
    Some(if yes {
        I::ONE
    } else if no {
        I::ZERO
    } else {
        I::new(0., 1.)
    })
}

pub(super) fn integral(f: Math, r: I) -> Option<I> {
    if !r.is_valid() {
        return None;
    }
    let op = match f {
        Math::Ceil => f64::ceil,
        Math::Floor => f64::floor,
        Math::Round => f64::round,
        _ => return None,
    };
    Some(I::new(op(r.lower()), op(r.upper())))
}
fn integer(k: usize) -> I {
    I::point(k as f64)
}

impl Program {
    pub fn evaluate(&self, x: &[A], inputs: &Inputs<'_>) -> Option<Vec<A>> {
        let (_, v) = self.run(x, inputs, 0)?;
        Some(self.results.iter().map(|&j| v[j][0].clone()).collect())
    }

    pub fn flow(&self, x: &[A], inputs: &Inputs<'_>, degree: usize) -> Option<Vec<Vec<A>>> {
        debug_assert_eq!(x.len(), self.results.len());
        debug_assert!(degree > 0);
        Some(self.run(x, inputs, degree)?.0)
    }

    fn run(
        &self,
        initial: &[A],
        inputs: &Inputs<'_>,
        degree: usize,
    ) -> Option<(SeriesTable, SeriesTable)> {
        let mut x = initial.iter().map(|s| vec![s.clone()]).collect::<Vec<_>>();
        let mut v = (0..self.ops.len())
            .map(|_| Vec::<A>::with_capacity(degree.max(1)))
            .collect::<Vec<_>>();
        for k in 0..degree.max(1) {
            for (j, op) in self.ops.iter().copied().enumerate() {
                let term = match op {
                    Op::Time => match k {
                        0 => inputs.time.clone(),
                        1 => A::value(1.),
                        _ => A::zero(),
                    },
                    Op::Covariate(i) => {
                        let (a, b) = inputs.covariates[i];
                        match k {
                            0 => A::constant(a).add(&inputs.time.scale(b)),
                            1 => A::constant(b),
                            _ => A::zero(),
                        }
                    }
                    Op::Parameter(i) if k == 0 => inputs.parameters[i].clone(),
                    Op::Rate(i) if k == 0 => A::constant(inputs.rates[i]),
                    Op::Constant(c) if k == 0 => A::value(c),
                    Op::Parameter(_) | Op::Rate(_) | Op::Constant(_) => A::zero(),
                    Op::State(i) => x[i][k].clone(),
                    Op::Add(a, b) => v[a][k].add(&v[b][k]),
                    Op::Sub(a, b) => v[a][k].sub(&v[b][k]),
                    Op::Mul(a, b) => convolution(&v[a], &v[b], k),
                    Op::Min(a, b) | Op::Max(a, b) => {
                        let x = v[a][0].range();
                        let y = v[b][0].range();
                        if !x.is_valid() || !y.is_valid() {
                            return None;
                        }
                        let min = matches!(op, Op::Min(..));
                        if a == b || x.upper() < y.lower() {
                            v[if min { a } else { b }][k].clone()
                        } else if y.upper() < x.lower() {
                            v[if min { b } else { a }][k].clone()
                        } else if degree == 0 {
                            // Static maps can safely forget the dependence
                            // at a kink. On a time jet the entire tube must
                            // lie on one smooth branch.
                            let range = if min {
                                I::new(x.lower().min(y.lower()), x.upper().min(y.upper()))
                            } else {
                                I::new(x.lower().max(y.lower()), x.upper().max(y.upper()))
                            };
                            A::constant(range)
                        } else {
                            return None;
                        }
                    }
                    Op::Integral(f, a) => {
                        let range = integral(f, v[a][0].range())?;
                        if degree > 0 && range.lower() != range.upper() {
                            return None;
                        }
                        if k == 0 {
                            A::constant(range)
                        } else {
                            A::zero()
                        }
                    }
                    Op::Compare(op, a, b) => {
                        let decision = compare(op, v[a][0].range(), v[b][0].range())?;
                        if degree > 0 && decision.lower() != decision.upper() {
                            return None;
                        }
                        if k == 0 {
                            A::constant(decision)
                        } else {
                            A::zero()
                        }
                    }
                    Op::Select(test, yes, no) => {
                        let branch = v[test][0].range();
                        if branch == I::ONE {
                            v[yes][k].clone()
                        } else if branch == I::ZERO {
                            v[no][k].clone()
                        } else if degree == 0 && branch.is_valid() {
                            A::constant(v[yes][0].range().hull(v[no][0].range()))
                        } else {
                            return None;
                        }
                    }
                    // effect50 uses 1/(1+(e50/x)^h) when x is positive
                    // and zero drug effect otherwise. The safe placeholder
                    // is consumed only by HillFraction on nonpositive or
                    // straddling boxes. It never bounds the positive ratio.
                    Op::HillRatio(dose, scale) => {
                        let x = v[dose][0].range();
                        let ec = v[scale][0].range();
                        if !x.is_valid() || !ec.is_valid() || (x.upper() > 0. && ec.lower() <= 0.) {
                            return None;
                        }
                        if x.lower() > 0. {
                            let r = (1..=k).fold(v[scale][k].clone(), |r, h| {
                                r.sub(&v[dose][h].mul(&v[j][k - h]))
                            });
                            r.div(&v[dose][0])
                        } else if degree > 0 && x.upper() >= 0. {
                            return None;
                        } else if k == 0 {
                            A::value(1.)
                        } else {
                            A::zero()
                        }
                    }
                    Op::HillFraction(dose, fraction) => {
                        let x = v[dose][0].range();
                        if x.upper() <= 0. {
                            A::zero()
                        } else if x.lower() > 0. {
                            v[fraction][k].clone()
                        } else if degree == 0 {
                            A::constant(I::new(0., 1.))
                        } else {
                            return None;
                        }
                    }
                    Op::Sin(a, _) if k == 0 => v[a][0].sin(),
                    Op::Cos(a, _) if k == 0 => v[a][0].cos(),
                    Op::Sin(a, other) | Op::Cos(a, other) => {
                        let sum = (1..=k).fold(A::zero(), |r, h| {
                            r.add(&v[a][h].mul(&v[other][k - h]).scale(integer(h)))
                        });
                        let sign = if matches!(op, Op::Sin(..)) {
                            I::ONE
                        } else {
                            -I::ONE
                        };
                        sum.scale(sign / integer(k))
                    }
                    Op::Square(a) if k == 0 => v[a][0].square(),
                    Op::Square(a) => convolution(&v[a], &v[a], k),
                    // y*b = a
                    Op::Div(a, b) => {
                        let r =
                            (1..=k).fold(v[a][k].clone(), |r, h| r.sub(&v[b][h].mul(&v[j][k - h])));
                        r.div(&v[b][0])
                    }
                    Op::Exp(a) if k == 0 => v[a][0].exp(),
                    // y' = a' y
                    Op::Exp(a) => {
                        let sum = (1..=k).fold(A::zero(), |r, h| {
                            r.add(&v[a][h].mul(&v[j][k - h]).scale(integer(h)))
                        });
                        sum.scale(integer(k).reciprocal())
                    }
                    Op::Ln(a) | Op::PowLog(a, _) if k == 0 => v[a][0].ln(),
                    // y' a = a'
                    Op::Ln(a) | Op::PowLog(a, _) => {
                        let sum = (1..k).fold(v[a][k].scale(integer(k)), |r, h| {
                            r.sub(&v[j][h].mul(&v[a][k - h]).scale(integer(h)))
                        });
                        sum.div(&v[a][0].scale(integer(k)))
                    }
                    Op::Sqrt(a) if k == 0 => v[a][0].sqrt(),
                    // y^2 = a
                    Op::Sqrt(a) => {
                        let sum =
                            (1..k).fold(v[a][k].clone(), |r, h| r.sub(&v[j][h].mul(&v[j][k - h])));
                        sum.div(&v[j][0].scale(integer(2)))
                    }
                };
                if !term.valid() {
                    return None;
                }
                v[j].push(term);
            }
            if degree != 0 {
                for (series, &j) in x.iter_mut().zip(&self.results) {
                    let next = v[j][k].scale(integer(k + 1).reciprocal());
                    if !next.valid() {
                        return None;
                    }
                    series.push(next);
                }
            }
        }
        Some((x, v))
    }
}
fn convolution(x: &[A], y: &[A], k: usize) -> A {
    (0..=k).fold(A::zero(), |r, j| r.add(&x[j].mul(&y[k - j])))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transcendental_time_coefficients() {
        let env = Inputs {
            time: A::zero(),
            parameters: &[],
            rates: &[],
            covariates: &[],
        };
        // Integrate exp(t), log(1+t), sqrt(1+t), 1/(1+t) through t^4.
        let p = Program {
            ops: vec![
                Op::Time,
                Op::Constant(1.),
                Op::Add(0, 1),
                Op::Exp(0),
                Op::Ln(2),
                Op::Sqrt(2),
                Op::Div(1, 2),
            ],
            results: vec![3, 4, 5, 6],
        };
        let q = p.flow(&vec![A::zero(); 4], &env, 4).unwrap();
        let wanted = [
            [1., 0.5, 1. / 6., 1. / 24.],
            [0., 0.5, -1. / 6., 1. / 12.],
            [1., 0.25, -1. / 24., 1. / 64.],
            [1., -0.5, 1. / 3., -0.25],
        ];
        for (coeffs, expected) in q.iter().zip(wanted) {
            for (x, k) in coeffs[1..].iter().zip(expected) {
                assert!(x.range().contains(k));
            }
        }
    }
}
