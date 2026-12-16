//! Evaluate smooth static instructions with both an anchored jet and
//! the natural interval range. Intersect these two independent bounds
//! for each intermediate, including the actual quotient denominator.
use super::super::super::super::algebra::{Algebra, Core, Term};
use super::super::super::Program;
use super::{Equation, Input, Op, Segment, Vector, I, J};

pub(super) fn chart(
    seg: &Segment<'_>,
    program: &Program,
    x: &[J],
    time: I,
    ranges: &[I],
) -> Option<Vec<(J, I)>> {
    use Op::*;
    let a = Algebra {
        v: seg.v,
        delta: &[],
    };
    let mut v = Vec::<Term>::with_capacity(program.ops.len());
    for &op in &program.ops {
        let at = |j: usize| v[j].core.clone();
        let product = |i: usize, j: usize| {
            let mut r = Core::constant(I::ZERO);
            r.product(I::ONE, &v[i], &v[j]);
            r
        };
        let (row, range) = match op {
            Constant(c) => (Core::constant(I::point(c)), None),
            Parameter(j) => (Core::from(seg.params.get(j)?.clone()), None),
            Rate(j) => (Core::constant(*seg.at.rates.get(j)?), None),
            Covariate(j) => {
                let &(c, b) = seg.at.covariates.get(j)?;
                (Core::constant(c + b * time), None)
            }
            Time => (Core::constant(time), None),
            State(j) => (Core::from(x.get(j)?.clone()), ranges.get(j).copied()),
            Add(i, j) | Sub(i, j) => {
                let sign = if matches!(op, Add(..)) {
                    I::ONE
                } else {
                    -I::ONE
                };
                let mut y = at(i);
                y.axpy(sign, &v[j].core);
                (y, Some(v[i].range() + sign * v[j].range()))
            }
            Square(i) => (product(i, i), Some(v[i].range().square())),
            Mul(i, j) => (product(i, j), Some(v[i].range() * v[j].range())),
            Div(i, j) => (a.quotient(at(i), &v[j])?, Some(v[i].range() / v[j].range())),
            _ => {
                let (u, i) = super::super::function(op)?;
                (a.unary(u, &v[i])?, Some(u.value(v[i].range())))
            }
        };
        let mut y = a.finish(row)?;
        if let Some(r) = range {
            y.constrain(r)?;
        }
        v.push(y);
    }
    Some(
        program
            .results
            .iter()
            .map(|&j| (v[j].full().clone(), v[j].range()))
            .collect(),
    )
}

impl Equation<'_> {
    fn values(&self, time: I, x: &Vector<I>) -> Option<Vector<I>> {
        use Input::*;
        let mut v = Vec::<I>::with_capacity(self.tape.len());
        for &op in &self.tape {
            let value = match op {
                Fixed(r) => r,
                X(i) => x[i],
                Clock(a, b) => a + b * time,
                Add(i, j) => v[i] + v[j],
                Sub(i, j) => v[i] - v[j],
                Mul(i, j) if i == j => v[i].square(),
                Mul(i, j) => v[i] * v[j],
                Div(i, j) => v[i] / v[j],
                Smooth(f, i) => f.value(v[i]),
            };
            if !value.is_valid() {
                return None;
            }
            v.push(value);
        }
        let mut y = [I::ZERO; super::N];
        for (u, &k) in y.iter_mut().zip(self.outputs) {
            *u = v[k];
        }
        Some(y)
    }

    pub(super) fn inward(
        &self,
        time: I,
        raw: &Vector<I>,
        known: &[bool],
    ) -> Option<(Vector<I>, Vec<bool>)> {
        let n = self.outputs.len();
        let mut good = known.to_vec();
        if good.len() != n {
            return None;
        }
        loop {
            let mut region = *raw;
            for i in 0..n {
                if good[i] {
                    region[i] = I::new(raw[i].lower().max(0.), raw[i].upper());
                    if !region[i].is_valid() {
                        return None;
                    }
                }
            }
            let mut changed = false;
            for i in 0..n {
                if !good[i] || raw[i].lower() > 0. {
                    continue;
                }
                let mut face = region;
                face[i] = I::ZERO;
                if !self.values(time, &face).is_some_and(|v| v[i].lower() >= 0.) {
                    good[i] = false;
                    changed = true;
                }
            }
            if !changed {
                return Some((region, good));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalidated_face_is_removed_before_certifying_the_others() {
        // x'=y, y'=-1. At first x looks inward only because the
        // restriction on y is still present. Neither sign survives.
        let raw = [I::new(-1., 1.); super::super::N];
        for slope in [-1., 1.] {
            let eq = Equation {
                tape: vec![Input::X(1), Input::Fixed(I::point(slope))],
                outputs: &[0, 1],
            };
            let (tube, signs) = eq.inward(I::ONE, &raw, &[true, true]).unwrap();
            assert_eq!(signs, vec![slope > 0.; 2]);
            assert_eq!(tube[0].lower(), if slope > 0. { 0. } else { -1. });
        }
    }
}
