//! Bound the error of linearizing on the collocation polynomial.
//! The derivative of the mathematical solution uses the true nominal
//! state. The residual uses the polynomial instead. Directly subtracting
//! evaluations loses the cancellation even as the defect tends to zero.
use super::{Column, Equation, Input, Vector, I, N};

#[derive(Clone, Copy)]
struct Change {
    a: I, // value on nominal polynomial
    b: I, // derivative with parameter and state directions
    u: I, // value change from replacing the nominal state
    v: I, // derivative change under the same replacement
}
impl Change {
    fn fixed(a: I, b: I) -> Self {
        Self {
            a,
            b,
            u: I::ZERO,
            v: I::ZERO,
        }
    }
    fn add(self, z: Self, subtract: bool) -> Self {
        let f = |x: I, y: I| if subtract { x - y } else { x + y };
        Self {
            a: f(self.a, z.a),
            b: f(self.b, z.b),
            u: f(self.u, z.u),
            v: f(self.v, z.v),
        }
    }
    fn product(self, z: Self) -> Self {
        Self {
            a: self.a * z.a,
            b: self.b * z.a + self.a * z.b,
            u: self.u * (z.a + z.u) + self.a * z.u,
            v: self.v * (z.a + z.u) + self.b * z.u + self.u * (z.b + z.v) + self.a * z.v,
        }
    }
    fn quotient(self, z: Self) -> Self {
        let a = self.a / z.a;
        let b = (self.b - a * z.b) / z.a;
        let u = (self.u - a * z.u) / (z.a + z.u);
        let v = (self.v - b * z.u - a * z.v - u * (z.b + z.v)) / (z.a + z.u);
        Self { a, b, u, v }
    }
    fn valid(self) -> bool {
        [self.a, self.b, self.u, self.v]
            .into_iter()
            .all(|z| z.is_valid())
    }
}
impl Equation<'_> {
    pub(super) fn changed(
        &self,
        t: I,
        base: Vector<I>,
        err: Vector<f64>,
        col: &Column,
        direction: Vector<I>,
    ) -> Option<Vector<I>> {
        use Input::*;
        let mut v = Vec::<Change>::with_capacity(self.tape.len());
        for (k, &op) in self.tape.iter().enumerate() {
            let z = match op {
                Fixed(a) => Change::fixed(a, col.fixed[k]),
                Clock(a, b) => Change::fixed(a + b * t, I::ZERO),
                X(i) => Change {
                    a: base[i],
                    b: direction[i],
                    u: I::symmetric(err[i]),
                    v: I::ZERO,
                },
                Add(i, j) => v[i].add(v[j], false),
                Sub(i, j) => v[i].add(v[j], true),
                Mul(i, j) => v[i].product(v[j]),
                Div(i, j) => v[i].quotient(v[j]),
                Smooth(f, i) => {
                    let g = v[i];
                    let a = f.value(g.a);
                    let base = f.first(g.a, a);
                    let w = g.a.hull(g.a + g.u);
                    let slope = f.first(w, f.value(w));
                    let curvature = I::point(2.) * f.half_second(w);
                    if !base.is_valid() || !slope.is_valid() || !curvature.is_valid() {
                        return None;
                    }
                    Change {
                        a,
                        b: base * g.b,
                        u: slope * g.u,
                        v: slope * g.v + curvature * g.u * g.b,
                    }
                }
            };
            if !z.valid() {
                return None;
            }
            v.push(z);
        }
        let mut result = [I::ZERO; N];
        for (r, &j) in result.iter_mut().zip(self.outputs) {
            *r = v[j].v;
        }
        Some(result)
    }
}
