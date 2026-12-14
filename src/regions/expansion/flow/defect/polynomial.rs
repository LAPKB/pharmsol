//! Directed Chebyshev algebra for the defect of a rational system.
//! Limit degree by declining the shortcut, never by dropping terms.
use super::{Equation, Input, Path, Vector, I, M, N};

mod analytic;
pub(super) mod parameters;

#[derive(Clone)]
struct Series(Vec<I>);
impl Series {
    fn new(x: I) -> Self {
        Self(vec![x])
    }
    fn scaled(&self, f: I) -> Self {
        Self(self.0.iter().map(|&x| x * f).collect())
    }
    fn add(&self, b: &Self, sub: bool) -> Self {
        let mut v = self.0.clone();
        v.resize(v.len().max(b.0.len()), I::ZERO);
        for (x, &y) in v.iter_mut().zip(&b.0) {
            *x = if sub { *x - y } else { *x + y };
        }
        Self(v)
    }
    fn times(&self, b: &Self) -> Option<Self> {
        if self.0.len() == 1 {
            return Some(b.scaled(self.0[0]));
        }
        if b.0.len() == 1 {
            return Some(self.scaled(b.0[0]));
        }
        let n = self.0.len() + b.0.len() - 1;
        if n > 8 * M + 1 {
            return None;
        }
        let mut v = vec![I::ZERO; n];
        // 2 T_i T_j = T_{i+j}+T_{|i-j|}.
        for (i, &x) in self.0.iter().enumerate() {
            for (j, &y) in b.0.iter().enumerate() {
                if i == 0 || j == 0 {
                    v[i + j] = v[i + j] + x * y;
                } else {
                    let z = I::point(0.5) * (x * y);
                    v[i + j] = v[i + j] + z;
                    v[i.abs_diff(j)] = v[i.abs_diff(j)] + z;
                }
            }
        }
        Some(Self(v))
    }
    fn range(&self) -> Option<I> {
        let mut sum = I::ZERO;
        for &x in &self.0[1..] {
            if !x.is_valid() {
                return None;
            }
            sum = sum + I::point(x.magnitude());
        }
        let range = self.0[0] + I::symmetric(sum.upper());
        range.is_valid().then_some(range)
    }
}

struct Fraction {
    num: Series,
    den: Series,
}
impl Fraction {
    fn new(p: Series) -> Self {
        Self {
            num: p,
            den: Series::new(I::ONE),
        }
    }
    fn add(&self, b: &Self, sub: bool) -> Option<Self> {
        Some(Self {
            num: self.num.times(&b.den)?.add(&b.num.times(&self.den)?, sub),
            den: self.den.times(&b.den)?,
        })
    }
    fn mul(&self, b: &Self, divide: bool) -> Option<Self> {
        let (num, den) = if divide {
            (&b.den, &b.num)
        } else {
            (&b.num, &b.den)
        };
        Some(Self {
            num: self.num.times(num)?,
            den: self.den.times(den)?,
        })
    }
}

pub(super) struct Residual {
    pub input: Vector<I>,
    pub range: Vector<I>,
    pub error: Vector<I>,
    pub end: Vector<I>,
    // Retain these only until verification of the same slab completes.
    // The directional channels borrow them without replaying the primal.
    fractions: Vec<Fraction>,
    derivative: Vec<Series>,
}

impl Residual {
    fn empty() -> Self {
        Self {
            input: [I::ZERO; N],
            range: [I::ZERO; N],
            error: [I::ZERO; N],
            end: [I::ZERO; N],
            fractions: Vec::new(),
            derivative: Vec::new(),
        }
    }
}

fn state(b: f64, c: &[f64; M]) -> (Series, Series, I, I) {
    // Pick an exact binary64 constant to preserve cancellations between
    // coupled states. Charge p(-1)-b to the incoming error.
    let mut p = vec![I::point(b)];
    let mut der = vec![I::ZERO; M];

    for (j, val) in (1..=M).zip(c) {
        let a = I::point(*val);
        p.push(a);
        if j % 2 == 1 {
            p[0] = p[0] + a;
        } else {
            p[0] = p[0] - a;
        }
        // T'_j = j U_{j-1}. In the first-kind basis all coefficients
        // of U_{j-1} with the right parity equal 2 except the constant.
        for k in (0..j).rev().step_by(2) {
            der[k] = der[k] + a * I::point(if k == 0 { j } else { 2 * j } as f64);
        }
    }
    let a0 = p[0].midpoint();
    p[0] = I::point(a0);
    let mut shift = I::point(a0) - I::point(b);
    let mut delta = I::ZERO;
    for (j, &z) in p.iter().enumerate().skip(1) {
        shift = if j % 2 == 1 { shift - z } else { shift + z };
        delta = delta + z;
    }
    (Series(p), Series(der), I::point(a0) + delta, shift)
}

impl Equation<'_> {
    pub(super) fn residual(&self, x: Vector<I>, t: I, h: I, coeff: &Path) -> Option<Residual> {
        use Input::*;
        let n = self.outputs.len();
        let mut result = Residual::empty();
        let mut states = Vec::with_capacity(n);
        let mut derivative = Vec::with_capacity(n);
        for i in 0..n {
            let (p, d, end, shift) = state(x[i].midpoint(), &coeff[i]);
            result.range[i] = p.range()?;
            result.input[i] = shift;
            result.end[i] = end;
            states.push(p);
            derivative.push(d);
        }
        let half = I::point(0.5) * h;
        let mut v = Vec::<Fraction>::with_capacity(self.tape.len());
        for &op in &self.tape {
            let term = match op {
                Fixed(a) => Fraction::new(Series::new(a)),
                Clock(a, b) => Fraction::new(Series(vec![a + b * (t + half), b * half])),
                X(i) => Fraction::new(states[i].clone()),
                Add(i, j) => v[i].add(&v[j], false)?,
                Sub(i, j) => v[i].add(&v[j], true)?,
                Mul(i, j) => v[i].mul(&v[j], false)?,
                Div(i, j) => v[i].mul(&v[j], true)?,
                Smooth(f, i) => Fraction::new(v[i].series()?.compose(f)?),
            };
            // Every original division is independently checked on the
            // tube in jacobian(), even when rational terms cancel.
            v.push(term);
        }
        for (i, &k) in self.outputs.iter().enumerate() {
            let y = &v[k];
            let diff = derivative[i].times(&y.den)?.add(&y.num.scaled(half), true);
            // Change from u in [-1,1] to normalized time in [0,1].
            let d = I::point(2.) * (diff.range()? / y.den.range()?);
            if !d.is_valid() || !result.end[i].is_valid() {
                return None;
            }
            result.error[i] = I::point(d.magnitude());
        }
        result.fractions = v;
        result.derivative = derivative;
        Some(result)
    }
}
