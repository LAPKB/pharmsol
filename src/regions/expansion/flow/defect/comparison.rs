//! Bound absolute component errors. The comparison generator is Metzler.
//! Its off-diagonal entries bound |h J_ij|. Its diagonal keeps the sign
//! of h J_ii. This avoids exponentiating a fast, dissipative loss as gain.
use super::{Equation, Input, Matrix, Vector, I, N};

mod homogeneous;
use homogeneous::{intersect, Power};

#[derive(Clone, Copy)]
struct Row {
    value: I,
    derivative: Vector<I>,
    // If present, value = origin + derivative . state. Constants and
    // coefficients may still depend on time and uncertain fixed inputs.
    origin: Option<I>,
    power: Vector<Option<Power>>,
}
impl Row {
    fn constant(x: I) -> Self {
        Self {
            value: x,
            derivative: [I::ZERO; N],
            origin: Some(x),
            power: [Power::constant(x); N],
        }
    }
    fn fixed(&self) -> bool {
        self.origin.is_some() && self.derivative == [I::ZERO; N]
    }
    fn plus(self, b: Self, subtract: bool) -> Self {
        let merge = |x: I, y: I| if subtract { x - y } else { x + y };
        Self {
            value: merge(self.value, b.value),
            derivative: std::array::from_fn(|i| merge(self.derivative[i], b.derivative[i])),
            power: std::array::from_fn(|i| self.power[i]?.add(b.power[i]?, subtract)),
            origin: self.origin.zip(b.origin).map(|(x, y)| merge(x, y)),
        }
    }
    fn product(self, b: Self, square: bool) -> Self {
        Self {
            value: if square {
                self.value.square()
            } else {
                self.value * b.value
            },
            derivative: std::array::from_fn(|i| {
                self.derivative[i] * b.value + self.value * b.derivative[i]
            }),
            power: std::array::from_fn(|i| self.power[i]?.product(b.power[i]?, square)),
            origin: if self.fixed() || b.fixed() {
                self.origin.zip(b.origin).map(|(x, y)| x * y)
            } else {
                None
            },
        }
    }
    fn quotient(self, b: Self, x: &Vector<I>) -> Self {
        // For affine numerators and denominators the self term cancels
        // exactly in the derivative numerator. Keep this dependence.
        let denominator = b.value.square();
        let value = self.value / b.value;
        let derivative = std::array::from_fn(|i| {
            let u = self.derivative[i];
            let v = b.derivative[i];
            if v == I::ZERO {
                return u / b.value;
            }
            let basic = if let Some((a0, b0)) = self.origin.zip(b.origin) {
                let mut top = u * b0 - v * a0;
                for (j, &z) in x.iter().enumerate() {
                    if j != i {
                        top = top + (u * b.derivative[j] - v * self.derivative[j]) * z;
                    }
                }
                top / denominator
            } else {
                (u * b.value - v * self.value) / denominator
            };
            let basic = intersect(basic, (u - value * v) / b.value);
            self.power[i].map_or(basic, |p| p.tighten(&b, x, i, u, basic))
        });
        Self {
            value,
            derivative,
            power: std::array::from_fn(|i| self.power[i]?.quotient(b.power[i]?)),
            origin: if b.fixed() {
                self.origin.map(|a| a / b.value)
            } else {
                None
            },
        }
    }
}

// State Jacobian and the optional enclosure of each selected row sum.
type JacobianSums = (Matrix<I>, Option<Vec<Vector<I>>>);

impl Equation<'_> {
    pub(super) fn jacobian(&self, t: I, x: &Vector<I>) -> Option<Matrix<I>> {
        self.jacobian_sum(t, x, None).map(|p| p.0)
    }
    pub(super) fn jacobian_sum(
        &self,
        t: I,
        x: &Vector<I>,
        sum: Option<&[Vec<(usize, i32)>]>,
    ) -> Option<JacobianSums> {
        use Input::*;
        let mut v = Vec::<Row>::with_capacity(self.tape.len());
        for &op in &self.tape {
            let r = match op {
                Fixed(y) => Row::constant(y),
                X(i) => {
                    let mut term = Row::constant(x[i]);
                    term.origin = Some(I::ZERO);
                    term.derivative[i] = I::ONE;
                    term.power[i] = Power::variable();
                    term
                }
                Clock(a, b) => Row::constant(a + b * t),
                Add(i, j) => v[i].plus(v[j], false),
                Sub(i, j) => v[i].plus(v[j], true),
                Mul(i, j) => v[i].product(v[j], i == j),
                Div(i, j) => v[i].quotient(v[j], x),
                Smooth(f, i) => {
                    let arg = v[i];
                    let value = f.value(arg.value);
                    let slope = f.first(arg.value, value);
                    if !slope.is_valid() {
                        return None;
                    }
                    if arg.fixed() {
                        Row::constant(value)
                    } else {
                        Row {
                            value,
                            derivative: arg.derivative.map(|x| slope * x),
                            origin: None,
                            power: [None; N],
                        }
                    }
                }
            };
            if !r.value.is_valid()
                || r.derivative.iter().any(|a| !a.is_valid())
                || r.origin.is_some_and(|a| !a.is_valid())
            {
                return None;
            }
            v.push(r);
        }
        let mut out = [[I::ZERO; N]; N];
        for (row, &i) in out.iter_mut().zip(self.outputs) {
            *row = v[i].derivative;
        }
        let sums = sum.and_then(|rows| {
            let n = self.outputs.len();
            let mut r = vec![[I::ZERO; N]; 1 << n];
            for s in 1..1 << n {
                for &(k, m) in &rows[s] {
                    for (dst, &term) in r[s][..n].iter_mut().zip(&v[k].derivative) {
                        *dst = *dst + term * I::point(f64::from(m));
                    }
                }
                for j in 0..n {
                    let u = (0..n)
                        .filter(|&i| s & (1 << i) != 0)
                        .fold(I::ZERO, |a, i| a + out[i][j]);
                    r[s][j] = intersect(r[s][j], u);
                    if !r[s][j].is_valid() {
                        return None;
                    }
                }
            }
            Some(r)
        });
        Some((out, sums))
    }
}

pub(super) struct Bound {
    pub end: Vector<f64>,
    pub tube: Vector<f64>,
    pub local: Vector<f64>,
}

mod basis;
mod weighted;
pub(super) use basis::Basis;

const ZERO: Matrix<I> = [[I::ZERO; N]; N];
fn identity(n: usize) -> Matrix<I> {
    let mut a = ZERO;
    for (i, row) in a.iter_mut().enumerate().take(n) {
        row[i] = I::ONE;
    }
    a
}
fn product(n: usize, a: &Matrix<I>, b: &Matrix<I>, mut offset: Matrix<I>) -> Matrix<I> {
    for (out, row) in offset.iter_mut().zip(a).take(n) {
        for (&scale, col) in row.iter().zip(b).take(n) {
            if scale == I::ZERO {
                continue;
            }
            for (dst, &v) in out.iter_mut().zip(col).take(n) {
                *dst = *dst + scale * v;
            }
        }
    }
    offset
}

fn scale(n: usize, a: &mut Matrix<I>, s: I) {
    for row in a.iter_mut().take(n) {
        for x in &mut row[..n] {
            *x = *x * s;
        }
    }
}

// On input each cell encloses, or bounds from above, an element of
// exp(uQ) or ∫_0^u exp(vQ) dv, 0 <= u <= 1. Both matrices are positive
// entrywise (zeros allowed). The column sum is at most the growth cap.
fn cap(n: usize, a: &mut Matrix<I>, growth: f64) -> Option<()> {
    for row in a.iter_mut().take(n) {
        for x in &mut row[..n] {
            if !x.is_valid() || x.upper() < 0. {
                return None;
            }
            *x = I::point(x.upper().min(growth));
        }
    }
    Some(())
}

fn exponential(n: usize, mut q: Matrix<I>) -> Option<(Matrix<I>, Matrix<I>, f64)> {
    let mut alpha = 0_f64;
    let mut norm = 0_f64;
    for j in 0..n {
        let mut col = I::ZERO;
        let mut abs = I::ZERO;
        for row in q.iter().take(n) {
            col = col + row[j];
            abs = abs + I::point(row[j].magnitude());
        }
        if !col.is_valid() || !abs.is_valid() {
            return None;
        }
        alpha = alpha.max(col.upper());
        norm = norm.max(abs.upper());
    }
    if alpha > 4. {
        return None;
    }
    let growth = if alpha == 0. {
        1.
    } else {
        I::point(alpha).exp().upper()
    };
    let mut s = 0;
    while norm > 0.125 {
        s += 1;
        if s > 60 {
            return None;
        }
        norm *= 0.5;
    }
    let h = I::point(f64::from_bits((1023 - s as u64) << 52));
    scale(n, &mut q, h);
    // phi(B) = sum B^k/(k+1)!. At ||B||_1 <= 1/8 the omitted
    // tail after k=12 is at most (1/8)^13 / 14! / (1 - 1/120).
    let eye = identity(n);
    let mut mean = eye;
    for j in (2..=13).rev() {
        scale(n, &mut mean, I::ONE / I::point(f64::from(j)));
        mean = product(n, &q, &mean, eye);
    }
    // A matrix function has exact zeros outside the transitive
    // support of I+|Q|. An absolute tail there would create transfers
    // between unrelated states and amplify changes of units.
    const _: () = assert!(N <= 8);
    let mut support = [0_u8; N];
    for i in 0..n {
        for (j, &entry) in q[i][..n].iter().enumerate() {
            if i == j || entry != I::ZERO {
                support[i] |= 1 << j;
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            if support[i] & (1 << k) != 0 {
                support[i] |= support[k];
            }
        }
    }
    for (i, row) in mean.iter_mut().enumerate().take(n) {
        for (j, x) in row[..n].iter_mut().enumerate() {
            if support[i] & (1 << j) != 0 {
                *x = *x + I::symmetric(f64::from_bits((1023 - 70) << 52));
            }
        }
    }
    let mut p = product(n, &q, &mean, eye);
    scale(n, &mut mean, h);
    cap(n, &mut p, growth)?;
    cap(n, &mut mean, growth)?;
    for _ in 0..s {
        mean = product(n, &p, &mean, mean);
        p = product(n, &p, &p, ZERO);
        cap(n, &mut p, growth)?;
        cap(n, &mut mean, growth)?;
    }
    Some((p, mean, growth))
}

pub(super) fn transport(
    n: usize,
    jac: &Matrix<I>,
    h: I,
    initial: &Vector<I>,
    defect: &Vector<I>,
) -> Option<Bound> {
    if !(1..=N).contains(&n) || !h.is_valid() || h.lower() <= 0. {
        return None;
    }
    if initial[..n]
        .iter()
        .chain(&defect[..n])
        .any(|x| !x.is_valid() || x.upper() < 0.)
    {
        return None;
    }
    let mut q = ZERO;
    for (i, row) in q.iter_mut().enumerate().take(n) {
        for (j, x) in row.iter_mut().enumerate().take(n) {
            let v = h * jac[i][j];
            if !v.is_valid() {
                return None;
            }
            *x = I::point(if i == j { v.upper() } else { v.magnitude() });
        }
    }
    if n > 1 && (0..n).any(|i| initial[i].upper() == 0. && defect[i].upper() == 0.) {
        // Only components reachable from a nonzero source can carry
        // error. The omitted subsystem has homogeneous initial data,
        // zero forcing, and no incoming edge from the retained states.
        // Its comparison trajectory is identically zero, even when it
        // has internal feedback. This never skips the domain check.
        let mut active = [false; N];
        for i in 0..n {
            active[i] = initial[i].upper() > 0. || defect[i].upper() > 0.;
        }
        for _ in 1..n {
            for i in 0..n {
                active[i] |= (0..n).any(|j| active[j] && q[i][j] != I::ZERO);
            }
        }
        let mut map = [0; N];
        let mut count = 0;
        for (i, &used) in active[..n].iter().enumerate() {
            if used {
                map[count] = i;
                count += 1;
            }
        }
        if count < n {
            let zero = [0.; N];
            let mut out = Bound {
                tube: zero,
                end: zero,
                local: zero,
            };
            if count > 0 {
                let mut a = ZERO;
                for i in 0..count {
                    for j in 0..count {
                        a[i][j] = q[map[i]][map[j]];
                    }
                }
                let b = propagate(count, a, &map.map(|i| initial[i]), &map.map(|i| defect[i]))?;
                for (i, &original) in map[..count].iter().enumerate() {
                    out.tube[original] = b.tube[i];
                    out.end[original] = b.end[i];
                    out.local[original] = b.local[i];
                }
            }
            return Some(out);
        }
    }
    propagate(n, q, initial, defect)
}

// For p(t) = exp(tQ) e, the integrated initial contribution is
// integral_0^1 p(t) dt = R e. Since p is nonnegative, p_i(t) is
// bounded above by e_i plus just its positive inflows over the slab.
// The forced contribution at t is bounded by the terminal R b.
// With a nonnegative diagonal the comparison component is monotone.
fn tighten(n: usize, q: &Matrix<I>, initial: &Vector<I>, integral: &Vector<I>, out: &mut Bound) {
    for i in 0..n {
        if q[i][i].upper() >= 0. {
            out.tube[i] = out.tube[i].min(out.end[i]);
        } else {
            let mut peak = initial[i] + I::point(out.local[i]);
            for j in 0..n {
                if j != i && q[i][j] != I::ZERO {
                    peak = peak + q[i][j] * integral[j];
                }
            }
            if peak.is_valid() {
                out.tube[i] = out.tube[i].min(peak.upper());
            }
        }
        out.end[i] = out.end[i].min(out.tube[i]);
    }
}

fn propagate(n: usize, q: Matrix<I>, initial: &Vector<I>, defect: &Vector<I>) -> Option<Bound> {
    // The absolute mean-series pad is 2^-70. If one input magnitude is
    // over 2^16 times another, that pad can cost a small channel close
    // to binary64 precision or worse on return to physical units.
    let prefer = weighted::prefer(n, initial, defect);
    if prefer {
        if let Some(b) = weighted::transport(n, &q, initial, defect) {
            return Some(b);
        }
    }
    let Some((p, r, growth)) = exponential(n, q) else {
        return if prefer {
            None
        } else {
            weighted::transport(n, &q, initial, defect)
        };
    };
    let norm = initial[..n].iter().copied().fold(I::ZERO, |a, b| a + b);
    let mut out = Bound {
        tube: [0.; N],
        local: [0.; N],
        end: [0.; N],
    };
    let act =
        |a: &Vector<I>, b: &Vector<I>| a[..n].iter().zip(b).fold(I::ZERO, |z, (&x, &y)| z + x * y);
    let mut integral = [I::ZERO; N];
    for i in 0..n {
        integral[i] = act(&r[i], initial);
        let increase = act(&r[i], defect);
        let all = I::point(growth) * norm + increase;
        let final_error = act(&p[i], initial) + increase;
        if !all.is_valid() || !final_error.is_valid() || !increase.is_valid() {
            return None;
        }
        out.local[i] = increase.upper();
        out.tube[i] = all.upper();
        out.end[i] = final_error.upper();
    }
    tighten(n, &q, initial, &integral, &mut out);
    Some(out)
}
