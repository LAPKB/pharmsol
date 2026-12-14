//! Time-ordered transfer matrices for a varying affine system.
//! On a normalized smooth piece z in [-1,1], represent its augmented
//! generator by M_0 + ... + z^N [M_N]. The last term covers every
//! Taylor remainder, even when the coefficients do not commute.
//!
//! The series for P(a+d,a) has T_0(a)=I and
//! T_{j+1}(a) = (T'_j(a) + T_j(a) M(a)) / (j+1).
//! Keep total degree <= N in (a,d) and use the time-ordered integral
//! expansion to majorize the discarded terms. The resulting single
//! polynomial transfer can be composed at adjacent times by translating
//! a. Thus a stiff step requires logarithmically many doublings.
//! This is an enclosure at a fixed support, never a derivative bound.
use super::{Inputs, Op, Program, Settings, I, J};

const DEG: usize = 13;
const MAX_STATES: usize = 4;
const MAX_WIDTH: usize = (MAX_STATES + 1) * (MAX_STATES + 1);
const NCOEF: usize = DEG + 1;
type Mat = [I; MAX_WIDTH];
const ZERO: Mat = [I::ZERO; MAX_WIDTH];

/// Only a dispatch hint. An extra possible edge costs work, a missed
/// edge simply selects the general time Taylor solver.
pub(super) fn candidate(field: &Program, n: usize) -> bool {
    if !(2..=MAX_STATES).contains(&n) || field.results.len() != n * (n + 1) {
        return false;
    }
    let mut adj = [0u32; MAX_STATES];
    for (i, row) in field.results.chunks_exact(n + 1).enumerate() {
        for (j, &k) in row[..n].iter().enumerate() {
            if i != j && !matches!(field.ops[k], Op::Constant(0.)) {
                adj[i] |= 1 << j;
            }
        }
    }
    // Two-state triangular systems can also have a stiff transit
    // driven by a changing covariate. An edge is enough to try this
    // enclosure before the general time Taylor solver.
    if n == 2 && adj[..n].iter().any(|&edges| edges != 0) {
        return true;
    }
    for k in 0..n {
        for i in 0..n {
            if adj[i] & (1 << k) != 0 {
                adj[i] |= adj[k];
            }
        }
    }
    (0..n).any(|i| adj[i] & (1 << i) != 0)
}
// A purely structural test. Zero factors are safe only after the
// original program has been checked across the entire slab by generator().
fn conserved(code: &Program, n: usize) -> Option<()> {
    if code.results.len() != n * (n + 1) {
        return None;
    }
    let ids = super::feedback::representatives(code);
    let literal = |i: usize| match code.ops[i] {
        Op::Constant(1.) => Some(1i32),
        Op::Constant(-1.) => Some(-1i32),
        _ => None,
    };
    let mut zero = Vec::<bool>::with_capacity(ids.len());
    for op in &code.ops {
        let v = match *op {
            Op::Constant(0.) => true,
            Op::Mul(a, b) => zero[a] || zero[b],
            Op::Div(a, _) | Op::Square(a) => zero[a],
            Op::Sub(a, b) => ids[a] == ids[b] || zero[a] && zero[b],
            Op::Add(a, b) => zero[a] && zero[b],
            _ => false,
        };
        zero.push(v);
    }
    let mut coef = vec![0_i32; ids.len()];
    for j in 0..=n {
        coef.fill(0);
        for &idx in code.results.iter().skip(j).step_by(n + 1) {
            let root = ids[idx];
            coef[root] = coef[root].checked_add(1)?;
        }
        for i in (0..coef.len()).rev() {
            let c = coef[i];
            if c == 0 || zero[i] {
                continue;
            }
            let mut add = |j: usize, m: i32| -> Option<()> {
                let j = ids[j];
                if j >= i {
                    return None;
                }
                coef[j] = coef[j].checked_add(c.checked_mul(m)?)?;
                Some(())
            };
            match code.ops[i] {
                Op::Add(a, b) => {
                    add(a, 1)?;
                    add(b, 1)?;
                }
                Op::Sub(a, b) => {
                    add(a, 1)?;
                    add(b, -1)?;
                }
                Op::Mul(a, b) if literal(a).is_some() => add(b, literal(a)?)?,
                Op::Mul(a, b) | Op::Div(a, b) if literal(b).is_some() => add(a, literal(b)?)?,
                _ => return None,
            }
        }
    }
    Some(())
}

fn norm(a: &Mat, n: usize) -> Option<f64> {
    let mut top = 0f64;
    for i in 0..n {
        let mut s = I::ZERO;
        for &v in &a[i * n..(i + 1) * n] {
            if !v.is_valid() {
                return None;
            }
            s = s + I::point(v.magnitude());
        }
        if !s.is_valid() {
            return None;
        }
        top = top.max(s.upper());
    }
    Some(top)
}
fn add_product(out: &mut Mat, a: &Mat, b: &Mat, n: usize) {
    for (row, to) in a[..n * n]
        .chunks_exact(n)
        .zip(out[..n * n].chunks_exact_mut(n))
    {
        for (&p, r) in row.iter().zip(b[..n * n].chunks_exact(n)) {
            if p == I::ZERO {
                continue;
            }
            for (v, &q) in to.iter_mut().zip(r) {
                if q != I::ZERO {
                    *v = *v + p * q;
                }
            }
        }
    }
}
/// Norm majorant exp(Σ_{j=1..N+1} λ_j w^j). For its coefficients e_r,
/// r e_r = Σ j λ_j e_{r-j}. Sum over r>N, charging the unknown tail
/// itself at most Σ j λ_j times. All quantities are nonnegative.
fn tail(size: &[f64; NCOEF], d: I) -> Option<f64> {
    let mut s = [I::ZERO; NCOEF];
    let mut sum = I::ZERO;
    for (j, &m) in size.iter().enumerate() {
        s[j] = I::point((j + 1) as f64) * d * I::point(m);
        sum = sum + s[j];
    }
    let margin = I::point(NCOEF as f64) - sum;
    if !margin.is_valid() || margin.lower() <= 0. {
        return None;
    }
    let mut e = [I::ZERO; NCOEF];
    e[0] = I::ONE;
    for j in 1..=DEG {
        let mut t = I::ZERO;
        for k in 1..=j {
            t = t + s[k - 1] * e[j - k];
        }
        e[j] = t / I::point(j as f64);
    }
    let mut acc = I::ZERO;
    let mut t = I::ZERO;
    for j in 0..=DEG {
        acc = acc + e[DEG - j];
        t = t + s[j] * acc;
    }
    let r = t / margin;
    r.is_valid().then_some(r.upper())
}

struct Polynomial {
    // Entries above degree are unused. The constant term also
    // carries the full remainder, which may depend on the start.
    a: Box<[Mat]>,
    degree: usize,
    n: usize,
}
fn storage() -> Box<[Mat]> {
    vec![ZERO; NCOEF].into_boxed_slice()
}
impl Polynomial {
    // Keep a term even when its center is exactly zero. Truncate
    // with an explicit symmetric interval on |a|<=1.
    fn trim(&mut self, threshold: f64) -> Option<()> {
        let n = self.n;
        if self.a[..=self.degree]
            .iter()
            .any(|a| a[..n * n].iter().any(|u| !u.is_valid()))
        {
            return None;
        }
        while self.degree > 0 {
            let last = &self.a[self.degree];
            if norm(last, n)? > threshold {
                break;
            }
            for i in 0..n * n {
                self.a[0][i] = self.a[0][i] + I::symmetric(self.a[self.degree][i].magnitude());
            }
            self.degree -= 1;
        }
        norm(&self.a[0], n)?;
        Some(())
    }
    fn small(field: &[Mat], size: &[f64; NCOEF], d: I, n: usize, active: usize) -> Option<Self> {
        let r = tail(size, d)?;
        // A failed accuracy heuristic asks for a shorter calendar panel.
        if r > 1e-10 {
            return None;
        }
        let mut p = Self {
            a: storage(),
            n,
            degree: DEG - 1,
        };
        for i in 0..n {
            p.a[0][i * n + i] = I::ONE;
        }
        let mut prev = storage();
        let mut next = storage();
        prev[0] = p.a[0];
        for j in 1..=DEG {
            let fac = d / I::point(j as f64);
            for l in 0..=DEG - j {
                let mut a = ZERO;
                let slope = I::point((l + 1) as f64);
                for (u, &w) in a[..n * n].iter_mut().zip(&prev[l + 1]) {
                    *u = slope * w;
                }
                for k in 0..=l {
                    if size[k] != 0. {
                        add_product(&mut a, &prev[l - k], &field[k], n);
                    }
                }
                for (i, v) in a[..n * n].iter_mut().enumerate() {
                    *v = *v * fac;
                    p.a[l][i] = p.a[l][i] + *v;
                }
                next[l] = a;
            }
            std::mem::swap(&mut prev, &mut next);
        }
        let count = active * n;
        for a in &mut p.a[0][..count] {
            *a = *a + I::symmetric(r);
        }
        p.trim(1e-22)?;
        Some(p)
    }
    fn at(&self, z: I) -> Option<Mat> {
        let mut out = self.a[self.degree];
        let count = self.n * self.n;
        for c in self.a[..self.degree].iter().rev() {
            for i in 0..count {
                out[i] = c[i] + z * out[i];
            }
        }
        norm(&out, self.n)?;
        Some(out)
    }
    /// T(a+δ,δ) T(a,δ). The shift is applied to the polynomial
    /// part only. Both remainders remain valid on the smaller domain.
    fn doubled(&self, d: I) -> Option<Self> {
        let (n, r) = (self.n, self.degree);
        let mut late = self.a[..=r].to_vec();
        for start in 0..r {
            for j in (start..r).rev() {
                let (dst, src) = late.split_at_mut(j + 1);
                for (a, &b) in dst[j][..n * n].iter_mut().zip(&src[0]) {
                    *a = *a + d * b;
                }
            }
        }
        let mut out = Self {
            a: storage(),
            degree: (r * 2).min(DEG),
            n,
        };
        for (i, a) in late.iter().enumerate() {
            for (j, b) in self.a[..=r].iter().enumerate() {
                if i + j <= DEG {
                    add_product(&mut out.a[i + j], a, b, n);
                } else {
                    let mut rest = ZERO;
                    add_product(&mut rest, a, b, n);
                    for (t, &e) in out.a[0][..n * n].iter_mut().zip(&rest) {
                        *t = *t + I::symmetric(e.magnitude());
                    }
                }
            }
        }
        out.trim(1e-21)?;
        Some(out)
    }
}

/// Construct an augmented generator on the normalized calendar panel.
/// The extra constant state β conditions a large infusion column.
/// Its scale is arbitrary and positive, and is undone in the action.
fn generator(
    code: &Program,
    params: &[J],
    at: &Settings,
    n: usize,
    from: I,
    h: I,
    mass: bool,
) -> Option<(Box<[Mat]>, usize, I)> {
    if !from.is_valid() || !h.is_valid() || h.lower() <= 0. || code.results.len() != n * (n + 1) {
        return None;
    }
    let d = J::constant(h * I::point(0.5));
    let center = J::constant(from + d.value);
    let whole = J::constant(from + I::new(0., h.upper()));
    if !center.value.is_valid() || !whole.value.is_valid() {
        return None;
    }
    let sheet = |time: &J, order: usize| {
        Inputs {
            params,
            at,
            time,
            h: &d,
            nonnegative: &[],
        }
        .fixed_field(code, order)
    };
    let wide = sheet(&whole, DEG)?;
    let local = sheet(&center, DEG - 1)?;
    let mut beta = 0f64;
    for row in wide.chunks_exact(n + 1) {
        beta = beta.max(row[n][0].magnitude());
    }
    let dim = n + usize::from(beta > 0.);
    let scale = if mass {
        wide.chunks_exact(n + 1)
            .flat_map(|row| &row[..n])
            .map(|column| column[0].magnitude())
            .fold(1_f64, f64::max)
    } else {
        1.
    };
    let beta = I::point((beta / scale).max(1.));
    let mut field = storage();
    for i in 0..n {
        for j in 0..dim {
            let k = i * (n + 1) + j;
            for (p, s) in field.iter_mut().enumerate() {
                let a = if p == DEG { wide[k][p] } else { local[k][p] };
                s[i * dim + j] = if j == n { a / beta } else { a };
            }
        }
        // A zero of the forcing at one time is insufficient.
        if dim == n && wide[i * (n + 1) + n][0] != I::ZERO {
            return None;
        }
    }
    Some((field, dim, beta))
}

struct Transfer {
    p: Mat,
    n: usize,
    beta: I,
}
impl Transfer {
    fn build(
        code: &Program,
        params: &[J],
        at: &Settings,
        n: usize,
        from: I,
        h: I,
        mass: bool,
    ) -> Option<Self> {
        let (mut field, m, beta) = generator(code, params, at, n, from, h, mass)?;
        let active = n - usize::from(mass);
        // z=(x_1,...,x_{n−1},sum_i x_i). Its mass row is
        // structurally zero. Preserve that row through every doubling.
        if mass {
            for coeff in field.iter_mut() {
                for i in 0..active {
                    let pivot = coeff[i * m + active];
                    for j in 0..active {
                        coeff[i * m + j] = coeff[i * m + j] - pivot;
                    }
                }
                coeff[active * m..active * m + m].fill(I::ZERO);
            }
        }
        let mut size = [0.; NCOEF];
        let mut total = I::ZERO;
        for (u, matrix) in size.iter_mut().zip(&field) {
            *u = norm(matrix, m)?;
            total = total + I::point(*u);
        }
        if !total.is_valid() {
            return None;
        }
        let mut d = 2.;
        let mut k = 0;
        while d * total.upper() > 0.18 {
            if k >= 40 {
                return None;
            }
            k += 1;
            d *= 0.5;
        }
        let mut poly = Polynomial::small(&field, &size, I::point(d), m, active)?;
        for _ in 1..k {
            poly = poly.doubled(I::point(d))?;
            d *= 2.;
        }
        let mut p = poly.at(-I::ONE)?;
        if k > 0 {
            // The final two solutions have initial times -1 and 0.
            // No enclosure at intermediate start times is needed.
            let mut product = ZERO;
            add_product(&mut product, &poly.a[0], &p, m);
            p = product;
            norm(&p, m)?;
        }
        Some(Self { p, n: m, beta })
    }
    fn apply(&self, x: &[I]) -> Option<Vec<I>> {
        let mut y = Vec::with_capacity(x.len());
        for row in self.p.chunks_exact(self.n).take(x.len()) {
            let mut a = I::ZERO;
            for (&b, &u) in row.iter().zip(x) {
                a = a + b * u;
            }
            if x.len() < self.n {
                a = a + self.beta * row[x.len()];
            }
            if !a.is_valid() {
                return None;
            }
            y.push(a);
        }
        Some(y)
    }
    // Express the identical transfer on physical coordinates.
    // R maps x to (x_1,...,x_{n−1},sum_i x_i). In R⁻¹TR the
    // right action adds column n to the first n−1 columns,
    // the left action subtracts rows 1:n−1 from row n.
    fn physical(&self, pivot: usize) -> Option<Self> {
        let mut p = self.p;
        let m = self.n;
        for i in 0..=pivot {
            let last = p[i * m + pivot];
            for j in 0..pivot {
                p[i * m + j] = p[i * m + j] + last;
            }
        }
        for i in 0..pivot {
            for j in 0..m {
                p[pivot * m + j] = p[pivot * m + j] - p[i * m + j];
            }
        }
        norm(&p, m)?;
        Some(Self {
            p,
            n: m,
            beta: self.beta,
        })
    }
    fn sharp(&self, tol: f64) -> bool {
        self.p[..self.n * self.n]
            .iter()
            .all(|&q| q.is_valid() && q.upper() - q.lower() <= tol * q.magnitude().max(1.))
    }
}
/// Subdivision is a numerical choice. A returned transfer is always
/// charged at its actual outward width. A failed trial alone cannot
/// certify anything or discard a physical parameter value.
#[allow(clippy::too_many_arguments)]
pub(super) fn step(
    code: &Program,
    params: &[J],
    at: &Settings,
    from: I,
    h: I,
    x: &[J],
    target: f64,
    limit: usize,
    attempts: &mut usize,
) -> Option<Vec<J>> {
    if !(2..=MAX_STATES).contains(&x.len())
        || limit == 0
        || x.iter()
            .any(|u| !u.gradient.is_empty() || !u.curvature.is_empty())
    {
        return None;
    }
    let mut z = x.iter().map(|u| u.value).collect::<Vec<_>>();
    let mass = conserved(code, x.len()).is_some();
    let pivot = x.len() - 1;
    // Successive independent changes of coordinates can otherwise
    // wrap the state interval exponentially in the number of samples.
    let mut physical = mass.then(|| z.clone());
    if mass {
        z[pivot] = z.iter().copied().fold(I::ZERO, |a, b| a + b);
        if !z[pivot].is_valid() {
            return None;
        }
    }
    let mut stack = vec![(from, h, 0)];
    let stop = limit.min(attempts.saturating_add(511));
    while let Some((t, d, depth)) = stack.pop() {
        if *attempts >= stop {
            return None;
        }
        *attempts += 1;
        let f = Transfer::build(code, params, at, z.len(), t, d, mass);
        let tol = target.clamp(1e-11, 1e-8);
        if let Some(q) = f.filter(|q| q.sharp(tol) || depth >= 8 && q.sharp(1e-7)) {
            z = q.apply(&z)?;
            if let Some(y) = &mut physical {
                *y = q.physical(pivot)?.apply(y)?;
                for j in 0..pivot {
                    y[j] = super::intersect(z[j], y[j]);
                    if !y[j].is_valid() {
                        return None;
                    }
                    z[j] = y[j];
                }
                let last = y[..pivot].iter().copied().fold(z[pivot], |a, b| a - b);
                if !last.is_valid() {
                    return None;
                }
                y[pivot] = super::intersect(y[pivot], last);
                if !y[pivot].is_valid() {
                    return None;
                }
            }
        } else {
            if depth >= 8 {
                return None;
            }
            let delta = d * I::point(0.5);
            // Push later half first. The exact predecessor's output
            // is the initial interval of the following half.
            stack.push((t + delta, delta, depth + 1));
            stack.push((t, delta, depth + 1));
        }
    }
    Some(physical.unwrap_or(z).into_iter().map(J::constant).collect())
}

#[cfg(test)]
mod tests;
