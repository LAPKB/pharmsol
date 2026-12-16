//! Row scaling of a Metzler comparison matrix. The proposed scale is
//! untrusted. Only the outward reconstruction and growth proof matter.
use super::{exponential, Bound, Matrix, Vector, I, N, ZERO};

// Try to find v>0 with Qv < target*v. A stable Metzler matrix has a
// positive resolvent above its spectral abscissa. Use the actual error
// inputs as the right hand side, so a change of state units changes v
// in the same proportion. Row-normalize before elimination.
fn propose(n: usize, q: &Matrix<I>, source: &Vector<f64>, target: f64) -> Option<Vector<f64>> {
    let mut a = [[0.; N]; N];
    let mut v = *source;
    for i in 0..n {
        let d = target - q[i][i].upper();
        if !(d > 0. && d.is_finite()) {
            return None;
        }
        for j in 0..n {
            a[i][j] = if i == j { 1. } else { -q[i][j].upper() / d };
        }
        v[i] /= d;
    }
    for k in 0..n {
        let d = a[k][k];
        if !(d > 0. && d.is_finite()) {
            return None;
        }
        let pivot = a[k];
        for i in k + 1..n {
            let m = -a[i][k] / d;
            for (dst, &entry) in a[i][k + 1..n].iter_mut().zip(&pivot[k + 1..n]) {
                *dst += m * entry;
            }
            v[i] += m * v[k];
        }
    }
    let mut lo = f64::INFINITY;
    let mut hi = 0_f64;
    for i in (0..n).rev() {
        for j in i + 1..n {
            v[i] -= a[i][j] * v[j];
        }
        v[i] /= a[i][i];
        if !(v[i] > 0. && v[i].is_finite()) {
            return None;
        }
        lo = lo.min(v[i]);
        hi = hi.max(v[i]);
    }
    // Center the exponents. The final binary64 weights only need to
    // be finite and strictly positive.
    let scale = lo.sqrt() * hi.sqrt();
    for x in &mut v[..n] {
        *x /= scale;
        if !(*x > 0. && x.is_finite()) {
            return None;
        }
    }
    Some(v)
}

fn attempt(
    n: usize,
    q: &Matrix<I>,
    initial: &Vector<I>,
    defect: &Vector<I>,
    v: Vector<f64>,
) -> Option<Bound> {
    let d = v.map(I::point);
    let mut scaled = ZERO;
    let mut e = [I::ZERO; N];
    let mut b = [I::ZERO; N];
    let mut norm = 0_f64;
    for i in 0..n {
        e[i] = initial[i] / d[i];
        b[i] = defect[i] / d[i];
        if !e[i].is_valid() || !b[i].is_valid() {
            return None;
        }
        norm = norm.max(e[i].upper());
        scaled[i][i] = q[i][i];
        for j in 0..n {
            if i == j || q[i][j] == I::ZERO {
                continue;
            }
            let x = (d[j] / d[i]) * q[i][j];
            if !x.is_valid() {
                return None;
            }
            // Round the off-diagonal entries up. The exponential
            // is entrywise monotone between Metzler generators.
            scaled[j][i] = I::point(x.upper());
        }
    }
    // A majorant of (D^-1 Q D)^T. The column cap of its exponential
    // bounds the row sums of the scaled error propagator for all times.
    let (p, r, growth) = exponential(n, scaled)?;
    let mut out = Bound {
        tube: [0.; N],
        end: [0.; N],
        local: [0.; N],
    };
    let mut integral = [I::ZERO; N];
    for i in 0..n {
        let mut local = I::ZERO;
        let mut end = I::ZERO;
        for j in 0..n {
            integral[i] = integral[i] + r[j][i] * e[j];
            local = local + r[j][i] * b[j];
            end = end + p[j][i] * e[j];
        }
        integral[i] = integral[i] * d[i];
        let tube = (I::point(growth) * I::point(norm) + local) * d[i];
        let final_error = (end + local) * d[i];
        let increase = local * d[i];
        if !(tube.is_valid() && final_error.is_valid() && increase.is_valid()) {
            return None;
        }
        out.tube[i] = tube.upper();
        out.end[i] = final_error.upper();
        out.local[i] = increase.upper();
    }
    super::tighten(n, q, initial, &integral, &mut out);
    Some(out)
}

pub(super) fn prefer(n: usize, initial: &Vector<I>, defect: &Vector<I>) -> bool {
    let mut lo = f64::INFINITY;
    let mut hi = 0_f64;
    for i in 0..n {
        let x = initial[i].upper().max(defect[i].upper());
        lo = lo.min(x);
        hi = hi.max(x);
    }
    hi > 65536. * lo
}

pub(super) fn transport(
    n: usize,
    q: &Matrix<I>,
    initial: &Vector<I>,
    defect: &Vector<I>,
) -> Option<Bound> {
    if n < 2 {
        return None;
    }
    let mut source = [0.; N];
    let mut lo = f64::INFINITY;
    for i in 0..n {
        source[i] = initial[i].upper().max(defect[i].upper());
        if source[i] > 0. {
            lo = lo.min(source[i]);
        }
    }
    // A channel can receive error through a transfer while its own
    // initial and defect inputs are both exactly zero. Try the genuine
    // right hand side first. Its resolvent is positive on the subgraph
    // reachable from the nonzero sources. A numerical underflow may
    // still require a strictly positive trial right hand side.
    let solve = |s: &Vector<f64>| {
        [1., 3.75].into_iter().find_map(|target| {
            propose(n, q, s, target).and_then(|v| attempt(n, q, initial, defect, v))
        })
    };
    let answer = solve(&source);
    if answer.is_some() || !source[..n].contains(&0.) || !lo.is_finite() {
        return answer;
    }
    for x in &mut source[..n] {
        if *x == 0. {
            *x = lo;
        }
    }
    solve(&source)
}
