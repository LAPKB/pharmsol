//! Affine propagation through a fixed ordered-integral program. The
//! intercept carries *all* nonlinear and temporal remainders. Slopes
//! are linear predictors, with no derivative claim on the whole box.
use super::{check_arithmetic, paths, Inst::*, OdeTrace, Result, Unresolved, DIM, I};

/// One normalized prediction in units of the reading's own assay SD.
/// offset + direction·(p-mid) encloses it on the traced domain.
pub struct AffineReadout {
    pub offset: I,
    pub direction: Vec<I>,
}
fn add(out: &mut [I], input: &[I], factor: I) {
    if factor == I::ZERO {
        return;
    }
    for (p, &x) in out.iter_mut().zip(input) {
        if x != I::ZERO {
            *p = *p + factor * x;
        }
    }
}
impl OdeTrace<'_> {
    /// Enclose the predictions for all observed and censored readings
    /// in assay units by affine forms at the coordinate
    /// midpoints. Time-varying input and transfer factors are allowed.
    pub fn affine(&self) -> Result<Vec<Vec<AffineReadout>>> {
        check_arithmetic()?;
        self.propagate()
            .ok_or_else(|| Unresolved("transfer affine enclosure".into()))
    }
    fn propagate(&self) -> Option<Vec<Vec<AffineReadout>>> {
        let d = self.cell.len();
        if d > 32 || self.values.len() > (1 << 22) / (d + 1) {
            return None;
        }
        let v = &self.values;
        let mut rows = vec![I::ZERO; v.len() * (d + 1)];
        let m = |i: usize| I::point(v[i].midpoint());
        let delta = |i: usize| v[i] - m(i);
        for (k, &op) in self.circuit.ops.iter().enumerate() {
            let (prior, after) = rows.split_at_mut(k * (d + 1));
            let out = &mut after[..=d];
            let line = |i: usize| &prior[i * (d + 1)..(i + 1) * (d + 1)];
            if v[k].lower() == v[k].upper() {
                continue;
            }
            let base = m(k);
            match op {
                Literal(..) => out[0] = delta(k),
                P(j) | Gain(j) => out[j + 1] = I::ONE,
                Add(i, j) | Sub(i, j) => {
                    let f = if matches!(op, Add(..)) {
                        I::ONE
                    } else {
                        -I::ONE
                    };
                    out[0] = m(i) + f * m(j) - base;
                    add(out, line(i), I::ONE);
                    add(out, line(j), f);
                }
                Mul(i, j) => {
                    out[0] = m(i) * m(j) - base + delta(i) * delta(j);
                    add(out, line(i), m(j));
                    add(out, line(j), m(i));
                }
                Div(i, j) => {
                    let a = m(i) / m(j);
                    let e = delta(j) * (a * delta(j) - delta(i)) / (m(j) * v[j]);
                    out[0] = a - base + e;
                    add(out, line(i), m(j).reciprocal());
                    add(out, line(j), -a / m(j));
                }
                Blend(t, i, j) => {
                    out[0] = (I::ONE - m(t)) * m(i) + m(t) * m(j) - base
                        + delta(t) * (delta(j) - delta(i));
                    add(out, line(i), I::ONE - m(t));
                    add(out, line(j), m(t));
                    add(out, line(t), m(j) - m(i));
                }
                Mixed(f, x, j) => {
                    let (l, h) = self.cell[j];
                    let u = I::point(l.midpoint(h));
                    out[0] =
                        m(f) + m(x) * (u - m(f)) - base + delta(x) * (I::new(l, h) - u - delta(f));
                    add(out, line(f), I::ONE - m(x));
                    add(out, line(x), u - m(f));
                    out[j + 1] = out[j + 1] + m(x);
                }
                Square(i) => {
                    out[0] = m(i).square() - base + delta(i).square();
                    add(out, line(i), I::point(2.) * m(i));
                }
                Ln(i) | Exp(i) | Sqrt(i) => {
                    let x = m(i);
                    let (at, slope, second) = match op {
                        Exp(_) => {
                            let a = x.fast_exp();
                            (a, a, v[k])
                        }
                        Ln(_) => (x.ln(), x.reciprocal(), -v[i].reciprocal().square()),
                        Sqrt(_) => {
                            let a = x.sqrt();
                            (a, I::point(0.5) / a, I::point(-0.25) / (v[i] * v[k]))
                        }
                        _ => unreachable!(),
                    };
                    out[0] = at - base + I::point(0.5) * second * delta(i).square();
                    add(out, line(i), slope);
                }
                Moment(items, n) => {
                    // A pointwise Taylor expansion in the exponent:
                    // 0 <= exp(D)-1-D <= exp(r)-1-r whenever |D|<=r.
                    // Choose each center <= exact midpoint so the
                    // upper endpoint gives the common worst deviation.
                    let mut z = [I::ZERO; DIM + 2];
                    for (t, &i) in items[..n].iter().enumerate() {
                        if v[i].lower() == v[i].upper() {
                            z[t] = v[i];
                            continue;
                        }
                        let half = I::point(0.5);
                        let low = half * I::point(v[i].lower()) + half * I::point(v[i].upper());
                        if !low.is_valid() {
                            return None;
                        }
                        z[t] = I::point(low.lower().max(v[i].lower()));
                    }
                    let center = paths::circuit_moment(&z[..n])?;
                    let mut tail = I::point(v[k].upper()) - center;
                    out[0] = center - base;
                    for (t, &i) in items[..n].iter().enumerate() {
                        if v[i].lower() == v[i].upper() {
                            continue;
                        }
                        z[n] = z[t];
                        let g = paths::circuit_moment(&z[..=n])?;
                        add(out, line(i), g);
                        out[0] = out[0] + g * (m(i) - z[t]);
                        tail = tail - g * (I::point(v[i].upper()) - z[t]);
                    }
                    if !tail.is_valid() || tail.upper() < 0. {
                        return None;
                    }
                    out[0] = out[0] + I::new(0., tail.upper());
                }
            }
            if out.iter().any(|a| !a.is_valid()) || out[0].magnitude() >= delta(k).magnitude() {
                // Keep the entire previously validated range.
                out.fill(I::ZERO);
                out[0] = delta(k);
            }
            if !out[0].is_valid() {
                return None;
            }
        }
        let mut result = Vec::new();
        for pat in &self.circuit.rows {
            let mut r = vec![];
            for &(i, band) in pat {
                let b = &rows[i * (d + 1)..(i + 1) * (d + 1)];
                let offset = (m(i) + b[0]) * band.inv_sd;
                let direction = b[1..].iter().map(|&x| x * band.inv_sd).collect::<Vec<_>>();
                if !offset.is_valid() || direction.iter().any(|a| !a.is_valid()) {
                    return None;
                }
                r.push(AffineReadout { offset, direction });
            }
            result.push(r);
        }
        Some(result)
    }
}
