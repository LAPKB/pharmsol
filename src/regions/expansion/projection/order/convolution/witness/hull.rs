//! Proposal only. Approximate the support of the trajectory envelope,
//! project the observations onto the convex hull of support locations,
//! and pass one candidate normal back to the directed check.
use super::{Witness, I};
const MAX: usize = 12;
const V: usize = MAX + 1;
type Row = [f64; MAX];
#[derive(Clone, Copy, Default)]
struct Choice {
    adj: f64,
    increment: f64,
    time: f64,
    q: f64,
    f: f64,
}
fn low(x: I, weight: f64) -> f64 {
    if weight >= 0. {
        x.lower()
    } else {
        x.upper()
    }
}
fn dot(a: &Row, b: &Row) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Witness<'_> {
    // Choose approximate endpoints giving the largest d·X. No
    // selected parameter or trajectory is assumed to be feasible.
    fn support(&self, d: &Row, buf: &mut [Choice]) -> Row {
        let r = self.grid.reference;
        let mut j = self.samples.len();
        let mut adj = 0.;
        let mut zcoef = 0.;
        let mut kmin = 0.;
        let mut kmax = 0.;
        for (i, p) in self.panels.iter().enumerate().rev() {
            while j > 0 && self.grid.ends[j - 1] == i + 1 {
                j -= 1;
                adj += d[j];
            }
            buf[i + 1].adj = adj;
            kmin += adj * low(p.dk, adj);
            kmax += adj * low(p.dk, -adj);
            let slope = adj * (1. - p.decay.midpoint()) * p.slope.midpoint();
            buf[i + 1].q = slope;
            zcoef += slope;
            adj *= p.decay.midpoint();
        }
        // A signed sum of log exposures is a sum of adjacent
        // increments. Approximate the support of their shared pole
        // terms, using midpoint values for the damping factors.
        let mut hcoef = 0.;
        let mut common = [0.; 9];
        for reverse in [false, true] {
            let mut prefix = 0.;
            let iter = if reverse {
                0..buf.len() - r - 1
            } else {
                0..r - 1
            };
            for q in iter {
                let i = if reverse { buf.len() - 1 - q } else { q + 2 };
                let p = &self.panels[i - 1];
                let w = buf[i].q;
                let candidate = |theta: f64| {
                    let a = if reverse {
                        prefix + w * theta
                    } else {
                        -prefix - w * (1. - theta)
                    };
                    let v = low(self.profile.translated[i], a);
                    (a * v, v, theta)
                };
                let a = candidate(p.mean_time.lower());
                let b = candidate(p.mean_time.upper());
                let (v, change, time) = if a.0 < b.0 { a } else { b };
                hcoef += v + w * low(p.bend, w);
                let a = if reverse {
                    prefix + w * time
                } else {
                    -prefix - w * (1. - time)
                };
                for (s, offset) in common.iter_mut().zip(&self.profile.offsets) {
                    *s += a * offset.coeff[i].midpoint();
                }
                buf[i].increment = change;
                buf[i].time = time;
                prefix += w;
            }
        }
        for (&s, pole) in common.iter().zip(&self.profile.offsets) {
            let offset = low(pole.delta, -s);
            hcoef -= offset * s;
            for (i, b) in buf.iter_mut().enumerate().skip(2) {
                b.increment -= offset * pole.coeff[i].midpoint();
            }
        }
        buf[r].f = 0.;
        for i in (2..=r).rev() {
            buf[i - 1].f = buf[i].f - buf[i].increment;
        }
        for i in r + 1..buf.len() {
            buf[i].f = buf[i - 1].f + buf[i].increment;
        }
        let [z, h, k] = self.range;
        let z = low(z, zcoef);
        let h = low(h, hcoef);
        let delta = if (k.lower() - k.midpoint()) * kmax < (k.upper() - k.midpoint()) * kmin {
            k.lower() - k.midpoint()
        } else {
            k.upper() - k.midpoint()
        };
        let mut next = 0.;
        for (i, p) in self.panels.iter().enumerate() {
            let w = buf[i + 1].adj;
            let f = buf[i].f + buf[i + 1].time * buf[i + 1].increment + low(p.bend, w);
            let q = low(p.intercept, w) + p.slope.midpoint() * (z + h * f);
            let c = p.decay.midpoint();
            next = c * next + (1. - c) * q + delta * low(p.dk, w * delta);
            buf[i + 1].q = next;
        }
        let mut v = [0.; MAX];
        for (i, &e) in self.grid.ends.iter().enumerate() {
            v[i] = 1. - buf[e].q;
        }
        let b = low(self.base, -dot(&v, d));
        for x in &mut v {
            *x *= b;
        }
        v
    }

    pub(super) fn hull(&self, first: &[f64]) -> Option<(f64, super::Margin)> {
        let n = self.samples.len();
        if !(3..=MAX).contains(&n) {
            return None;
        }
        let mut buf = vec![Choice::default(); self.panels.len() + 1];
        let mut sd = [0.; MAX];
        let mut y = [0.; MAX];
        let mut d = [0.; MAX];
        for (i, s) in self.samples.iter().enumerate() {
            sd[i] = s.variance.midpoint().sqrt();
            y[i] = s.y;
            d[i] = first[i];
        }
        let mut verts = [[0.; MAX]; V];
        let mut gram = [[0.; V]; V];
        let mut coeff = [0.; V];
        let mut used = 0;
        let mut best = 0.;
        let mut normal = d;
        let mut p = [0.; MAX];
        for _ in 0..15 {
            let mut v = self.support(&d, &mut buf);
            for j in 0..n {
                v[j] = (v[j] - y[j]) / sd[j];
            }
            if used > 0 {
                let m = dot(&p, &v);
                let norm = dot(&p, &p);
                let score = m.max(0.).powi(2) / norm;
                if score > best {
                    best = score;
                    normal = d;
                }
                if norm < 1e-14 || m >= 0.998 * norm || used >= V {
                    break;
                }
            }
            verts[used] = v;
            for j in 0..=used {
                gram[used][j] = dot(&verts[j], &v);
                gram[j][used] = gram[used][j];
            }
            coeff[used] = 0.;
            used += 1;
            // Wolfe's minimum norm iteration on a small active simplex.
            // A singular or ill-conditioned step only discards a proposal.
            for _ in 0..V {
                let Some(a) = affine(&gram, used) else {
                    break;
                };
                let mut step = 1.;
                let mut drop = None;
                for i in 0..used {
                    if a[i] < -1e-10 {
                        let t = coeff[i] / (coeff[i] - a[i]);
                        if t < step {
                            step = t;
                            drop = Some(i);
                        }
                    }
                }
                for i in 0..used {
                    coeff[i] += step * (a[i] - coeff[i]);
                }
                let Some(i) = drop else {
                    break;
                };
                used -= 1;
                verts.swap(i, used);
                coeff.swap(i, used);
                gram.swap(i, used);
                for row in &mut gram {
                    row.swap(i, used);
                }
            }
            p = [0.; MAX];
            for i in 0..used {
                for j in 0..n {
                    p[j] += coeff[i] * verts[i][j];
                }
            }
            for i in 0..n {
                d[i] = -p[i] / sd[i];
            }
        }
        if best > 0. {
            Some(self.verify(&normal[..n]))
        } else {
            None
        }
    }
}
// Closest point to zero in the affine hull of the candidate residuals.
// Solve the small normal equations on v_i-v_0. Only proposals depend
// on this Cholesky solve, including the stopping and drop decisions.
fn affine(g: &[[f64; V]; V], m: usize) -> Option<[f64; V]> {
    let mut a = [0.; V];
    a[0] = 1.;
    if m == 1 {
        return Some(a);
    }
    let mut l = [[0.; V]; V];
    for i in 1..m {
        let mut rhs = g[0][0] - g[i][0];
        for j in 1..=i {
            let mut v = g[i][j] - g[i][0] - g[j][0] + g[0][0];
            for (&x, &y) in l[i][1..j].iter().zip(&l[j][1..j]) {
                v -= x * y;
            }
            if i == j {
                if v <= 1e-14 {
                    return None;
                }
                l[i][j] = v.sqrt();
            } else {
                l[i][j] = v / l[j][j];
                rhs -= l[i][j] * a[j];
            }
        }
        a[i] = rhs / l[i][i];
    }
    for i in (1..m).rev() {
        for j in i + 1..m {
            a[i] -= l[j][i] * a[j];
        }
        a[i] /= l[i][i];
        a[0] -= a[i];
    }
    Some(a)
}
