//! A pair of response curves must obey A X <= b at one common site.
//! For any λ>=0 put z=Aᵀλ, L=λᵀ(Ay-b), P²=zᵀVz. Completing the square
//! gives C(y)>=L-P²/2+C(y-Vz) for the concatenated Gaussian residuals.
//! The last two shifted trajectories can be relaxed independently.
//! Multipliers need not be optimal, and the moved observations must
//! still be enclosed with their original assay errors.
use super::{hill, order, positive, Age, Invalid, Pair, RegionalModel, Result, Sample, Subject, I};

struct Cut {
    terms: Vec<(usize, I)>,
    rhs: I,
}

impl Cut {
    // At a matched positive age the bound for curve a is the
    // perspective of z -> s p z/(1-(1-p)z), z=X_b/B_b. At any
    // t in [0,1] its tangent, multiplied by D(t)^2, is
    // s p X_b - D(t)^2 X_a <= s p (1-p)t² B_b.
    fn inhibition(
        proof: hill::Proof,
        a: usize,
        b: usize,
        base: Option<usize>,
        t: f64,
    ) -> Option<Self> {
        let (p, scale, baseline) = proof.group_shape();
        let h = I::point(scale.lower()) * p;
        let c = I::ONE - p;
        let t = I::point(t.clamp(0., 1.));
        let d = I::ONE - c * t;
        let r = h * c * t.square();
        if !d.is_valid() || !h.is_valid() || !r.is_valid() {
            return None;
        }
        let mut terms = vec![(b, h), (a, -d.square())];
        let rhs = if let Some(idx) = base {
            terms.push((idx, -r));
            I::ZERO
        } else {
            r * baseline
        };
        rhs.is_valid().then_some(Self { terms, rhs })
    }

    fn from_pair(pair: &Pair<'_>, slot: usize, ia: usize, ib: usize, rows: &mut Vec<Self>) {
        let a = &pair.a.samples[slot];
        let b = &pair.b.samples[slot];
        let base = b
            .iter()
            .position(|v| v.age == Age::Baseline)
            .map(|i| ib + i);
        for (i, u) in a.iter().enumerate() {
            let Some((r, proof)) = pair.ratio(slot, u.age) else {
                continue;
            };
            for (j, v) in b.iter().enumerate() {
                if u.age != v.age {
                    continue;
                }
                let (x, y) = (ia + i, ib + j);
                rows.push(Self {
                    terms: vec![(x, I::ONE), (y, -I::point(r.upper()))],
                    rhs: I::ZERO,
                });
                rows.push(Self {
                    terms: vec![(x, -I::ONE), (y, I::point(r.lower()))],
                    rhs: I::ZERO,
                });
                if let Some(h) = proof {
                    let (_, _, baseline) = h.group_shape();
                    for t in [0.25, 0.5, 0.75, 1., v.y.midpoint() / baseline.midpoint()] {
                        if let Some(row) = Self::inhibition(h, x, y, base, t) {
                            rows.push(row);
                        }
                    }
                }
            }
        }
    }
}

// Coordinate ascent supplies trial multipliers. Several cuts, possibly
// sharing the same pre-pulse observation, are verified as one vector.
fn projection(s: &[Sample], rows: &[Cut]) -> Option<(I, Vec<I>)> {
    let mut x = s.iter().map(|r| r.y.midpoint()).collect::<Vec<_>>();
    let mut lambda = vec![0.; rows.len()];
    let norm = rows
        .iter()
        .map(|row| {
            row.terms
                .iter()
                .map(|&(i, c)| c.midpoint().powi(2) * s[i].variance.midpoint())
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    for _ in 0..48 {
        let mut largest = 0_f64;
        for ((row, l), &v) in rows.iter().zip(&mut lambda).zip(&norm) {
            if v <= 0. || !v.is_finite() {
                continue;
            }
            let delta = row
                .terms
                .iter()
                .map(|&(i, c)| c.midpoint() * x[i])
                .sum::<f64>()
                - row.rhs.midpoint();
            let next = (*l + delta / v).max(0.);
            let step = next - *l;
            if !step.is_finite() || step == 0. {
                continue;
            }
            *l = next;
            largest = largest.max(step.abs() * v.sqrt());
            for &(i, c) in &row.terms {
                x[i] -= step * c.midpoint() * s[i].variance.midpoint();
            }
        }
        if largest < 1e-10 {
            break;
        }
    }
    let mut shift = vec![I::ZERO; s.len()];
    let mut linear = I::ZERO;
    for (row, l) in rows.iter().zip(lambda) {
        if l == 0. {
            continue;
        }
        if !l.is_finite() || l < 0. {
            return None;
        }
        let l = I::point(l);
        linear = linear - l * row.rhs;
        for &(i, c) in &row.terms {
            shift[i] = shift[i] + l * c;
        }
    }
    for (v, z) in s.iter().zip(&shift) {
        linear = linear + v.y * *z;
    }
    (linear.is_valid() && linear.lower() > 0.).then_some((linear, shift))
}

struct Side {
    norm2: I,
    radius: I,
    midpoint_error2: I,
    table: Option<order::Linked>,
}

impl Side {
    fn new(
        subject: &Subject<'_>,
        slot: usize,
        z: &[I],
        splits: usize,
        ages: Option<[Age; 2]>,
    ) -> Option<Self> {
        let mut norm2 = I::ZERO;
        let mut delta = I::ZERO;
        let mut data = vec![];
        for (s, &v) in subject.samples[slot].iter().zip(z) {
            norm2 = norm2 + s.variance * v.square();
            let y = s.y - s.variance * v;
            if !y.is_valid() {
                return None;
            }
            let m = y.midpoint();
            delta = delta + (y - I::point(m)).square() / s.variance;
            data.push((s.time, m, s.variance));
        }
        if !norm2.is_valid() || norm2.lower() < 0. || !delta.is_valid() {
            return None;
        }
        let at = super::linked::indices(&subject.samples[slot], ages);
        let (gain, table) = subject
            .shifted_loss(slot, &data, splits, at, None)
            .unwrap_or((0., None));
        // Reverse triangle pays for replacing the exact shifted
        // observations by the binary64 points passed to the solver.
        let midpoint_error2 = I::new(0., delta.upper());
        let error = midpoint_error2.sqrt();
        let r = (I::point(2.) * I::point(gain)).sqrt() - error;
        let radius = if r.is_valid() {
            I::point(r.lower().max(0.))
        } else {
            I::ZERO
        };
        Some(Self {
            norm2,
            radius,
            midpoint_error2,
            table,
        })
    }

    // For weight w and multiplier θλ the shifted data are
    // y-(θ/w)Vz. The radius at y-Vz transfers by reverse triangle.
    fn term(&self, w: f64, theta: I) -> I {
        let w = I::point(w);
        let x = (I::ONE - theta / w) * self.norm2.sqrt();
        if !x.is_valid() {
            return x;
        }
        let r = self.radius - I::point(x.magnitude());
        if !r.is_valid() {
            return r;
        }
        w * I::point(r.lower().max(0.)).square() - theta.square() * self.norm2 / w
    }
}

impl Subject<'_> {
    pub(super) fn shifted_loss(
        &self,
        slot: usize,
        data: &[(f64, f64, I)],
        splits: usize,
        at: Option<[usize; 2]>,
        translations: Option<&mut order::Translations>,
    ) -> Option<(f64, Option<order::Linked>)> {
        let factor = if let Some(b) = &self.bio {
            b.constant(self.input)?
        } else {
            I::ONE
        };
        let jump = positive(factor * self.dose)?;
        order::shifted_loss(
            &self.rhs,
            &self.rows,
            (self.root, self.start, jump),
            self.outputs.output(slot)?,
            data,
            (splits, at, translations),
        )
    }
}

fn weighted(linear: I, a: &Side, b: &Side, u: f64, v: f64, compatible: f64) -> f64 {
    let guess = linear.midpoint() / (a.norm2.midpoint() / u + b.norm2.midpoint() / v);
    let mut best = 0_f64;
    for t in [1., 1.25, 1.5, 2., 2.5, 3., guess] {
        if !t.is_finite() || t <= 0. {
            continue;
        }
        let theta = I::point(t);
        let value = theta * linear + I::point(0.5) * (a.term(u, theta) + b.term(v, theta));
        if value.is_valid() {
            best = best.max(value.lower());
        }
        if compatible > 0. {
            // A compatible table pair supplies one radius for the
            // concatenated weighted residual vector. Move first from
            // the binary64 observations to the exact shifted data,
            // then from that common shift to θ/w on each side.
            let (u, v) = (I::point(u), I::point(v));
            let rounding = (u * a.midpoint_error2 + v * b.midpoint_error2).sqrt();
            let squared = (u - theta).square() * a.norm2 / u + (v - theta).square() * b.norm2 / v;
            let remaining =
                (I::point(2.) * I::point(compatible)).sqrt() - rounding - squared.sqrt();
            if remaining.is_valid() {
                let norm = I::point(remaining.lower().max(0.)).square();
                let penalty = theta.square() * (a.norm2 / u + b.norm2 / v);
                let value = theta * linear + I::point(0.5) * (norm - penalty);
                if value.is_valid() {
                    best = best.max(value.lower());
                }
            }
        }
    }
    best
}

fn costs(pair: &Pair<'_>, splits: usize, linked: bool) -> [f64; 3] {
    let reverse = Pair::new(pair.eq, pair.b, pair.a);
    let mut total = [I::ZERO; 3];
    for (slot, (a, b)) in pair.a.samples.iter().zip(&pair.b.samples).enumerate() {
        if a.is_empty() || b.is_empty() || a.len().max(b.len()) > 64 {
            continue;
        }
        let mut cuts = vec![];
        Cut::from_pair(pair, slot, 0, a.len(), &mut cuts);
        Cut::from_pair(&reverse, slot, a.len(), 0, &mut cuts);
        let samples = a.iter().chain(b).copied().collect::<Vec<_>>();
        let Some((l, z)) = projection(&samples, &cuts) else {
            continue;
        };
        let ages = if linked {
            super::linked::common([a.as_slice(), b.as_slice()].into_iter())
        } else {
            None
        };
        let Some(x) = Side::new(pair.a, slot, &z[..a.len()], splits, ages) else {
            continue;
        };
        let Some(y) = Side::new(pair.b, slot, &z[a.len()..], splits, ages) else {
            continue;
        };
        let compatible = ages
            .and_then(|ages| pair.compatible(slot, ages, x.table.as_ref()?, y.table.as_ref()?))
            .unwrap_or([0.; 3]);
        for ((s, (u, v)), g) in total
            .iter_mut()
            .zip([(1., 1.), (3., 1.), (1., 3.)])
            .zip(compatible)
        {
            let next = *s + I::point(weighted(l, &x, &y, u, v, g));
            if next.is_valid() {
                *s = next;
            }
        }
    }
    total.map(|v| v.lower().max(0.))
}

impl RegionalModel {
    /// For every (i,j,splits) return lower bounds on C_i+C_j,
    /// 3 C_i+C_j and C_i+3 C_j at one common support point. Each
    /// convolution gets the requested work limit. A shifted pair proof
    /// replaces weaker inequalities by maximum, never by addition.
    /// Unsupported pairs and zero budgets receive no extra restriction.
    pub fn ode_shifted_pair_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        requests: &[(usize, usize, usize)],
    ) -> Result<Vec<[f64; 3]>> {
        self.shifted_pairs(keep, domain, requests, false)
    }

    /// As [Self::ode_shifted_pair_costs], also requiring compatible
    /// nuisance cells in the two shifted residual searches.
    pub fn ode_linked_shifted_pair_costs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        requests: &[(usize, usize, usize)],
    ) -> Result<Vec<[f64; 3]>> {
        self.shifted_pairs(keep, domain, requests, true)
    }

    fn shifted_pairs(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        requests: &[(usize, usize, usize)],
        linked: bool,
    ) -> Result<Vec<[f64; 3]>> {
        super::super::super::validate(domain, self.parameters().len())?;
        let n = self.subject_count();
        if requests
            .iter()
            .any(|&(i, j, s)| i == j || i >= n || j >= n || s > 65_535)
        {
            return Err(Invalid("invalid shifted pair request".into()));
        }
        let mut omit = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= omit.len() || !std::mem::replace(&mut omit[idx], false) {
                return Err(Invalid("invalid or duplicate output index".into()));
            }
        }
        if !omit.contains(&true) || self.equations.info.analytical.is_some() {
            return Ok(vec![[0.; 3]; requests.len()]);
        }
        let params = domain
            .iter()
            .map(|&(x, y)| I::new(x, y))
            .collect::<Vec<_>>();
        let subjects = self
            .subjects
            .iter()
            .map(|(_, plans)| Subject::new(&self.equations, plans, &omit, &params))
            .collect::<Vec<_>>();
        Ok(requests
            .iter()
            .map(|&(i, j, s)| match (&subjects[i], &subjects[j]) {
                (Some(a), Some(b)) if s > 0 => costs(&Pair::new(&self.equations, a, b), s, linked),
                _ => [0.; 3],
            })
            .collect())
    }
}
