//! For any signed d the half squared residual dominates
//! α d·(y-X) - α² dᵀΣd/2. Bound its linear margin for all admissible
//! predictions, then optimize the scalar α >= 0. No condition on the
//! floating-point proposal is needed.
use super::{
    grid::{Grid, Profile},
    panel::Panel,
    Sample, I,
};

mod hull;
use std::rc::Rc;

/// For every residual vector r = (y-X)/sigma in the current leaf,
/// C = ||r||²/2 >= t(2-t)g + ||r-t a||²/2 for all t>=0.
/// Keep both endpoints of g because t may exceed 2.
pub(crate) struct Normal {
    pub gain: I,
    pub vector: Vec<I>,
}
pub(crate) type Translations = Vec<Rc<Normal>>;

pub(super) struct Witness<'a> {
    pub samples: &'a [Sample],
    pub grid: &'a Grid,
    pub profile: &'a Profile,
    pub panels: &'a [Panel],
    pub base: I,
    pub range: [I; 3],
}

fn lower(margin: I, variance: I) -> f64 {
    if !margin.is_valid() || !variance.is_valid() || margin.lower() <= 0. || variance.upper() <= 0.
    {
        return 0.;
    }
    let v = I::point(0.5) * I::point(margin.lower()).square() / I::point(variance.upper());
    if v.is_valid() {
        v.lower().max(0.)
    } else {
        0.
    }
}

// Keep the signed, normalized response before z, h and k are widened.
// The same proposal remains valid on every subset of its nuisance box.
pub(super) struct Margin {
    pub(super) translation: Option<Rc<Normal>>,
    sum: I,
    intercept: I,
    coeff: [I; 3],
    center: f64,
    observed: I,
    variance: I,
    base: I,
    first: Option<(f64, f64, I)>,
}

pub(super) struct Curve {
    floor: f64,
    center: I,
    variance: I,
}

impl Curve {
    pub(super) fn cost(&self, base: I) -> f64 {
        let y =
            I::point(self.floor) + I::point(0.5) * (base - self.center).square() / self.variance;
        if y.is_valid() {
            y.lower().max(0.)
        } else {
            0.
        }
    }
}

impl Margin {
    pub(super) fn cost(&self, range: [I; 3]) -> f64 {
        self.evaluate(range, false).0
    }
    pub(super) fn conditioned(&self, range: [I; 3]) -> (f64, Option<Curve>) {
        self.evaluate(range, true)
    }
    fn support(&self, [z, h, k]: [I; 3]) -> I {
        let [z_coeff, curvature, k_coeff] = self.coeff;
        let deficiency =
            self.intercept + z * z_coeff + h * curvature + (k - I::point(self.center)) * k_coeff;
        self.sum - deficiency
    }

    fn adjusted(&self, support: I) -> Option<(I, I, I)> {
        let (y, d, var) = self.first.filter(|_| support.is_valid())?;
        let t = I::point(-support.upper());
        let m = self.observed + t * I::point(y) - self.base * (support + t);
        let v = self.variance + t * (I::point(2.) * I::point(d) + t) * var;
        Some((m, v, t))
    }

    fn evaluate(&self, range: [I; 3], retain: bool) -> (f64, Option<Curve>) {
        let support = self.support(range);
        let margin = self.observed - self.base * support;
        let mut value = lower(margin, self.variance);
        let mut curve = None;
        if let Some((y, d, var)) = self.first.filter(|_| support.is_valid()) {
            // Shift a baseline reading onto the face where its
            // coefficient in the worst-case prediction vanishes.
            let Some((m, v, t)) = self.adjusted(support) else {
                return (value, None);
            };
            let floor = lower(m, v);
            value = value.max(floor);
            if !retain {
                return (value, None);
            }
            // Write d+ for the direction without the baseline, and S
            // for the upper support of d+·X+/B. With y0, v0 denoting the
            // baseline datum and variance, m=d+·y+ - S y0 and
            // v=d+ Σ+ d+ + S²v0. For every λ>=0, completing the square
            // in the actual baseline residual gives
            //    C >= λ m - λ² v/2 + (B-y0-v0 λ S)²/(2 v0).
            // The chosen λ=m.lo_+ / v.hi yields exactly the old floor
            // plus a conditional quadratic. S=-(t+d0) here.
            let lambda = if m.is_valid() && v.is_valid() && v.upper() > 0. {
                I::point(m.lower().max(0.)) / I::point(v.upper())
            } else {
                I::ZERO
            };
            let center = I::point(y) - var * lambda * (t + I::point(d));
            curve = Some(Curve {
                floor,
                center,
                variance: var,
            });
        }
        (value, curve)
    }
}

impl Witness<'_> {
    fn direct(&self, j: usize) -> I {
        let end = self.grid.ends[j];
        if end == 0 {
            I::ONE
        } else {
            I::ONE - self.panels[end - 1].end
        }
    }

    // With m a positive lower bound on d·(y-X), v an upper bound
    // on dᵀΣd and λ=m/v, the shift a=λ Σ^(1/2)d has norm² <= 2g,
    // a·r >= 2g for g=m²/(2v). Store λ and g via the same two
    // *point* endpoints regardless of which witness won.
    fn translate(&self, d: &[f64], direct: I, form: &Margin) -> Option<Rc<Normal>> {
        let support = form.support(self.range);
        let mut best = (form.observed - form.base * direct, form.variance, I::ZERO);
        let plain = (form.observed - form.base * support, form.variance, I::ZERO);
        for case in [Some(plain), form.adjusted(support)].into_iter().flatten() {
            if lower(case.0, case.1) > lower(best.0, best.1) {
                best = case;
            }
        }
        let (m, v, extra) = best;
        if lower(m, v) <= 0. {
            return None;
        }
        let m = I::point(m.lower());
        let v = I::point(v.upper());
        let lambda = m / v;
        let gain = I::point(0.5) * m.square() / v;
        let vector = self
            .samples
            .iter()
            .zip(d)
            .enumerate()
            .map(|(i, (s, &x))| {
                let direction = if i == 0 {
                    I::point(x) + extra
                } else {
                    I::point(x)
                };
                lambda * s.variance.sqrt() * direction
            })
            .collect::<Vec<_>>();
        (gain.is_valid() && vector.iter().all(|v| v.is_valid()))
            .then(|| Rc::new(Normal { gain, vector }))
    }

    fn verify(&self, d: &[f64]) -> (f64, Margin) {
        let mut variance = I::ZERO;
        let mut observed = I::ZERO;
        let mut sum = I::ZERO;
        let mut direct = I::ZERO;
        for (j, s) in self.samples.iter().enumerate() {
            let v = I::point(d[j]);
            variance = variance + v.square() * s.variance;
            observed = observed + v * I::point(s.y);
            sum = sum + v;
            direct = direct + v * self.direct(j);
        }
        let cheap = lower(observed - self.base * direct, variance);
        let mut adjoint = I::ZERO;
        let mut j = d.len();
        let mut intercept = I::ZERO;
        let mut z_coeff = I::ZERO;
        let mut k_coeff = I::ZERO;
        let mut flow = vec![I::ZERO; self.panels.len() + 1];
        let mut curvature = I::ZERO;
        // Exact backward substitution in D_v = c0 D_u + (1-c0) Q
        // + (c-c0) (D_u-Q). The last term retains the common k-k0.
        for (i, p) in self.panels.iter().enumerate().rev() {
            while j > 0 && self.grid.ends[j - 1] == i + 1 {
                j -= 1;
                adjoint = adjoint + I::point(d[j]);
            }
            k_coeff = k_coeff + adjoint * p.dk;
            let w = adjoint * (I::ONE - p.decay);
            let slope = w * p.slope;
            intercept = intercept + w * p.intercept;
            z_coeff = z_coeff + slope;
            flow[i + 1] = slope;
            curvature = curvature + slope * p.bend;
            adjoint = adjoint * p.decay;
        }
        // f_r=0 at the common reference. Telescope both ways before
        // bounding individual increments, so nearby visits share them.
        let r = self.grid.reference;
        let mut adjusted = curvature;
        let mut common = [I::ZERO; 9];
        let mut prefix = I::ZERO;
        for (i, &w) in flow.iter().enumerate().take(r + 1).skip(2) {
            let weight = prefix + w * (I::ONE - self.panels[i - 1].mean_time);
            curvature = curvature - weight * self.profile.change[i];
            adjusted = adjusted - weight * self.profile.translated[i];
            for (s, offset) in common.iter_mut().zip(&self.profile.offsets) {
                *s = *s - weight * offset.coeff[i];
            }
            prefix = prefix + w;
        }
        let mut suffix = I::ZERO;
        for i in (r + 1..flow.len()).rev() {
            let weight = suffix + flow[i] * self.panels[i - 1].mean_time;
            curvature = curvature + weight * self.profile.change[i];
            adjusted = adjusted + weight * self.profile.translated[i];
            for (s, offset) in common.iter_mut().zip(&self.profile.offsets) {
                *s = *s + weight * offset.coeff[i];
            }
            suffix = suffix + flow[i];
        }
        // Restore each common pole offset only after summing its
        // signed coefficients. Keep the unshifted bound too.
        let mut alternate = adjusted;
        for (&s, offset) in common.iter().zip(&self.profile.offsets) {
            alternate = alternate - offset.delta * s;
        }
        if alternate.is_valid() && curvature.is_valid() {
            curvature = I::new(
                curvature.lower().max(alternate.lower()),
                curvature.upper().min(alternate.upper()),
            );
        }
        let mut margin = Margin {
            translation: None,
            sum,
            intercept,
            coeff: [z_coeff, curvature, k_coeff],
            center: self.range[2].midpoint(),
            observed,
            variance,
            base: self.base,
            first: (self.grid.ends[0] == 0)
                .then(|| (self.samples[0].y, d[0], self.samples[0].variance)),
        };
        if self.grid.translate {
            margin.translation = self.translate(d, direct, &margin);
        }
        (cheap.max(margin.cost(self.range)), margin)
    }

    // Minimize the distance to the rectangular reachable set at a
    // common baseline. Every computed direction is checked above.
    pub(super) fn cost(&self) -> (f64, Margin) {
        let mut bounds = (self.base.lower(), self.base.upper());
        let mut d = vec![0.; self.samples.len()];
        for _ in 0..16 {
            let b = bounds.0.midpoint(bounds.1);
            let mut deriv = 0.;
            for (j, s) in self.samples.iter().enumerate() {
                let t = self.direct(j);
                let a = (s.y / b).clamp(t.lower(), t.upper());
                d[j] = if s.y >= b * t.lower() && s.y <= b * t.upper() {
                    0.
                } else {
                    (s.y - b * a) / s.variance.midpoint()
                };
                deriv += d[j] * a;
            }
            if deriv > 0. {
                bounds.0 = b;
            } else {
                bounds.1 = b;
            }
        }
        let mut best = self.verify(&d);
        // Fit a tangent response in B, z, h and k by a few coordinate
        // sweeps. This predictor is never used as a certificate.
        let mut x = [0.; 4];
        x[0] = bounds.0.midpoint(bounds.1);
        let mut rows = Vec::with_capacity(d.len());
        for &end in &self.grid.ends {
            let v = if end == 0 {
                [0.; 4]
            } else {
                self.panels[end - 1].guide
            };
            rows.push([1. - v[0], -v[1], -v[2], -v[3]]);
        }
        let mut err = self
            .samples
            .iter()
            .zip(&rows)
            .map(|(s, v)| s.y - x[0] * v[0])
            .collect::<Vec<_>>();
        for _ in 0..8 {
            for j in [1, 3, 2, 0] {
                let mut num = 0.;
                let mut den = 0.;
                for ((s, v), &e) in self.samples.iter().zip(&rows).zip(&err) {
                    let a = v[j] / s.variance.midpoint();
                    num += a * e;
                    den += a * v[j];
                }
                if den <= 0. {
                    continue;
                }
                let (lo, hi) = if j == 0 {
                    (self.base.lower(), self.base.upper())
                } else {
                    let r = self.range[j - 1];
                    (
                        x[0] * (r.lower() - r.midpoint()),
                        x[0] * (r.upper() - r.midpoint()),
                    )
                };
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    continue;
                }
                let next = (x[j] + num / den).clamp(lo, hi);
                for (e, v) in err.iter_mut().zip(&rows) {
                    *e -= (next - x[j]) * v[j];
                }
                x[j] = next;
            }
        }
        for ((v, s), e) in d.iter_mut().zip(self.samples).zip(err) {
            *v = e / s.variance.midpoint();
        }
        let fit = self.verify(&d);
        if fit.0 >= best.0 {
            best = fit;
        }
        // Reserve the extra proposal work for weakly separated leaves.
        if best.0 < 1.5 {
            if let Some(fit) = self.hull(&d) {
                if fit.0 >= best.0 {
                    best = fit;
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completing_the_baseline_square_covers_each_noisy_physical_reading() {
        for a in [-2., 0., 1., 3.] {
            for b in [-3., -0.25, 0., 0.25, 2.] {
                for u in [0.125, 0.5, 0.875] {
                    for y in [0.25, 4., 8.] {
                        let m = Margin {
                            translation: None,
                            sum: I::point(a + b * u),
                            intercept: I::ZERO,
                            coeff: [I::ZERO; 3],
                            center: 0.,
                            observed: I::point(a * y + b * 3.),
                            variance: I::point(a * a * 2. + b * b * 0.25),
                            base: I::new(1., 9.),
                            first: Some((y, a, I::point(2.))),
                        };
                        let (_, curve) = m.conditioned([I::ONE; 3]);
                        let curve = curve.unwrap();
                        for k in 0..=128 {
                            let x = 1. + k as f64 / 16.;
                            let actual = 0.25 * (x - y).powi(2) + 2. * (x * u - 3.).powi(2);
                            assert!(
                                curve.cost(I::point(x)) <= actual + 1e-13,
                                "{a} {b} {u} {y} {x}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn translated_normal_covers_the_residual_after_arbitrary_nonnegative_rescaling() {
        let mut index = 0;
        let mut residual = [0.; 6];
        let samples = [0., 0.125, 0.5, 1., 2., 4.].map(|time| {
            let h = index as f64 + 1.;
            let noise = if index % 2 == 0 { h } else { -h };
            residual[index] = noise / (0.5 * h).sqrt();
            index += 1;
            Sample {
                time,
                y: response(time, 0.5, 1.5) + noise,
                variance: I::point(0.5 * h),
            }
        });
        let cost = residual.iter().map(|r| 0.5 * r * r).sum::<f64>();
        let mut grid = Grid::new(&samples, 0., 3).unwrap();
        grid.translate = true;
        let profile = grid.profile(&[I::point(0.25); 3]).unwrap();
        let range = [I::point(1.5) * profile.origin, I::point(1.5), I::point(0.5)];
        let mut panels = vec![];
        for (i, p) in grid.knots.iter().enumerate() {
            panels.push(Panel::new(p, &profile, i, range, panels.last()).unwrap());
        }
        let w = Witness {
            samples: &samples,
            grid: &grid,
            profile: &profile,
            panels: &panels,
            base: I::new(8., 12.),
            range,
        };
        let mut count = 0;
        for mask in 0..(1 << samples.len()) {
            let direction =
                std::array::from_fn::<_, 6, _>(|i| if mask & (1 << i) == 0 { 1. } else { -1. });
            let (g, m) = w.verify(&direction);
            let Some(v) = m.translation else {
                assert_eq!(g, 0.);
                continue;
            };
            count += 1;
            for x in [0., 0.125, 0.5, 1., 1.5, 2., 4., 8.] {
                let t = I::point(x);
                let mut lower = t * (I::point(2.) - t) * v.gain;
                for (&a, &r) in v.vector.iter().zip(&residual) {
                    lower = lower + I::point(0.5) * (I::point(r) - t * a).square();
                }
                assert!(
                    lower.is_valid() && lower.lower() <= cost + 1e-10,
                    "{mask} {x} {lower:?}"
                );
            }
        }
        assert!(count >= 10);
    }

    // Independent trajectory at three coincident poles. This tests the
    // signed support itself, including cancellation across tied scores,
    // before applying any heuristic to choose the witness direction.
    fn response(t: f64, k: f64, h: f64) -> f64 {
        let term = |u: f64| {
            let s = t * u.powi(4);
            let effect = 0.5 * s * s * (-0.25 * s).exp();
            let odds = effect.powf(h);
            4. * t * u.powi(3) * k * (-k * (t - s)).exp() * odds / (1. + odds)
        };
        let integral = |n: usize| {
            let sum = (1..n)
                .map(|i| {
                    let c = if i % 2 == 1 { 4. } else { 2. };
                    c * term(i as f64 / n as f64)
                })
                .sum::<f64>();
            (term(0.) + sum + term(1.)) / (3. * n as f64)
        };
        let d = integral(16_384);
        assert!((d - integral(8192)).abs() < 1e-10, "t={t}, k={k}, h={h}");
        10. * (1. - d)
    }

    #[test]
    fn every_sign_pattern_covers_an_independent_trajectory() {
        for (k, h) in [(0.025, 0.7), (0.5, 1.5), (1., 2.8)] {
            let samples = [0., 0.125, 0.5, 1., 2., 2., 8., 12.].map(|time| Sample {
                time,
                y: response(time, k, h),
                variance: I::ONE,
            });
            for width in [0., 0.15] {
                let mut grid = Grid::new(&samples, 0., 3).unwrap();
                grid.all_poles = width > 0.;
                let poles = [
                    I::new(0.25 - width, 0.25),
                    I::point(0.25),
                    I::new(0.25, 0.25 + width),
                ];
                let profile = grid.profile(&poles).unwrap();
                let degree = I::new(h, h + width);
                let range = [degree * profile.origin, degree, I::new(k / (1. + width), k)];
                let base = I::new(10. - width, 10. + width);
                let mut panels = vec![];
                for (i, p) in grid.knots.iter().enumerate() {
                    let stage = Panel::new(p, &profile, i, range, panels.last()).unwrap();
                    panels.push(stage);
                }
                let w = Witness {
                    samples: &samples,
                    grid: &grid,
                    profile: &profile,
                    panels: &panels,
                    base,
                    range,
                };
                let at_ref = grid.ends.iter().position(|&e| e == grid.reference).unwrap();
                let age = samples[at_ref].time;
                let exact_z = h * (0.5 * age * age * (-0.25 * age).exp()).ln();
                let fixed = [I::point(exact_z), I::point(h), I::point(k)];
                for mask in 0..(1 << samples.len()) {
                    let d = std::array::from_fn::<_, 8, _>(|i| {
                        let number = (i + 1) as f64;
                        if mask & (1 << i) == 0 {
                            number
                        } else {
                            -number
                        }
                    });
                    let (cost, margin) = w.verify(&d);
                    let (at, curve) = margin.conditioned(fixed);
                    assert!(
                        cost < 1e-12 && at < 1e-12 && curve.unwrap().cost(I::point(10.)) < 1e-12,
                        "{mask}, {k}, {h}, {width}"
                    );
                }
            }
        }
    }
}
