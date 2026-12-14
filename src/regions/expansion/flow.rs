//! Interval Taylor integration with a verified tube and an explicit tail.
use super::super::{
    affine::A,
    compiler::{Op, Program},
    series::Inputs as AffineInputs,
    Integration, Result, Settings, Unresolved,
};
use super::{
    algebra::{pairs, Algebra, Core},
    series::{Folded, Inputs},
    OdeExpansion as J, I,
};

mod defect;

pub(super) struct Segment<'a> {
    pub rhs: &'a Program,
    pub config: Integration,
    pub params: &'a [J],
    pub at: &'a Settings,
    pub v: &'a [I],
}
pub(super) struct Step {
    pub end: Vec<J>,
    pub positive: Vec<bool>,
}

// An exact dyadic mesh in *normalized* time. Absolute event times and
// durations may both vary with the parameters. Subdivision never freezes
// either clock or differentiates the step size controller.
const TICKS: u64 = 1 << 32;

struct Trial {
    step: Step,
    used: u64,
    next: u64,
}

// Control the error where the Taylor expansion will be used. The
// physical displacement v is shared across all readings. This norm
// charges both occurrences of an off-diagonal entry of the symmetric
// remainder. The full interval tail is always included in the answer.
fn relative_tail(tails: &[J], initial: &[J], radii: &[f64]) -> Option<f64> {
    let mut worst = 0_f64;
    for (tail, x) in tails.iter().zip(initial) {
        let mut size = I::point(tail.value.magnitude());
        for (&b, &r) in tail.gradient.iter().zip(radii) {
            size = size + I::point(b.magnitude()) * I::point(r);
        }
        for ((i, j), &c) in pairs(radii.len()).zip(&tail.curvature) {
            let term = I::point(c.magnitude()) * I::point(radii[i]) * I::point(radii[j]);
            size = size + if i == j { term } else { term + term };
        }
        let relative = size / I::point(x.value.magnitude().max(1.));
        if !relative.is_valid() {
            return None;
        }
        worst = worst.max(relative.upper());
    }
    Some(worst)
}

// A tube enclosing [0,1] also encloses [0,u/n]. Under the normalized
// clock s = (u/n) z, every (p+1)-st derivative gains the same factor
// (u/n)^(p+1). The positive unit-mass integral weight is unchanged. We
// must scale the *bound* over the whole tube, never a point estimate.
fn prefix(
    tails: &mut [J],
    initial: &[J],
    radii: &[f64],
    ticks: u64,
    config: Integration,
    growth: f64,
) -> Option<(u64, u64, I)> {
    debug_assert!((1..=TICKS).contains(&ticks));
    let error = relative_tail(tails, initial, radii)?;
    let target = config.remainder_target;
    // Floating point here only proposes integer ticks. The actual
    // fraction, tail and acceptance test use outward intervals below.
    let rate = if error == 0. {
        2.
    } else {
        (target / error).powf(1. / (config.order + 1) as f64)
    };
    let next = ((growth * rate).clamp(0.1, 2.) * ticks as f64) as u64;
    let next = next.clamp(1, TICKS);
    if error <= target {
        return Some((ticks, next, I::ONE));
    }
    let used = (0.99 * rate * ticks as f64) as u64;
    if used == 0 || used >= ticks {
        return None;
    }
    let fraction = I::point(used as f64) / I::point(ticks as f64);
    let factor = (0..=config.order).fold(I::ONE, |x, _| x * fraction);
    for tail in &mut *tails {
        *tail = tail.scale(factor);
    }
    if relative_tail(tails, initial, radii)? > target {
        return None;
    }
    Some((used, next, fraction))
}

pub(super) fn inflate(image: I, initial: I) -> I {
    // The Picard image already includes the uncertainty at the start of
    // the slab. Padding that width again leaves a nonvanishing extension
    // as h tends to zero, which can create an artificial near-pole in a
    // rational field. Pad only the new overhang, plus a rounding margin.
    // This is a proposal. Acceptance checks the full, unpadded image.
    let growth =
        (image.upper() - initial.upper()).max(0.) + (initial.lower() - image.lower()).max(0.);
    let extra = 0.15 * growth + 1e-14 * image.magnitude().max(1e-100);
    image + I::symmetric(extra)
}
// This is a work allocation rule. A failure returns to the cover for
// subdivision and never supplies a likelihood or permits a rejection.
// Enable it only when the adaptive policy actually relaxed the local
// tolerance. Leave point evaluations and physically narrow cells alone.
fn collapsing(
    base: Integration,
    active: Option<Integration>,
    remaining: u64,
    offered: u64,
    largest: u64,
) -> bool {
    active.is_some_and(|c| c.remainder_target > base.remainder_target)
        && offered < remaining / 64
        && offered < largest / 8
}

impl Segment<'_> {
    fn control_radii(&self) -> Vec<f64> {
        // The small floor prevents completely uncontrolled derivative
        // errors in narrow cells. For singleton AD queries the public
        // API probes a one-ulp neighborhood to check smoothness. Use at
        // least unit weights there to retain full derivative accuracy.
        let mut r = self
            .v
            .iter()
            .map(|s| {
                if s.magnitude() <= 4. * f64::EPSILON {
                    1.
                } else {
                    s.magnitude().max(1e-3)
                }
            })
            .collect::<Vec<_>>();
        for p in self.params {
            for (i, &g) in p.gradient.iter().enumerate() {
                if g == I::ONE
                    && self.v[i].magnitude() <= 4. * f64::EPSILON * p.value.magnitude().max(1.)
                {
                    r[i] = r[i].max(1.);
                }
            }
        }
        r
    }

    // A genuinely stiff physical trajectory can need progressively
    // shorter steps, independently of parameter width. Only abandon
    // regional transport when value-only transport can take a longer
    // step at the same time and with exactly the same local error goal.
    fn can_advance_anchor(&self, x: &[J], positive: &[bool], time: I, h: I) -> bool {
        let params = self
            .params
            .iter()
            .map(|u| J::constant(u.value))
            .collect::<Vec<_>>();
        let states = x.iter().map(|u| J::constant(u.value)).collect::<Vec<_>>();
        let anchor = Segment {
            params: &params,
            v: &[],
            ..*self
        };
        // One tick forbids a shortened prefix. This result can only
        // suggest subdivision. No part of it is used to price a box.
        anchor
            .step(&states, positive, &J::constant(time), &J::constant(h))
            .is_some()
    }

    pub fn advance(
        &self,
        x: &mut Vec<J>,
        nonnegative: &mut Vec<bool>,
        from: &J,
        to: &J,
        maps: (
            Option<&mut super::fractional::Plan<'_>>,
            &super::linear::Transitions<'_>,
        ),
        (attempts, mesh): (&mut usize, &mut super::precision::Mesh),
    ) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        let duration = super::clock::duration(self.at, self.params, self.v, from, to)?;
        if *attempts >= self.config.max_attempts {
            return Err(Unresolved("integration budget".into()));
        }
        let mut transfer = (std::mem::take(&mut mesh.transfer), nonnegative.clone());
        if x.len() == 1 && nonnegative[0] {
            if let Some(mut y) = maps.0.and_then(|m| m.advance(self.at, &duration, &x[0])) {
                y.dense(self.v.len());
                *attempts += 1;
                x[0] = y;
                nonnegative[0] = true;
                return Ok(());
            }
        }
        if let Some(mut out) = maps.1.advance(self.at, &duration, x) {
            for y in &mut out {
                y.dense(self.v.len());
            }
            *attempts += 1;
            *nonnegative = out.iter().map(|z| z.range(self.v).lower() >= 0.).collect();
            *x = out;
            return Ok(());
        }
        // A time-varying scalar affine system can often be enclosed on
        // the entire interval with a single path integral. Try it before
        // collocation expands a washed-out transient into many panels.
        // Leave broader enclosures to the usual fallback below.
        if x.len() == 1 && maps.1.path_available() {
            if let Some(y) = maps.1.path_step(self.at, from.value, duration.value, x, 1) {
                let v = y[0].value;
                if v.is_valid()
                    && v.upper() - v.lower() <= self.config.remainder_target * v.magnitude().max(1.)
                {
                    *attempts += 1;
                    nonnegative[0] = v.lower() >= 0.;
                    *x = y;
                    return Ok(());
                }
            }
        }
        let folded = if self.v.is_empty() {
            Folded::new(self.rhs, self.params, self.at)
        } else {
            None
        };
        let optimized = folded.as_ref().map(|plan| Segment {
            rhs: &plan.program,
            params: &plan.params,
            ..*self
        });
        let collocation = |budget: &mut usize| {
            defect::integrate(
                optimized.as_ref().unwrap_or(self),
                x,
                from.value,
                duration.value,
                budget,
            )
        };
        let ordered = |budget: &mut usize| {
            maps.1
                .ordered_step(self.at, from.value, duration.value, x, self.config, budget)
        };
        // A transfer matrix can have tiny entries in one system of state
        // units. Prefer the verified trajectory for a small stiff rational
        // field, reserving the full 511-attempt chronological fallback.
        let prior = self.v.is_empty()
            && x.len() <= 4
            && self.config.max_attempts.saturating_sub(*attempts) >= 1024
            && self.rhs.ops.iter().any(|op| matches!(op, Op::Div(..)));
        let accelerated = if prior {
            collocation(attempts).or_else(|| ordered(attempts))
        } else {
            ordered(attempts).or_else(|| collocation(attempts))
        };
        if let Some(out) = accelerated {
            *nonnegative = out.iter().map(|u| u.value.lower() >= 0.).collect();
            *x = out;
            return Ok(());
        }
        let adaptive = mesh.config.map(|config| Segment { config, ..*self });
        let evaluator = adaptive.as_ref().or(optimized.as_ref()).unwrap_or(self);
        if let Some(out) = defect::parameters::propagate(
            evaluator,
            x,
            from,
            &duration,
            attempts,
            &mut transfer,
            &mut mesh.dispatch,
        ) {
            mesh.transfer = transfer.0;
            *nonnegative = out
                .iter()
                .zip(transfer.1)
                .map(|(u, ok)| ok || u.range(self.v).lower() >= 0.)
                .collect();
            *x = out;
            return Ok(());
        }
        self.advance_taylor(
            x,
            nonnegative,
            from,
            duration,
            (maps.1, evaluator),
            (attempts, mesh),
        )
    }

    fn advance_taylor(
        &self,
        x: &mut Vec<J>,
        nonnegative: &mut Vec<bool>,
        from: &J,
        duration: J,
        (maps, evaluator): (&super::linear::Transitions<'_>, &Segment<'_>),
        (attempts, mesh): (&mut usize, &mut super::precision::Mesh),
    ) -> Result<()> {
        let radii = self.control_radii();
        let mut start = 0;
        let growth = if mesh.config.is_some() { 1.05 } else { 1.25 };
        let dur = duration.value.magnitude();
        let mut ticks = if mesh.next_duration > 0. && dur > 0. {
            ((0.95 * mesh.next_duration / dur * TICKS as f64) as u64).clamp(TICKS / 512, TICKS)
        } else {
            TICKS
        };
        let allow_path = maps.path_available();
        let mut next_path = 0;
        let first_attempt = *attempts;
        let mut largest = 0;
        let mut consider = true;
        while start < TICKS {
            let offered = ticks;
            ticks = ticks.min(TICKS - start);
            let mut t = from.clone();
            t.axpy(I::point(start as f64 / TICKS as f64), &duration);
            // Start the step history afresh at every scheduled event.
            // If the anchor trajectory is also stiff, continue integration.
            if consider
                && collapsing(self.config, mesh.config, TICKS - start, offered, largest)
                && x.iter()
                    .any(|u| !u.value.contains(0.) && u.range(self.v).contains(0.))
                && *attempts < self.config.max_attempts
            {
                *attempts += 1;
                let longer = (8 * offered).max((TICKS - start) / 64);
                let test = duration.value * I::point(longer as f64 / TICKS as f64);
                if evaluator.can_advance_anchor(x, nonnegative, t.value, test) {
                    return Err(Unresolved("regional mesh collapse".into()));
                }
                consider = false;
            }
            let h = duration.scale(I::point(ticks as f64 / TICKS as f64));
            // A single unresolved stiff segment must not consume the
            // remaining allowance needed for later samples and doses.
            let stiffness = ticks < (TICKS - start) / 2048 || *attempts - first_attempt >= 512;
            if allow_path
                && *attempts < self.config.max_attempts
                && (*attempts >= next_path
                    || ticks == 1
                    || *attempts == self.config.max_attempts - 1
                    || (stiffness && *attempts == first_attempt + 1))
            {
                next_path = *attempts + 32;
                let remain = duration.value * I::point((TICKS - start) as f64 / TICKS as f64);
                let last = ticks == 1 || stiffness || *attempts == self.config.max_attempts - 1;
                // Once the fast state has washed out, a signed Duhamel
                // bound often includes the entire remainder in one step.
                // Near the work limit a wider *proved* endpoint is still
                // valid. Its uncertainty persists in the final score.
                let mut best = None;
                let mut width = f64::INFINITY;
                for parts in if last { &[1, 8, 64, 256][..] } else { &[1][..] } {
                    if let Some(y) = maps.path_step(self.at, t.value, remain, x, *parts) {
                        let w = y
                            .iter()
                            .map(|u| {
                                (u.value.upper() - u.value.lower()) / u.value.magnitude().max(1.)
                            })
                            .fold(0., f64::max);
                        if w < width {
                            width = w;
                            best = Some(y);
                        }
                        if width <= self.config.remainder_target {
                            break;
                        }
                    }
                }
                if let Some(y) = best.filter(|_| last || width <= self.config.remainder_target) {
                    *attempts += 1;
                    *nonnegative = y.iter().map(|u| u.value.lower() >= 0.).collect();
                    *x = y;
                    return Ok(());
                }
            }
            if *attempts >= self.config.max_attempts {
                return Err(Unresolved(format!(
                    "Taylor step budget at t={}",
                    t.value.midpoint()
                )));
            }
            *attempts += 1;
            let trial = evaluator
                .trial(x, nonnegative, &t, &h, (ticks, growth), &radii)
                .or_else(|| {
                    // A fractional-power bridge proves a full step only.
                    let step = super::bridge::attempt(self, x, nonnegative, &t, &h)?;
                    Some(Trial {
                        step,
                        used: ticks,
                        next: 2 * ticks,
                    })
                });
            if let Some(Trial { step, used, next }) = trial {
                *x = step.end;
                *nonnegative = step.positive;
                start += used;
                largest = largest.max(used);
                // The last piece may be very short solely because the next
                // event is close. Preserve a larger successful proposal.
                if mesh.config.is_some() {
                    let predicted = if ticks < offered && next > ticks {
                        next.max(offered.min(2 * next))
                    } else {
                        next
                    };
                    mesh.next_duration = dur * (predicted as f64 / TICKS as f64);
                }
                ticks = next;
            } else {
                if ticks == 1 {
                    return Err(Unresolved(format!(
                        "tube, smoothness or tail at t={}",
                        t.value.midpoint()
                    )));
                }
                ticks /= 2;
            }
        }
        Ok(())
    }

    // Only on a tube satisfying the actual boundary inequality may we
    // continue max(x,0) as x. Other states are unrestricted on their
    // enclosures. There is no assumption that a compartment stays positive.
    fn invariant(&self, x: &[J], time: &J, positive: &[bool]) -> Vec<bool> {
        // A face sign by itself does not imply uniqueness for a
        // discontinuous field. Do not mask an undecided switch or
        // a singular Hill branch on the other side of a face.
        if self.rhs.ops.iter().any(|op| {
            matches!(
                op,
                Op::Compare(..)
                    | Op::Select(..)
                    | Op::Integral(..)
                    | Op::HillRatio(..)
                    | Op::HillFraction(..)
                    | Op::Sqrt(..)
            )
        }) || !self
            .rhs
            .ops
            .iter()
            .any(|op| matches!(op, Op::Max(..) | Op::Min(..)))
        {
            return vec![false; x.len()];
        }
        if self.v.is_empty() && x.iter().all(|u| u.value.lower() > 0.) {
            return positive.to_vec();
        }
        let par = self
            .params
            .iter()
            .map(|p| A::constant(p.range(self.v)))
            .collect::<Vec<_>>();
        let broad = AffineInputs {
            parameters: &par,
            time: A::constant(time.range(self.v)),
            rates: &self.at.rates,
            covariates: &self.at.covariates,
        };
        let mut states = x
            .iter()
            .map(|u| A::constant(u.range(self.v)))
            .collect::<Vec<_>>();
        let mut proof = vec![false; x.len()];
        for (i, &known) in positive.iter().enumerate() {
            if !known {
                continue;
            }
            if states[i].a.lower() > 0. {
                proof[i] = true;
                continue;
            }
            let old = std::mem::replace(&mut states[i], A::zero());
            proof[i] = self
                .rhs
                .evaluate(&states, &broad)
                .is_some_and(|f| f[i].range().lower() >= 0.);
            states[i] = old;
        }
        proof
    }

    pub(super) fn tube(&self, x: &[J], positive: &[bool], time: &J, h: &J) -> Option<Step> {
        let algebra = Algebra {
            v: self.v,
            delta: &[],
        };
        let dt = algebra.finish(Core::from(h.clone()))?;
        let mut tube = x.to_vec();
        let elapsed = I::new(0., 1.);
        for _ in 0..14 {
            let proof = self.invariant(&tube, time, positive);
            let broad = Inputs {
                params: self.params,
                at: self.at,
                time,
                h,
                nonnegative: &proof,
            };
            let f = broad.eval(self.rhs, &tube, self.v)?;
            let mut inside = true;
            let mut next = Vec::with_capacity(tube.len());
            for ((x0, old), rhs) in x.iter().zip(&tube).zip(f) {
                let mut image = Core::from(x0.clone());
                image.product(elapsed, &dt, &algebra.finish(Core::from(rhs))?);
                image.base.visit(old, |w, prev| {
                    inside &= prev.interior(w);
                    w
                });
                image.base.visit(x0, inflate);
                if !image.base.valid() {
                    return None;
                }
                next.push(image.base);
            }
            if inside {
                return Some(Step {
                    end: tube,
                    positive: proof,
                });
            }
            tube = next;
        }
        None
    }

    pub(super) fn step(&self, x: &[J], positive: &[bool], time: &J, h: &J) -> Option<Step> {
        // Used inside the startup bridge. One tick forbids returning a
        // shorter solution than the integral over the original slab.
        Some(
            self.trial(x, positive, time, h, (1, 1.), &self.control_radii())?
                .step,
        )
    }

    fn trial(
        &self,
        x: &[J],
        positive: &[bool],
        time: &J,
        h: &J,
        (ticks, growth): (u64, f64),
        radii: &[f64],
    ) -> Option<Trial> {
        let order = self.config.order;
        let mut slab = time.clone();
        slab.axpy(I::new(0., 1.), h);
        let enclosure = self.tube(x, positive, &slab, h)?;
        let broad = Inputs {
            params: self.params,
            at: self.at,
            time: &slab,
            h,
            nonnegative: &enclosure.positive,
        };
        let plain = Algebra {
            v: self.v,
            delta: &[],
        };
        // Integral Taylor remainder. All components can use the same
        // probability weight (p+1)(1-s)^p. The [p+1] coefficients already
        // contain h^(p+1) and the factorial.
        let mut tails = if self.v.is_empty() {
            broad.fixed_tail(self.rhs, &enclosure.end, order + 1)?
        } else if Inputs::compact(self.rhs, &enclosure.end, self.v, order + 1) {
            broad.compact_tail(self.rhs, &enclosure.end, self.v, order + 1)?
        } else {
            let high = broad.run(
                self.rhs,
                enclosure.end.into_iter().map(Core::from),
                &plain,
                order + 1,
            )?;
            let mut tails = Vec::with_capacity(x.len());
            for state in high {
                let mut tail = state.into_iter().last()?.into_jet();
                tail.dense(self.v.len());
                tails.push(tail);
            }
            tails
        };
        let (used, next, fraction) = prefix(&mut tails, x, radii, ticks, self.config, growth)?;
        let shorter;
        let h = if used == ticks {
            h
        } else {
            shorter = h.scale(fraction);
            &shorter
        };
        // Sum the signed transition of the incoming coefficients first.
        // Intervalizing each Taylor power independently here can turn
        // clearance into exponential amplification of numerical width.
        let start = Inputs { time, h, ..broad };
        let early = if self.v.is_empty() {
            start.fixed_end(self.rhs, x, order, &tails)
        } else if Inputs::compact(self.rhs, x, self.v, order) {
            start.compact_end(self.rhs, x, self.v, order, &tails)
        } else {
            None
        };
        if let Some(end) = early {
            let mut positive = enclosure.positive;
            for (p, s) in positive.iter_mut().zip(&end) {
                *p |= s.range(self.v).lower() >= 0.;
            }
            return Some(Trial {
                step: Step { end, positive },
                used,
                next,
            });
        }
        let delta = x
            .iter()
            .map(|u| u.map(|w| w - I::point(w.midpoint())))
            .collect::<Vec<_>>();
        let center = Algebra {
            v: self.v,
            delta: &delta,
        };
        let init = x.iter().enumerate().map(|(i, state)| {
            let mut transfer = vec![I::ZERO; x.len()];
            transfer[i] = I::ONE;
            Core {
                base: state.map(|w| I::point(w.midpoint())),
                transfer,
            }
        });
        let terms = start.run(self.rhs, init, &center, order)?;
        let mut end = Vec::with_capacity(x.len());
        let mut positive = enclosure.positive;
        for (j, (series, tail)) in terms.into_iter().zip(tails).enumerate() {
            let mut acc = Core::from(tail);
            for z in series.into_iter().rev() {
                acc.axpy(I::ONE, &z.core);
            }
            let value = center.finish(acc)?;
            positive[j] |= value.range().lower() >= 0.;
            end.push(value.into_jet());
        }
        Some(Trial {
            step: Step { end, positive },
            used,
            next,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_collapse_does_not_count_short_events_or_uniform_stiffness() {
        let base = Integration {
            order: 8,
            max_attempts: 500,
            remainder_target: 1e-10,
        };
        let adaptive = Some(Integration {
            order: 5,
            remainder_target: 1e-5,
            ..base
        });
        let remaining = TICKS / 2;
        let tiny = TICKS / 4096;
        let largest = TICKS / 8;
        assert!(collapsing(base, adaptive, remaining, tiny, largest));
        assert!(!collapsing(base, None, remaining, tiny, largest));
        assert!(!collapsing(base, Some(base), remaining, tiny, largest));
        assert!(!collapsing(base, adaptive, remaining, tiny, 0));
        assert!(!collapsing(base, adaptive, remaining, tiny, tiny));
        assert!(!collapsing(base, adaptive, tiny, tiny, largest));
        assert!(!collapsing(base, adaptive, remaining, tiny, tiny * 8));
        assert!(!collapsing(base, adaptive, tiny * 64, tiny, largest));
    }

    #[test]
    fn padding_tracks_growth_without_reinflating_the_incoming_box() {
        let start = I::new(-1., 1.);
        let image = I::new(-1.125, 1.25);
        let padded = inflate(image, start);
        assert!(padded.interior(image));
        let extra = padded.upper() - image.upper();
        assert!((extra - 0.15 * 0.375).abs() < 1e-12);
        // Even when the original width would overflow, no old uncertainty
        // is charged again. A genuinely overflowing proposal fails closed.
        let wide = I::symmetric(0.75 * f64::MAX);
        assert!(inflate(wide, wide).interior(wide));
        assert!(!inflate(I::point(f64::MAX), I::ZERO).is_valid());
        assert!(!inflate(I::INVALID, start).is_valid());
    }

    fn two_state_flow(
        source: &str,
        center: &[f64],
        v: &[I],
        config: Integration,
        initial: f64,
        events: &[(f64, f64)],
        taylor_only: bool,
    ) -> (Option<Vec<J>>, usize) {
        use super::super::linear::Transitions;
        use crate::regions::compiler::Equations;
        let eq = Equations::compile(source).unwrap();
        let at = Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: vec![],
            covariates: vec![],
        };
        let params = center
            .iter()
            .enumerate()
            .map(|(i, &x)| J::parameter(x, i, v.len()))
            .collect::<Vec<_>>();
        let segment = Segment {
            rhs: &eq.rhs,
            config,
            params: &params,
            at: &at,
            v,
        };
        let maps = Transitions::new(&eq.rhs, &params, v);
        let mut x = vec![J::zero(v.len()); 2];
        x[0].value = I::point(initial);
        let mut positive = vec![true; 2];
        let mut from = J::constant(I::ZERO);
        let mut attempts = 0;
        for &(end, bolus) in events {
            let to = J::constant(I::point(end));
            // Exercise each individual integrator directly. The public
            // API tests cover the rollback between them.
            let mut mesh = super::super::precision::Mesh {
                dispatch: super::super::precision::Dispatch::Rescue,
                ..Default::default()
            };
            let budget = (&mut attempts, &mut mesh);
            let result = if taylor_only {
                let duration = super::super::clock::duration(&at, &params, v, &from, &to).unwrap();
                segment.advance_taylor(
                    &mut x,
                    &mut positive,
                    &from,
                    duration,
                    (&maps, &segment),
                    budget,
                )
            } else {
                segment.advance(&mut x, &mut positive, &from, &to, (None, &maps), budget)
            };
            if result.is_err() {
                return (None, attempts);
            }
            x[0].value = x[0].value + I::point(bolus);
            from = to;
        }
        (Some(x), attempts)
    }

    #[test]
    fn broad_rational_cell_exits_without_thousands_of_vanishing_steps() {
        let source = r#"
name = saturation
kind = ode
params = k, v, q, half
states = central, peripheral
outputs = cp
c = central / v
transfer = q * (1.0 + 0.1 * time) * (c - peripheral)
dx(central) = -k * c / (half + c) - transfer
dx(peripheral) = transfer
out(cp) = c
"#;
        let center = [0.675, 0.914, 0.311, 0.634];
        let cell = [(0.4, 0.986), (0.85, 1.2), (0.18, 0.55), (0.45, 0.8)];
        let config = Integration {
            order: 10,
            remainder_target: 1e-7,
            max_attempts: 256,
        };
        let run = |width, taylor_only| {
            let v: [I; 4] = std::array::from_fn(|i| {
                (I::new(cell[i].0, cell[i].1) - I::point(center[i])) * I::point(width)
            });
            two_state_flow(
                source,
                &center,
                &v,
                config,
                0.875,
                &[(0.125, 0.), (0.5, 0.), (1., 0.)],
                taylor_only,
            )
        };
        // Exercise the Taylor fallback independently of faster verified routes.
        let (broad, attempts) = run(1., true);
        assert!(
            broad.is_none() && attempts < config.max_attempts,
            "{attempts}"
        );
        // Narrowing the parameter region is sufficient for a valid patch.
        let (narrower, steps) = run(0.75, true);
        assert!(narrower.is_some() && steps < config.max_attempts, "{steps}");
        // The signed transfer route can now enclose even the broad box.
        let (enclosed, steps) = run(1., false);
        assert!(enclosed.is_some() && steps < config.max_attempts, "{steps}");
    }

    #[test]
    fn stiff_time_dependent_input_and_repeated_dose_keep_the_exact_trajectory() {
        let source = r#"
name = two_rates
kind = ode
params = p
states = fast, slow
outputs = cp
dx(fast) = -256.0 * (fast - p - time)
dx(slow) = fast - slow
out(cp) = slow
"#;
        let config = Integration {
            order: 10,
            remainder_target: 1e-11,
            ..Integration::default()
        };
        let (answer, steps) = two_state_flow(
            source,
            &[0.5],
            &[I::symmetric(0.25)],
            config,
            1.,
            &[(0.5, 1.), (1., 0.)],
            false,
        );
        let answer = answer.unwrap();
        // Many small, valid steps must be allowed after both doses.
        assert!(steps > 128 && steps < config.max_attempts, "{steps}");
        for p in [0.25, 0.5, 0.75] {
            let a = p - 1. / 256.;
            let decay = |t: f64| (-t).exp();
            let fast = a + 1. + (1. - a) * decay(256.) + decay(128.);
            let slow = a * (1. - decay(1.))
                + decay(1.)
                + ((1. - a) * (decay(1.) - decay(256.)) + decay(0.5) - decay(128.)) / 255.;
            for (state, expected) in answer.iter().zip([fast, slow]) {
                let x = state.range(&[I::point(p - 0.5)]);
                assert!(
                    x.contains(expected) && x.upper() - x.lower() < 1e-7,
                    "{x:?} versus {expected}"
                );
            }
        }
    }

    #[test]
    fn non_dyadic_prefix_scales_signed_mixed_tail_and_control_weight() {
        let config = Integration {
            order: 2,
            remainder_target: 2.,
            ..Integration::default()
        };
        let mut tail = J::zero(2);
        // Initial value zero, mixed coefficient −19^3. The projection
        // weight 2*(1/2)*(1/4) is 1/4, so the accepted integer u obeys
        // u^3/4 <= 2. A single copy of C01 would underestimate the size.
        tail.curvature[1] = I::point(-6859.);
        let initial = [J::zero(2)];
        let r = [0.5, 0.25];
        let mut tails = [tail];
        let e = relative_tail(&tails, &initial, &r).unwrap();
        assert!((1714.75..1714.76).contains(&e));
        let (u, _, ratio) = prefix(&mut tails, &initial, &r, 19, config, 1.25).unwrap();
        assert!(u > 0 && u < 19 && (ratio * I::point(19.)).contains(u as f64));
        assert!(tails[0].curvature[1].contains(-(u as f64).powi(3)));
        assert!(relative_tail(&tails, &initial, &r).unwrap() <= config.remainder_target);
    }

    #[test]
    fn shorter_polynomial_keeps_a_parameter_dependent_duration() {
        // x' = t²/p, t0 = 1, duration = p. At a fraction a of the full
        // duration the exact value is a + p*a² + p²*a³/3. With order 2
        // the cubic term lives entirely in the rescaled integral tail.
        let rhs = Program {
            ops: vec![
                Op::Constant(0.),
                Op::Time,
                Op::Square(1),
                Op::Parameter(0),
                Op::Div(2, 3),
            ],
            results: vec![4],
        };
        let at = Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: vec![],
            covariates: vec![],
        };
        let params = [J::parameter(2., 0, 1)];
        let segment = Segment {
            rhs: &rhs,
            params: &params,
            at: &at,
            config: Integration {
                order: 2,
                remainder_target: 0.1,
                ..Integration::default()
            },
            v: &[I::ZERO],
        };
        let x = [J::zero(1)];
        let t = J::constant(I::ONE);
        let h = &params[0];
        let radii = segment.control_radii();
        assert_eq!(radii, [1.]);
        assert!(segment.step(&x, &[true], &t, h).is_none());
        let trial = segment
            .trial(&x, &[true], &t, h, (19, 1.25), &radii)
            .unwrap();
        assert!(trial.used > 0 && trial.used < 19);
        let a = trial.used as f64 / 19.;
        let end = &trial.step.end[0];
        assert!(end.value.contains(a + 2. * a * a + 4. * a.powi(3) / 3.));
        assert!(end.gradient[0].contains(a * a + 4. * a.powi(3) / 3.));
        assert!(end.curvature[0].contains(a.powi(3) / 3.));
        // A time-constant denominator still has to clear its domain check.
        let singular = Segment {
            v: &[I::new(-2., 0.)],
            ..segment
        };
        assert!(singular
            .trial(&x, &[true], &t, h, (19, 1.25), &[2.])
            .is_none());
    }

    #[test]
    fn zero_tail_minimum_step_and_nonfinite_controls() {
        let tiny = f64::from_bits(1);
        let config = Integration {
            remainder_target: tiny,
            ..Integration::default()
        };
        let x = [J::zero(0)];
        let mut tails = [J::constant(I::ZERO)];
        assert_eq!(
            prefix(&mut tails, &x, &[], TICKS, config, 1.25),
            Some((TICKS, TICKS, I::ONE))
        );
        tails[0].value = I::point(tiny);
        assert!(prefix(&mut tails, &x, &[], 1, config, 1.25).is_some());
        // The bridge requests exactly one tick. A failed tail check cannot
        // substitute a fraction of that step, even under extreme ratios.
        tails[0].value = I::ONE;
        assert!(prefix(&mut tails, &x, &[], 1, config, 1.25).is_none());
        assert!(prefix(&mut tails, &x, &[], TICKS, config, 1.25).is_none());
        let mut overflow = J::zero(1);
        overflow.gradient[0] = I::point(f64::MAX);
        assert!(relative_tail(&[overflow], &[J::zero(1)], &[2.]).is_none());
        assert!(relative_tail(&[J::constant(I::INVALID)], &x, &[]).is_none());
    }
}
