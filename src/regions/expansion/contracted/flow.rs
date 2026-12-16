//! Validated normalized time steps on a fixed event calendar. For every
//! displacement the anchor, gradient and finite residual solve an augmented
//! ODE. Picard inclusion and the time Taylor remainder cover all three.
use super::super::{
    flow::inflate,
    series::{Arithmetic, Inputs},
    Program, Result, Settings, Unresolved, I, J,
};
use super::algebra::{Affine, Contract, Core, Term};
use crate::regions::Integration;

const TICKS: u64 = 1 << 32;

pub(super) struct Segment<'a> {
    pub rhs: &'a Program,
    pub params: &'a [J],
    pub at: &'a Settings,
    pub v: &'a [I],
    pub config: Integration,
}

// The trial mesh is a numerical choice. Every accepted step still
// carries the full directed enclosure of its own integral remainder.
fn error(tails: &[Affine], x: &[Affine], radii: &[I]) -> Option<f64> {
    let mut worst = 0_f64;
    for (tail, initial) in tails.iter().zip(x) {
        let mut size = I::point(tail.value.magnitude()) + I::point(tail.remainder.magnitude());
        for (&g, &radius) in tail.gradient.iter().zip(radii) {
            size = size + I::point(g.magnitude()) * radius;
        }
        let relative = size / I::point(initial.value.magnitude().max(1.));
        if !relative.is_valid() {
            return None;
        }
        worst = worst.max(relative.upper());
    }
    Some(worst)
}

fn prefix(
    tails: &mut [Affine],
    x: &[Affine],
    radii: &[I],
    ticks: u64,
    config: Integration,
) -> Option<(u64, u64, I)> {
    let estimate = error(tails, x, radii)?;
    let target = config.remainder_target;
    let rate = if estimate == 0. {
        2.
    } else {
        (target / estimate).powf(1. / (config.order + 1) as f64)
    };
    let next = ((1.25 * rate).clamp(0.1, 2.) * ticks as f64) as u64;
    let next = next.clamp(1, TICKS);
    if estimate <= target {
        return Some((ticks, next, I::ONE));
    }
    let used = (0.99 * rate * ticks as f64) as u64;
    if used == 0 || used >= ticks {
        return None;
    }
    // The full tube encloses this prefix too. Reparameterizing multiplies
    // every degree p+1 term by the same positive factor (used/ticks)^(p+1).
    let fraction = I::point(used as f64) / I::point(ticks as f64);
    let factor = (0..=config.order).fold(I::ONE, |x, _| x * fraction);
    for t in &mut *tails {
        t.scale(factor);
    }
    (error(tails, x, radii)? <= target).then_some((used, next, fraction))
}

impl Segment<'_> {
    fn run(
        &self,
        code: &Program,
        initial: impl Iterator<Item = Core>,
        algebra: &Contract<'_>,
        time: I,
        h: I,
        order: usize,
    ) -> Option<Vec<Vec<Term>>> {
        if !time.is_valid() || !h.is_valid() {
            return None;
        }
        Inputs {
            params: self.params,
            at: self.at,
            time: &J::constant(time),
            h: &J::constant(h),
            // A nonsmooth branch or singular startup is left unresolved.
            nonnegative: &[],
        }
        .run_with(code, initial, algebra, order)
    }

    pub fn eval(&self, code: &Program, x: &[Affine], time: I, h: I) -> Option<Vec<Affine>> {
        let plain = Contract {
            v: self.v,
            delta: &[],
        };
        self.run(code, x.iter().cloned().map(Core::plain), &plain, time, h, 0)?
            .into_iter()
            .map(|mut row| Some(row.pop()?.into_value()))
            .collect()
    }

    fn tube(&self, x: &[Affine], slab: I, h: I) -> Option<Vec<Affine>> {
        let mut tube = x.to_vec();
        let elapsed = I::new(0., 1.) * h;
        for _ in 0..14 {
            let f = self.eval(self.rhs, &tube, slab, h)?;
            let mut inside = true;
            let mut next = Vec::with_capacity(x.len());
            for ((initial, old), rhs) in x.iter().zip(&tube).zip(f) {
                let mut image = initial.clone();
                image.axpy(elapsed, &rhs);
                image.visit(old, |w, prev| {
                    inside &= prev.interior(w);
                    w
                });
                image.visit(initial, inflate);
                if !image.range(self.v).is_valid() {
                    return None;
                }
                next.push(image);
            }
            if inside {
                return Some(tube);
            }
            tube = next;
        }
        None
    }

    fn trial(
        &self,
        x: &[Affine],
        time: I,
        h: I,
        ticks: u64,
        radii: &[I],
    ) -> Option<(Vec<Affine>, u64, u64)> {
        let order = self.config.order;
        let slab = time + I::new(0., 1.) * h;
        let enclosure = self.tube(x, slab, h)?;
        let broad = Contract {
            v: self.v,
            delta: &[],
        };
        let high = self.run(
            self.rhs,
            enclosure.into_iter().map(Core::plain),
            &broad,
            slab,
            h,
            order + 1,
        )?;
        let mut tails = high
            .into_iter()
            .map(|mut row| {
                let mut tail = row.pop()?.into_value();
                tail.dense(self.v.len());
                Some(tail)
            })
            .collect::<Option<Vec<_>>>()?;
        let (used, next, fraction) = prefix(&mut tails, x, radii, ticks, self.config)?;

        // Keep signed dependence on each incoming state until all powers
        // of normalized time have been summed. The tail itself has already
        // been bounded over the entire verified slab.
        let delta = x
            .iter()
            .map(|z| z.map(|u| u - I::point(u.midpoint())))
            .collect::<Vec<_>>();
        let center = Contract {
            v: self.v,
            delta: &delta,
        };
        let initial = x.iter().enumerate().map(|(i, state)| {
            let mut transfer = vec![I::ZERO; x.len()];
            transfer[i] = I::ONE;
            Core {
                base: state.map(|u| I::point(u.midpoint())),
                transfer,
            }
        });
        let terms = self.run(self.rhs, initial, &center, time, h * fraction, order)?;
        let mut end = Vec::with_capacity(x.len());
        for (row, tail) in terms.into_iter().zip(tails) {
            let mut total = Core::plain(tail);
            for t in row.into_iter().rev() {
                total.axpy(I::ONE, &t.core);
            }
            end.push(center.finish(total)?.into_value());
        }
        Some((end, used, next))
    }

    pub fn advance(
        &self,
        x: &mut Vec<Affine>,
        from: I,
        duration: I,
        attempts: &mut usize,
    ) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        if !duration.is_valid() || duration.lower() <= 0. {
            return Err(Unresolved("nonpositive contracted duration".into()));
        }
        // A singularity at the incoming state cannot be repaired by
        // halving the step. Never apply the no-step zero-power rule here.
        if self.eval(self.rhs, x, from, I::ONE).is_none() {
            return Err(Unresolved("contracted ODE startup or domain".into()));
        }
        let radii = self
            .v
            .iter()
            .map(|u| {
                I::point(if u.magnitude() <= 4. * f64::EPSILON {
                    1.
                } else {
                    u.magnitude().max(1e-3)
                })
            })
            .collect::<Vec<_>>();
        let (mut start, mut ticks) = (0, TICKS);
        while start < TICKS {
            if *attempts >= self.config.max_attempts {
                return Err(Unresolved("contracted integration budget".into()));
            }
            *attempts += 1;
            ticks = ticks.min(TICKS - start);
            let time = from + duration * I::point(start as f64 / TICKS as f64);
            let h = duration * I::point(ticks as f64 / TICKS as f64);
            if let Some((end, used, next)) = self.trial(x, time, h, ticks, &radii) {
                *x = end;
                start += used;
                ticks = next;
            } else if ticks > 1 {
                ticks /= 2;
            } else {
                return Err(Unresolved("contracted tube, tail, or smoothness".into()));
            }
        }
        Ok(())
    }
}
