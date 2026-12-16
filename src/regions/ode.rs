//! Validated Taylor integration on one smooth part of a dosing schedule.
//! A trial step must first enclose the entire solution, including all
//! intermediate times. Agreement between two step sizes is not a bound.
use super::{affine::A, compiler::Program, series::Inputs, Interval as I, RegionError, Result};

/// Limits apply separately to a subject in each region. The Taylor
/// remainder is always retained even when below the requested step target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Integration {
    /// Time polynomial degree in 2..=16.
    pub order: usize,
    /// Local time-step accuracy target. Taylor steps scale by the larger
    /// of one and the initial state magnitude. Verified collocation uses
    /// the larger of the polynomial magnitude and the largest accepted
    /// endpoint magnitude on this event segment, the latter capped at one.
    /// This is a mesh control. The returned intervals include propagated
    /// errors and parameter variation and may be wider than this target.
    pub remainder_target: f64,
    /// Includes failed step attempts, across all occasions of a subject.
    pub max_attempts: usize,
}

impl Default for Integration {
    fn default() -> Self {
        Self {
            order: 8,
            remainder_target: 1e-12,
            max_attempts: 8192,
        }
    }
}

impl Integration {
    pub(super) fn validate(&self) -> Result<()> {
        if !(2..=16).contains(&self.order)
            || !self.remainder_target.is_finite()
            || self.remainder_target <= 0.
            || self.max_attempts == 0
        {
            return Err(RegionError::Invalid("invalid integration settings".into()));
        }
        Ok(())
    }
}

pub(super) struct Segment<'a> {
    pub rhs: &'a Program,
    pub params: &'a [A],
    pub rates: &'a [I],
    pub covariates: &'a [(I, I)],
    pub config: Integration,
}

impl Segment<'_> {
    pub fn advance(&self, x: &mut Vec<A>, from: &A, to: &A, attempts: &mut usize) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        let duration = to.sub(from);
        if !duration.range().is_valid() || duration.range().lower() <= 0. {
            return Err(RegionError::Unresolved("uncertain event order".into()));
        }
        // Split a normalized clock, never a nominal absolute event time.
        // Dyadic fractions at depth <= 32 are exact binary64 numbers.
        // Every trajectory keeps its own correlated start and duration.
        let mut stack = vec![(0_f64, 1_f64, 0_usize)];
        while let Some((a, b, depth)) = stack.pop() {
            let time = from.add(&duration.scale(I::point(a)));
            let dt = duration.scale(I::point(b - a));
            if *attempts >= self.config.max_attempts {
                return Err(RegionError::Unresolved(format!(
                    "integration budget exhausted near t={}",
                    time.range().midpoint()
                )));
            }
            *attempts += 1;
            if let Some(y) = self.step(x, time.clone(), &dt) {
                *x = y;
            } else {
                let m = a.midpoint(b);
                if depth >= 32 || !(a < m && m < b) {
                    return Err(RegionError::Unresolved(format!(
                        "tube, domain or step failure near t={}",
                        time.range().midpoint()
                    )));
                }
                stack.push((m, b, depth + 1));
                stack.push((a, m, depth + 1));
            }
        }
        Ok(())
    }
    fn step(&self, x: &[A], time: A, dt: &A) -> Option<Vec<A>> {
        let h = dt.range();
        if !h.is_valid() || h.lower() <= 0. {
            return None;
        }
        let order = self.config.order;
        let params = self.params.iter().map(A::forget).collect::<Vec<_>>();
        let broad = Inputs {
            time: A::constant(time.range() + I::new(0., h.upper())),
            parameters: &params,
            covariates: self.covariates,
            rates: self.rates,
        };
        let tube = self.tube(x, h, &broad)?;
        // For each component the omitted term is h^(p+1) times coefficient
        // p+1 at an unknown intermediate time and the true state there.
        let bounds = self.rhs.flow(&tube, &broad, order + 1)?;
        let hp = (0..=order).fold(I::ONE, |acc, _| acc * h);
        let mut remainders = Vec::with_capacity(x.len());
        for (coeffs, initial) in bounds.iter().zip(x) {
            let tail = coeffs[order + 1].range() * hp;
            if !tail.is_valid()
                || tail.magnitude()
                    > self.config.remainder_target * initial.range().magnitude().max(1.)
            {
                return None;
            }
            remainders.push(tail);
        }
        let d = self.params.iter().map(|p| p.b.len()).max().unwrap_or(0);
        let lifted = x
            .iter()
            .enumerate()
            .map(|(i, s)| s.lift(d, i))
            .collect::<Vec<_>>();
        let start = Inputs {
            time,
            parameters: self.params,
            covariates: self.covariates,
            rates: self.rates,
        };
        let coeffs = self.rhs.flow(&lifted, &start, order)?;
        let mut out = Vec::with_capacity(x.len());
        for (terms, tail) in coeffs.into_iter().zip(remainders) {
            let mut y = terms
                .iter()
                .rev()
                .fold(A::zero(), |r, c| r.mul(dt).add(c))
                .project(d);
            y.a = y.a + tail;
            // Do not repeatedly amplify last-bit uncertainty in slopes
            // under stable dynamics. Move it into the lifted remainder.
            for b in &mut y.b {
                let m = I::point(b.midpoint());
                y.a = y.a + I::symmetric((*b - m).magnitude());
                *b = m;
            }
            if !y.range().is_valid() {
                return None;
            }
            out.push(y);
        }
        Some(out)
    }

    fn tube(&self, x: &[A], h: I, inputs: &Inputs<'_>) -> Option<Vec<A>> {
        let initial = x.iter().map(A::range).collect::<Vec<_>>();
        let mut tube = x.iter().map(A::forget).collect::<Vec<_>>();
        let elapsed = I::new(0., h.upper());
        for _ in 0..12 {
            let dx = self.rhs.evaluate(&tube, inputs)?;
            let mut enclosed = true;
            let mut next = Vec::with_capacity(x.len());
            for ((x0, old), f) in initial.iter().zip(&tube).zip(dx) {
                let image = *x0 + elapsed * f.range();
                if !image.is_valid() {
                    return None;
                }
                enclosed &= old.a.interior(image);
                let width = image.upper() - image.lower();
                let padding = 0.125 * width + 1e-14 * image.magnitude().max(1.);
                let cover = image + I::symmetric(padding);
                if !cover.is_valid() {
                    return None;
                }
                next.push(A::constant(cover));
            }
            // Strict inclusion, smooth RHS and compact tube exclude a
            // first exit and ensure existence through the whole step.
            if enclosed {
                return Some(tube);
            }
            tube = next;
        }
        None
    }
}
