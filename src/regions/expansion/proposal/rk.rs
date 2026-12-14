//! Dormand–Prince 5(4), with FSAL reuse inside a fixed schedule piece.
//! Every state and every requested derivative participates in acceptance.
use super::{Result, Settings, Tape, Unresolved, Unsupported};

const STAGES: [(f64, &[f64]); 6] = [
    (1. / 5., &[1. / 5.]),
    (3. / 10., &[3. / 40., 9. / 40.]),
    (4. / 5., &[44. / 45., -56. / 15., 32. / 9.]),
    (
        8. / 9.,
        &[
            19372. / 6561.,
            -25360. / 2187.,
            64448. / 6561.,
            -212. / 729.,
        ],
    ),
    (
        1.,
        &[
            9017. / 3168.,
            -355. / 33.,
            46732. / 5247.,
            49. / 176.,
            -5103. / 18656.,
        ],
    ),
    (
        1.,
        &[
            35. / 384.,
            0.,
            500. / 1113.,
            125. / 192.,
            -2187. / 6784.,
            11. / 84.,
        ],
    ),
];
const ERROR: [f64; 7] = [
    71. / 57600.,
    0.,
    -71. / 16695.,
    71. / 1920.,
    -17253. / 339200.,
    22. / 525.,
    -1. / 40.,
];
pub(super) const ATOL: f64 = 1e-10;
pub(super) const RTOL: f64 = 2e-8;

/// Keep the absolute tolerance in the local units of each state and
/// derivative. A tiny compartment can be measured with a large gain.
/// Carry the scale over ordinary observation times, but reset it on
/// every occasion. Only an unscaled, previously zero channel needs a pilot.
#[derive(Clone)]
pub(super) struct Amplitudes {
    stride: usize,
    levels: Vec<f64>,
}

impl Amplitudes {
    pub fn new(size: usize, stride: usize) -> Self {
        Self {
            stride,
            levels: vec![0.; size],
        }
    }
    pub fn reset(&mut self, x: &[f64]) {
        self.levels.fill(0.);
        self.observe(x);
    }
    pub fn observe(&mut self, x: &[f64]) {
        for (row, data) in self
            .levels
            .chunks_exact_mut(self.stride)
            .zip(x.chunks_exact(self.stride))
        {
            for (record, &v) in row.iter_mut().zip(data) {
                *record = (*record).max(v.abs()).max(data[0].abs()).min(1.);
            }
        }
    }
    pub fn restrict(&self, narrow: &mut Self, channels: &[usize]) {
        for (src, dst) in self
            .levels
            .chunks_exact(self.stride)
            .zip(narrow.levels.chunks_exact_mut(narrow.stride))
        {
            for (v, &j) in dst.iter_mut().zip(channels) {
                *v = src[j];
            }
        }
    }
    pub fn merge(&mut self, narrow: &Self, channels: &[usize]) {
        for (dst, src) in self
            .levels
            .chunks_exact_mut(self.stride)
            .zip(narrow.levels.chunks_exact(narrow.stride))
        {
            for (&j, &v) in channels.iter().zip(src) {
                dst[j] = v;
            }
            for k in 1..self.stride {
                dst[k] = dst[k].max(dst[0]);
            }
        }
    }
    // A solution behaving as t^alpha at a zero initial condition can
    // have non-vanishing *relative* error at every first step. Retain
    // the first plausible estimate of its scale while reducing h.
    #[inline]
    pub fn pilot(&mut self, j: usize, norm: f64, error: f64) {
        if self.levels[j] == 0. && error.abs() <= 0.25 * norm {
            self.levels[j] = norm.min(1.);
        }
    }
    #[inline]
    pub fn scale(&self, j: usize, norm: f64) -> f64 {
        ATOL * self.levels[j].max(norm).clamp(f64::MIN_POSITIVE, 1.) + RTOL * norm
    }
}

#[derive(Clone)]
pub(super) struct Stepper<'a> {
    amplitudes: Amplitudes,
    stiff: Option<Box<super::radau::Nonlinear<'a>>>,
    k: [Vec<f64>; 7],
    trial: Vec<f64>,
    difference: Vec<f64>,
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    if a != 0. {
        for (u, &v) in y.iter_mut().zip(x) {
            *u += a * v;
        }
    }
}

impl<'a> Stepper<'a> {
    pub fn new(n: usize, stride: usize, stiff: Option<Box<super::radau::Nonlinear<'a>>>) -> Self {
        Self {
            stiff,
            amplitudes: Amplitudes::new(n, stride),
            k: std::array::from_fn(|_| vec![0.; n]),
            trial: vec![0.; n],
            difference: vec![0.; n],
        }
    }

    pub fn reset(&mut self, x: &[f64]) {
        self.amplitudes.reset(x);
    }

    fn trial_step(
        &mut self,
        field: &mut Tape<'_>,
        x: &[f64],
        at: &Settings,
        t: f64,
        h: f64,
    ) -> f64 {
        for (s, &(c, row)) in STAGES.iter().enumerate() {
            self.trial.copy_from_slice(x);
            for (&a, k) in row.iter().zip(&self.k) {
                axpy(&mut self.trial, h * a, k);
            }
            if !field.stage(at, t + c * h, &self.trial, &mut self.k[s + 1]) {
                return f64::INFINITY;
            }
        }
        self.difference.fill(0.);
        for (a, k) in ERROR.into_iter().zip(&self.k) {
            axpy(&mut self.difference, h * a, k);
        }
        let mut worst = 0_f64;
        for (j, ((&a, &b), &err)) in x.iter().zip(&self.trial).zip(&self.difference).enumerate() {
            if !b.is_finite() || !err.is_finite() {
                return f64::INFINITY;
            }
            let norm = a.abs().max(b.abs());
            self.amplitudes.pilot(j, norm, err);
            let scale = self.amplitudes.scale(j, norm);
            worst = worst.max(err.abs() / scale);
        }
        worst
    }

    pub fn advance(
        &mut self,
        field: &mut Tape<'_>,
        x: &mut [f64],
        at: &Settings,
        duration: f64,
        attempts: &mut usize,
        limit: usize,
    ) -> Result<()> {
        if x.is_empty() {
            return Ok(());
        }
        let origin = at.time.range().midpoint();
        if !duration.is_finite() || duration <= 0. || !origin.is_finite() {
            return Err(Unresolved("ODE proposal event spacing".into()));
        }
        field.at(at, x)?;
        field.read_all(&mut self.k[0]);
        if self.k[0].iter().any(|a| !a.is_finite()) {
            return Err(Unresolved("nonfinite initial ODE sensitivities".into()));
        }
        // Resolve an initial transient by cheap explicit steps, then
        // switch once explicit stability would dictate the work.
        let mut stiff = self
            .stiff
            .as_mut()
            .and_then(|s| s.prepare(at, x, duration, limit.saturating_sub(*attempts)));
        self.amplitudes.observe(x);
        let first = *attempts;
        let mut elapsed = 0.;
        let mut h = stiff.map_or(duration.min(0.1), |r| 0.25 / r);
        let mut rejected = false;
        while elapsed < duration {
            if *attempts >= limit || elapsed + h <= elapsed || !h.is_finite() {
                return Err(Unresolved("ODE proposal step or precision limit".into()));
            }
            if let Some(rate) = stiff {
                if h * rate >= 1.35 || *attempts - first >= 36 {
                    let span = (elapsed, duration - elapsed, h * 3.);
                    let suffix = self.stiff.as_mut().unwrap();
                    suffix.start_from(&self.amplitudes);
                    if suffix.try_advance(field, x, at, span, attempts, limit) {
                        suffix.finish_into(&mut self.amplitudes);
                        return Ok(());
                    }
                    // Restore FSAL from the last accepted explicit endpoint.
                    stiff = None;
                    if *attempts >= limit {
                        return Err(Unresolved("ODE proposal step limit".into()));
                    }
                }
            }
            *attempts += 1;
            let error = self.trial_step(field, x, at, origin + elapsed, h);
            let mut factor = (0.9 * error.powf(-0.2)).clamp(0.1, 5.);
            if error <= 1. {
                if field.flat_root(x, &self.trial) {
                    return Err(Unsupported(
                        "persistent zero beneath fractional power".into(),
                    ));
                }
                x.copy_from_slice(&self.trial);
                self.amplitudes.observe(x);
                self.k.swap(0, 6);
                if h >= duration - elapsed {
                    break;
                }
                elapsed += h;
                if rejected {
                    factor = factor.min(1.);
                }
                rejected = false;
            } else {
                rejected = true;
            }
            h = (h * factor).min(duration - elapsed);
        }
        Ok(())
    }
}
