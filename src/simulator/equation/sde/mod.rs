//! Stochastic models simulated with particles.
//!
//! [`SDE`] pairs an [`SdeModel`] with a particle count, a random seed and a
//! cache for caller-defined summaries. Between events every particle
//! advances with adaptive Euler-Maruyama steps. At each observation a
//! visitor may provide weights for systematic resampling.
//!
//! Simulation is deterministic: the random streams depend only on the seed,
//! the subject and the event being simulated, never on the parameters. Two
//! support points are therefore compared under the same noise, and repeated
//! calls return the same result.

mod em;
mod native;

pub use native::NativeSde;

use diffsol::{NalgebraContext, Vector};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use em::EmScratch;

use super::model::{
    fill_active_rates, prepare_occasion, with_subject_context, InfusionDose, Model, Step,
};
use super::{
    salted_parameters_hash, Cache, Equation, ParticleAction, PredictionVisitor, Predictions,
    ValidatedModelMetadata,
};
use crate::prelude::simulator::Prediction;
use crate::simulator::cache::{ParticleSummaryCache, DEFAULT_CACHE_SIZE};
use crate::simulator::V;
use crate::{Covariates, Occasion, PharmsolError, Subject};

/// Model functions for an [`SDE`].
pub trait SdeModel: Model {
    /// Write the drift of `x` at `time` into `dx`, which is zeroed on entry.
    #[allow(clippy::too_many_arguments)]
    fn drift(
        &self,
        ws: &mut Self::Workspace,
        time: f64,
        x: &V,
        p: &V,
        cov: &Covariates,
        rates: &V,
        dx: &mut V,
    ) -> Result<(), PharmsolError>;

    /// Write the diffusion of each state at `time` into `sigma`, which is
    /// zeroed on entry. Each state receives independent noise.
    #[allow(clippy::too_many_arguments)]
    fn diffusion(
        &self,
        ws: &mut Self::Workspace,
        time: f64,
        x: &V,
        p: &V,
        cov: &Covariates,
        rates: &V,
        sigma: &mut V,
    ) -> Result<(), PharmsolError>;
}

/// An [`SdeModel`] simulated with particles, with a cache for visitor summaries.
///
/// Caching is on by default; see [`Cache`]. Clones share the cache.
#[derive(Clone, Debug)]
pub struct SDE<M = NativeSde> {
    model: M,
    nparticles: usize,
    seed: u64,
    cache: Option<ParticleSummaryCache>,
}

impl<M: SdeModel> SDE<M> {
    /// Wrap a model with `nparticles` particles, the default seed and the
    /// default cache.
    pub fn from_model(model: M, nparticles: usize) -> Self {
        Self {
            model,
            nparticles,
            seed: 0,
            cache: Some(ParticleSummaryCache::new(DEFAULT_CACHE_SIZE)),
        }
    }

    /// The model functions.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Mutable access to the model functions.
    ///
    /// Cached results were computed with the old model, so this equation
    /// switches to a fresh, empty cache of the same size (clones keep theirs).
    pub(crate) fn model_mut(&mut self) -> &mut M {
        self.cache = self.cache.as_ref().map(|cache| cache.emptied());
        &mut self.model
    }

    /// Number of particles.
    pub fn nparticles(&self) -> usize {
        self.nparticles
    }

    /// The random seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Swap in a model with a different particle count, keeping the seed and
    /// the (shared) cache. Cache keys include the particle count.
    #[cfg(feature = "dsl")]
    pub(crate) fn with_model(mut self, model: M, nparticles: usize) -> Self {
        self.model = model;
        self.nparticles = nparticles;
        self
    }

    /// Use a different random seed.
    ///
    /// Results are deterministic for a given seed; change it to draw an
    /// independent set of particle paths.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn parameter_index(&self, name: &str) -> Option<usize> {
        self.model.metadata()?.parameter_index(name)
    }

    pub fn covariate_index(&self, name: &str) -> Option<usize> {
        self.model.metadata()?.covariate_index(name)
    }

    pub fn state_index(&self, name: &str) -> Option<usize> {
        self.model.metadata()?.state_index(name)
    }

    /// Simulate a subject's particles; see [`Mode`].
    fn run_particles(
        &self,
        subject: &Subject,
        parameters: &[f64],
        mut mode: Mode,
    ) -> Result<ParticleRun, PharmsolError> {
        let in_context = |error| with_subject_context(&self.model, error, subject.id(), parameters);
        if self.nparticles == 0 {
            return Err(PharmsolError::OtherError(
                "an SDE needs at least one particle".to_string(),
            ));
        }
        self.model
            .check_parameters(parameters)
            .map_err(in_context)?;

        let p = V::from_vec(parameters.to_vec(), NalgebraContext::new());
        let mut run = ParticleRun {
            predictions: Vec::new(),
            streams: RandomStreams::new(self.seed, subject.hash()),
            finished: false,
        };
        for occasion in subject.occasions() {
            self.simulate_occasion(occasion, &p, &mut mode, &mut run)
                .map_err(in_context)?;
            if run.finished {
                break;
            }
        }
        Ok(run)
    }

    fn simulate_occasion(
        &self,
        occasion: &Occasion,
        p: &V,
        mode: &mut Mode<'_>,
        run: &mut ParticleRun,
    ) -> Result<(), PharmsolError> {
        let covariates = occasion.covariates();
        let mut ws = self.model.workspace();
        let schedule = prepare_occasion(&self.model, &mut ws, occasion, p)?;
        let mut initial = V::zeros(self.model.nstates(), NalgebraContext::new());
        self.model.init(&mut ws, 0.0, p, covariates, &mut initial)?;
        let mut particles = vec![initial; self.nparticles];
        let mut rates = V::zeros(self.model.ninputs(), NalgebraContext::new());
        let mut y = V::zeros(self.model.noutputs(), NalgebraContext::new());

        for (index, step) in schedule.steps.iter().enumerate() {
            match *step {
                Step::Bolus {
                    time,
                    input,
                    amount,
                } => {
                    for particle in &mut particles {
                        self.model
                            .bolus(&mut ws, time, particle, p, covariates, input, amount)?;
                    }
                }
                // Infusions enter through the rates the drift receives.
                Step::Infusion(_) => {}
                Step::Observation { observation, outeq } => {
                    fill_active_rates(&schedule.infusions, observation.time(), &mut rates);
                    let first = run.predictions.len();
                    for particle in &particles {
                        y.fill(0.0);
                        self.model.outputs(
                            &mut ws,
                            observation.time(),
                            particle,
                            p,
                            covariates,
                            &rates,
                            &mut y,
                        )?;
                        run.predictions.push(
                            observation
                                .to_prediction(y[outeq], particle.batch_as_slice(0).to_vec()),
                        );
                    }

                    if let Some(indices) = mode.observe(run, first)? {
                        particles = indices.iter().map(|&i| particles[i].clone()).collect();
                    }
                    if matches!(mode, Mode::Visit { retain: false, .. }) {
                        run.predictions.truncate(first);
                    }
                    if run.finished {
                        return Ok(());
                    }
                }
            }

            if let Some(next) = schedule.steps.get(index + 1) {
                self.advance(
                    &mut particles,
                    p,
                    covariates,
                    &schedule.infusions,
                    step.time(),
                    next.time(),
                    run.streams.next_seed(),
                )?;
            }
        }
        Ok(())
    }

    /// Advance every particle from `start` to `end`, in parallel.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &self,
        particles: &mut [V],
        p: &V,
        covariates: &Covariates,
        infusions: &[InfusionDose],
        start: f64,
        end: f64,
        seed: u64,
    ) -> Result<(), PharmsolError> {
        if start == end {
            return Ok(());
        }

        let model = &self.model;
        particles.par_iter_mut().enumerate().try_for_each_init(
            || ParticleScratch::new(model),
            |scratch, (index, particle)| {
                let ParticleScratch { ws, rates, em } = scratch;
                let mut rng = StdRng::seed_from_u64(mix(seed, index as u64));
                // Drift and diffusion are evaluated one after the other, never
                // at once, so they can share the workspace and rates.
                let shared = std::cell::RefCell::new((ws, rates));
                let mut drift = |time: f64, x: &V, dx: &mut V| {
                    let (ws, rates) = &mut *shared.borrow_mut();
                    fill_active_rates(infusions, time, rates);
                    model.drift(ws, time, x, p, covariates, rates, dx)
                };
                let mut diffusion = |time: f64, x: &V, sigma: &mut V| {
                    let (ws, rates) = &mut *shared.borrow_mut();
                    fill_active_rates(infusions, time, rates);
                    model.diffusion(ws, time, x, p, covariates, rates, sigma)
                };
                em::advance(
                    &mut drift,
                    &mut diffusion,
                    particle,
                    start,
                    end,
                    &mut rng,
                    em,
                )
            },
        )
    }

    fn run_visitor<T: PredictionVisitor>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        visitor: &mut T,
        retain: bool,
    ) -> Result<ParticleRun, T::Error> {
        // Stop before advancing or drawing again if the callback failed.
        let mut outcome = Ok(());
        let mut visit = |column: &[Prediction]| match visitor.particles(column) {
            Ok(action) => action,
            Err(error) => {
                outcome = Err(error);
                ParticleAction::Stop
            }
        };
        let run = self.run_particles(
            subject,
            parameters,
            Mode::Visit {
                visit: &mut visit,
                retain,
            },
        )?;
        outcome.map(|()| run)
    }
}

enum Mode<'a> {
    Predict,
    Visit {
        visit: &'a mut dyn FnMut(&[Prediction]) -> ParticleAction,
        retain: bool,
    },
}

impl Mode<'_> {
    fn observe(
        &mut self,
        run: &mut ParticleRun,
        first: usize,
    ) -> Result<Option<Vec<usize>>, PharmsolError> {
        let Self::Visit { visit, .. } = self else {
            return Ok(None);
        };
        let column = &run.predictions[first..];
        match visit(column) {
            ParticleAction::Skip => Ok(None),
            ParticleAction::Stop => {
                run.finished = true;
                Ok(None)
            }
            ParticleAction::Resample(mut weights) => {
                normalize(&mut weights, column.len())?;
                Ok(Some(systematic_resample(&weights, &mut run.streams.next())))
            }
        }
    }
}

/// Buffers one rayon worker reuses across the particles it advances.
struct ParticleScratch<W> {
    ws: W,
    rates: V,
    em: EmScratch,
}

impl<W> ParticleScratch<W> {
    fn new<M: Model<Workspace = W>>(model: &M) -> Self {
        Self {
            ws: model.workspace(),
            rates: V::zeros(model.ninputs(), NalgebraContext::new()),
            em: EmScratch::new(model.nstates()),
        }
    }
}

/// The outcome of simulating one subject.
struct ParticleRun {
    /// Predictions in observation order, `nparticles` per observation
    /// Empty after a visit that does not retain predictions.
    predictions: Vec<Prediction>,
    streams: RandomStreams,
    finished: bool,
}

impl ParticleRun {
    /// Particle predictions with one row per particle and one column per
    /// observation.
    fn into_matrix(self, nparticles: usize) -> Result<Array2<Prediction>, PharmsolError> {
        let observations = self.predictions.len() / nparticles.max(1);
        let by_observation = Array2::from_shape_vec((observations, nparticles), self.predictions)?;
        Ok(by_observation
            .reversed_axes()
            .as_standard_layout()
            .into_owned())
    }
}

fn normalize(weights: &mut [f64], expected: usize) -> Result<(), PharmsolError> {
    let sum: f64 = weights.iter().sum();
    if weights.len() != expected
        || !sum.is_finite()
        || sum <= 0.0
        || weights.iter().any(|&w| w < 0.0)
    {
        return Err(PharmsolError::OtherError(
            "expected one nonnegative weight per particle and a positive finite sum".into(),
        ));
    }
    weights.iter_mut().for_each(|w| *w /= sum);
    Ok(())
}

/// Systematic resampling: indices drawn from `weights` (summing to one) with
/// a single uniform offset.
fn systematic_resample(weights: &[f64], rng: &mut StdRng) -> Vec<usize> {
    let n = weights.len();
    let offset: f64 = rng.random();
    let mut indices = Vec::with_capacity(n);
    let mut cumulative = weights[0];
    let mut k = 0;
    for j in 0..n {
        let u = (j as f64 + offset) / n as f64;
        while cumulative < u && k + 1 < n {
            k += 1;
            cumulative += weights[k];
        }
        indices.push(k);
    }
    indices
}

/// Independent random streams for one subject, one per simulation step.
struct RandomStreams {
    base: u64,
    step: u64,
}

impl RandomStreams {
    fn new(seed: u64, subject: u64) -> Self {
        Self {
            base: mix(seed, subject),
            step: 0,
        }
    }

    fn next_seed(&mut self) -> u64 {
        self.step += 1;
        mix(self.base, self.step)
    }

    fn next(&mut self) -> StdRng {
        StdRng::seed_from_u64(self.next_seed())
    }
}

/// Combine two values into a well-mixed seed (SplitMix64 finalizer).
fn mix(a: u64, b: u64) -> u64 {
    let mut z = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Predictions for Array2<Prediction> {
    /// Mean prediction across particles, one per observation.
    fn get_predictions(&self) -> Vec<Prediction> {
        if self.is_empty() || self.ncols() == 0 {
            return Vec::new();
        }

        let mut result = Vec::with_capacity(self.ncols());
        for column in self.columns() {
            let mean = column.iter().map(Prediction::prediction).sum::<f64>() / self.nrows() as f64;
            let mut prediction = column[0].clone();
            prediction.set_prediction(mean);
            result.push(prediction);
        }
        result
    }
}

impl<M: SdeModel> Cache for SDE<M> {
    fn with_cache_capacity(mut self, size: usize) -> Self {
        self.cache = Some(ParticleSummaryCache::new(size));
        self
    }

    fn enable_cache(mut self) -> Self {
        self.cache = Some(ParticleSummaryCache::new(DEFAULT_CACHE_SIZE));
        self
    }

    fn clear_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.invalidate_all();
        }
    }

    fn disable_cache(mut self) -> Self {
        self.cache = None;
        self
    }
}

impl<M: SdeModel> Equation for SDE<M> {
    /// One row per particle, one column per observation.
    type P = Array2<Prediction>;

    fn metadata(&self) -> Option<&ValidatedModelMetadata> {
        self.model.metadata()
    }

    fn nstates(&self) -> usize {
        self.model.nstates()
    }

    fn nouteqs(&self) -> usize {
        self.model.noutputs()
    }

    /// Particle predictions without filtering: each particle follows its own
    /// path through every observation.
    fn predict(
        &self,
        subject: &Subject,
        parameters: &[f64],
    ) -> Result<Array2<Prediction>, PharmsolError> {
        self.run_particles(subject, parameters, Mode::Predict)?
            .into_matrix(self.nparticles)
    }

    fn visit_predictions<T: PredictionVisitor>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        visitor: &mut T,
    ) -> Result<(), T::Error> {
        self.run_visitor(subject, parameters, visitor, false)
            .map(|_| ())
    }

    fn predict_with<T: PredictionVisitor>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        visitor: &mut T,
    ) -> Result<Self::P, T::Error> {
        Ok(self
            .run_visitor(subject, parameters, visitor, true)?
            .into_matrix(self.nparticles)?)
    }

    fn cached_particle_summary<E>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        policy_key: u64,
        compute: impl FnOnce() -> Result<f64, E>,
    ) -> Result<f64, E> {
        let Some(cache) = &self.cache else {
            return compute();
        };
        let key = (
            mix(mix(subject.hash(), self.seed), self.nparticles as u64),
            salted_parameters_hash(parameters, 1),
            policy_key,
        );
        cache.get_or_try_insert(key, compute)
    }
}

#[cfg(test)]
mod tests;
