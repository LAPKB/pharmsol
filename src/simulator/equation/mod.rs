//! Equation families and their shared simulation interfaces.
//!
//! This module is the public home for the [`ODE`], [`Analytical`], and [`SDE`]
//! families, the shared [`Equation`] trait, and the metadata types that attach
//! public names to parameters, states, routes, and outputs.
//!
//! Use this module when you want to:
//! - choose between deterministic ODE, analytical, and stochastic SDE models
//! - attach metadata so dataset labels such as `"iv"` and `"cp"` resolve by
//!   name instead of by dense numeric index
//! - work with prediction and visitor APIs across equation families
//!
//! # Equation Families
//!
//! - [`ODE`] for deterministic models that must be numerically integrated.
//! - [`Analytical`] for supported closed-form models.
//! - [`SDE`] for stochastic models that use particles.
//!
//! # Models And Drivers
//!
//! Each family is a driver that advances a model through a subject's events
//! and caches the results. The model supplies the functions it evaluates: the
//! shared [`Model`] trait (initial state, doses, lag, bioavailability,
//! outputs) plus one family trait ([`OdeModel`], [`AnalyticalModel`],
//! [`SdeModel`]).
//!
//! Handwritten models ([`NativeOde`], [`NativeAnalytical`], [`NativeSde`]) are
//! the default, so `ODE::new(...)` works as before. Models compiled from the
//! DSL use the same drivers with a `JitModel`.
//!
//! # Labels And Metadata
//!
//! Input and output labels arrive from public data APIs as strings.
//!
//! - With [`metadata::ModelMetadata`] attached, route and output labels are
//!   resolved by exact name against the declared routes and outputs before
//!   simulation. Numeric names such as `"1"` are ordinary names and never
//!   resolve by position.
//! - Without metadata, handwritten models declare no names, so labels are
//!   dense indices such as `0` or `1`.
//!
//! That label-first path is the preferred public workflow for current authoring.
//!
//! # Example
//!
//! ```rust
//! use pharmsol::{metadata, ModelKind};
//!
//! let metadata = metadata::new("one_cmt")
//!     .kind(ModelKind::Ode)
//!     .parameters(["cl", "v"])
//!     .states(["central"])
//!     .outputs(["cp"])
//!     .route(metadata::Route::infusion("iv").to_state("central"))
//!     .validate()
//!     .unwrap();
//!
//! assert_eq!(metadata.route("iv").unwrap().destination(), "central");
//! assert!(metadata.output("cp").is_some());
//! ```

pub mod analytical;
pub mod metadata;
pub mod model;
pub mod ode;
pub(crate) mod schedule;
pub mod sde;
pub use analytical::*;
pub use metadata::*;
pub use model::{AttachMetadataError, Model};
pub use ode::*;
pub use pharmsol_dsl::{AnalyticalKernel, ModelKind};
pub use sde::*;

use super::predictions::Prediction;
use crate::{PharmsolError, Subject};

// Keep the declaration on the equation, since a JitModel can be rewrapped
// in a different driver. Clones share the original DSL text.
#[cfg(feature = "regions")]
#[derive(Clone, Debug)]
enum RegionalSource {
    Generated(&'static str),
    #[cfg(feature = "dsl")]
    Compiled(std::sync::Arc<str>),
}

#[cfg(feature = "regions")]
impl RegionalSource {
    fn as_str(&self) -> &str {
        match self {
            Self::Generated(source) => source,
            #[cfg(feature = "dsl")]
            Self::Compiled(source) => source,
        }
    }
}

/// Prediction container returned by an [`Equation`].
pub trait Predictions {
    /// Get all predictions as a vector.
    ///
    /// Particle containers return the mean prediction across particles.
    fn get_predictions(&self) -> Vec<Prediction>;
}

/// What the simulator should do after presenting one cloud of particles.
#[derive(Debug)]
pub enum ParticleAction {
    /// Keep every particle and consume no resampling draw.
    Skip,
    /// Resample using one nonnegative weight per particle, in the supplied order.
    /// The sum must be positive and finite. The simulator normalizes the weights.
    Resample(Vec<f64>),
    /// Finish the entire subject immediately, including any remaining occasions.
    Stop,
}

/// Consume simulation output without copying a cached trajectory.
///
/// Deterministic models call [Self::trajectory] once. A particle model calls
/// [Self::particles] at each observation, before advancing to the next event.
/// A visitor may accumulate its own result. Callbacks run on the calling thread.
pub trait PredictionVisitor {
    /// Errors from either the simulator or the visitor.
    type Error: From<PharmsolError>;

    /// All predictions for one subject, in simulation order.
    fn trajectory(&mut self, predictions: &[Prediction]) -> Result<(), Self::Error>;

    /// One prediction per particle at a single observation.
    fn particles(&mut self, _predictions: &[Prediction]) -> Result<ParticleAction, Self::Error> {
        Err(PharmsolError::OtherError("visitor does not support particle models".into()).into())
    }
}

/// Trait for enabling prediction caching on equation types.
///
/// Caching is **enabled by default** with a capacity of 100,000 entries.
/// Use these methods to adjust capacity, clear entries, or disable caching.
///
/// # Example
/// ```ignore
/// use pharmsol::*;
///
/// // Caching is on by default:
/// let ode = ODE::new(diffeq, lag, fa, init, out);
///
/// // Adjust capacity:
/// let ode = ODE::new(diffeq, lag, fa, init, out)
///     .with_cache_capacity(50_000);
///
/// // Disable caching:
/// let ode = ODE::new(diffeq, lag, fa, init, out)
///     .disable_cache();
/// ```
pub trait Cache: Sized {
    /// Enable caching with the given maximum number of entries.
    ///
    /// When caching is enabled, results for the same inputs are stored and reused.
    /// Cloned equations share the same cache.
    ///
    /// If caching is already enabled, this **replaces** the cache with a new, empty
    /// one of the given size — all previously cached entries are discarded.
    fn with_cache_capacity(self, size: usize) -> Self;

    /// Enable caching with the default size (100,000 entries).
    ///
    /// If caching is already enabled, this **replaces** the cache with a new,
    /// empty one — all previously cached entries are discarded.
    fn enable_cache(self) -> Self;

    /// Clear all entries from this equation's cache, if caching is enabled.
    ///
    /// The cache itself remains active (with the same capacity).
    /// Does nothing if caching is not enabled.
    fn clear_cache(&self);

    /// Disable caching.
    ///
    /// Disables caching and discards all cached entries.
    fn disable_cache(self) -> Self;
}

/// A model that can be simulated against subject data.
///
/// [`Equation`] is the shared interface of the [`ODE`], [`Analytical`], and
/// [`SDE`] families, whether their model functions are handwritten closures or
/// compiled from the DSL.
///
/// Subject data enters this layer through public labels on dose and observation
/// events. If the equation carries metadata, those labels are resolved by exact
/// name before simulation. Otherwise, the equation declares no names and labels
/// must be dense indices.
///
/// Parameters are passed as a dense slice in the model's parameter order.
/// [`Parameters`](crate::Parameters) dereferences to a slice, so
/// `&parameters` can be passed directly.
pub trait Equation: Clone + Send + Sync + 'static {
    /// Prediction container: [`SubjectPredictions`](crate::prelude::simulator::SubjectPredictions)
    /// for deterministic models, a particle matrix for [`SDE`].
    type P: Predictions;

    /// Validated metadata attached to this equation, if any.
    fn metadata(&self) -> Option<&ValidatedModelMetadata>;

    /// DSL source for the same model, when available for regional simulation.
    ///
    /// [`ode_with_source!`](crate::ode_with_source!) generates both representations
    /// together. With the `dsl` feature, `compile_module_source_to_runtime` also
    /// retains single-model ODE and analytical declarations. Implementors must
    /// return `None` if they cannot guarantee that the equations, labels and
    /// parameter order match the source.
    #[cfg(feature = "regions")]
    fn regional_source(&self) -> Option<&str> {
        None
    }

    /// Number of state variables.
    fn nstates(&self) -> usize;

    /// Number of output equations.
    fn nouteqs(&self) -> usize;

    /// Simulate a subject and return its predictions.
    ///
    /// Results may be served from the equation's cache.
    fn predict(&self, subject: &Subject, parameters: &[f64]) -> Result<Self::P, PharmsolError>;

    /// Deliver predictions to a visitor, including on cache hits.
    ///
    /// The default adapts an existing deterministic equation. Implementations
    /// that propagate particles must override this method to visit each cloud
    /// before resampling. A mean trajectory loses this information.
    fn visit_predictions<T: PredictionVisitor>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        visitor: &mut T,
    ) -> Result<(), T::Error> {
        check_trajectory_visitor(self)?;
        visitor.trajectory(&self.predict(subject, parameters)?.get_predictions())
    }

    /// Reuse a pure scalar summary of a seeded particle simulation.
    ///
    /// The caller's key must identify both the policy and all its settings.
    /// The simulator supplies the subject, parameters, seed and particle count.
    /// Errors are never stored. Deterministic models already cache trajectories
    /// and simply run the closure. Use [Self::visit_predictions] directly for
    /// visitors with side effects, which must run on every call.
    #[inline]
    fn cached_particle_summary<E>(
        &self,
        _subject: &Subject,
        _parameters: &[f64],
        _policy_key: u64,
        compute: impl FnOnce() -> Result<f64, E>,
    ) -> Result<f64, E> {
        compute()
    }

    /// Return the trajectory while also passing it to a visitor.
    /// For an SDE, the result records the particle cloud before each
    /// resampling decision. The visitor controls subsequent propagation.
    fn predict_with<T: PredictionVisitor>(
        &self,
        subject: &Subject,
        parameters: &[f64],
        visitor: &mut T,
    ) -> Result<Self::P, T::Error> {
        check_trajectory_visitor(self)?;
        let predictions = self.predict(subject, parameters)?;
        visitor.trajectory(&predictions.get_predictions())?;
        Ok(predictions)
    }
}

fn check_trajectory_visitor<E: Equation>(equation: &E) -> Result<(), PharmsolError> {
    if equation
        .metadata()
        .is_some_and(|m| m.kind() == ModelKind::Sde)
        || std::any::TypeId::of::<E::P>() == std::any::TypeId::of::<ndarray::Array2<Prediction>>()
    {
        return Err(PharmsolError::OtherError(
            "a particle equation must implement the requested particle visitor method".into(),
        ));
    }
    Ok(())
}

/// Hash the parameter vector together with settings that affect the result.
#[inline(always)]
pub(crate) fn salted_parameters_hash(parameters: &[f64], salt: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = ahash::AHasher::default();
    salt.hash(&mut hasher);
    for &value in parameters {
        // User callbacks may distinguish the signs of zero.
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}
