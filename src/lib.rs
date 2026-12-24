//! `pharmsol` is a Rust library for pharmacometric work.
//!
//! You can use it to:
//!
//! - build PK/PD datasets from dose and observation events
//! - simulate analytical, ODE, and SDE models
//! - run non-compartmental analysis (NCA)
//! - compile and run models from the pharmsol DSL when the DSL features are enabled
//!
//! Most users start in one of these places:
//!
//! - [`prelude`] for the common types, traits, and macros
//! - [`data`] to build subjects, occasions, events, and covariates
//! - [`simulator`] to define models and generate predictions
//! - [`nca`] to calculate NCA metrics from the same data structures
//! - [`optimize`] for optimizer-oriented workflows
//!
//! The DSL runtime surface is feature-gated. When you enable `dsl`, the
//! `pharmsol::dsl` module adds parsing, analysis, compilation, and runtime
//! entrypoints for models written as DSL source text.
//!
//! ## Quick Start
//!
//! This example shows the smallest full workflow: define a model, build a
//! subject, and generate predictions.
//!
//! ```rust
//! use pharmsol::{Parameters, prelude::*};
//!
//! let model = analytical! {
//!     name: "one_cmt_iv",
//!     params: [ke, v],
//!     states: [central],
//!     outputs: [cp],
//!     routes: [
//!         infusion(iv) -> central,
//!     ],
//!     structure: one_compartment,
//!     out: |x, _p, _t, _cov, y| {
//!         y[cp] = x[central] / v;
//!     },
//! };
//!
//! let subject = Subject::builder("patient_001")
//!     .infusion(0.0, 500.0, "iv", 0.5)
//!     .missing_observation(0.5, "cp")
//!     .missing_observation(1.0, "cp")
//!     .build();
//!
//! let parameters = Parameters::with_model(&model, [("ke", 1.022), ("v", 194.0)])
//!     .expect("valid named parameters");
//! let predictions = model.predict(&subject, &parameters)?;
//! assert_eq!(predictions.flat_predictions().len(), 2);
//! # Ok::<(), pharmsol::PharmsolError>(())
//! ```
//!
//! For metadata-backed models, use [`Parameters::with_model`] for one support
//! point and [`ParameterOrder::with_model`] for repeated dense batches.
//! Handwritten models without attached parameter metadata cannot validate
//! named input.
//!
//! ## Choose A Workflow
//!
//! Use this guide when you are deciding where to start.
//!
//! | Task | Start Here | Notes |
//! | --- | --- | --- |
//! | Build subject data | [`data`] or [`prelude`] | Best when you already know dose times, labels, and observations. |
//! | Simulate a model written in Rust | [`simulator`] or [`prelude`] | Supports analytical, ODE, and SDE models. |
//! | Run NCA | [`nca`] or [`prelude`] | Reuses the same `Subject`, `Occasion`, and `Data` types. |
//! | Use optimization helpers | [`optimize`] | Intended for advanced workflows. |
//! | Parse or compile DSL source | `pharmsol::dsl` | Requires the `dsl` feature. |
//!
//! ## Feature Guide
//!
//! Core simulation and NCA APIs do not need extra crate features on native
//! targets.
//!
//! DSL work is feature-gated:
//!
//! - `dsl`: exposes the `pharmsol::dsl` facade, the DSL compiler types, and
//!   in-process JIT compilation
//!
//! ## Labels And Indices
//!
//! Public data APIs use route labels and output labels such as `"iv"`,
//! `"oral"`, and `"cp"`.
//!
//! Use labels in builders and parsed data unless you are deliberately working
//! with dense internal indices from a lower-level API.
//!
//! ## Platform Notes
//!
//! The main `data`, `simulator`, `nca`, and `optimize` modules are documented
//! for native targets. The DSL runtime also has feature-specific platform
//! limits.
//!
//! ## Next Stops
//!
//! - Start with [`prelude`] if you want one import for the common workflow.
//! - Open [`data`] if you need to construct subjects or parse input files.
//! - Open [`simulator`] if you need predictions from analytical, ODE, or SDE models.
//! - Open [`nca`] if you need exposure and terminal metrics.
//! - Use `pharmsol::dsl` if the model comes from source text instead of Rust code.

// Lets `ode!`, `analytical!`, and `sde!` expand to `::pharmsol::…` inside this crate too.
extern crate self as pharmsol;

pub mod data;
#[cfg(feature = "dsl")]
pub mod dsl;
pub mod error;
#[cfg(any(feature = "regions", feature = "dsl"))]
#[path = "dsl/model_info.rs"]
mod model_info;
pub mod nca;
pub mod optimize;
mod parameter_order;
mod parameters;
/// Shared model metadata and resolved schedules for deterministic model analysis.
/// This feature retains the equation source without requiring an interval library.
#[cfg(feature = "regions")]
pub mod model_source {
    pub use crate::model_info::RuntimeModelInfo;
    pub use crate::simulator::equation::{
        ode::advance::validate_resolved_ode_schedule,
        schedule::{finish_schedule, InfusionDose, Schedule, Step},
    };
}
pub mod simulator;
#[cfg(all(test, feature = "dsl"))]
mod test_fixtures;

//extension traits
pub use crate::data::builder::SubjectBuilderExt;
pub use crate::data::Interpolation::*;
pub use crate::data::*;
pub use crate::optimize::effect::{estimate_effect_2, estimate_effect_3};
pub use crate::simulator::equation::analytical::*;
pub use crate::simulator::equation::metadata;
pub use crate::simulator::equation::{
    self,
    ode::{ExplicitRkTableau, OdeSolver, SdirkTableau},
    Analytical, AnalyticalKernel, Cache, Equation, ModelKind, ModelMetadata, ModelMetadataError,
    NameDomain, ParticleAction, PredictionVisitor, Predictions, RouteInputPolicy, RouteKind,
    ValidatedModelMetadata, ODE, SDE,
};
pub use error::PharmsolError;
pub use nalgebra::dmatrix;
pub use parameters::{ParameterError, ParameterOrder, Parameters};
pub use pharmsol_dsl::effect50;
#[doc(hidden)]
pub use pharmsol_macros::sde as __sde_impl;
#[cfg(not(feature = "macro-source"))]
#[doc(hidden)]
pub use pharmsol_macros::{analytical as __analytical_impl, ode as __ode_impl};
#[cfg(feature = "macro-source")]
#[doc(hidden)]
pub use pharmsol_macros::{retained_analytical as __analytical_impl, retained_ode as __ode_impl};
pub use std::collections::HashMap;

/// Define an ODE (ordinary differential equation) model.
///
/// This is the primary entry point for building pharmacometric ODE models.
/// The macro generates and validates an `ODE` model and automatically generates its metadata
/// (parameter names, state labels, output labels, and inferred input routes).
/// Write `bolus[oral] * oral_scale` and `infusion[iv] * iv_scale` in the derivative
/// RHS. The macro uses the existing simulator input vectors; no `routes` or `fa`
/// field is needed. Use `lag` for delayed bolus inputs.
///
/// # Fields
///
/// | Field | Required | Description |
/// |-------|----------|-------------|
/// | `name` | yes | Model name (`"my_model"`) |
/// | `params` | yes | Parameter identifiers `[ka, ke, v]` |
/// | `covariates` | no | Covariate identifiers `[wt, age]` |
/// | `states` | yes | State identifiers `[gut, central]` |
/// | `outputs` | yes | Output identifiers `[cp]` |
/// | `diffeq` | yes | Closure `\|x, p, t, dx, cov\| { … }` writing derivatives into `dx` |
/// | `lag` | no | Closure returning route‑specific lag times via `lag! { route => expr }` |
/// | `init` | no | Closure setting initial state values |
/// | `out` | yes | Closure `\|x, p, t, cov, y\| { … }` mapping states to outputs |
/// | `crate` | no | Escape hatch to override the resolved `pharmsol` path, e.g. `"my_vendor::pharmsol"` |
///
/// # Example
///
/// ```ignore
/// let model = ode! {
///     name: "one_cmt_iv",
///     params: [ke, v],
///     states: [central],
///     outputs: [cp],
///     diffeq: |x, _p, _t, dx, _cov| {
///         dx[central] = infusion[iv] - ke * x[central];
///     },
///     out: |x, _p, _t, _cov, y| {
///         y[cp] = x[central] / v;
///     },
/// };
/// ```
#[macro_export]
macro_rules! ode {
    ($($body:tt)*) => {
        $crate::__ode_impl! { @pharmsol_crate($crate) $($body)* }
    };
}

#[cfg(feature = "regions")]
#[doc(hidden)]
pub use pharmsol_macros::ode_with_source as __ode_with_source_impl;

/// Define one native ODE and its corresponding pharmsol DSL source.
///
/// Accepts the straight-line arithmetic subset of [`ode!`]. Returns
/// `(ODE, &'static str)`. Pass the second component to
/// a source-based evaluator or retrieve the same source from the
/// native equation via [`Equation::regional_source`]. Cloning or changing
/// solver and cache settings preserves the source. Changing the model's
/// dimensions or replacing its metadata clears it.
///
/// The macro sees the equations at compile time. It cannot recover arbitrary
/// Rust functions or branches. No second declaration, JIT or derivative code
/// is required.
///
/// ```
/// use pharmsol::{ode_with_source, Equation};
/// let (native, source) = ode_with_source! {
///     name: "nonlinear",
///     params: [v, vmax, km],
///     states: [central],
///     outputs: [cp],
///     diffeq: |x, _t, dx| {
///         let c = x[central] / v;
///         dx[central] = infusion[iv] - vmax*c/(km+c);
///     },
///     out: |x, _t, y| { y[cp] = x[central] / v; },
/// };
/// assert!(source.contains("dx(central)"));
/// assert_eq!(native.regional_source(), Some(source));
/// ```
#[cfg(feature = "regions")]
#[macro_export]
macro_rules! ode_with_source {
    ($($body:tt)*) => {
        $crate::__ode_with_source_impl! { @pharmsol_crate($crate) $($body)* }
    };
}

/// Define an analytical (closed‑form) PK model.
///
/// Builds a model that uses a built‑in analytical solution. The macro validates that the declared parameters
/// match the chosen analytical solution's requirements and generates an `Analytical` value
/// with full metadata.
///
/// # Fields
///
/// | Field | Required | Description |
/// |-------|----------|-------------|
/// | `name` | yes | Model name |
/// | `params` | yes | Parameter identifiers |
/// | `derived` | no | Derived parameter identifiers (computed in `derive`) |
/// | `covariates` | no | Covariate identifiers |
/// | `states` | yes | State identifiers |
/// | `outputs` | yes | Output identifiers |
/// | `routes` | no | Route declarations |
/// | `structure` | yes | Built‑in function name, e.g. `one_compartment` or `one_compartment_with_absorption` |
/// | `derive` | no | Closure `\|t\| { … }` computing derived parameters from primaries and covariates |
/// | `lag` | no | Lag‑time closure |
/// | `fa` | no | Bioavailability closure |
/// | `init` | no | Initial‑state closure |
/// | `out` | yes | Output mapping closure |
/// | `crate` | no | Escape hatch to override the resolved `pharmsol` path |
///
/// # Example
///
/// ```ignore
/// let model = analytical! {
///     name: "one_cmt_oral",
///     params: [ka, ke, v],
///     states: [gut, central],
///     outputs: [cp],
///     routes: [bolus(oral) -> gut],
///     structure: one_compartment_with_absorption,
///     out: |x, _t, y| {
///         y[cp] = x[central] / v;
///     },
/// };
/// ```
#[macro_export]
macro_rules! analytical {
    ($($body:tt)*) => {
        $crate::__analytical_impl! { @pharmsol_crate($crate) $($body)* }
    };
}

/// Define an SDE (stochastic differential equation) model.
///
/// Builds a particle‑based stochastic model with a drift term, a diffusion
/// term, and a configurable number of particles. The macro generates an `SDE`
/// value with full metadata.
///
/// # Fields
///
/// | Field | Required | Description |
/// |-------|----------|-------------|
/// | `name` | yes | Model name |
/// | `params` | yes | Parameter identifiers |
/// | `covariates` | no | Covariate identifiers |
/// | `states` | yes | State identifiers |
/// | `outputs` | yes | Output identifiers |
/// | `particles` | yes | Number of particles for the simulation |
/// | `routes` | no | Route declarations |
/// | `drift` | yes | Closure `\|x, p, t, dx, cov\| { … }` for the deterministic drift |
/// | `diffusion` | yes | Closure `\|p, sigma\| { … }` setting per‑state diffusion coefficients |
/// | `lag` | no | Lag‑time closure |
/// | `fa` | no | Bioavailability closure |
/// | `init` | no | Initial‑state closure |
/// | `out` | yes | Output mapping closure |
/// | `crate` | no | Escape hatch to override the resolved `pharmsol` path |
///
/// # Example
///
/// ```ignore
/// let model = sde! {
///     name: "one_cmt_sde",
///     params: [ke, sigma_ke, v],
///     states: [central],
///     outputs: [cp],
///     particles: 16,
///     routes: [infusion(iv) -> central],
///     drift: |x, _p, _t, dx, _cov| {
///         dx[central] = -ke * x[central];
///     },
///     diffusion: |_p, sigma| {
///         sigma[central] = sigma_ke;
///     },
///     out: |x, _p, _t, _cov, y| {
///         y[cp] = x[central] / v;
///     },
/// };
/// ```
#[macro_export]
macro_rules! sde {
    ($($body:tt)*) => {
        $crate::__sde_impl! { @pharmsol_crate($crate) $($body)* }
    };
}

#[doc(hidden)]
pub mod __macro_support {
    pub fn vector_from_values(values: Vec<f64>) -> crate::simulator::V {
        nalgebra::DVector::from_vec(values).into()
    }
}

/// Common imports for the main pharmsol workflow.
///
/// Use the prelude when you want one import that covers the common public API:
///
/// - subject and dataset types
/// - subject builders and events
/// - simulation types and prediction results
/// - NCA traits and option types
/// - declaration-first macros such as [`crate::ode`] and [`crate::analytical`]
///
/// This is the fastest way to get started with examples, scripts, and small
/// applications.
///
/// If you need a narrower import surface, use the modules directly instead.
///
/// # Example
/// ```rust
/// use pharmsol::prelude::*;
///
/// let subject = Subject::builder("patient_001")
///     .infusion(0.0, 100.0, "iv", 1.0)
///     .missing_observation(1.0, "cp")
///     .build();
///
/// assert_eq!(subject.id(), "patient_001");
/// ```
pub mod prelude {

    pub use crate::Parameters;
    // Re-export error type
    pub use crate::error::PharmsolError;

    // Data submodule for organized access and backward compatibility
    pub mod data {
        pub use crate::data::{
            parser::{read_pmetrics, DataError, DataRow, DataRowBuilder},
            Covariates, Data, Event, Occasion, Subject,
        };
    }

    // Direct data re-exports for convenience
    pub use crate::data::{
        builder::SubjectBuilderExt,
        event::{AUCMethod, BLQRule, OutputLabel, Route},
        Covariates, Data, ErrorPoly, Event, Interpolation, Occasion, Subject,
    };

    // NCA extension traits (provides .nca(), .nca_all(), etc. on data types)
    pub use crate::nca::NCA;
    pub use crate::nca::{MetricsError, ObservationMetrics};
    pub use crate::nca::{NCAOptions, NCAPopulation, SubjectNCAResult};

    // AUC primitives for direct use on raw arrays
    pub use crate::data::auc::{auc, auc_interval, aumc, interpolate_linear};

    // Simulator submodule for organized access to simulation types.
    pub mod simulator {
        pub use crate::simulator::{
            cache::{self, ParticleSummaryCache, PredictionCache, DEFAULT_CACHE_SIZE},
            equation,
            equation::{Equation, ParticleAction, PredictionVisitor},
            predictions::{PopulationPredictions, Prediction, SubjectPredictions},
        };
    }

    // Direct simulator re-exports for convenience
    pub use crate::simulator::{
        cache::{ParticleSummaryCache, PredictionCache, DEFAULT_CACHE_SIZE},
        equation::{
            self,
            ode::{ExplicitRkTableau, OdeSolver, SdirkTableau},
            Equation, ParticleAction, PredictionVisitor,
        },
        predictions::{Prediction, SubjectPredictions},
    };

    // Analytical model functions
    pub use crate::simulator::equation::analytical::{
        one_compartment, one_compartment_cl, one_compartment_cl_with_absorption,
        one_compartment_with_absorption, three_compartments, three_compartments_with_absorption,
        two_compartments, two_compartments_cl, two_compartments_cl_with_absorption,
        two_compartments_with_absorption,
    };

    /// Models submodule for organized access to analytical model functions
    pub mod models {
        pub use crate::simulator::equation::analytical::{
            one_compartment, one_compartment_cl, one_compartment_cl_with_absorption,
            one_compartment_with_absorption, three_compartments,
            three_compartments_with_absorption, two_compartments, two_compartments_cl,
            two_compartments_cl_with_absorption, two_compartments_with_absorption,
        };
    }

    // Re-export macros (they are exported at crate root via #[macro_export])
    #[doc(inline)]
    pub use crate::analytical;
    #[doc(inline)]
    pub use crate::fa;
    #[doc(inline)]
    pub use crate::fetch_cov;
    #[doc(inline)]
    pub use crate::fetch_params;
    #[doc(inline)]
    pub use crate::lag;
    #[doc(inline)]
    pub use crate::ode;
    #[doc(inline)]
    pub use crate::sde;
}

#[macro_export]
macro_rules! fetch_params {
    ($p:expr, $($name:ident),*) => {
        let p = $p;
        let mut idx = 0;
        $(
            #[allow(unused_mut)]
            let mut $name = p[idx];
            idx += 1;
        )*
        let _ = idx; // Consume idx to avoid unused_assignments warning
    };
}

#[macro_export]
macro_rules! fetch_cov {
    ($cov:expr, $t:expr, $($name:ident),*) => {
        $(
            let $name = match $cov.get_covariate(::core::stringify!($name)) {
                Some(cov) => cov.interpolate($t).unwrap(),
                None => panic!("Covariate {} not found", ::core::stringify!($name)),
            };

        )*
    };
}

#[macro_export]
macro_rules! lag {
    ($($k:expr => $v:expr),* $(,)?) => {{
        ::core::convert::From::from([$(($k, $v),)*])
    }};
}

#[macro_export]
macro_rules! fa {
    ($($k:expr => $v:expr),* $(,)?) => {{
        ::core::convert::From::from([$(($k, $v),)*])
    }};
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_fetch_params_macro() {
        // Test basic parameter fetching
        let params = vec![1.0, 2.5, 3.7];

        fetch_params!(params, ka, ke, v);

        assert_eq!(ka, 1.0);
        assert_eq!(ke, 2.5);
        assert_eq!(v, 3.7);
    }
}
