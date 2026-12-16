//! Regional scoring, interval bounds and native model parity.
use pharmsol::{AssayErrorModel, AssayErrorModels, ErrorPoly};

fn fixed(sd: f64) -> AssayErrorModel {
    AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.)
}

fn assay(output: &str, sd: f64) -> AssayErrorModels {
    AssayErrorModels::new().add(output, fixed(sd)).unwrap()
}

mod adaptive_referee;
mod assay_peaks;
mod breakpoints_audit;
mod chart;
mod circuit_time;
mod clocks;
mod constant_arithmetic;
mod contracted;
mod defect_dispatch;
mod defect_regions;
mod defect_smooth;
mod domain;
mod feedback;
mod late_stiffness;
mod linear_screen;
mod mixed;
mod observations;
mod order;
mod patch;
mod proposal;
mod proposal_stiff;
mod response_recognition;
mod responses;
mod scales;
mod scalings;
mod screen;
#[cfg(feature = "dsl")]
mod semantics_audit;
mod short_retry;
mod signed_subset;
mod source_audit;
mod source_bolus;
mod startup;
mod trajectory;
mod with_source;
