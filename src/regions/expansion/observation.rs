//! Individual observation intervals for a fixed physical location.
use super::{
    ode_reading, validate, Action, Invalid, Reading, RegionError, RegionalModel, Result,
    Unresolved, I, J,
};
use crate::Censor;

/// One scored record, in the same order used to form [RegionalModel::ode_values].
/// Values and censoring limits are private patient data. Prediction-only
/// events do not contribute a likelihood and are omitted.
#[derive(Clone, Copy, PartialEq)]
pub struct OdeObservation {
    /// Zero-based visit position within the patient.
    pub occasion: usize,
    /// Observation time within this visit, in the model's time convention.
    pub time: I,
    /// Zero-based output index in the compiled equation.
    pub output: usize,
    /// Measured result or censoring limit.
    pub observed: f64,
    pub censor: Censor,
    /// Conditional model prediction on the reported scale.
    pub prediction: I,
    /// Log density (measured) or log tail probability (censored).
    pub log_kernel: I,
}

impl std::fmt::Debug for OdeObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeObservation").finish_non_exhaustive()
    }
}

pub(super) fn log_term(r: &Reading, pivot: Option<I>, normalizer: I) -> I {
    let z = r.at(pivot);
    if let Some(ld) = r.log_sd {
        I::point(-0.5) * z.square() - normalizer - ld
    } else {
        z.log_phi()
    }
}

impl RegionalModel {
    /// One physical integration per distinct fixed calendar at `site`,
    /// returning the scored observations of each subject in order and the
    /// number of attempted integration steps. No population weights enter.
    /// Useful for evaluating whole-patient forecasts after a fixed prefix.
    /// Errors propagate for the full cohort. No partial score is returned.
    pub fn ode_observations(&self, site: &[f64]) -> Result<(Vec<Vec<OdeObservation>>, usize)> {
        self.point_readings(site, self.config, |occasion, action, prediction| {
            let Action::Score {
                at,
                output,
                y,
                censor,
                ..
            } = action
            else {
                return Err(Invalid("expected a scored observation".into()));
            };
            let reading = ode_reading(action, prediction, &[])?;
            let log_kernel = log_term(&reading, None, self.normalizer);
            let time = at.time.range();
            if !time.is_valid() || !prediction.value.is_valid() || !log_kernel.is_valid() {
                return Err(Unresolved("nonfinite ODE forecast term".into()));
            }
            Ok(OdeObservation {
                occasion,
                time,
                output: *output,
                observed: *y,
                censor: *censor,
                prediction: prediction.value,
                log_kernel,
            })
        })
    }

    pub(super) fn point_readings<T: Send>(
        &self,
        site: &[f64],
        config: crate::regions::Integration,
        read: impl Fn(usize, &Action, &J) -> Result<T> + Sync,
    ) -> Result<(Vec<Vec<T>>, usize)> {
        let bounds = site.iter().map(|&x| (x, x)).collect::<Vec<_>>();
        validate(&bounds, self.parameters().len())?;
        if self.equations.info.analytical.is_some() {
            return Err(RegionError::Unsupported(
                "ODE observations require an ODE model".into(),
            ));
        }
        let params = site
            .iter()
            .map(|&x| J::constant(I::point(x)))
            .collect::<Vec<_>>();
        let (people, attempts, _) =
            self.collect_readings(&bounds, (false, config), &[], &params, None, read)?;
        Ok((people, attempts))
    }
}
