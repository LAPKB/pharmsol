//! Statistical distribution functions for likelihood calculations.
//!
//! This module provides numerically stable implementations of probability
//! distribution functions used in pharmacometric likelihood calculations.
//!
//! All functions operate in log-space for numerical stability.

use crate::ErrorModelError;
use statrs::distribution::Normal;
use statrs::function::erf::erfc;

// ln(2π) = ln(2) + ln(π) ≈ 1.8378770664093453
pub(crate) const LOG_2PI: f64 = 1.8378770664093453_f64;

// Opposite-sign finite inputs can overflow on subtraction even when the
// standardized residual is small. Only in that case scale before subtracting.
#[inline]
fn standardized(obs: f64, pred: f64, sigma: f64) -> f64 {
    let diff = obs - pred;
    if diff.is_infinite() && obs.is_finite() && pred.is_finite() {
        obs / sigma - pred / sigma
    } else {
        diff / sigma
    }
}

/// Log of the probability density function of the normal distribution.
///
/// This is numerically stable and avoids underflow for extreme values.
///
/// # Formula
/// ```text
/// log(φ(x; μ, σ)) = -0.5 * ln(2π) - ln(σ) - (x - μ)² / (2σ²)
/// ```
///
/// # Parameters
/// - `obs`: Observed value
/// - `pred`: Predicted value (mean)
/// - `sigma`: Standard deviation
///
/// # Returns
/// The log probability density
#[inline(always)]
pub fn lognormpdf(obs: f64, pred: f64, sigma: f64) -> f64 {
    let diff = obs - pred;
    let numerator = diff * diff;
    let denominator = 2.0 * sigma * sigma;
    // Preserve the usual evaluation order for normal-scale observations.
    // Avoid losing the entire residual term to underflow or overflow when
    // either square is outside the normal range.
    let loss = if denominator.is_normal() && (numerator.is_normal() || diff == 0.0) {
        numerator / denominator
    } else {
        let z = standardized(obs, pred, sigma);
        (0.5 * z) * z
    };
    -0.5 * LOG_2PI - sigma.ln() - loss
}

/// Log probability to the left of `z` under a standard normal distribution.
fn log_standard_normal_cdf(z: f64) -> f64 {
    let x = z * std::f64::consts::FRAC_1_SQRT_2;
    if z >= 0.0 {
        return (-0.5 * erfc(x)).ln_1p();
    }
    if z > -32.0 {
        return (0.5 * erfc(-x)).ln();
    }
    // Normal left-tail expansion in standardized units. The first omitted
    // relative term is 10395/|z|^12, below 1e-14 at the switch.
    let inv_sq = (1.0 / z).powi(2);
    let correction =
        inv_sq * (-1.0 + inv_sq * (3.0 + inv_sq * (-15.0 + inv_sq * (105.0 - 945.0 * inv_sq))));
    (-0.5 * z) * z - 0.5 * LOG_2PI - (-z).ln() + correction.ln_1p()
}

/// Log of the cumulative distribution function of the normal distribution.
///
/// Used for BLOQ (below limit of quantification) observations where the
/// likelihood is the probability of observing a value ≤ LOQ.
///
/// # Parameters
/// - `obs`: Observed value (typically the LOQ)
/// - `pred`: Predicted value (mean)
/// - `sigma`: Standard deviation
///
/// # Returns
/// The log of the CDF value, or an error if numerical issues occur
///
/// # Numerical Stability
/// Evaluate the standardized log CDF directly, including its far-left tail.
#[inline]
pub fn lognormcdf(obs: f64, pred: f64, sigma: f64) -> Result<f64, ErrorModelError> {
    Normal::new(pred, sigma).map_err(|_| ErrorModelError::NegativeSigma)?;
    Ok(log_standard_normal_cdf(standardized(obs, pred, sigma)))
}

/// Log of the survival function (1 - CDF) of the normal distribution.
///
/// Used for ALOQ (above limit of quantification) observations where the
/// likelihood is the probability of observing a value > LOQ.
///
/// # Parameters
/// - `obs`: Observed value (typically the LOQ)
/// - `pred`: Predicted value (mean)
/// - `sigma`: Standard deviation
///
/// # Returns
/// The log of the survival function value, or an error if numerical issues occur
///
/// # Numerical Stability
/// Evaluate the upper tail by reflection about the mean.
#[inline]
pub fn lognormccdf(obs: f64, pred: f64, sigma: f64) -> Result<f64, ErrorModelError> {
    lognormcdf(-obs, -pred, sigma)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_standardized_residual_survives_extreme_units() {
        let reference = lognormpdf(2., 0., 1.);
        for sd in [1e-250, 1e250, f64::MAX] {
            let got = lognormpdf(sd, -sd, sd) + sd.ln();
            assert!((got - reference).abs() < 2e-13);
            let lower = lognormcdf(-sd, sd, sd).unwrap();
            let upper = lognormccdf(sd, -sd, sd).unwrap();
            assert_eq!(lower, lognormcdf(-2., 0., 1.).unwrap());
            assert_eq!(upper, lower);
        }
    }

    #[test]
    fn censored_tails_match_reference_across_concentration_scales() {
        // Standard normal log probabilities from R's pnorm(log.p = TRUE).
        for (z, expected) in [
            (8.0, -35.01343715991455),
            (12.0, -75.4106730015688),
            (32.0, -516.3856486257254),
            (40.0, -804.6084420137538),
        ] {
            for sigma in [0.25, 1.0, 2.0] {
                let mean = 3.0 * sigma;
                let below = lognormcdf(mean - z * sigma, mean, sigma).unwrap();
                let above = lognormccdf(mean + z * sigma, mean, sigma).unwrap();
                assert!(
                    (below - expected).abs() < 1e-9,
                    "lower tail at {z} SD: {below}"
                );
                assert!(
                    (above - expected).abs() < 1e-9,
                    "upper tail at {z} SD: {above}"
                );
            }
        }
    }

    #[test]
    fn censored_log_probabilities_near_one_retain_the_small_tail() {
        let expected = -1.776482112077679e-33;
        for actual in [lognormcdf(12.0, 0.0, 1.0), lognormccdf(-12.0, 0.0, 1.0)] {
            assert!((actual.unwrap() / expected - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_lognormpdf_standard_normal() {
        // At mean, log PDF should be -0.5 * ln(2π) - ln(σ)
        let log_pdf = lognormpdf(0.0, 0.0, 1.0);
        let expected = -0.5 * LOG_2PI;
        assert!(
            (log_pdf - expected).abs() < 1e-10,
            "lognormpdf at mean should be -0.5*ln(2π)"
        );
    }

    #[test]
    fn test_lognormpdf_matches_exp_pdf() {
        let obs = 1.5;
        let pred = 1.0;
        let sigma = 0.5;

        let log_pdf = lognormpdf(obs, pred, sigma);
        let pdf = log_pdf.exp();

        // Manual calculation
        let diff = obs - pred;
        let expected_pdf = (1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt()))
            * (-diff * diff / (2.0 * sigma * sigma)).exp();

        assert!(
            (pdf - expected_pdf).abs() < 1e-10,
            "exp(lognormpdf) should match manual PDF calculation"
        );
    }

    #[test]
    fn test_lognormcdf_basic() {
        // CDF at mean should be 0.5, so log should be ln(0.5)
        let log_cdf = lognormcdf(0.0, 0.0, 1.0).unwrap();
        let expected = 0.5_f64.ln();
        assert!(
            (log_cdf - expected).abs() < 1e-10,
            "lognormcdf at mean should be ln(0.5)"
        );
    }

    #[test]
    fn test_lognormccdf_basic() {
        // SF at mean should be 0.5, so log should be ln(0.5)
        let log_sf = lognormccdf(0.0, 0.0, 1.0).unwrap();
        let expected = 0.5_f64.ln();
        assert!(
            (log_sf - expected).abs() < 1e-10,
            "lognormccdf at mean should be ln(0.5)"
        );
    }

    #[test]
    fn test_lognormcdf_extreme() {
        // Very far in the tail - should still return finite value
        let result = lognormcdf(-40.0, 0.0, 1.0);
        assert!(result.is_ok(), "lognormcdf should handle extreme values");
        assert!(
            result.unwrap().is_finite(),
            "lognormcdf should return finite value"
        );
    }

    #[test]
    fn test_lognormccdf_extreme() {
        // Very far in the upper tail
        let result = lognormccdf(40.0, 0.0, 1.0);
        assert!(result.is_ok(), "lognormccdf should handle extreme values");
        assert!(
            result.unwrap().is_finite(),
            "lognormccdf should return finite value"
        );
    }
}
