//! Simulated observations and trajectories.

mod prediction;
pub use prediction::Prediction;

use crate::Predictions;
use ndarray::{Array2, ShapeBuilder};
use std::{borrow::Cow, sync::Arc};

/// All predictions for one subject in simulation order.
/// Clones share their rows until [add_prediction](Self::add_prediction) is called.
#[derive(Debug, Clone, Default)]
pub struct SubjectPredictions {
    predictions: Arc<Vec<Prediction>>,
}

impl Predictions for SubjectPredictions {
    fn get_predictions(&self) -> Vec<Prediction> {
        self.predictions.to_vec()
    }

    #[inline]
    fn prediction_rows(&self) -> Cow<'_, [Prediction]> {
        Cow::Borrowed(self.predictions())
    }
}

impl SubjectPredictions {
    pub(crate) fn rows_for(subject: &crate::Subject) -> Vec<Prediction> {
        let n = subject
            .occasions()
            .iter()
            .flat_map(|o| o.events())
            .filter(|e| matches!(e, crate::Event::Observation(_)))
            .count();
        Vec::with_capacity(n)
    }

    /// Sum of squared errors over all observed predictions.
    pub fn squared_error(&self) -> f64 {
        self.predictions
            .iter()
            .filter_map(|p| p.observation().map(|obs| (obs - p.prediction()).powi(2)))
            .sum()
    }

    /// Add a new prediction to the collection.
    ///
    /// # Parameters
    /// - `prediction`: The prediction to add
    pub fn add_prediction(&mut self, prediction: Prediction) {
        Arc::make_mut(&mut self.predictions).push(prediction);
    }

    /// Get a reference to the vector of predictions.
    pub fn predictions(&self) -> &Vec<Prediction> {
        &self.predictions
    }

    /// Return a flat vector of prediction values.
    pub fn flat_predictions(&self) -> Vec<f64> {
        self.predictions.iter().map(|p| p.prediction()).collect()
    }

    /// Return a flat vector of time points.
    pub fn flat_times(&self) -> Vec<f64> {
        self.predictions.iter().map(|p| p.time()).collect()
    }

    /// Return a flat vector of observations.
    pub fn flat_observations(&self) -> Vec<Option<f64>> {
        self.predictions.iter().map(|p| p.observation()).collect()
    }
}

impl From<Vec<Prediction>> for SubjectPredictions {
    fn from(predictions: Vec<Prediction>) -> Self {
        Self {
            predictions: Arc::new(predictions),
        }
    }
}

/// Container for predictions across a population of subjects.
///
/// This struct holds predictions for multiple subjects organized in a 2D array
/// where rows represent subjects and columns represent support points (or
/// other groupings).
pub struct PopulationPredictions {
    /// 2D array of subject predictions
    pub subject_predictions: Array2<SubjectPredictions>,
}

impl Default for PopulationPredictions {
    fn default() -> Self {
        Self {
            subject_predictions: Array2::default((0, 0).f()),
        }
    }
}

impl From<Array2<SubjectPredictions>> for PopulationPredictions {
    fn from(subject_predictions: Array2<SubjectPredictions>) -> Self {
        Self {
            subject_predictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_flat_vectors() {
        let predictions = vec![
            Prediction {
                time: 1.0,
                observation: Some(10.0),
                prediction: 11.0,
                ..Default::default()
            },
            Prediction {
                time: 2.0,
                observation: Some(8.0),
                prediction: 9.0,
                ..Default::default()
            },
        ];

        let subject_predictions = SubjectPredictions::from(predictions);

        assert_eq!(subject_predictions.flat_times(), vec![1.0, 2.0]);
        assert_eq!(subject_predictions.flat_predictions(), vec![11.0, 9.0]);
        assert_eq!(
            subject_predictions.flat_observations(),
            vec![Some(10.0), Some(8.0)]
        );
    }
}
