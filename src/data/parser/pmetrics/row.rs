//! Pmetrics-shaped row ingestion for [`Data`] and [`Subject`] assembly.
//!
//! This module owns the Pmetrics row schema, validation, `ADDL` expansion, and
//! occasion construction used by the Pmetrics parser. The public row names are
//! re-exported through their existing paths for API compatibility.
//!
//! [`DataRow`] keeps public route and output labels as strings. Labels such as
//! `"iv"`, `"depot"`, and `"cp"` are preserved through row parsing and later
//! resolved against model metadata by downstream workflows.
//!
//! # Example
//!
//! ```rust
//! use pharmsol::data::parser::DataRow;
//!
//! let row = DataRow::builder("subject_1", 0.0)
//!     .evid(1)
//!     .dose(100.0)
//!     .input("iv")
//!     .addl(3)
//!     .ii(12.0)
//!     .build();
//!
//! let events = row.into_events().unwrap();
//! assert_eq!(events.len(), 4);
//! ```

use crate::data::*;
use std::collections::HashMap;
use thiserror::Error;

fn ensure_finite(value: f64, field: &str, id: &str) -> Result<(), DataError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(DataError::NonFiniteValue {
            field: field.to_string(),
            id: id.to_string(),
        })
    }
}

/// A common representation of one row-shaped event record.
///
/// [`DataRow`] collects the common fields needed to turn one external row
/// into one or more [`Event`] values.
///
/// Build this type from your own column mapping or external schema, then call
/// [`DataRow::into_events`] or [`build_data`] to assemble subjects and datasets.
///
/// A single row can expand into several events when `ADDL` and `II` are both
/// present.
///
/// # Fields
///
/// All fields use the public labeling conventions:
/// - `input` and `outeq` preserve the route and output labels from the source data
/// - `evid`: 0=observation, 1=dose, 2=covariates only, 3=reset only, 4=reset with dose
/// - `addl`: positive=forward in time, negative=backward in time
/// - a covariate name ending in `!` selects fixed carry-forward interpolation
///
/// # Example
///
/// ```rust
/// use pharmsol::data::parser::DataRow;
///
/// let obs = DataRow::builder("pt1", 1.0)
///     .evid(0)
///     .out(25.5)
///     .outeq("cp")
///     .build();
///
/// let dose = DataRow::builder("pt1", 0.0)
///     .evid(1)
///     .dose(100.0)
///     .input("iv")
///     .addl(-10)
///     .ii(12.0)
///     .build();
///
/// let events = dose.into_events().unwrap();
/// assert_eq!(obs.outeq.as_ref().map(|label| label.as_str()), Some("cp"));
/// assert_eq!(events.len(), 11);
/// ```
#[derive(Debug, Clone, Default)]
pub struct DataRow {
    /// Subject identifier (required)
    pub id: String,
    /// Event time (required)
    pub time: f64,
    /// Event type: 0=observation, 1=dose, 2=covariates only, 3=reset only, 4=reset with dose
    pub evid: i64,
    /// Dose amount (for EVID=1)
    pub dose: Option<f64>,
    /// Infusion duration (if > 0, dose is infusion; otherwise bolus)
    pub dur: Option<f64>,
    /// Additional doses count (positive=forward, negative=backward in time)
    pub addl: Option<i64>,
    /// Interdose interval for ADDL
    pub ii: Option<f64>,
    /// Input route label
    pub input: Option<InputLabel>,
    /// Observed value (for EVID=0)
    pub out: Option<f64>,
    /// Output label
    pub outeq: Option<OutputLabel>,
    /// Censoring indicator
    pub cens: Option<Censor>,
    /// Error polynomial coefficients
    pub c0: Option<f64>,
    /// Error polynomial coefficients
    pub c1: Option<f64>,
    /// Error polynomial coefficients
    pub c2: Option<f64>,
    /// Error polynomial coefficients
    pub c3: Option<f64>,
    /// Covariate values at this time point
    pub covariates: HashMap<String, f64>,
}

impl DataRow {
    /// Create a builder for constructing one [`DataRow`].
    ///
    /// # Arguments
    ///
    /// * `id` - Subject identifier
    /// * `time` - Event time
    ///
    /// # Example
    ///
    /// ```rust
    /// use pharmsol::data::parser::DataRow;
    ///
    /// let row = DataRow::builder("patient_001", 0.0)
    ///     .evid(1)
    ///     .dose(100.0)
    ///     .input("depot")
    ///     .build();
    /// ```
    pub fn builder(id: impl Into<String>, time: f64) -> DataRowBuilder {
        DataRowBuilder::new(id, time)
    }

    fn validate(&self) -> Result<(), DataError> {
        if self.id.is_empty() {
            return Err(DataError::InvalidDataRow(
                "subject ID cannot be empty".to_string(),
            ));
        }
        ensure_finite(self.time, "TIME", &self.id)?;
        for (field, value) in [
            ("DUR", self.dur),
            ("DOSE", self.dose),
            ("II", self.ii),
            ("OUT", self.out),
            ("C0", self.c0),
            ("C1", self.c1),
            ("C2", self.c2),
            ("C3", self.c3),
        ] {
            if let Some(value) = value {
                ensure_finite(value, field, &self.id)?;
            }
        }
        for (name, value) in &self.covariates {
            ensure_finite(*value, name, &self.id)?;
        }

        let coefficients = [self.c0, self.c1, self.c2, self.c3];
        let present = coefficients.iter().filter(|value| value.is_some()).count();
        if present != 0 && present != coefficients.len() {
            return Err(DataError::InvalidDataRow(format!(
                "partial error polynomial for {} at time {}",
                self.id, self.time
            )));
        }

        if self.addl.is_some_and(|addl| addl != 0) {
            if !matches!(self.evid, 1 | 4) {
                return Err(DataError::InvalidDataRow(format!(
                    "nonzero ADDL for {} at time {} requires a dose row",
                    self.id, self.time
                )));
            }
            if !self.ii.is_some_and(|ii| ii > 0.0) {
                return Err(DataError::InvalidDataRow(format!(
                    "nonzero ADDL for {} at time {} requires a positive II",
                    self.id, self.time
                )));
            }
        }

        if self.evid == 4 && (self.dose.is_none() || self.input.is_none()) {
            return Err(DataError::InvalidDataRow(format!(
                "EVID=4 row for {} at time {} must contain a dose and INPUT",
                self.id, self.time
            )));
        }
        if matches!(self.evid, 1 | 4) && self.dur.is_some_and(|duration| duration < 0.0) {
            return Err(DataError::InvalidDataRow(format!(
                "dose row for {} at time {} contains a negative duration",
                self.id, self.time
            )));
        }
        if !matches!(self.evid, 0..=4) {
            return Err(DataError::UnknownEvid {
                evid: self.evid as isize,
                id: self.id.clone(),
                time: self.time,
            });
        }
        Ok(())
    }

    /// Get error polynomial if all coefficients are present
    fn get_errorpoly(&self) -> Option<ErrorPoly> {
        match (self.c0, self.c1, self.c2, self.c3) {
            (Some(c0), Some(c1), Some(c2), Some(c3)) => Some(ErrorPoly::new(c0, c1, c2, c3)),
            _ => None,
        }
    }

    /// Convert this row into one or more [`Event`] values.
    ///
    /// This method performs the row-level translation logic:
    /// - EVID interpretation (0=observation, 1=dose, 2=covariates only, 3=reset only, 4=reset with dose)
    /// - ADDL/II expansion (both positive and negative directions)
    /// - Infusion vs bolus detection based on DUR
    /// - Censoring and error polynomial handling
    /// - Preservation of public input and output labels
    ///
    /// # ADDL Expansion
    ///
    /// When `addl` and `ii` are both specified:
    /// - **Positive ADDL**: Additional doses are placed *after* the base time
    ///   - Example: time=0, addl=3, ii=12 → doses at 12, 24, 36, then 0
    /// - **Negative ADDL**: Additional doses are placed *before* the base time
    ///   - Example: time=0, addl=-3, ii=12 → doses at -36, -24, -12, then 0
    ///
    /// # Returns
    ///
    /// A vector of Events. A single row may produce multiple events when ADDL is used.
    /// EVID=2 and EVID=3 produce no events; [`build_data`] collects their covariates
    /// at the row time and starts a new occasion for EVID=3.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] if required fields are missing for the given EVID:
    /// - EVID=0: Requires `outeq`
    /// - EVID=1: Requires `dose` and `input`; if `dur > 0`, it's an infusion
    ///
    /// # Example
    ///
    /// ```rust
    /// use pharmsol::data::parser::DataRow;
    ///
    /// let row = DataRow::builder("pt1", 0.0)
    ///     .evid(1)
    ///     .dose(100.0)
    ///     .input("iv")
    ///     .addl(2)
    ///     .ii(24.0)
    ///     .build();
    ///
    /// let events = row.into_events().unwrap();
    /// assert_eq!(events.len(), 3);
    ///
    /// let times: Vec<f64> = events.iter().map(|e| e.time()).collect();
    /// assert_eq!(times, vec![24.0, 48.0, 0.0]);
    /// ```
    pub fn into_events(self) -> Result<Vec<Event>, DataError> {
        self.validate()?;
        let mut events: Vec<Event> = Vec::new();

        match self.evid {
            2 | 3 => {} // Covariates and occasion boundaries are handled by build_data.
            0 => {
                // Observation event
                let outeq =
                    self.outeq
                        .clone()
                        .ok_or_else(|| DataError::MissingObservationOuteq {
                            id: self.id.clone(),
                            time: self.time,
                        })?;
                events.push(Event::Observation(Observation::new(
                    self.time,
                    self.out,
                    outeq,
                    self.get_errorpoly(),
                    0, // occasion set later
                    self.cens.unwrap_or(Censor::None),
                )));
            }
            1 | 4 => {
                // Dosing event (1) or reset with dose (4)
                let input = self
                    .input
                    .clone()
                    .ok_or_else(|| DataError::MissingBolusInput {
                        id: self.id.clone(),
                        time: self.time,
                    })?;

                let event = if self.dur.unwrap_or(0.0) > 0.0 {
                    // Infusion
                    Event::Infusion(Infusion::new(
                        self.time,
                        self.dose.ok_or_else(|| DataError::MissingInfusionDose {
                            id: self.id.clone(),
                            time: self.time,
                        })?,
                        input,
                        self.dur.ok_or_else(|| DataError::MissingInfusionDur {
                            id: self.id.clone(),
                            time: self.time,
                        })?,
                        0,
                    ))
                } else {
                    // Bolus
                    Event::Bolus(Bolus::new(
                        self.time,
                        self.dose.ok_or_else(|| DataError::MissingBolusDose {
                            id: self.id.clone(),
                            time: self.time,
                        })?,
                        input,
                        0,
                    ))
                };

                // Handle ADDL/II expansion
                if let (Some(addl), Some(ii)) = (self.addl, self.ii) {
                    if addl != 0 {
                        let repetitions = addl
                            .checked_abs()
                            .and_then(|count| usize::try_from(count).ok())
                            .ok_or_else(|| {
                                DataError::InvalidDataRow(format!(
                                    "ADDL for {} at time {} is too large to expand",
                                    self.id, self.time
                                ))
                            })?;
                        events.try_reserve(repetitions).map_err(|_| {
                            DataError::InvalidDataRow(format!(
                                "ADDL for {} at time {} is too large to expand",
                                self.id, self.time
                            ))
                        })?;
                        let interval = ii.abs();
                        let direction = addl.signum() as f64;

                        for repetition in 1..=repetitions {
                            let offset = direction * interval * repetition as f64;
                            if !(event.time() + offset).is_finite() {
                                return Err(DataError::NonFiniteValue {
                                    field: "expanded TIME".to_string(),
                                    id: self.id.clone(),
                                });
                            }
                            let mut repeated = event.clone();
                            repeated.inc_time(offset);
                            events.push(repeated);
                        }
                    }
                }

                events.push(event);
            }
            _ => {
                return Err(DataError::UnknownEvid {
                    evid: self.evid as isize,
                    id: self.id.clone(),
                    time: self.time,
                });
            }
        }

        Ok(events)
    }

    /// Get the covariate values for this row
    ///
    /// Returns a reference to the HashMap of covariate name → value pairs.
    pub fn covariates(&self) -> &HashMap<String, f64> {
        &self.covariates
    }

    /// Check if this row represents a new occasion (EVID=3 or EVID=4).
    pub fn is_occasion_reset(&self) -> bool {
        matches!(self.evid, 3 | 4)
    }

    /// Get the subject ID
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Get the event time
    pub fn time(&self) -> f64 {
        self.time
    }
}

/// Fluent builder for [`DataRow`].
///
/// Use [`DataRowBuilder`] when you have row-shaped data in memory and want to
/// construct rows incrementally before calling [`DataRow::into_events`] or
/// [`build_data`].
///
/// # Example
///
/// ```rust
/// use pharmsol::data::parser::DataRow;
/// use pharmsol::data::Censor;
///
/// let row = DataRow::builder("patient_001", 1.5)
///     .evid(0)
///     .out(25.5)
///     .outeq("cp")
///     .cens(Censor::None)
///     .covariate("weight", 70.0)
///     .covariate("age", 45.0)
///     .build();
/// ```
#[derive(Debug, Clone)]
pub struct DataRowBuilder {
    row: DataRow,
}

impl DataRowBuilder {
    /// Create a new builder with required fields
    ///
    /// # Arguments
    ///
    /// * `id` - Subject identifier
    /// * `time` - Event time
    pub fn new(id: impl Into<String>, time: f64) -> Self {
        Self {
            row: DataRow {
                id: id.into(),
                time,
                evid: 0, // Default to observation
                ..Default::default()
            },
        }
    }

    /// Set the event type
    ///
    /// # Arguments
    ///
    /// * `evid` - Event ID: 0=observation, 1=dose, 2=covariates only, 3=reset only, 4=reset with dose
    pub fn evid(mut self, evid: i64) -> Self {
        self.row.evid = evid;
        self
    }

    /// Set the dose amount
    ///
    /// Required for EVID=1 (dosing events).
    pub fn dose(mut self, dose: f64) -> Self {
        self.row.dose = Some(dose);
        self
    }

    /// Set the infusion duration
    ///
    /// If > 0, the dose is treated as an infusion rather than a bolus.
    pub fn dur(mut self, dur: f64) -> Self {
        self.row.dur = Some(dur);
        self
    }

    /// Set the additional doses count
    ///
    /// # Arguments
    ///
    /// * `addl` - Number of additional doses
    ///   - Positive: doses placed after the base time
    ///   - Negative: doses placed before the base time
    pub fn addl(mut self, addl: i64) -> Self {
        self.row.addl = Some(addl);
        self
    }

    /// Set the interdose interval
    ///
    /// Used with ADDL to specify time between additional doses.
    pub fn ii(mut self, ii: f64) -> Self {
        self.row.ii = Some(ii);
        self
    }

    /// Set the input route label.
    ///
    /// Required for EVID=1 dosing rows.
    /// The provided value is preserved as the public label until downstream
    /// model resolution.
    pub fn input(mut self, input: impl ToString) -> Self {
        self.row.input = Some(InputLabel::new(input));
        self
    }

    /// Set the observed value
    ///
    /// Used for EVID=0 (observation events).
    pub fn out(mut self, out: f64) -> Self {
        self.row.out = Some(out);
        self
    }

    /// Set the output label.
    ///
    /// Required for EVID=0 observation rows.
    /// The provided value is preserved as the public label until downstream
    /// model resolution.
    pub fn outeq(mut self, outeq: impl ToString) -> Self {
        self.row.outeq = Some(OutputLabel::new(outeq));
        self
    }

    /// Set the censoring type
    pub fn cens(mut self, cens: Censor) -> Self {
        self.row.cens = Some(cens);
        self
    }

    /// Set error polynomial coefficients
    ///
    /// The error polynomial models observation error as:
    /// SD = c0 + c1*Y + c2*Y² + c3*Y³
    pub fn error_poly(mut self, c0: f64, c1: f64, c2: f64, c3: f64) -> Self {
        self.row.c0 = Some(c0);
        self.row.c1 = Some(c1);
        self.row.c2 = Some(c2);
        self.row.c3 = Some(c3);
        self
    }

    /// Add a covariate value
    ///
    /// Can be called multiple times to add multiple covariates.
    ///
    /// # Arguments
    ///
    /// * `name` - Covariate name
    /// * `value` - Covariate value at this time point
    pub fn covariate(mut self, name: impl Into<String>, value: f64) -> Self {
        self.row.covariates.insert(name.into(), value);
        self
    }

    /// Build the DataRow
    pub fn build(self) -> DataRow {
        self.row
    }
}

/// Build a [`Data`] object from row-shaped input.
///
/// This function assembles rows into subjects and occasions:
/// - Groups rows by subject ID
/// - Splits into occasions at EVID=3 or EVID=4 boundaries
/// - Converts rows to events via [`DataRow::into_events()`]
/// - Builds covariates from row covariate data
/// - Preserves per-subject row order within each occasion block
///
/// Use this when you already have a collection of [`DataRow`] values in memory.
/// If your source file is a Pmetrics CSV, use [`crate::data::parser::read_pmetrics`]
/// instead.
///
/// # Example
///
/// ```rust
/// use pharmsol::data::parser::{DataRow, build_data};
///
/// let rows = vec![
///     DataRow::builder("pt1", 0.0)
///         .evid(1).dose(100.0).input("iv").build(),
///     DataRow::builder("pt1", 1.0)
///         .evid(0).out(50.0).outeq("cp").build(),
///     DataRow::builder("pt1", 24.0)
///         .evid(4).dose(100.0).input("iv").build(),
///     DataRow::builder("pt1", 25.0)
///         .evid(0).out(48.0).outeq("cp").build(),
///     DataRow::builder("pt2", 0.0)
///         .evid(1).dose(50.0).input("iv").build(),
/// ];
///
/// let data = build_data(rows).unwrap();
/// assert_eq!(data.subjects().len(), 2);
/// assert_eq!(data.subjects()[0].occasions().len(), 2);
/// ```
pub fn build_data(rows: impl IntoIterator<Item = DataRow>) -> Result<Data, DataError> {
    build_data_checked(rows, |_, _, _| Ok(()))
}

/// Check each occasion after ADDL expansion, while source record order is still available.
pub(crate) fn build_data_checked(
    rows: impl IntoIterator<Item = DataRow>,
    check: impl Fn(&str, usize, &[Event]) -> Result<(), DataError>,
) -> Result<Data, DataError> {
    // Group rows by subject ID
    let mut rows_map: std::collections::HashMap<String, Vec<DataRow>> =
        std::collections::HashMap::new();
    for row in rows {
        rows_map.entry(row.id.clone()).or_default().push(row);
    }

    let mut subjects: Vec<Subject> = Vec::new();

    for (id, rows) in rows_map {
        // Split rows into occasion blocks at reset boundaries.
        let split_indices: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row.is_occasion_reset().then_some(i))
            .collect();

        let mut block_rows_vec: Vec<&[DataRow]> = Vec::new();
        let mut start = 0;
        for &split_index in &split_indices {
            if start < split_index {
                block_rows_vec.push(&rows[start..split_index]);
            }
            start = split_index;
        }
        if start < rows.len() {
            block_rows_vec.push(&rows[start..]);
        }

        // Build occasions
        let mut occasions: Vec<Occasion> = Vec::new();
        for (block_index, block) in block_rows_vec.iter().enumerate() {
            let mut events: Vec<Event> = Vec::new();

            // Collect covariate observations for this block
            let mut observed_covariates: std::collections::HashMap<String, Vec<(f64, f64)>> =
                std::collections::HashMap::new();

            for row in *block {
                // Parse events
                let row_events = row.clone().into_events()?;
                events.extend(row_events);

                // Collect covariates
                for (name, value) in &row.covariates {
                    let observations = observed_covariates.entry(name.clone()).or_default();
                    if let Some((_, existing)) =
                        observations.iter().find(|(time, _)| *time == row.time)
                    {
                        if existing != value {
                            return Err(DataError::InvalidDataRow(format!(
                                "conflicting covariate `{name}` values for subject `{id}` occasion {block_index} at time {}",
                                row.time
                            )));
                        }
                    } else {
                        observations.push((row.time, *value));
                    }
                }
            }

            check(&id, block_index, &events)?;

            // Set occasion index on all events
            events.iter_mut().for_each(|e| e.set_occasion(block_index));

            // Build covariates
            let covariates = Covariates::from_row_observations(&observed_covariates);

            // Create occasion
            let mut occasion = Occasion::new(block_index);
            occasion.events = events;
            occasion.covariates = covariates;
            occasion.sort();
            occasions.push(occasion);
        }

        subjects.push(Subject::new(id, occasions));
    }

    // Sort subjects alphabetically by ID for consistent ordering
    subjects.sort_by(|a, b| a.id().cmp(b.id()));

    Ok(Data::new(subjects))
}

/// Errors returned while ingesting or exporting row-shaped data.
#[derive(Error, Debug, Clone)]
pub enum DataError {
    /// Error encountered when reading or writing CSV data
    #[error("CSV error: {0}")]
    CSVError(String),
    /// Encountered an unsupported EVID value
    #[error("Unsupported EVID={evid} for subject {id} at time {time}")]
    UnknownEvid { evid: isize, id: String, time: f64 },
    /// Required observation output label (`OUTEQ`) is missing
    #[error("Observation OUTEQ is missing for {id} at time {time}")]
    MissingObservationOuteq { id: String, time: f64 },
    /// Required infusion dose amount is missing
    #[error("Infusion amount (DOSE) is missing for {id} at time {time}")]
    MissingInfusionDose { id: String, time: f64 },
    /// Required infusion duration is missing
    #[error("Infusion duration (DUR) is missing for {id} at time {time}")]
    MissingInfusionDur { id: String, time: f64 },
    /// Required bolus dose amount is missing
    #[error("Bolus amount (DOSE) is missing for {id} at time {time}")]
    MissingBolusDose { id: String, time: f64 },
    /// Required bolus input label (`INPUT`) is missing
    #[error("Bolus input label (INPUT) is missing for {id} at time {time}")]
    MissingBolusInput { id: String, time: f64 },
    /// A row or exported value was not finite
    #[error("Nonfinite value in {field} for {id}")]
    NonFiniteValue { field: String, id: String },
    /// A row violated an ingestion invariant
    #[error("Invalid data row: {0}")]
    InvalidDataRow(String),
    /// Data cannot be represented by the current Pmetrics CSV format
    #[error("Data cannot be represented as Pmetrics CSV: {0}")]
    UnrepresentablePmetricsData(String),
    /// The Pmetrics data was invalid
    #[error("Invalid Pmetrics data: {0}")]
    InvalidPmetricsData(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_observation_row() {
        let row = DataRow::builder("pt1", 1.0)
            .evid(0)
            .out(25.5)
            .outeq(1)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 1);

        match &events[0] {
            Event::Observation(obs) => {
                assert_eq!(obs.time(), 1.0);
                assert_eq!(obs.value(), Some(25.5));
                assert_eq!(obs.outeq(), 1); // Kept as 1-indexed
            }
            _ => panic!("Expected observation event"),
        }
    }

    #[test]
    fn test_bolus_row() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 1);

        match &events[0] {
            Event::Bolus(bolus) => {
                assert_eq!(bolus.time(), 0.0);
                assert_eq!(bolus.amount(), 100.0);
                assert_eq!(bolus.input(), 1); // Kept as 1-indexed
            }
            _ => panic!("Expected bolus event"),
        }
    }

    #[test]
    fn test_infusion_row() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .dur(2.0)
            .input(1)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 1);

        match &events[0] {
            Event::Infusion(inf) => {
                assert_eq!(inf.time(), 0.0);
                assert_eq!(inf.amount(), 100.0);
                assert_eq!(inf.duration(), 2.0);
                assert_eq!(inf.input(), 1); // Kept as 1-indexed
            }
            _ => panic!("Expected infusion event"),
        }
    }

    #[test]
    fn test_positive_addl() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .addl(3)
            .ii(12.0)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 4); // Original + 3 additional

        let times: Vec<f64> = events.iter().map(|e| e.time()).collect();
        // Additional doses come first, then original
        assert_eq!(times, vec![12.0, 24.0, 36.0, 0.0]);
    }

    #[test]
    fn test_negative_addl() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .addl(-3)
            .ii(12.0)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 4); // Original + 3 additional

        let times: Vec<f64> = events.iter().map(|e| e.time()).collect();
        // Negative ADDL: doses go backward in time
        assert_eq!(times, vec![-12.0, -24.0, -36.0, 0.0]);
    }

    #[test]
    fn test_large_negative_addl() {
        // Match the pharmsol pmetrics test case
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .addl(-10)
            .ii(12.0)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 11); // Original + 10 additional

        let times: Vec<f64> = events.iter().map(|e| e.time()).collect();
        assert_eq!(
            times,
            vec![-12.0, -24.0, -36.0, -48.0, -60.0, -72.0, -84.0, -96.0, -108.0, -120.0, 0.0]
        );
    }

    #[test]
    fn test_infusion_with_addl() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .dur(1.0)
            .input(1)
            .addl(2)
            .ii(24.0)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 3);

        // All events should be infusions
        for event in &events {
            match event {
                Event::Infusion(inf) => {
                    assert_eq!(inf.amount(), 100.0);
                    assert_eq!(inf.duration(), 1.0);
                }
                _ => panic!("Expected infusion event"),
            }
        }
    }

    /// After `build_data` assembles an occasion, the expanded dose events must be
    /// in strictly non-decreasing time order regardless of the ADDL direction.
    fn assert_dose_times_sorted(subject: &crate::Subject) {
        for occasion in subject.occasions() {
            let times: Vec<f64> = occasion.events().iter().map(|e| e.time()).collect();
            for pair in times.windows(2) {
                assert!(
                    pair[0] <= pair[1],
                    "events out of order: {:?} then {:?} in full list {times:?}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }

    #[test]
    fn test_build_data_positive_addl_is_sorted() {
        let rows = vec![DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input("iv")
            .addl(24)
            .ii(120.0)
            .build()];

        let data = build_data(rows).unwrap();
        let subject = data.get_subject("pt1").unwrap();
        assert_dose_times_sorted(subject);

        let times: Vec<f64> = subject.occasions()[0]
            .events()
            .iter()
            .map(|e| e.time())
            .collect();
        // Base dose at 0, then 24 additional doses spaced by 120.
        assert_eq!(times.len(), 25);
        assert_eq!(times.first(), Some(&0.0));
        assert_eq!(times.last(), Some(&2880.0));
    }

    #[test]
    fn test_build_data_negative_addl_is_sorted() {
        let rows = vec![DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(500.0)
            .dur(0.5)
            .input("iv")
            .addl(-1)
            .ii(48.0)
            .build()];

        let data = build_data(rows).unwrap();
        let subject = data.get_subject("pt1").unwrap();
        assert_dose_times_sorted(subject);

        let times: Vec<f64> = subject.occasions()[0]
            .events()
            .iter()
            .map(|e| e.time())
            .collect();
        // Negative ADDL places the extra dose *before* the base dose.
        assert_eq!(times, vec![-48.0, 0.0]);
    }

    #[test]
    fn test_build_data_mixed_regimen_from_issue_is_sorted() {
        // Mirrors the regimen from issue #292: a negative-ADDL infusion, a block
        // of observations, then a long positive-ADDL infusion regimen.
        let mut rows = vec![DataRow::builder("51", 0.0)
            .evid(1)
            .dose(500.0)
            .dur(0.5)
            .input("iv")
            .addl(-1)
            .ii(48.0)
            .build()];

        for t in [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0] {
            rows.push(
                DataRow::builder("51", t)
                    .evid(0)
                    .out(1.0)
                    .outeq("cp")
                    .build(),
            );
        }

        rows.push(
            DataRow::builder("51", 25.0)
                .evid(1)
                .dose(20000.0)
                .dur(0.0001)
                .input("iv")
                .addl(24)
                .ii(120.0)
                .build(),
        );

        let data = build_data(rows).unwrap();
        let subject = data.get_subject("51").unwrap();
        assert_dose_times_sorted(subject);

        // The last infusion of the long regimen lands at 25 + 24 * 120 = 2905.
        let last_time = subject.occasions()[0]
            .events()
            .iter()
            .map(|e| e.time())
            .fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(last_time, 2905.0);
    }

    #[test]
    fn test_addl_expansion_uses_exact_multiples() {
        let rows = vec![DataRow::builder("pt1", 25.0)
            .evid(1)
            .dose(100.0)
            .input("iv")
            .addl(24)
            .ii(0.1)
            .build()];

        let data = build_data(rows).unwrap();
        let subject = data.get_subject("pt1").unwrap();
        let times: Vec<f64> = subject.occasions()[0]
            .events()
            .iter()
            .map(|e| e.time())
            .collect();

        let expected: Vec<f64> = (0..=24).map(|k| 25.0 + 0.1 * k as f64).collect();
        assert_eq!(times, expected);
    }

    #[test]
    fn test_covariates() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(0)
            .out(25.0)
            .outeq(1)
            .covariate("weight", 70.0)
            .covariate("age", 45.0)
            .build();

        assert_eq!(row.covariates().len(), 2);
        assert_eq!(row.covariates().get("weight"), Some(&70.0));
        assert_eq!(row.covariates().get("age"), Some(&45.0));
    }

    #[test]
    fn test_error_poly() {
        let row = DataRow::builder("pt1", 1.0)
            .evid(0)
            .out(25.0)
            .outeq(1)
            .error_poly(0.1, 0.2, 0.0, 0.0)
            .build();

        let events = row.into_events().unwrap();
        match &events[0] {
            Event::Observation(obs) => {
                let ep = obs.errorpoly().unwrap();
                assert_eq!(ep.coefficients(), (0.1, 0.2, 0.0, 0.0));
            }
            _ => panic!("Expected observation"),
        }
    }

    #[test]
    fn test_censoring() {
        let row = DataRow::builder("pt1", 1.0)
            .evid(0)
            .out(0.5)
            .outeq(1)
            .cens(Censor::BLOQ)
            .build();

        let events = row.into_events().unwrap();
        match &events[0] {
            Event::Observation(obs) => {
                assert!(obs.censored());
                assert_eq!(obs.censoring(), Censor::BLOQ);
            }
            _ => panic!("Expected observation"),
        }
    }

    #[test]
    fn test_missing_outeq_error() {
        let row = DataRow::builder("pt1", 1.0)
            .evid(0)
            .out(25.0)
            // Missing outeq
            .build();

        let result = row.into_events();
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            DataError::MissingObservationOuteq { .. }
        ));
    }

    #[test]
    fn test_missing_dose_error() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .input(1)
            // Missing dose
            .build();

        let result = row.into_events();
        assert!(result.is_err());
    }

    #[test]
    fn test_missing_input_error() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            // Missing input
            .build();

        let result = row.into_events();
        assert!(result.is_err());
    }

    #[test]
    fn test_unknown_evid_error() {
        let row = DataRow::builder("pt1", 0.0).evid(99).build();

        let result = row.into_events();
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            DataError::UnknownEvid { evid: 99, .. }
        ));
    }

    #[test]
    fn test_addl_zero_has_no_effect() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .addl(0)
            .ii(12.0)
            .build();

        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 1); // Only original dose
    }

    #[test]
    fn test_addl_without_ii_is_rejected() {
        let row = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input(1)
            .addl(5)
            .build();

        assert!(matches!(
            row.into_events(),
            Err(DataError::InvalidDataRow(message))
                if message.contains("requires a positive II")
        ));
    }

    #[test]
    fn direct_rows_use_the_shared_validation() {
        let negative_duration = DataRow::builder("pt1", 0.0)
            .evid(1)
            .dose(100.0)
            .input("iv")
            .dur(-1.0)
            .build();
        assert!(matches!(
            negative_duration.into_events(),
            Err(DataError::InvalidDataRow(message))
                if message.contains("negative duration")
        ));

        let mut partial_error = DataRow::builder("pt1", 1.0).evid(0).outeq("cp").build();
        partial_error.c0 = Some(0.1);
        assert!(matches!(
            partial_error.into_events(),
            Err(DataError::InvalidDataRow(message))
                if message.contains("partial error polynomial")
        ));
    }

    #[test]
    fn test_evid_4_reset() {
        let row = DataRow::builder("pt1", 24.0)
            .evid(4)
            .dose(100.0)
            .input(1)
            .build();

        assert!(row.is_occasion_reset());
        let events = row.into_events().unwrap();
        assert_eq!(events.len(), 1);
    }
}
