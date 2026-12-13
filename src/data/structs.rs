use crate::{
    data::*,
    simulator::{Fa, Lag, V},
    Censor,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;

/// Times, values and censoring flags for one output label
pub(crate) type ObservedSeries = (Vec<f64>, Vec<f64>, Vec<Censor>);

/// The main data container for pharmacokinetic/pharmacodynamic data
///
/// [Data] is a collection of [Subject] instances, which themselves contain [Occasion] instances with [Event]s.
/// This structure represents the complete dataset for pharmacometric analysis.
///
/// # Examples
///
/// ```
/// use pharmsol::*;
///
/// // Create subjects
/// let subject1 = Subject::builder("patient_001")
///     .bolus(0.0, 100.0, 0)
///     .observation(1.0, 5.0, 0)
///     .build()
///     .unwrap();
///     
/// let subject2 = Subject::builder("patient_002")
///     .bolus(0.0, 120.0, 0)
///     .observation(1.0, 6.0, 0)
///     .build()
///     .unwrap();
///     
/// // Create dataset with multiple subjects
/// let mut data = Data::new(vec![subject1]);
/// data.add_subject(subject2);
///
/// // Filter data
/// let filtered = data.filter_include(&["patient_001".to_string()]);
/// ```
///
/// # Serialization
///
/// Deserialization needs a self-describing format such as JSON, because a
/// covariate observation may hold a number or a categorical label. This
/// applies to all-numeric data too: formats that are not self-describing,
/// such as bincode, cannot read a [Data] value.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct Data {
    subjects: Vec<Subject>,
}
impl Data {
    /// Constructs a new [Data] object from a vector of [Subject]s
    ///
    /// It is recommended to construct subjects using the [`crate::data::builder::SubjectBuilder`] to ensure proper data formatting.
    ///
    /// # Arguments
    ///
    /// * `subjects` - Vector of [Subject]s to include in the dataset
    pub fn new(subjects: Vec<Subject>) -> Self {
        Data { subjects }
    }

    /// Get a vector of references to all subjects in the dataset
    ///
    /// # Returns
    ///
    /// Vector of references to all subjects
    pub fn subjects(&self) -> Vec<&Subject> {
        self.subjects.iter().collect()
    }

    pub(crate) fn subjects_slice(&self) -> &[Subject] {
        &self.subjects
    }

    /// Add a subject to the dataset
    ///
    /// # Arguments
    ///
    /// * `subject` - Subject to add to the dataset
    pub fn add_subject(&mut self, subject: Subject) {
        self.subjects.push(subject);
    }

    /// Get a specific subject by ID
    ///
    /// # Arguments
    ///
    /// * `id` - The ID of the subject to retrieve
    ///
    /// # Returns
    ///
    /// An `Option` containing a reference to the subject if found, or `None` if not found
    pub fn get_subject(&self, id: &str) -> Option<&Subject> {
        self.subjects.iter().find(|subject| subject.id() == id)
    }

    /// Get a mutable reference to a specific subject by ID
    ///
    /// # Arguments
    ///
    /// * `id` - The ID of the subject to retrieve
    ///
    /// # Returns
    ///
    /// An `Option` containing a reference to the subject if found, or `None` if not found
    pub fn get_subject_mut(&mut self, id: &str) -> Option<&mut Subject> {
        self.subjects.iter_mut().find(|subject| subject.id() == id)
    }

    /// Filter the dataset to include only subjects with specific IDs
    ///
    /// # Arguments
    ///
    /// * `include` - Vector of subject IDs to include
    ///
    /// # Returns
    ///
    /// A new `Data` object containing only the specified subjects
    pub fn filter_include(&self, include: &[String]) -> Data {
        let subjects = self
            .subjects
            .iter()
            .filter(|subject| include.iter().any(|id| id == subject.id()))
            .cloned()
            .collect();
        Data::new(subjects)
    }

    /// Filter the dataset to exclude subjects with specific IDs
    ///
    /// # Arguments
    ///
    /// * `exclude` - Vector of subject IDs to exclude
    ///
    /// # Returns
    ///
    /// A new `Data` object with the specified subjects excluded
    pub fn filter_exclude(&self, exclude: Vec<String>) -> Data {
        let subjects = self
            .subjects
            .iter()
            .filter(|subject| !exclude.iter().any(|id| id == subject.id()))
            .cloned()
            .collect();
        Data::new(subjects)
    }

    /// Expand the dataset by adding observations at regular time intervals
    ///
    /// This is useful for creating a dense grid of time points for simulations.
    /// Observations are only added if they don't already exist at that time/outeq combination.
    ///
    /// # Arguments
    ///
    /// * `idelta` - Time interval between added observations. Times are handled
    ///   with microsecond resolution, so `idelta` must be at least `5e-7`
    ///   (0.5 µs, which rounds up to 1 µs); any smaller positive value rounds
    ///   to zero and the dataset is returned unchanged.
    /// * `tad` - Additional time to add after the last dose (time after dose)
    ///
    /// The grid for each occasion starts at 0. If the occasion's earliest event
    /// (dose or observation) is before 0, the grid instead starts at that event
    /// and continues from the next multiple of `idelta`, so the simulation
    /// still starts at the first real event and every later grid time is a
    /// multiple of `idelta` measured from t = 0. The grid ends at the last dose
    /// (or infusion end) of the occasion plus `tad`, inclusive.
    ///
    /// # Returns
    ///
    /// A new `Data` object with expanded observations
    pub fn expand(&self, idelta: f64, tad: f64) -> Data {
        if idelta <= 0.0 {
            return self.clone();
        }

        // Work in integer microseconds so the grid always makes progress.
        // A sub-microsecond `idelta` would otherwise round back to the previous
        // time on every iteration and spin forever.
        let step_us = (idelta * 1e6).round() as i64;
        if step_us == 0 {
            return self.clone();
        }

        // Collect unique output equations more efficiently
        let outeq_values = self.get_output_equations();

        // Create new data structure with expanded observations
        let new_subjects = self
            .subjects
            .iter()
            .map(|subject| {
                let new_occasions = subject
                    .occasions
                    .iter()
                    .map(|occasion| {
                        let old_events = occasion.process_events(None);

                        // Determine the last dose time for this occasion
                        let last_time = occasion
                            .events
                            .iter()
                            .filter_map(|event| match event {
                                Event::Bolus(bolus) => Some(bolus.time()),
                                Event::Infusion(infusion) => {
                                    Some(infusion.time() + infusion.duration())
                                }
                                _ => None,
                            })
                            .max_by(|a, b| a.partial_cmp(b).unwrap())
                            .unwrap_or(0.0)
                            + tad;

                        // Earliest event of this occasion. The grid starts here when it is
                        // before 0, so dosing histories with negative times are covered.
                        let first_time = occasion
                            .events
                            .iter()
                            .map(|event| match event {
                                Event::Bolus(bolus) => bolus.time(),
                                Event::Infusion(infusion) => infusion.time(),
                                Event::Observation(obs) => obs.time(),
                            })
                            .min_by(|a, b| a.partial_cmp(b).unwrap())
                            .unwrap_or(0.0);

                        // Create a set of existing (time, outeq) pairs for fast lookup
                        let existing_obs: std::collections::HashSet<(i64, OutputLabel)> =
                            old_events
                                .iter()
                                .filter_map(|event| match event {
                                    Event::Observation(obs) => {
                                        // Convert to microseconds for consistent comparison
                                        let time_key = (obs.time() * 1e6).round() as i64;
                                        Some((time_key, obs.outeq().clone()))
                                    }
                                    _ => None,
                                })
                                .collect();

                        // Generate new observation times, stepping in integer
                        // microseconds to guarantee forward progress.
                        let mut new_events = Vec::new();
                        let mut add_grid_point = |time: f64, time_key: i64| {
                            for outeq in &outeq_values {
                                // Only add if this (time, outeq) combination doesn't exist
                                if !existing_obs.contains(&(time_key, outeq.clone())) {
                                    let obs = Observation::new(
                                        time,
                                        None,
                                        outeq.clone(),
                                        None,
                                        occasion.index,
                                        Censor::None,
                                    );
                                    new_events.push(Event::Observation(obs));
                                }
                            }
                        };

                        // Signed microseconds, so times before 0 neither saturate nor
                        // collide. When the first event is before 0, the grid starts with
                        // a point at that event's exact time, so it is never moved across
                        // the first dose or before the simulation start. It then continues
                        // from the first multiple of `step_us` strictly after that event,
                        // to stay aligned with the grid after 0.
                        let last_time_us = (last_time * 1e6).round() as i64;
                        let mut time_key = if first_time < 0.0 {
                            let first_time_us = (first_time * 1e6).round() as i64;
                            if first_time <= last_time {
                                add_grid_point(first_time, first_time_us);
                            }
                            let mut aligned = -(-first_time_us).div_euclid(step_us) * step_us;
                            if aligned as f64 / 1e6 <= first_time {
                                aligned += step_us;
                            }
                            aligned
                        } else {
                            0
                        };
                        while time_key <= last_time_us {
                            add_grid_point(time_key as f64 / 1e6, time_key);
                            time_key += step_us;
                        }

                        // Add original events
                        new_events.extend(old_events);

                        // Create new occasion and sort events
                        let mut new_occasion = Occasion::new(occasion.index);
                        new_occasion.events = new_events;
                        new_occasion.covariates = occasion.covariates.clone();

                        new_occasion.sort();
                        new_occasion
                    })
                    .collect();

                Subject::new(subject.id.clone(), new_occasions)
            })
            .collect();

        Data::new(new_subjects)
    }

    /// Get an iterator over all subjects
    ///
    /// # Returns
    ///
    /// An iterator yielding references to subjects
    pub fn iter(&'_ self) -> std::slice::Iter<'_, Subject> {
        self.subjects.iter()
    }

    /// Get a mutable iterator over all subjects
    ///
    /// # Returns
    ///
    /// A mutable iterator yielding references to subjects
    pub fn iter_mut(&'_ mut self) -> std::slice::IterMut<'_, Subject> {
        self.subjects.iter_mut()
    }

    /// Get the number of subjects in the dataset
    ///
    /// # Returns
    ///
    /// The number of subjects
    pub fn len(&self) -> usize {
        self.subjects.len()
    }

    /// Check if the dataset is empty
    ///
    /// # Returns
    ///
    /// `true` if there are no subjects, `false` otherwise
    pub fn is_empty(&self) -> bool {
        self.subjects.is_empty()
    }

    /// Get a vector of all unique output labels (outeq) across all subjects
    pub fn get_output_equations(&self) -> Vec<OutputLabel> {
        // Collect all unique outeq values in order of occurrence
        let mut outeq_values: Vec<OutputLabel> = self
            .subjects
            .iter()
            .flat_map(|subject| subject.get_output_equations())
            .collect();
        outeq_values.sort();
        outeq_values.dedup();
        outeq_values
    }
}

impl IntoIterator for Data {
    type Item = Subject;
    type IntoIter = std::vec::IntoIter<Subject>;
    /// Consumes the data and yields owned subjects
    fn into_iter(self) -> Self::IntoIter {
        self.subjects.into_iter()
    }
}

impl<'a> IntoIterator for &'a Data {
    type Item = &'a Subject;
    type IntoIter = std::slice::Iter<'a, Subject>;
    /// Iterate immutably over all subjects in the dataset
    fn into_iter(self) -> Self::IntoIter {
        self.subjects.iter()
    }
}
impl<'a> IntoIterator for &'a mut Data {
    type Item = &'a mut Subject;
    type IntoIter = std::slice::IterMut<'a, Subject>;
    /// Iterate mutably over all subjects in the dataset
    fn into_iter(self) -> Self::IntoIter {
        self.subjects.iter_mut()
    }
}

impl From<Vec<Subject>> for Data {
    /// Convert a vector of subjects into a Data object
    fn from(subjects: Vec<Subject>) -> Data {
        Data::new(subjects)
    }
}

impl From<Subject> for Data {
    /// Convert a subject into a Data object
    fn from(subject: Subject) -> Data {
        Data::new(vec![subject])
    }
}

/// A subject in a pharmacometric dataset
///
/// A [Subject] represents a single individual with one or more occasions of data,
/// each containing events (doses, observations) and covariates.
///
/// # Serialization
///
/// Deserialization needs a self-describing format such as JSON, as for [Data].
#[derive(Serialize, Debug, Deserialize, Clone)]
pub struct Subject {
    id: String,
    occasions: Vec<Occasion>,
    /// Memoized [`Subject::hash`]. Every method that hands out the occasions
    /// mutably clears it.
    #[serde(skip)]
    hash: OnceLock<u64>,
}
impl Subject {
    /// Create a new subject with the given ID and occasions
    ///
    /// # Arguments
    ///
    /// * `id` - The subject identifier
    /// * `occasions` - Vector of occasions for this subject
    pub(crate) fn new(id: String, occasions: Vec<Occasion>) -> Self {
        let mut subject = Subject::from_occasions(id, occasions);
        for occasion in subject.occasions.iter_mut() {
            occasion.sort();
        }
        subject
    }

    /// Get a vector of references to all occasions for this subject
    ///
    /// # Returns
    ///
    /// A slice of all occasions for this subject
    pub fn occasions(&self) -> &[Occasion] {
        &self.occasions
    }

    /// Get the ID of the subject
    ///
    /// # Returns
    ///
    /// The subject's identifier
    pub fn id(&self) -> &String {
        &self.id
    }

    /// Create a new subject from one or more occasions
    ///
    /// This is useful when you want to create a subject from specific occasions
    /// rather than building it completely from scratch.
    ///
    /// # Arguments
    ///
    /// * `id` - The subject identifier
    /// * `occasions` - Vector of occasions to include in this subject
    ///
    /// # Returns
    ///
    /// A new subject containing the specified occasions
    pub fn from_occasions(id: String, occasions: Vec<Occasion>) -> Self {
        Subject {
            id,
            occasions,
            hash: OnceLock::new(),
        }
    }

    /// Iterate over a mutable reference to the occasions
    pub fn occasions_mut(&mut self) -> &mut Vec<Occasion> {
        self.hash.take();
        &mut self.occasions
    }

    /// Get a mutable iterator to the occasions
    pub fn occasions_iter_mut(&'_ mut self) -> std::slice::IterMut<'_, Occasion> {
        self.hash.take();
        self.occasions.iter_mut()
    }

    pub fn get_output_equations(&self) -> Vec<OutputLabel> {
        // Collect all unique outeq values in order of occurrence
        let outeq_values: Vec<OutputLabel> = self
            .occasions
            .iter()
            .flat_map(|occasion| {
                occasion.events.iter().filter_map(|event| match event {
                    Event::Observation(obs) => Some(obs.outeq().clone()),
                    _ => None,
                })
            })
            .collect();
        outeq_values
    }

    /// Get a mutable reference to an occasion by index
    ///
    /// # Arguments
    ///
    /// * `index` - The index of the occasion to retrieve
    ///
    /// # Returns
    ///
    /// An `Option` containing a mutable reference to the occasion if found, or `None` if not found
    pub fn get_occasion_mut(&mut self, index: usize) -> Option<&mut Occasion> {
        self.hash.take();
        self.occasions.iter_mut().find(|occ| occ.index() == index)
    }

    /// Get an iterator over all occasions
    ///
    /// # Returns
    ///
    /// An iterator yielding references to occasions
    pub fn iter(&'_ self) -> std::slice::Iter<'_, Occasion> {
        self.occasions.iter()
    }

    /// Get a mutable iterator over all occasions
    ///
    /// # Returns
    ///
    /// A mutable iterator yielding references to occasions
    pub fn iter_mut(&'_ mut self) -> std::slice::IterMut<'_, Occasion> {
        self.hash.take();
        self.occasions.iter_mut()
    }

    /// Get the number of occasions for this subject
    ///
    /// # Returns
    ///
    /// The number of occasions
    pub fn len(&self) -> usize {
        self.occasions.len()
    }

    /// Check if the subject has any occasions
    ///
    /// # Returns
    ///
    /// `true` if there are no occasions, `false` otherwise
    pub fn is_empty(&self) -> bool {
        self.occasions.is_empty()
    }

    /// Calculate the hash for a subject
    ///
    /// The hash is produced over all events and all covariates of the subject, providing a unique identifier for the subject data.
    /// It is computed once and reused until the subject is modified.
    pub fn hash(&self) -> u64 {
        *self.hash.get_or_init(|| self.compute_hash())
    }

    fn compute_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = ahash::AHasher::default();
        self.id.hash(&mut hasher);
        for occasion in &self.occasions {
            occasion.index.hash(&mut hasher);
            for event in &occasion.events {
                match event {
                    crate::data::event::Event::Bolus(b) => {
                        0u8.hash(&mut hasher);
                        b.time().to_bits().hash(&mut hasher);
                        b.amount().to_bits().hash(&mut hasher);
                        b.input().hash(&mut hasher);
                    }
                    crate::data::event::Event::Infusion(inf) => {
                        1u8.hash(&mut hasher);
                        inf.time().to_bits().hash(&mut hasher);
                        inf.amount().to_bits().hash(&mut hasher);
                        inf.input().hash(&mut hasher);
                        inf.duration().to_bits().hash(&mut hasher);
                    }
                    crate::data::event::Event::Observation(obs) => {
                        2u8.hash(&mut hasher);
                        obs.time().to_bits().hash(&mut hasher);
                        obs.value().map(f64::to_bits).hash(&mut hasher);
                        obs.outeq().hash(&mut hasher);
                        // Cached predictions carry these, and the likelihood
                        // reads them back.
                        (obs.censoring() as u8).hash(&mut hasher);
                        obs.errorpoly()
                            .map(|poly| {
                                let (c0, c1, c2, c3) = poly.coefficients();
                                [c0, c1, c2, c3].map(f64::to_bits)
                            })
                            .hash(&mut hasher);
                    }
                }
            }
            // Also hash covariates to ensure that changes are propagated
            occasion.covariates.hash().hash(&mut hasher);
        }
        hasher.finish()
    }

    // ========================================================================
    // Filtered Observations
    // ========================================================================
}

impl IntoIterator for Subject {
    type Item = Occasion;
    type IntoIter = std::vec::IntoIter<Occasion>;
    /// Consumes the subject and yields owned occasions
    fn into_iter(self) -> Self::IntoIter {
        self.occasions.into_iter()
    }
}
impl<'a> IntoIterator for &'a Subject {
    type Item = &'a Occasion;
    type IntoIter = std::slice::Iter<'a, Occasion>;
    /// Iterate immutably over all occasions in the subject
    fn into_iter(self) -> Self::IntoIter {
        self.occasions.iter()
    }
}
impl<'a> IntoIterator for &'a mut Subject {
    type Item = &'a mut Occasion;
    type IntoIter = std::slice::IterMut<'a, Occasion>;
    /// Iterate mutably over all occasions in the subject
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// An occasion within a subject's dataset
///
/// An [Occasion] represents a distinct period of data collection for a subject,
/// such as a hospital visit or dosing regimen. It contains events (doses, observations)
/// and time-varying covariates.
///
/// # Serialization
///
/// Deserialization needs a self-describing format such as JSON, as for [Data].
#[derive(Serialize, Debug, Deserialize, Clone)]
pub struct Occasion {
    pub(crate) events: Vec<Event>,
    pub(crate) covariates: Covariates,
    pub(crate) index: usize,
}

impl Occasion {
    /// Create a new occasion
    ///
    /// # Arguments
    ///
    /// * `events` - Vector of events for this occasion
    /// * `covariates` - Covariates for this occasion
    /// * `index` - The occasion index (0-based)
    pub(crate) fn new(index: usize) -> Self {
        Occasion {
            events: Vec::new(),
            covariates: Covariates::new(),
            index,
        }
    }

    /// Get a vector of references to all events in this occasion
    ///
    /// # Returns
    ///
    /// A slice of all events in this occasion
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Get the index of the occasion
    ///
    /// # Returns
    ///
    /// The occasion index (0-based)
    pub fn index(&self) -> usize {
        self.index
    }

    /// Add a covariate to this occasion
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the covariate
    /// * `covariate` - The covariate to add
    pub fn add_covariate(&mut self, name: String, covariate: Covariate) {
        self.covariates.add_covariate(name, covariate);
    }

    /// Set covariates for this occasion
    pub(crate) fn set_covariates(&mut self, covariates: Covariates) {
        self.covariates = covariates;
    }

    fn add_lagtime(&mut self, reorder: Option<(&Fa, &Lag, &[f64], &Covariates)>) {
        let Some((_, fn_lag, parameters, covariates)) = reorder else {
            // No model context: events are already time-sorted from construction.
            return;
        };

        // Build the parameter vector once and reuse it for every dose.
        let parameters: V = nalgebra::DVector::from_vec(parameters.to_vec()).into();
        let mut shifted = false;

        for event in self.events.iter_mut() {
            // Lag time delays boluses only; infusions are never lagged.
            let Event::Bolus(bolus) = event else {
                continue;
            };
            let Some(input) = bolus.input_index() else {
                continue;
            };
            let lagtime = fn_lag(&parameters, bolus.time(), covariates);
            if let Some(&l) = lagtime.get(&input) {
                if l != 0.0 {
                    *bolus.mut_time() += l;
                    shifted = true;
                }
            }
        }

        // Re-sort only when a lag actually moved an event; the events were
        // already sorted at construction time, so an unchanged pass stays sorted.
        if shifted {
            self.sort();
        }
    }

    fn add_bioavailability(&mut self, reorder: Option<(&Fa, &Lag, &[f64], &Covariates)>) {
        let Some((fn_fa, _, parameters, covariates)) = reorder else {
            return;
        };

        // Build the parameter vector once and reuse it for every dose.
        let parameters: V = nalgebra::DVector::from_vec(parameters.to_vec()).into();

        for event in self.events.iter_mut() {
            // Bioavailability scales bolus amounts only.
            let Event::Bolus(bolus) = event else {
                continue;
            };
            let Some(input) = bolus.input_index() else {
                continue;
            };
            let fa = fn_fa(&parameters, bolus.time(), covariates);
            if let Some(&f) = fa.get(&input) {
                bolus.set_amount(bolus.amount() * f);
            }
        }
    }

    /// Sort by time, placing observations before doses at equal times.
    pub(crate) fn sort(&mut self) {
        self.events.sort_by(Event::cmp_time_then_type);
    }

    /// Process the events with modifications for lag time, bioavailability and input remapping.
    ///
    /// # Arguments
    ///
    /// * `reorder` - Optional tuple containing references to (Fa, Lag, parameter values, covariates) for adjustments
    /// # Returns
    ///
    /// Vector of events with times adjusted for lag and bioavailability.
    pub(crate) fn process_events(
        &self,
        reorder: Option<(&Fa, &Lag, &[f64], &Covariates)>,
    ) -> Vec<Event> {
        let mut occ = self.clone();
        occ.add_lagtime(reorder);
        occ.add_bioavailability(reorder);

        occ.events
    }

    /// Get a reference to the  covariates for this occasion
    ///
    /// # Returns
    ///
    /// Reference to the occasion's covariates, if any
    pub fn covariates(&self) -> &Covariates {
        &self.covariates
    }

    /// Get a mutable refernce to the covariates for this occasion
    ///
    /// # Returns
    ///
    /// Reference to the occasion's covariates, if any
    pub fn covariates_mut(&mut self) -> &mut Covariates {
        &mut self.covariates
    }

    /// Add an event to the [Occasion]
    ///
    /// Note that this will trigger a call to [Occasion::sort] after each addition to ensure correct ordering of events.
    pub(crate) fn add_event(&mut self, event: Event) {
        self.events.push(event);
        self.sort();
    }

    /// Add an [Observation] event to the [Occasion]
    pub fn add_observation(
        &mut self,
        time: f64,
        value: f64,
        outeq: impl ToString,
        errorpoly: Option<ErrorPoly>,
        censored: Censor,
    ) {
        let observation =
            Observation::new(time, Some(value), outeq, errorpoly, self.index, censored);
        self.add_event(Event::Observation(observation));
    }

    /// Add a missing [Observation] event to the [Occasion]
    pub fn add_missing_observation(&mut self, time: f64, outeq: impl ToString) {
        let observation = Observation::new(time, None, outeq, None, self.index, Censor::None);
        self.add_event(Event::Observation(observation));
    }

    /// Add a missing [Observation] with a custom [ErrorPoly] to the [Occasion]
    ///
    /// This is useful if you want a different weight for the observation
    pub fn add_observation_with_error(
        &mut self,
        time: f64,
        value: f64,
        outeq: impl ToString,
        errorpoly: ErrorPoly,
        censored: Censor,
    ) {
        let observation = Observation::new(
            time,
            Some(value),
            outeq,
            Some(errorpoly),
            self.index,
            censored,
        );
        self.add_event(Event::Observation(observation));
    }

    /// Add a [Bolus] event to the [Occasion]
    pub fn add_bolus(&mut self, time: f64, amount: f64, input: impl ToString) {
        let bolus = Bolus::new(time, amount, input, self.index);
        self.add_event(Event::Bolus(bolus));
    }

    /// Add an [Infusion] event to the [Occasion]
    pub fn add_infusion(&mut self, time: f64, amount: f64, input: impl ToString, duration: f64) {
        let infusion = Infusion::new(time, amount, input, duration, self.index);
        self.add_event(Event::Infusion(infusion));
    }

    /// Get a mutable reference to the events
    pub fn events_mut(&mut self) -> &mut Vec<Event> {
        &mut self.events
    }

    /// Get a mutable iterator to the events
    pub fn events_iter_mut(&'_ mut self) -> std::slice::IterMut<'_, Event> {
        self.events.iter_mut()
    }

    /// Get an iterator over all events
    ///
    /// # Returns
    ///
    /// An iterator yielding references to events
    pub fn iter(&'_ self) -> std::slice::Iter<'_, Event> {
        self.events.iter()
    }

    /// Get a mutable iterator over all events
    ///
    /// # Returns
    ///
    /// A mutable iterator yielding references to events
    pub fn iter_mut(&'_ mut self) -> std::slice::IterMut<'_, Event> {
        self.events.iter_mut()
    }

    /// Get the number of events in this occasion
    ///
    /// # Returns
    ///
    /// The number of events
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Check if the occasion has any events
    ///
    /// # Returns
    ///
    /// `true` if there are no events, `false` otherwise
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    // ========================================================================
    // Dose Introspection
    // ========================================================================

    /// Total dose administered in this occasion
    ///
    /// Sums the amounts of all [`Event::Bolus`] and [`Event::Infusion`] events.
    /// Returns 0.0 if there are no dose events.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use pharmsol::*;
    ///
    /// let subject = Subject::builder("pt1")
    ///     .bolus(0.0, 50.0, 0)
    ///     .bolus(0.0, 50.0, 0)
    ///     .observation(1.0, 10.0, 0)
    ///     .build()
    ///     .unwrap();
    ///
    /// let occasion = &subject.occasions()[0];
    /// assert_eq!(occasion.total_dose(), 100.0);
    /// ```
    pub(crate) fn total_dose(&self) -> f64 {
        self.events.iter().fold(0.0, |acc, e| match e {
            Event::Bolus(b) => acc + b.amount(),
            Event::Infusion(inf) => acc + inf.amount(),
            _ => acc,
        })
    }

    /// Administration route detected from dose events
    ///
    /// Route is determined by the following rules:
    /// - If any infusion is present → [`Route::IVInfusion`]
    /// - If all boluses target depot compartment (`input == 0`) → [`Route::Extravascular`]
    /// - If any bolus targets central compartment (`input >= 1`) → [`Route::IVBolus`]
    /// - If no doses → [`Route::Extravascular`] (default)
    ///
    /// # Input convention
    ///
    /// The `input` field on [`Bolus`] and [`Infusion`] events encodes the target compartment:
    /// - `input == 0`: Depot compartment (extravascular absorption — oral, SC, IM, etc.)
    /// - `input >= 1`: Central compartment (intravenous)
    pub(crate) fn route(&self) -> Route {
        let mut has_infusion = false;
        let mut has_extravascular = false;
        let mut has_dose = false;

        for event in &self.events {
            match event {
                Event::Infusion(_) => {
                    has_infusion = true;
                    has_dose = true;
                }
                Event::Bolus(b) => {
                    has_dose = true;
                    if b.input() == 0 {
                        has_extravascular = true;
                    }
                }
                _ => {}
            }
        }

        if !has_dose {
            return Route::Extravascular; // default
        }

        if has_infusion {
            Route::IVInfusion
        } else if has_extravascular {
            Route::Extravascular
        } else {
            Route::IVBolus
        }
    }

    /// All distinct administration routes detected from dose events
    ///
    /// Used by NCA to detect mixed-route occasions. Returns one entry per
    /// unique [`Route`] variant present (IVBolus, IVInfusion, Extravascular).
    pub(crate) fn routes(&self) -> Vec<Route> {
        let mut has_infusion = false;
        let mut has_extravascular = false;
        let mut has_iv_bolus = false;

        for event in &self.events {
            match event {
                Event::Infusion(_) => has_infusion = true,
                Event::Bolus(b) => {
                    if b.input() == 0 {
                        has_extravascular = true;
                    } else {
                        has_iv_bolus = true;
                    }
                }
                _ => {}
            }
        }

        let mut routes = Vec::new();
        if has_infusion {
            routes.push(Route::IVInfusion);
        }
        if has_iv_bolus {
            routes.push(Route::IVBolus);
        }
        if has_extravascular {
            routes.push(Route::Extravascular);
        }
        routes
    }

    /// Duration of the (first) infusion, if any
    ///
    /// Returns `None` if there are no infusion events.
    /// If multiple infusions exist, returns the duration of the first.
    pub(crate) fn infusion_duration(&self) -> Option<f64> {
        self.events.iter().find_map(|e| match e {
            Event::Infusion(inf) => Some(inf.duration()),
            _ => None,
        })
    }

    // ========================================================================
    // Observation Extraction
    // ========================================================================

    /// Output labels carried by the observations in this occasion, in order of
    /// first appearance
    pub(crate) fn output_labels(&self) -> Vec<OutputLabel> {
        let mut labels: Vec<OutputLabel> = Vec::new();
        for event in &self.events {
            if let Event::Observation(obs) = event {
                if !labels.contains(obs.outeq()) {
                    labels.push(obs.outeq().clone());
                }
            }
        }
        labels
    }

    /// Resolve an optional output label selection
    ///
    /// `Some(label)` is returned as-is; `None` selects the first output label
    /// present in the occasion's observations.
    pub(crate) fn resolve_output_label(
        &self,
        outeq: Option<&OutputLabel>,
    ) -> Result<OutputLabel, ObservationError> {
        match outeq {
            Some(label) => Ok(label.clone()),
            None => self
                .output_labels()
                .into_iter()
                .next()
                .ok_or(ObservationError::InsufficientData { n: 0, required: 2 }),
        }
    }

    /// Extract time-concentration data for a specific output label
    ///
    /// # Arguments
    ///
    /// * `outeq` - Output label to extract
    ///
    /// # Returns
    ///
    /// Tuple of (times, concentrations, censoring) vectors, or
    /// [`ObservationError::NoObservations`] naming the labels that are present
    /// when no observation carries `outeq`.
    pub(crate) fn get_observations(
        &self,
        outeq: &OutputLabel,
    ) -> Result<ObservedSeries, ObservationError> {
        let mut found = false;
        let mut times = Vec::new();
        let mut concs = Vec::new();
        let mut censoring = Vec::new();

        for event in &self.events {
            if let Event::Observation(obs) = event {
                if obs.outeq() == outeq {
                    found = true;
                    if let Some(value) = obs.value() {
                        times.push(obs.time());
                        concs.push(value);
                        censoring.push(obs.censoring());
                    }
                }
            }
        }

        if !found {
            return Err(ObservationError::NoObservations {
                outeq: outeq.clone(),
                available: self.output_labels(),
            });
        }

        Ok((times, concs, censoring))
    }
}

impl IntoIterator for Occasion {
    type Item = Event;
    type IntoIter = std::vec::IntoIter<Event>;
    /// Consumes the occasion and yields owned events
    fn into_iter(self) -> Self::IntoIter {
        self.events.into_iter()
    }
}
impl<'a> IntoIterator for &'a Occasion {
    type Item = &'a Event;
    type IntoIter = std::slice::Iter<'a, Event>;
    /// Iterate immutably over all events in the occasion
    fn into_iter(self) -> Self::IntoIter {
        self.events.iter()
    }
}
impl<'a> IntoIterator for &'a mut Occasion {
    type Item = &'a mut Event;
    type IntoIter = std::slice::IterMut<'a, Event>;
    /// Iterate mutably over all events in the occasion
    fn into_iter(self) -> Self::IntoIter {
        self.events.iter_mut()
    }
}

// For Event, IntoIterator yields a single reference to self (for & and &mut)
impl<'a> IntoIterator for &'a Event {
    type Item = &'a Event;
    type IntoIter = std::option::IntoIter<&'a Event>;
    /// Yields a single reference to the event
    fn into_iter(self) -> Self::IntoIter {
        Some(self).into_iter()
    }
}
impl<'a> IntoIterator for &'a mut Event {
    type Item = &'a mut Event;
    type IntoIter = std::option::IntoIter<&'a mut Event>;
    /// Yields a single mutable reference to the event
    fn into_iter(self) -> Self::IntoIter {
        Some(self).into_iter()
    }
}

impl fmt::Display for Data {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "Data Overview: {} subjects", self.subjects.len())?;
        for subject in &self.subjects {
            writeln!(f, "{}", subject)?;
        }
        Ok(())
    }
}
impl fmt::Display for Subject {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "Subject ID: {}", self.id)?;
        for occasion in &self.occasions {
            writeln!(f, "{}", occasion)?;
        }
        Ok(())
    }
}
impl fmt::Display for Occasion {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "Occasion {}:", self.index)?;
        for event in &self.events {
            writeln!(f, "  {}", event)?;
        }

        writeln!(f, "  Covariates:\n{}", self.covariates)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    fn create_sample_data() -> Data {
        let subject1 = Subject::builder("subject1")
            .observation(1.0, 10.0, 1)
            .bolus(2.0, 50.0, 1)
            .infusion(3.0, 100.0, 1, 1.0)
            .covariate("age", 0.0, 30.0)
            .covariate("weight", 0.0, 70.0)
            .reset()
            .observation(4.0, 20.0, 2)
            .bolus(5.0, 60.0, 2)
            .infusion(6.0, 120.0, 2, 2.0)
            .covariate("age", 0.0, 31.0)
            .covariate("weight", 0.0, 75.0)
            .build()
            .unwrap();

        let subject2 = Subject::builder("subject2")
            .observation(1.5, 15.0, 1)
            .bolus(2.5, 55.0, 1)
            .infusion(3.5, 110.0, 1, 1.5)
            .covariate("age", 0.0, 25.0)
            .covariate("weight", 0.0, 65.0)
            .reset()
            .observation(4.5, 25.0, 2)
            .bolus(5.5, 65.0, 2)
            .infusion(6.5, 130.0, 2, 2.5)
            .covariate("age", 0.0, 26.0)
            .covariate("weight", 0.0, 68.0)
            .build()
            .unwrap();

        Data::new(vec![subject1, subject2])
    }

    #[test]
    fn test_new_data() {
        let data = create_sample_data();
        assert_eq!(data.len(), 2);
    }

    #[test]
    fn test_get_subjects() {
        let data = create_sample_data();
        let subjects = data.subjects();
        assert_eq!(subjects.len(), 2);
        assert_eq!(subjects[0].id(), "subject1");
        assert_eq!(subjects[1].id(), "subject2");
    }

    #[test]
    fn test_add_subject() {
        let mut data = create_sample_data();
        let new_subject = Subject::builder("subject3")
            .observation(1.0, 10.0, 1)
            .bolus(2.0, 50.0, 1)
            .infusion(3.0, 100.0, 1, 1.0)
            .covariate("age", 0.0, 30.0)
            .covariate("weight", 0.0, 70.0)
            .build()
            .unwrap();
        data.add_subject(new_subject);
        assert_eq!(data.len(), 3);
        assert_eq!(data.subjects()[2].id(), "subject3");
    }

    #[test]
    fn test_filter_include() {
        let data = create_sample_data();
        let include = vec!["subject1".to_string()];
        let filtered_data = data.filter_include(&include);
        assert_eq!(filtered_data.subjects().len(), 1);
        assert_eq!(filtered_data.subjects()[0].id(), "subject1");
    }

    #[test]
    fn test_filter_exclude() {
        let data = create_sample_data();
        let filtered_data = data.filter_exclude(vec!["subject1".to_string()]);
        assert_eq!(filtered_data.len(), 1);
        assert_eq!(filtered_data.subjects()[0].id(), "subject2");
    }

    #[test]
    fn test_occasion_sort_by_time() {
        let mut occasion = Occasion::new(0);
        occasion.add_observation(2.0, 1.0, 1, None, Censor::None);
        occasion.add_bolus(1.0, 100.0, 1);
        occasion.sort();
        let events = occasion.process_events(None);
        match &events[0] {
            Event::Bolus(b) => assert_eq!(b.time(), 1.0),
            _ => panic!("First event should be a Bolus (earlier time)"),
        }
        match &events[1] {
            Event::Observation(o) => assert_eq!(o.time(), 2.0),
            _ => panic!("Second event should be an Observation (later time)"),
        }
    }

    #[test]
    fn test_observation_before_bolus_at_same_time() {
        let mut occasion = Occasion::new(0);
        occasion.add_bolus(1.0, 100.0, 1);
        occasion.add_observation(1.0, 5.0, 1, None, Censor::None);
        occasion.sort();
        let events = occasion.process_events(None);
        assert_eq!(events.len(), 2);
        match &events[0] {
            Event::Observation(o) => assert_eq!(o.time(), 1.0),
            _ => panic!("Observation should come before Bolus at the same time"),
        }
        match &events[1] {
            Event::Bolus(b) => assert_eq!(b.time(), 1.0),
            _ => panic!("Bolus should come after Observation at the same time"),
        }
    }

    #[test]
    fn test_observation_before_infusion_at_same_time() {
        let mut occasion = Occasion::new(0);
        occasion.add_infusion(1.0, 100.0, 1, 0.5);
        occasion.add_observation(1.0, 5.0, 1, None, Censor::None);
        occasion.sort();
        let events = occasion.process_events(None);
        assert_eq!(events.len(), 2);
        match &events[0] {
            Event::Observation(o) => assert_eq!(o.time(), 1.0),
            _ => panic!("Observation should come before Infusion at the same time"),
        }
        match &events[1] {
            Event::Infusion(i) => assert_eq!(i.time(), 1.0),
            _ => panic!("Infusion should come after Observation at the same time"),
        }
    }

    #[test]
    fn test_sort_mixed_events_same_time() {
        // All three event types at the same time
        let mut occasion = Occasion::new(0);
        occasion.add_infusion(0.0, 500.0, 1, 1.0);
        occasion.add_bolus(0.0, 100.0, 1);
        occasion.add_observation(0.0, 0.0, 1, None, Censor::None);
        occasion.sort();
        let events = occasion.process_events(None);
        assert_eq!(events.len(), 3);
        assert!(
            matches!(&events[0], Event::Observation(_)),
            "Observation should be first"
        );
        assert!(
            matches!(&events[1], Event::Bolus(_)),
            "Bolus should be second"
        );
        assert!(
            matches!(&events[2], Event::Infusion(_)),
            "Infusion should be third"
        );
    }

    #[test]
    fn test_sort_multiple_timepoints_with_ties() {
        let mut occasion = Occasion::new(0);
        // t=0: dose and observation
        occasion.add_bolus(0.0, 100.0, 1);
        occasion.add_observation(0.0, 0.0, 1, None, Censor::None);
        // t=1: observation only
        occasion.add_observation(1.0, 5.0, 1, None, Censor::None);
        // t=2: dose and observation
        occasion.add_observation(2.0, 3.0, 1, None, Censor::None);
        occasion.add_bolus(2.0, 100.0, 1);
        occasion.sort();
        let events = occasion.process_events(None);
        assert_eq!(events.len(), 5);
        // t=0: observation before bolus
        assert!(matches!(&events[0], Event::Observation(o) if o.time() == 0.0));
        assert!(matches!(&events[1], Event::Bolus(b) if b.time() == 0.0));
        // t=1: observation
        assert!(matches!(&events[2], Event::Observation(o) if o.time() == 1.0));
        // t=2: observation before bolus
        assert!(matches!(&events[3], Event::Observation(o) if o.time() == 2.0));
        assert!(matches!(&events[4], Event::Bolus(b) if b.time() == 2.0));
    }

    fn lag_input0(_p: &V, _t: f64, _cov: &Covariates) -> std::collections::HashMap<usize, f64> {
        let mut m = std::collections::HashMap::new();
        m.insert(0usize, 5.0);
        m
    }

    fn fa_input0(_p: &V, _t: f64, _cov: &Covariates) -> std::collections::HashMap<usize, f64> {
        let mut m = std::collections::HashMap::new();
        m.insert(0usize, 0.5);
        m
    }

    fn no_adjustment(_p: &V, _t: f64, _cov: &Covariates) -> std::collections::HashMap<usize, f64> {
        std::collections::HashMap::new()
    }

    #[test]
    fn test_lagtime_delays_bolus_but_not_infusion() {
        let lag: Lag = lag_input0;
        let fa: Fa = no_adjustment;
        let params = [1.0_f64];
        let cov = Covariates::new();

        let mut occasion = Occasion::new(0);
        occasion.add_bolus(1.0, 100.0, 0);
        occasion.add_infusion(1.0, 200.0, 0, 0.5);
        occasion.sort();

        let events = occasion.process_events(Some((&fa, &lag, &params, &cov)));

        let bolus = events
            .iter()
            .find(|e| matches!(e, Event::Bolus(_)))
            .expect("bolus present");
        let infusion = events
            .iter()
            .find(|e| matches!(e, Event::Infusion(_)))
            .expect("infusion present");

        // Bolus is delayed by the lag; the infusion is never lagged.
        assert_eq!(bolus.time(), 6.0);
        assert_eq!(infusion.time(), 1.0);
    }

    #[test]
    fn test_lagtime_reorders_events() {
        let lag: Lag = lag_input0;
        let fa: Fa = no_adjustment;
        let params = [1.0_f64];
        let cov = Covariates::new();

        let mut occasion = Occasion::new(0);
        occasion.add_bolus(1.0, 100.0, 0);
        occasion.add_observation(3.0, 10.0, 1, None, Censor::None);
        occasion.sort();

        let events = occasion.process_events(Some((&fa, &lag, &params, &cov)));

        // Bolus moves from t=1 to t=6, so it must now come *after* the t=3 observation.
        assert!(matches!(&events[0], Event::Observation(o) if o.time() == 3.0));
        assert!(matches!(&events[1], Event::Bolus(b) if b.time() == 6.0));
    }

    #[test]
    fn test_bioavailability_scales_bolus_not_infusion() {
        let lag: Lag = no_adjustment;
        let fa: Fa = fa_input0;
        let params = [1.0_f64];
        let cov = Covariates::new();

        let mut occasion = Occasion::new(0);
        occasion.add_bolus(1.0, 100.0, 0);
        occasion.add_infusion(2.0, 200.0, 0, 0.5);
        occasion.sort();

        let events = occasion.process_events(Some((&fa, &lag, &params, &cov)));

        let bolus_amount = events.iter().find_map(|e| match e {
            Event::Bolus(b) => Some(b.amount()),
            _ => None,
        });
        let infusion_amount = events.iter().find_map(|e| match e {
            Event::Infusion(i) => Some(i.amount()),
            _ => None,
        });

        // Bioavailability scales the bolus amount; the infusion is untouched.
        assert_eq!(bolus_amount, Some(50.0));
        assert_eq!(infusion_amount, Some(200.0));
    }

    #[test]
    fn test_process_events_none_preserves_order_and_values() {
        let mut occasion = Occasion::new(0);
        occasion.add_bolus(1.0, 100.0, 0);
        occasion.add_observation(2.0, 10.0, 1, None, Censor::None);
        occasion.sort();

        let events = occasion.process_events(None);
        assert!(matches!(&events[0], Event::Bolus(b) if b.time() == 1.0 && b.amount() == 100.0));
        assert!(matches!(&events[1], Event::Observation(o) if o.time() == 2.0));
    }

    #[test]
    fn test_data_iterators() {
        let data = create_sample_data();
        let mut count = 0;
        for subject in data.iter() {
            assert!(subject.id().starts_with("subject"));
            count += 1;
        }
        assert_eq!(count, 2);

        let mut data = create_sample_data();
        for subject in data.iter_mut() {
            subject.occasions_mut().push(Occasion::new(2));
        }
        assert_eq!(data.subjects()[0].occasions().len(), 3);
    }

    #[test]
    fn test_subject_iterators() {
        let subject = Subject::builder("test")
            .observation(1.0, 10.0, 1)
            .bolus(2.0, 50.0, 1)
            .reset()
            .observation(3.0, 20.0, 1)
            .build()
            .unwrap();

        let mut count = 0;
        for occasion in subject.iter() {
            assert!(occasion.index() < 2);
            count += 1;
        }
        assert_eq!(count, 2);

        let mut subject = subject;
        for occasion in subject.iter_mut() {
            occasion.add_observation(12.0, 100.0, 0, None, Censor::None);
        }
        assert_eq!(subject.occasions()[0].events().len(), 3);
    }

    #[test]
    fn test_occasion_iterators() {
        let mut occasion = Occasion::new(0);
        occasion.add_observation(1.0, 10.0, 1, None, Censor::None);
        occasion.add_bolus(2.0, 50.0, 1);
        occasion.sort();

        let mut count = 0;
        for event in occasion.iter() {
            match event {
                Event::Observation(_) => count += 1,
                Event::Bolus(_) => count += 2,
                _ => panic!("Unexpected event type"),
            }
        }
        assert_eq!(count, 3);

        for event in occasion.iter_mut() {
            event.inc_time(1.0);
        }
        assert_eq!(occasion.events()[0].time(), 2.0);
    }

    #[test]
    fn test_data_intoiterator_refs() {
        let data = create_sample_data();
        let mut count = 0;
        for subject in &data {
            assert!(subject.id().starts_with("subject"));
            count += 1;
        }
        assert_eq!(count, 2);
        let mut data = create_sample_data();
        for subject in &mut data {
            subject.occasions_mut().push(Occasion::new(2));
        }
        assert_eq!(data.subjects()[0].occasions().len(), 3);
    }
    #[test]
    fn test_subject_intoiterator_all_forms() {
        let data = create_sample_data();
        let subject = data.get_subject("subject1").unwrap().clone();

        // Test owned iterator - consumes the subject
        let mut occasion_count = 0;
        let mut total_events = 0;
        for occasion in subject.clone() {
            assert_eq!(occasion.index(), occasion_count);
            total_events += occasion.events().len();
            occasion_count += 1;
        }
        assert_eq!(occasion_count, 2); // subject1 has 2 occasions
        assert_eq!(total_events, 6); // 3 events per occasion (obs + bolus + infusion)

        // Test immutable reference iterator
        let mut covariate_ages = Vec::new();
        for occasion in &subject {
            if let Some(age_cov) = occasion.covariates().get_covariate("age") {
                if let Ok(age_value) = age_cov.interpolate(0.1) {
                    covariate_ages.push(age_value);
                }
            }
        }
        assert_eq!(covariate_ages, vec![30.0, 31.0]); // Ages from sample data

        // Test mutable reference iterator - add missing observations
        let mut subject_mut = subject;
        for occasion in &mut subject_mut {
            occasion.add_missing_observation(10.0, 1); // Add observation at t=10 for outeq 1
        }

        // Verify we added observations to both occasions
        assert_eq!(subject_mut.occasions()[0].events().len(), 4);
        assert_eq!(subject_mut.occasions()[1].events().len(), 4);
    }
    #[test]
    fn test_occasion_intoiterator_all_forms() {
        let data = create_sample_data();
        let subject = data.get_subject("subject2").unwrap();
        let occasion = subject.occasions()[0].clone(); // Clone to get owned occasion

        // Test owned iterator - verify event types and ordering
        let mut event_types = Vec::new();
        let mut event_times = Vec::new();
        for event in occasion.clone() {
            event_times.push(event.time());
            match event {
                Event::Observation(_) => event_types.push("obs"),
                Event::Bolus(_) => event_types.push("bolus"),
                Event::Infusion(_) => event_types.push("infusion"),
            }
        }
        // Should be sorted by time, then by event type priority
        assert_eq!(event_times, vec![1.5, 2.5, 3.5]);
        assert_eq!(event_types, vec!["obs", "bolus", "infusion"]);

        // Test immutable reference iterator - calculate total dose
        let mut total_dose = 0.0;
        for event in &occasion {
            match event {
                Event::Bolus(bolus) => total_dose += bolus.amount(),
                Event::Infusion(infusion) => total_dose += infusion.amount(),
                _ => {}
            }
        }
        assert_eq!(total_dose, 165.0); // 55.0 (bolus) + 110.0 (infusion)

        // Test mutable reference iterator - shift all event times by 1 hour
        let mut occasion_mut = occasion;
        for event in &mut occasion_mut {
            event.inc_time(1.0);
        }

        // Verify all times were shifted
        let shifted_times: Vec<f64> = occasion_mut.events().iter().map(|e| e.time()).collect();
        assert_eq!(shifted_times, vec![2.5, 3.5, 4.5]);
    }
    #[test]
    fn test_event_intoiterator_refs() {
        let data = create_sample_data();
        let subject = data.get_subject("subject1").unwrap();
        let occasion = &subject.occasions()[0];

        // Get a bolus event from sample data and test immutable reference iterator
        if let Some(bolus_event) = occasion
            .events()
            .iter()
            .find(|e| matches!(e, Event::Bolus(_)))
        {
            let mut event_count = 0;
            for event in bolus_event {
                assert_eq!(event.time(), 2.0); // Bolus time from sample data
                assert!(matches!(event, Event::Bolus(_)));
                if let Event::Bolus(bolus) = event {
                    assert_eq!(bolus.amount(), 50.0); // Amount from sample data
                    assert_eq!(bolus.input(), 1); // Input compartment 1
                }
                event_count += 1;
            }
            assert_eq!(event_count, 1);
        }

        // Test mutable reference iterator on a new event
        let mut infusion_event = Event::Infusion(Infusion::new(5.0, 200.0, 1, 2.0, 2));
        let original_time = infusion_event.time();

        for event in &mut infusion_event {
            event.inc_time(3.0); // Increase time by 3 hours
        }

        assert_eq!(infusion_event.time(), original_time + 3.0);

        // Test with observation event from sample data
        if let Some(obs_event) = occasion
            .events()
            .iter()
            .find(|e| matches!(e, Event::Observation(_)))
        {
            for event in obs_event {
                assert_eq!(event.time(), 1.0); // Observation time from sample data
                if let Event::Observation(observation) = event {
                    assert_eq!(observation.value(), Some(10.0)); // Value from sample data
                    assert_eq!(observation.outeq(), 1); // Output equation 1
                }
            }
        }
    }

    #[test]
    fn test_subject_builder_and_data_modification() {
        // Create a subject with one bolus and three observations using the builder
        let mut subject = Subject::builder("test_subject")
            .bolus(0.0, 100.0, 1)
            .missing_observation(0.0, 1)
            .missing_observation(1.0, 1)
            .missing_observation(3.0, 1)
            .build()
            .unwrap();

        // Verify initial setup
        assert_eq!(subject.id(), "test_subject");
        assert_eq!(subject.occasions().len(), 1);

        let occasions = subject.occasions();
        let occasion = &occasions.first().unwrap();
        assert_eq!(occasion.events().len(), 4); // 1 bolus + 3 observations

        // Find the bolus and verify initial dose
        if let Some(Event::Bolus(bolus)) = occasion
            .events()
            .iter()
            .find(|e| matches!(e, Event::Bolus(_)))
        {
            assert_eq!(bolus.amount(), 100.0);
            assert_eq!(bolus.time(), 0.0);
            assert_eq!(bolus.input(), 1);
        } else {
            panic!("Bolus event not found");
        }

        // Count observations with None values
        let none_obs_count = occasion
            .events()
            .iter()
            .filter(|e| matches!(e, Event::Observation(obs) if obs.value().is_none()))
            .count();
        assert_eq!(none_obs_count, 3);

        // Edit the data: double the dose
        let occasion_mut = subject.get_occasion_mut(0).unwrap();
        for event in occasion_mut.events_iter_mut() {
            if let Event::Bolus(bolus) = event {
                let dose = bolus.mut_amount();
                *dose *= 2.0; // Double the dose
            }
        }

        // Add an observation at time 12 with value None
        occasion_mut.add_missing_observation(12.0, 1);

        // Verify the modifications
        let occasion = &subject.occasions()[0];
        assert_eq!(occasion.events().len(), 5); // 1 bolus + 4 observations

        // Verify doubled dose
        if let Some(Event::Bolus(bolus)) = occasion
            .events()
            .iter()
            .find(|e| matches!(e, Event::Bolus(_)))
        {
            assert_eq!(bolus.amount(), 200.0); // Should be doubled
        } else {
            panic!("Bolus event not found after modification");
        }

        // Verify the new observation at time 12
        if let Some(Event::Observation(obs)) = occasion
            .events()
            .iter()
            .find(|e| matches!(e, Event::Observation(obs) if obs.time() == 12.0))
        {
            assert_eq!(obs.time(), 12.0);
            assert_eq!(obs.value(), None);
            assert_eq!(obs.outeq(), 1);
        } else {
            panic!("Observation at time 12 not found");
        }

        // Verify all observations still have None values
        let none_obs_count = occasion
            .events()
            .iter()
            .filter(|e| matches!(e, Event::Observation(obs) if obs.value().is_none()))
            .count();
        assert_eq!(none_obs_count, 4); // Should now be 4 observations with None values
    }

    #[test]
    fn hash_is_deterministic() {
        let s = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        assert_eq!(s.hash(), s.hash());
    }

    #[test]
    fn hash_differs_by_id() {
        let a = Subject::builder("a")
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        let b = Subject::builder("b")
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        assert_ne!(a.hash(), b.hash());
    }

    #[test]
    fn hash_differs_by_event_data() {
        let a = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        let b = Subject::builder("s1")
            .bolus(0.0, 200.0, 0) // different amount
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        assert_ne!(a.hash(), b.hash());
    }

    #[test]
    fn hash_follows_mutation() {
        let mut subject = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        let before = subject.hash();

        subject.occasions_mut()[0].add_bolus(2.0, 50.0, 0);
        let after = subject.hash();
        assert_ne!(before, after);
        assert_eq!(after, subject.clone().compute_hash());

        for occasion in &mut subject {
            occasion.add_bolus(3.0, 25.0, 0);
        }
        assert_ne!(subject.hash(), after);
        assert_eq!(subject.hash(), subject.compute_hash());
    }

    #[test]
    fn hash_differs_by_censoring_and_error_poly() {
        let base = || Subject::builder("s1").bolus(0.0, 100.0, 0);
        let plain = base().observation(1.0, 5.0, 0).build().unwrap();
        let censored = base()
            .censored_observation(1.0, 5.0, 0, Censor::BLOQ)
            .build()
            .unwrap();
        let with_poly = base()
            .observation_with_error(
                1.0,
                5.0,
                0,
                ErrorPoly::new(0.1, 0.2, 0.0, 0.0),
                Censor::None,
            )
            .build()
            .unwrap();
        let other_poly = base()
            .observation_with_error(
                1.0,
                5.0,
                0,
                ErrorPoly::new(0.1, 0.3, 0.0, 0.0),
                Censor::None,
            )
            .build()
            .unwrap();
        assert_ne!(plain.hash(), censored.hash());
        assert_ne!(plain.hash(), with_poly.hash());
        assert_ne!(with_poly.hash(), other_poly.hash());
    }

    #[test]
    fn hash_identical_subjects_match() {
        let a = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .infusion(1.0, 50.0, 0, 0.5)
            .covariate("wt", 0.0, 70.0)
            .observation(2.0, 5.0, 0)
            .build()
            .unwrap();
        let b = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .infusion(1.0, 50.0, 0, 0.5)
            .covariate("wt", 0.0, 70.0)
            .observation(2.0, 5.0, 0)
            .build()
            .unwrap();
        assert_eq!(a.hash(), b.hash());
    }

    #[test]
    fn expand_grid_reaches_last_dose_plus_tad() {
        // Single occasion: last dose at t=0, tad extends the grid to t=3 inclusive
        let subject = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(0.0, 5.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(1.0, 3.0);
        let occasion = &expanded.subjects()[0].occasions()[0];

        let mut obs_times: Vec<f64> = occasion
            .events()
            .iter()
            .filter_map(|e| match e {
                Event::Observation(o) => Some(o.time()),
                _ => None,
            })
            .collect();
        obs_times.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Grid at 0,1,2,3 (last dose 0 + tad 3), endpoint included
        assert_eq!(obs_times, vec![0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn expand_last_time_is_per_occasion() {
        // Occasion 0 dosed at t=0, occasion 1 dosed at t=10
        let subject = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(0.0, 5.0, 0)
            .reset()
            .bolus(10.0, 100.0, 0)
            .observation(10.0, 5.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(5.0, 0.0);
        let subject = &expanded.subjects()[0];

        let count_obs = |occ: &Occasion| {
            occ.events()
                .iter()
                .filter(|e| matches!(e, Event::Observation(_)))
                .count()
        };

        // Occasion 0: last dose = 0, grid only at t=0 (already present) -> 1 observation
        assert_eq!(count_obs(&subject.occasions()[0]), 1);
        // Occasion 1: last dose = 10, grid at 0,5,10 -> 2 generated + 1 real = 3
        assert_eq!(count_obs(&subject.occasions()[1]), 3);
    }

    fn sorted_obs_times(occasion: &Occasion) -> Vec<f64> {
        let mut times: Vec<f64> = occasion
            .events()
            .iter()
            .filter_map(|e| match e {
                Event::Observation(o) => Some(o.time()),
                _ => None,
            })
            .collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times
    }

    #[test]
    fn expand_grid_covers_negative_times() {
        // Dosing history before t = 0 with a trough sample just before the
        // dose at 0; the grid ends at that last dose + tad.
        let subject = Subject::builder("s1")
            .bolus(-24.0, 100.0, 0)
            .observation(-0.5, 5.0, 0)
            .bolus(0.0, 100.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(0.5, 12.0);
        let occasion = &expanded.subjects()[0].occasions()[0];
        let times = sorted_obs_times(occasion);

        assert_eq!(times.first(), Some(&-24.0));
        assert_eq!(times.last(), Some(&12.0));
        // -24..=12 in steps of 0.5
        assert_eq!(times.len(), 73);
        assert!(times.windows(2).all(|w| w[0] < w[1]), "no duplicate times");

        // -0.5 appears once, and it is the original observation
        let at_minus_half: Vec<_> = occasion
            .events()
            .iter()
            .filter_map(|e| match e {
                Event::Observation(o) if o.time() == -0.5 => Some(o),
                _ => None,
            })
            .collect();
        assert_eq!(at_minus_half.len(), 1);
        assert_eq!(at_minus_half[0].value(), Some(5.0));

        assert!(times.contains(&0.0));
    }

    #[test]
    fn expand_negative_observation_keeps_grid_point_at_zero() {
        let subject = Subject::builder("s1")
            .bolus(0.0, 100.0, 0)
            .observation(-0.5, 5.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(1.0, 2.0);
        let times = sorted_obs_times(&expanded.subjects()[0].occasions()[0]);

        // Grid starts at the observation at -0.5, then 0 is still added
        assert_eq!(times, vec![-0.5, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn expand_negative_grid_starts_at_first_event_then_aligns() {
        let subject = Subject::builder("s1")
            .bolus(-23.3, 100.0, 0)
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(0.5, 1.0);
        let times = sorted_obs_times(&expanded.subjects()[0].occasions()[0]);

        // First point at the first dose, then the grid continues from -23.0
        assert_eq!(times[..3], [-23.3, -23.0, -22.5]);
        for t in times.iter().skip(1) {
            let k = t / 0.5;
            assert_eq!(k, k.round(), "{t} is not a multiple of idelta");
        }
        assert!(times.contains(&0.0));
        assert_eq!(times.last(), Some(&1.0));
    }

    #[test]
    fn expand_negative_observation_starts_grid_without_extra_point() {
        // No doses: the grid starts at the first observation and ends at 0 + tad
        let subject = Subject::builder("s1")
            .observation(-0.5, 5.0, 0)
            .observation(12.0, 3.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(1.0, 3.0);
        let times = sorted_obs_times(&expanded.subjects()[0].occasions()[0]);

        assert_eq!(times, vec![-0.5, 0.0, 1.0, 2.0, 3.0, 12.0]);
    }

    #[test]
    fn expand_last_time_before_zero() {
        // An observation is needed so the dataset has an output equation
        let subject = Subject::builder("s1")
            .bolus(-10.0, 100.0, 0)
            .observation(-9.0, 5.0, 0)
            .build()
            .unwrap();
        let data = Data::from(subject);

        let expanded = data.expand(1.0, 2.0);
        let times = sorted_obs_times(&expanded.subjects()[0].occasions()[0]);

        assert_eq!(times, vec![-10.0, -9.0, -8.0]);
    }

    /// Observation times after expanding a subject with doses at `first_dose`
    /// and 0, an observation at 1, `idelta = 0.5` and `tad = 1`.
    fn expanded_times_with_first_dose(first_dose: f64) -> Vec<f64> {
        let subject = Subject::builder("s1")
            .bolus(first_dose, 100.0, 0)
            .bolus(0.0, 100.0, 0)
            .observation(1.0, 5.0, 0)
            .build()
            .unwrap();
        let expanded = Data::from(subject).expand(0.5, 1.0);
        sorted_obs_times(&expanded.subjects()[0].occasions()[0])
    }

    #[test]
    fn expand_first_point_keeps_exact_time_when_rounding_up() {
        // -1.1000004 rounds to -1.1 µs-wise, which would put the first point
        // after the first dose
        let times = expanded_times_with_first_dose(-1.1000004);
        assert_eq!(times[..3], [-1.1000004, -1.0, -0.5]);
    }

    #[test]
    fn expand_first_point_keeps_exact_time_when_rounding_down() {
        // -1.1000006 rounds to -1.100001, which would start the simulation
        // before the first dose
        let times = expanded_times_with_first_dose(-1.1000006);
        assert_eq!(times[..3], [-1.1000006, -1.0, -0.5]);
    }

    #[test]
    fn expand_first_point_rounding_onto_grid_multiple() {
        // Rounds down onto -1.0: the next grid point must still be after the dose
        let times = expanded_times_with_first_dose(-0.9999996);
        assert_eq!(times[..3], [-0.9999996, -0.5, 0.0]);

        // Rounds up onto -1.0: -1.0 is after the dose and stays on the grid
        let times = expanded_times_with_first_dose(-1.0000004);
        assert_eq!(times[..3], [-1.0000004, -1.0, -0.5]);

        // Exactly on a grid multiple: one point there, no duplicate
        let times = expanded_times_with_first_dose(-1.0);
        assert_eq!(times[..3], [-1.0, -0.5, 0.0]);
    }
}
