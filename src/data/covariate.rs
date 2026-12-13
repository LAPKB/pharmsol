use pharmsol_dsl::{canonical_label, Level};
use serde::{
    de,
    ser::{SerializeStruct, Serializer},
    Deserialize, Deserializer, Serialize,
};
use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};
use thiserror::Error;

const NO_LEFT_CONTINUITY_TIME: u64 = u64::MAX;

/// Hash tag written in place of the `fixed` flag for categorical covariates.
///
/// `bool` hashes as the byte `0` or `1`, so `2` keeps the categorical byte
/// stream distinct from every numeric one at the same position.
const CATEGORICAL_HASH_TAG: u8 = 2;

/// Error type for covariate operations
#[derive(Error, Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CovariateError {
    #[error("No segments available for interpolation")]
    MissingSegments,
    #[error(
        "Covariate `{name}` has a non-finite ODE observation: time = {time:?}, value = {value:?}"
    )]
    NonFiniteObservation { name: String, time: f64, value: f64 },
    #[error("Covariate `{name}` has duplicate ODE observations at time {time:?}")]
    DuplicateObservation { name: String, time: f64 },
    /// An observation time was NaN or infinite.
    #[error("Covariate `{name}` cannot have an observation at non-finite time {time:?}")]
    NonFiniteTime { name: String, time: f64 },
    /// A value of one kind was given to a covariate of the other kind.
    #[error("Covariate `{name}` is {expected}, but a {found} value was given at time {time:?}")]
    KindMismatch {
        name: String,
        time: f64,
        expected: ValueKind,
        found: ValueKind,
    },
    /// A label is not a valid [`Level`].
    #[error("Covariate `{name}` has an invalid label: {reason}")]
    InvalidLevel {
        name: String,
        label: String,
        reason: String,
    },
    /// A numeric read was made on a categorical covariate.
    #[error("Covariate `{name}` is categorical and has no numeric value")]
    NotNumeric { name: String },
    /// A categorical read was made on a numeric covariate.
    #[error("Covariate `{name}` is numeric and has no categorical level")]
    NotCategorical { name: String },
    /// A numeric value could not become a categorical label because it is
    /// not an integer.
    #[error(
        "Covariate `{name}` cannot become categorical: value {value:?} at time {time:?} is not an integer"
    )]
    NonIntegerCode { name: String, time: f64, value: f64 },
    /// No covariate with this name exists.
    ///
    /// This is raised by reads and mutations of a [`Covariates`] collection
    /// that name a covariate it does not hold.
    #[error("Covariate `{name}` does not exist")]
    UnknownCovariate { name: String },
    /// A categorical covariate was read, but it has no observations.
    #[error("Covariate `{name}` has no observations")]
    NoObservations { name: String },
}

/// Method used to interpolate covariate values between observations
#[derive(Serialize, Clone, Debug, Deserialize)]
pub enum Interpolation {
    /// Linear interpolation between two points with slope and intercept
    Linear { slope: f64, intercept: f64 },
    /// Constant value carried forward
    CarryForward { value: f64 },
}

/// The kind of a covariate or of a covariate value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ValueKind {
    /// A real number.
    Numeric,
    /// A [`Level`] label.
    Categorical,
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueKind::Numeric => f.write_str("numeric"),
            ValueKind::Categorical => f.write_str("categorical"),
        }
    }
}

/// A covariate value given as input: a number or a categorical label.
///
/// Labels are validated as [`Level`]s when they are added to a covariate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CovariateValue {
    /// A real number for a numeric covariate.
    Numeric(f64),
    /// A label for a categorical covariate.
    Label(String),
}

impl CovariateValue {
    fn kind(&self) -> ValueKind {
        match self {
            CovariateValue::Numeric(_) => ValueKind::Numeric,
            CovariateValue::Label(_) => ValueKind::Categorical,
        }
    }
}

impl From<f64> for CovariateValue {
    fn from(value: f64) -> Self {
        CovariateValue::Numeric(value)
    }
}

impl From<&str> for CovariateValue {
    fn from(label: &str) -> Self {
        CovariateValue::Label(label.to_string())
    }
}

impl From<String> for CovariateValue {
    fn from(label: String) -> Self {
        CovariateValue::Label(label)
    }
}

impl From<Level> for CovariateValue {
    fn from(level: Level) -> Self {
        CovariateValue::Label(level.as_str().to_string())
    }
}

/// A borrowed covariate value read at a point in time.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CovariateValueRef<'a> {
    /// The value of a numeric covariate.
    Numeric(f64),
    /// The level of a categorical covariate.
    Level(&'a Level),
}

/// The source observations of a covariate, by kind.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CovariateObservations<'a> {
    /// Time-value pairs of a numeric covariate, sorted by time.
    Numeric(&'a [(f64, f64)]),
    /// Time-label pairs of a categorical covariate, sorted by time.
    Categorical(&'a [(f64, Level)]),
}

impl CovariateObservations<'_> {
    /// The number of observations.
    pub fn len(&self) -> usize {
        match self {
            CovariateObservations::Numeric(observations) => observations.len(),
            CovariateObservations::Categorical(observations) => observations.len(),
        }
    }

    /// Whether there are no observations.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A segment of a piecewise interpolation function for a covariate
///
/// Each segment defines how to interpolate values within its time range.
#[derive(Clone, Debug)]
struct CovariateSegment {
    from: f64,
    to: Option<f64>,
    method: Interpolation,
}

impl CovariateSegment {
    /// Create a new covariate segment
    ///
    /// # Arguments
    ///
    /// * `from` - Start time of the segment
    /// * `to` - End time of the segment (None for unbounded)
    /// * `method` - Interpolation method to use within this segment
    pub(crate) fn new(from: f64, to: Option<f64>, method: Interpolation) -> Self {
        CovariateSegment { from, to, method }
    }

    /// Interpolate the covariate value at a specific time within this segment
    ///
    /// Returns None if the time is outside the segment's range.
    #[inline]
    fn interpolate(&self, time: f64) -> Option<f64> {
        if !self.in_interval(time) {
            return None;
        }

        match self.method {
            Interpolation::Linear { slope, intercept } => Some(slope * time + intercept),
            Interpolation::CarryForward { value } => Some(value),
        }
    }

    /// Evaluate the segment at its right endpoint without changing the public
    /// right-continuous interpolation rule.
    #[inline]
    fn interpolate_at_end(&self, time: f64) -> Option<f64> {
        if self.to != Some(time) {
            return None;
        }

        match self.method {
            Interpolation::Linear { slope, intercept } => Some(slope * time + intercept),
            Interpolation::CarryForward { value } => Some(value),
        }
    }

    /// Check if a given time is within this segment's interval
    #[inline]
    fn in_interval(&self, time: f64) -> bool {
        self.from <= time && self.to.is_none_or(|to| time < to)
    }
}

/// The observations of a covariate and the data derived from them.
#[derive(Clone, Debug)]
enum Series {
    Continuous {
        /// Original time-value observations, sorted by time.
        obs: Vec<(f64, f64)>,
        /// Segments representing the covariate's value over time.
        segments: Vec<CovariateSegment>,
        /// Whether this covariate always uses carry-forward interpolation.
        fixed: bool,
    },
    Categorical {
        /// Original time-label observations, sorted by time.
        obs: Vec<(f64, Level)>,
        /// Observations with consecutive equal labels merged: each entry is
        /// the time a new level starts.
        steps: Vec<(f64, Level)>,
    },
}

/// A time-varying covariate built from source observations.
///
/// A covariate is either numeric or categorical, chosen when it is created
/// with [`Covariate::new`] or [`Covariate::categorical`]. Adding a value of
/// the other kind is an error.
///
/// Source observations are retained exactly. Numeric interpolation segments
/// and categorical steps are rebuilt whenever those observations or the
/// interpolation mode change.
///
/// Categorical covariates are always last observation carried forward. Before
/// the first observation the first level applies, just as numeric covariates
/// carry their first value backwards.
///
/// # Serialization
///
/// A numeric covariate serializes as
/// `{"name": .., "observations": [[t, v], ..], "fixed": ..}` and a categorical
/// one as `{"name": .., "kind": "categorical", "observations": [[t, "label"], ..]}`.
/// Deserialization needs a self-describing format such as JSON.
#[derive(Debug)]
pub struct Covariate {
    /// The name of the covariate
    name: String,
    /// Observations and derived interpolation data
    series: Series,
    /// Session-local boundary used to select the segment ending at an exact knot.
    ///
    /// This is deliberately atomic so public covariates remain `Send + Sync`.
    /// `Clone` resets it because continuity belongs to one solver session.
    left_continuity_time: AtomicU64,
}

impl Clone for Covariate {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            series: self.series.clone(),
            left_continuity_time: AtomicU64::new(NO_LEFT_CONTINUITY_TIME),
        }
    }
}

impl Serialize for Covariate {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.series {
            Series::Continuous { obs, fixed, .. } => {
                let mut state = serializer.serialize_struct("Covariate", 3)?;
                state.serialize_field("name", &self.name)?;
                state.serialize_field("observations", obs)?;
                state.serialize_field("fixed", fixed)?;
                state.end()
            }
            Series::Categorical { obs, .. } => {
                let mut state = serializer.serialize_struct("Covariate", 3)?;
                state.serialize_field("name", &self.name)?;
                state.serialize_field("kind", &SerializedKind::Categorical)?;
                state.serialize_field("observations", obs)?;
                state.end()
            }
        }
    }
}

/// The `kind` field of a serialized covariate. It is absent for numeric
/// covariates, so that their JSON is unchanged from earlier versions.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum SerializedKind {
    Categorical,
}

/// A serialized observation value; the covariate kind decides which is valid.
///
/// This is deserialized by hand rather than as an untagged enum, so that it
/// reports clear errors and also reads numbers from `serde_json` when its
/// `arbitrary_precision` feature is on.
enum SerializedValue {
    Numeric(f64),
    Label(String),
}

/// The single map key `serde_json` uses to pass a number through
/// `deserialize_any` when its `arbitrary_precision` feature is on.
const SERDE_JSON_NUMBER_TOKEN: &str = "$serde_json::private::Number";

impl<'de> Deserialize<'de> for SerializedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValueVisitor;

        impl<'de> de::Visitor<'de> for ValueVisitor {
            type Value = SerializedValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a number or a string label")
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Ok(SerializedValue::Numeric(value))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(SerializedValue::Numeric(value as f64))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(SerializedValue::Numeric(value as f64))
            }

            fn visit_i128<E: de::Error>(self, value: i128) -> Result<Self::Value, E> {
                Ok(SerializedValue::Numeric(value as f64))
            }

            fn visit_u128<E: de::Error>(self, value: u128) -> Result<Self::Value, E> {
                Ok(SerializedValue::Numeric(value as f64))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(SerializedValue::Label(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(SerializedValue::Label(value))
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let key: Option<String> = map.next_key()?;
                if key.as_deref() != Some(SERDE_JSON_NUMBER_TOKEN) {
                    return Err(de::Error::invalid_type(de::Unexpected::Map, &self));
                }
                let text: String = map.next_value()?;
                let value = text
                    .parse::<f64>()
                    .map_err(|_| de::Error::invalid_value(de::Unexpected::Str(&text), &self))?;
                Ok(SerializedValue::Numeric(value))
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CovariateData {
    name: String,
    #[serde(default)]
    kind: Option<SerializedKind>,
    observations: Vec<(f64, SerializedValue)>,
    #[serde(default)]
    fixed: Option<bool>,
}

impl<'de> Deserialize<'de> for Covariate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let data = CovariateData::deserialize(deserializer)?;
        for (time, _) in &data.observations {
            if !time.is_finite() {
                return Err(de::Error::custom(
                    "covariate observations must contain finite times and values",
                ));
            }
        }

        let series = match data.kind {
            None => {
                let fixed = data
                    .fixed
                    .ok_or_else(|| de::Error::missing_field("fixed"))?;
                let mut observations = Vec::with_capacity(data.observations.len());
                for (time, value) in data.observations {
                    match value {
                        SerializedValue::Numeric(value) if value.is_finite() => {
                            observations.push((time, value));
                        }
                        SerializedValue::Numeric(_) => {
                            return Err(de::Error::custom(
                                "covariate observations must contain finite times and values",
                            ));
                        }
                        SerializedValue::Label(label) => {
                            return Err(de::Error::custom(format!(
                                "numeric covariate `{}` has a label observation {label:?}; \
                                 categorical covariates need \"kind\": \"categorical\"",
                                data.name
                            )));
                        }
                    }
                }
                sort_and_check_duplicates(&mut observations)?;
                Series::Continuous {
                    obs: observations,
                    segments: Vec::new(),
                    fixed,
                }
            }
            Some(SerializedKind::Categorical) => {
                if data.fixed.is_some() {
                    return Err(de::Error::custom(format!(
                        "categorical covariate `{}` must not have a `fixed` field; \
                         categorical covariates are always carried forward",
                        data.name
                    )));
                }
                let mut observations = Vec::with_capacity(data.observations.len());
                for (time, value) in data.observations {
                    match value {
                        SerializedValue::Label(label) => {
                            let level = Level::new(&label).map_err(de::Error::custom)?;
                            observations.push((time, level));
                        }
                        SerializedValue::Numeric(value) => {
                            return Err(de::Error::custom(format!(
                                "categorical covariate `{}` has a numeric observation {value}; \
                                 labels must be strings",
                                data.name
                            )));
                        }
                    }
                }
                sort_and_check_duplicates(&mut observations)?;
                Series::Categorical {
                    obs: observations,
                    steps: Vec::new(),
                }
            }
        };

        let mut covariate = Self {
            name: data.name,
            series,
            left_continuity_time: AtomicU64::new(NO_LEFT_CONTINUITY_TIME),
        };
        covariate.rebuild();
        Ok(covariate)
    }
}

fn sort_and_check_duplicates<T, E: de::Error>(observations: &mut [(f64, T)]) -> Result<(), E> {
    observations.sort_by(|left, right| left.0.total_cmp(&right.0));
    if let Some(duplicate) = observations.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(E::custom(format!(
            "duplicate covariate observation at time {}",
            duplicate[0].0
        )));
    }
    Ok(())
}

/// Insert `value` at `time`, replacing an existing observation at that time.
fn upsert<T>(observations: &mut Vec<(f64, T)>, time: f64, value: T) {
    if let Some(existing) = observations
        .iter_mut()
        .find(|observation| observation.0 == time)
    {
        existing.1 = value;
    } else {
        observations.push((time, value));
    }
}

/// Replace the value at `time`, returning whether the time was present.
fn update<T>(observations: &mut [(f64, T)], time: f64, value: T) -> bool {
    let Some(existing) = observations
        .iter_mut()
        .find(|observation| observation.0 == time)
    else {
        return false;
    };
    existing.1 = value;
    true
}

/// Times at which the level of a categorical covariate changes.
fn step_change_times(steps: &[(f64, Level)]) -> Vec<f64> {
    steps.iter().skip(1).map(|(time, _)| *time).collect()
}

/// A typed observation value for the covariate it is added to.
enum CheckedValue {
    Numeric(f64),
    Label(Level),
}

impl Covariate {
    /// Create a new numeric covariate with the given name
    ///
    /// # Arguments
    ///
    /// * `name` - The name of the covariate
    /// * `fixed` - Whether this covariate should use carry-forward interpolation
    pub fn new(name: String, fixed: bool) -> Self {
        Covariate {
            name,
            series: Series::Continuous {
                obs: Vec::new(),
                segments: Vec::new(),
                fixed,
            },
            left_continuity_time: AtomicU64::new(NO_LEFT_CONTINUITY_TIME),
        }
    }

    /// Create a new, empty categorical covariate with the given name.
    ///
    /// Categorical covariates hold [`Level`] labels and are always last
    /// observation carried forward.
    ///
    /// ```rust
    /// use pharmsol::data::Covariate;
    ///
    /// let mut sex = Covariate::categorical("sex");
    /// sex.add_observation(0.0, "female")?;
    /// sex.add_observation(24.0, "male")?;
    ///
    /// assert_eq!(sex.level_at(12.0)?, "female");
    /// assert_eq!(sex.level_at(24.0)?, "male");
    /// # Ok::<(), pharmsol::data::CovariateError>(())
    /// ```
    pub fn categorical(name: impl Into<String>) -> Self {
        Covariate {
            name: name.into(),
            series: Series::Categorical {
                obs: Vec::new(),
                steps: Vec::new(),
            },
            left_continuity_time: AtomicU64::new(NO_LEFT_CONTINUITY_TIME),
        }
    }

    /// Whether this covariate is numeric or categorical.
    pub fn kind(&self) -> ValueKind {
        match self.series {
            Series::Continuous { .. } => ValueKind::Numeric,
            Series::Categorical { .. } => ValueKind::Categorical,
        }
    }

    /// Check the time and value of a new observation against this covariate.
    fn check_input(
        &self,
        time: f64,
        value: CovariateValue,
    ) -> Result<CheckedValue, CovariateError> {
        if !time.is_finite() {
            return Err(CovariateError::NonFiniteTime {
                name: self.name.clone(),
                time,
            });
        }
        match (&self.series, value) {
            (Series::Continuous { .. }, CovariateValue::Numeric(value)) => {
                Ok(CheckedValue::Numeric(value))
            }
            (Series::Categorical { .. }, CovariateValue::Label(label)) => Level::new(&label)
                .map(CheckedValue::Label)
                .map_err(|error| CovariateError::InvalidLevel {
                    name: self.name.clone(),
                    label,
                    reason: error.to_string(),
                }),
            (_, value) => Err(CovariateError::KindMismatch {
                name: self.name.clone(),
                time,
                expected: self.kind(),
                found: value.kind(),
            }),
        }
    }

    /// Add an observation, updating an existing value at the same time.
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::NonFiniteTime`] if `time` is NaN or infinite,
    /// [`CovariateError::KindMismatch`] if `value` is of the other kind, and
    /// [`CovariateError::InvalidLevel`] if a label is not a valid [`Level`].
    /// The covariate is unchanged on error.
    pub fn add_observation(
        &mut self,
        time: f64,
        value: impl Into<CovariateValue>,
    ) -> Result<(), CovariateError> {
        match (self.check_input(time, value.into())?, &mut self.series) {
            (CheckedValue::Numeric(value), Series::Continuous { obs, .. }) => {
                upsert(obs, time, value)
            }
            (CheckedValue::Label(level), Series::Categorical { obs, .. }) => {
                upsert(obs, time, level)
            }
            _ => unreachable!("check_input matches the value to the series kind"),
        }
        self.rebuild();
        Ok(())
    }

    /// Update an observation, returning whether the time was present.
    ///
    /// # Errors
    ///
    /// The same as [`Covariate::add_observation`]. The value is checked even
    /// when no observation exists at `time`.
    pub fn update_observation(
        &mut self,
        time: f64,
        new_value: impl Into<CovariateValue>,
    ) -> Result<bool, CovariateError> {
        let updated = match (self.check_input(time, new_value.into())?, &mut self.series) {
            (CheckedValue::Numeric(value), Series::Continuous { obs, .. }) => {
                update(obs, time, value)
            }
            (CheckedValue::Label(level), Series::Categorical { obs, .. }) => {
                update(obs, time, level)
            }
            _ => unreachable!("check_input matches the value to the series kind"),
        };
        if updated {
            self.rebuild();
        }
        Ok(updated)
    }

    /// Remove an observation at a specific time.
    pub fn remove_observation(&mut self, time: f64) -> bool {
        let removed = match &mut self.series {
            Series::Continuous { obs, .. } => {
                let initial_len = obs.len();
                obs.retain(|observation| observation.0 != time);
                obs.len() != initial_len
            }
            Series::Categorical { obs, .. } => {
                let initial_len = obs.len();
                obs.retain(|observation| observation.0 != time);
                obs.len() != initial_len
            }
        };
        if removed {
            self.rebuild();
        }
        removed
    }

    /// Get all source observations, sorted by time.
    pub fn observations(&self) -> CovariateObservations<'_> {
        match &self.series {
            Series::Continuous { obs, .. } => CovariateObservations::Numeric(obs),
            Series::Categorical { obs, .. } => CovariateObservations::Categorical(obs),
        }
    }

    /// Convert a numeric covariate whose values are all integers into a
    /// categorical one.
    ///
    /// Each value becomes the label [`canonical_label`] gives for it, so
    /// `1.0` becomes `"1"` and `-0.0` becomes `"0"`. Observation times are
    /// kept. A categorical covariate is returned unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::NonIntegerCode`] for the first value that
    /// is not a finite integer.
    ///
    /// ```rust
    /// use pharmsol::data::Covariate;
    ///
    /// let mut sex = Covariate::new("sex".to_string(), true);
    /// sex.add_observation(0.0, 0.0)?;
    /// sex.add_observation(24.0, 1.0)?;
    ///
    /// let sex = sex.into_categorical()?;
    /// assert_eq!(sex.level_at(0.0)?, "0");
    /// assert_eq!(sex.level_at(24.0)?, "1");
    /// # Ok::<(), pharmsol::data::CovariateError>(())
    /// ```
    pub fn into_categorical(self) -> Result<Self, CovariateError> {
        let Series::Continuous { obs, .. } = &self.series else {
            return Ok(self);
        };
        let mut labels = Vec::with_capacity(obs.len());
        for &(time, value) in obs {
            if !value.is_finite() || value.fract() != 0.0 {
                return Err(CovariateError::NonIntegerCode {
                    name: self.name.clone(),
                    time,
                    value,
                });
            }
            let text = value.to_string();
            let level = Level::new(canonical_label(&text)).map_err(|error| {
                CovariateError::InvalidLevel {
                    name: self.name.clone(),
                    label: text.clone(),
                    reason: error.to_string(),
                }
            })?;
            labels.push((time, level));
        }
        let mut covariate = Covariate {
            name: self.name,
            series: Series::Categorical {
                obs: labels,
                steps: Vec::new(),
            },
            left_continuity_time: AtomicU64::new(NO_LEFT_CONTINUITY_TIME),
        };
        covariate.rebuild();
        Ok(covariate)
    }

    /// Validate source observations before they are used by an ODE callback.
    pub(crate) fn validate_for_ode(&self) -> Result<(), CovariateError> {
        match &self.series {
            Series::Continuous { obs, .. } => {
                for &(time, value) in obs {
                    if !time.is_finite() || !value.is_finite() {
                        return Err(CovariateError::NonFiniteObservation {
                            name: self.name.clone(),
                            time,
                            value,
                        });
                    }
                }
                self.check_unique_times(obs)
            }
            Series::Categorical { obs, .. } => {
                if let Some(&(time, _)) = obs.iter().find(|(time, _)| !time.is_finite()) {
                    return Err(CovariateError::NonFiniteTime {
                        name: self.name.clone(),
                        time,
                    });
                }
                self.check_unique_times(obs)
            }
        }
    }

    fn check_unique_times<T>(&self, observations: &[(f64, T)]) -> Result<(), CovariateError> {
        if let Some(pair) = observations.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(CovariateError::DuplicateObservation {
                name: self.name.clone(),
                time: pair[0].0,
            });
        }
        Ok(())
    }

    /// Return exact ODE integration boundaries introduced by this covariate.
    ///
    /// LOCF contributes only observation times whose carried value changes.
    /// Linear interpolation contributes every observation knot, including the
    /// first and last knots, because endpoint clamping and slope changes can
    /// change the RHS derivative there. Categorical covariates contribute the
    /// times where the level changes. These are exact f64 times; no tolerance
    /// based deduplication is used.
    pub(crate) fn ode_breakpoint_times(&self) -> Result<Vec<f64>, CovariateError> {
        self.validate_for_ode()?;

        let mut breakpoints: Vec<f64> = match &self.series {
            Series::Continuous { obs, fixed, .. } => {
                if *fixed {
                    obs.windows(2)
                        .filter(|pair| pair[0].1 != pair[1].1)
                        .map(|pair| pair[1].0)
                        .collect()
                } else {
                    obs.iter().map(|&(time, _)| time).collect()
                }
            }
            Series::Categorical { steps, .. } => step_change_times(steps),
        };
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup();
        Ok(breakpoints)
    }

    /// Return exact knots where the covariate value itself changes at the
    /// right-hand side. Linear knots are intentionally absent: their values
    /// are continuous even when the time derivative changes, so they need an
    /// integration stop but not a state/RHS discontinuity restart.
    pub(crate) fn ode_discontinuity_times(&self) -> Result<Vec<f64>, CovariateError> {
        self.validate_for_ode()?;

        let mut discontinuities = match &self.series {
            Series::Continuous { obs, fixed, .. } => {
                if *fixed {
                    obs.windows(2)
                        .filter(|pair| pair[0].1 != pair[1].1)
                        .map(|pair| pair[1].0)
                        .collect()
                } else {
                    Vec::new()
                }
            }
            Series::Categorical { steps, .. } => step_change_times(steps),
        };
        discontinuities.sort_by(f64::total_cmp);
        discontinuities.dedup();
        Ok(discontinuities)
    }

    fn set_left_continuity_time(&self, time: Option<f64>) {
        let encoded = time.map_or(NO_LEFT_CONTINUITY_TIME, f64::to_bits);
        self.left_continuity_time.store(encoded, Ordering::Relaxed);
    }

    fn left_continuity_time(&self) -> Option<f64> {
        let encoded = self.left_continuity_time.load(Ordering::Relaxed);
        (encoded != NO_LEFT_CONTINUITY_TIME).then(|| f64::from_bits(encoded))
    }

    /// Sort the source observations and rebuild the derived segments or steps.
    fn rebuild(&mut self) {
        match &mut self.series {
            Series::Continuous {
                obs,
                segments,
                fixed,
            } => build_segments(obs, segments, *fixed),
            Series::Categorical { obs, steps } => {
                obs.sort_by(|left, right| left.0.total_cmp(&right.0));
                steps.clear();
                for (time, level) in obs.iter() {
                    if steps.last().is_none_or(|(_, last)| last != level) {
                        steps.push((*time, level.clone()));
                    }
                }
            }
        }
    }

    /// Interpolate between observations, carrying endpoint values outside their range.
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::NotNumeric`] for a categorical covariate and
    /// [`CovariateError::MissingSegments`] if there are no observations.
    #[inline]
    pub fn interpolate(&self, time: f64) -> Result<f64, CovariateError> {
        let (obs, segments) = match &self.series {
            Series::Continuous { obs, segments, .. } => (obs, segments),
            Series::Categorical { .. } => {
                return Err(CovariateError::NotNumeric {
                    name: self.name.clone(),
                })
            }
        };

        if segments.is_empty() {
            return Err(CovariateError::MissingSegments);
        }

        if self.left_continuity_time() == Some(time) {
            if let Some(value) = segments
                .iter()
                .find_map(|segment| segment.interpolate_at_end(time))
            {
                return Ok(value);
            }
        }

        if let Some(value) = segments
            .iter()
            .find_map(|segment| segment.interpolate(time))
        {
            return Ok(value);
        }

        if let Some(first) = obs.first() {
            if time < first.0 {
                return Ok(first.1);
            }
        }
        if let Some(last) = obs.last() {
            if time >= last.0 {
                return Ok(last.1);
            }
        }

        Err(CovariateError::MissingSegments)
    }

    /// The level of a categorical covariate at `time`.
    ///
    /// The level observed at or most recently before `time` applies. Before
    /// the first observation the first level applies. This allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::NotCategorical`] for a numeric covariate,
    /// [`CovariateError::NonFiniteTime`] if `time` is NaN or infinite and
    /// [`CovariateError::NoObservations`] if there are no observations.
    #[inline]
    pub fn level_at(&self, time: f64) -> Result<&Level, CovariateError> {
        let steps = match &self.series {
            Series::Categorical { steps, .. } => steps,
            Series::Continuous { .. } => {
                return Err(CovariateError::NotCategorical {
                    name: self.name.clone(),
                })
            }
        };
        if !time.is_finite() {
            return Err(CovariateError::NonFiniteTime {
                name: self.name.clone(),
                time,
            });
        }
        let Some((_, first)) = steps.first() else {
            return Err(CovariateError::NoObservations {
                name: self.name.clone(),
            });
        };

        // An armed continuity marker at a level change selects the level
        // that ends there, matching numeric LOCF at an exact knot.
        if self.left_continuity_time() == Some(time) {
            let index = steps.partition_point(|(start, _)| *start < time);
            if index > 0 && steps.get(index).is_some_and(|(start, _)| *start == time) {
                return Ok(&steps[index - 1].1);
            }
        }

        let index = steps.partition_point(|(start, _)| *start <= time);
        Ok(match index {
            0 => first,
            index => &steps[index - 1].1,
        })
    }

    /// The value of this covariate at `time`, of either kind.
    ///
    /// Numeric covariates are read with [`Covariate::interpolate`] and
    /// categorical ones with [`Covariate::level_at`].
    pub fn value_at(&self, time: f64) -> Result<CovariateValueRef<'_>, CovariateError> {
        match self.series {
            Series::Continuous { .. } => self.interpolate(time).map(CovariateValueRef::Numeric),
            Series::Categorical { .. } => self.level_at(time).map(CovariateValueRef::Level),
        }
    }

    /// Get the name of the covariate
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Set the covariate as fixed (use carry-forward interpolation)
    ///
    /// This is useful when you want to treat a time-varying covariate as constant
    /// using carry-forward interpolation, which is common in pharmacokinetic modeling.
    ///
    /// Categorical covariates are always carried forward, so this does
    /// nothing for them.
    pub fn set_fixed(&mut self, fixed: bool) {
        if let Series::Continuous { fixed: current, .. } = &mut self.series {
            *current = fixed;
            self.rebuild();
        }
    }

    /// Check if this covariate is set to use carry-forward interpolation
    ///
    /// Always `true` for categorical covariates.
    pub fn fixed(&self) -> bool {
        match self.series {
            Series::Continuous { fixed, .. } => fixed,
            Series::Categorical { .. } => true,
        }
    }

    /// Feed this covariate into a content hash.
    ///
    /// The numeric arm writes exactly the bytes of earlier versions, so
    /// numeric cache keys and SDE seeds do not change.
    fn hash_into<H: std::hash::Hasher>(&self, name: &str, hasher: &mut H) {
        use std::hash::Hash;
        name.hash(hasher);
        match &self.series {
            Series::Continuous { obs, fixed, .. } => {
                fixed.hash(hasher);
                for (time, value) in obs {
                    time.to_bits().hash(hasher);
                    value.to_bits().hash(hasher);
                }
            }
            Series::Categorical { obs, .. } => {
                CATEGORICAL_HASH_TAG.hash(hasher);
                for (time, level) in obs {
                    time.to_bits().hash(hasher);
                    level.as_str().hash(hasher);
                }
            }
        }
    }
}

/// Sort numeric observations and rebuild their interpolation segments.
fn build_segments(obs: &mut [(f64, f64)], segments: &mut Vec<CovariateSegment>, fixed: bool) {
    obs.sort_by(|left, right| left.0.total_cmp(&right.0));
    segments.clear();

    for (index, current) in obs.iter().enumerate() {
        let next = obs.get(index + 1);
        let end = next.map(|observation| observation.0);

        let method = if fixed {
            Interpolation::CarryForward { value: current.1 }
        } else if let Some(next) = next {
            let slope = (next.1 - current.1) / (next.0 - current.0);
            Interpolation::Linear {
                slope,
                intercept: current.1 - slope * current.0,
            }
        } else {
            Interpolation::CarryForward { value: current.1 }
        };
        segments.push(CovariateSegment::new(current.0, end, method));
    }
}

impl fmt::Display for Covariate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.series {
            Series::Continuous { segments, .. } => {
                writeln!(f, "Covariate '{}':", self.name)?;
                for (index, segment) in segments.iter().enumerate() {
                    let to_str = segment.to.map_or("∞".to_string(), |t| format!("{:.2}", t));
                    write!(
                        f,
                        "  Segment {}: from {:.2} to {}, ",
                        index + 1,
                        segment.from,
                        to_str
                    )?;
                    match &segment.method {
                        Interpolation::Linear { slope, intercept } => {
                            writeln!(
                                f,
                                "Linear, Slope: {:.2}, Intercept: {:.2}",
                                slope, intercept
                            )
                        }
                        Interpolation::CarryForward { value } => {
                            writeln!(f, "Carry Forward, Value: {:.2}", value)
                        }
                    }?;
                }
            }
            Series::Categorical { steps, .. } => {
                writeln!(f, "Covariate '{}' (categorical):", self.name)?;
                for (index, (from, level)) in steps.iter().enumerate() {
                    let to_str = steps
                        .get(index + 1)
                        .map_or("∞".to_string(), |(t, _)| format!("{:.2}", t));
                    writeln!(
                        f,
                        "  Step {}: from {:.2} to {}, Level: {}",
                        index + 1,
                        from,
                        to_str,
                        level
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// A collection of [Covariate]s
///
/// This struct provides methods to manage multiple covariates and retrieve
/// interpolated values for all covariates at specific time points.
///
/// # Serialization
///
/// Deserialization needs a self-describing format such as JSON. This applies
/// to numeric covariates too. See [`Covariate`] for the serialized shape.
#[derive(Serialize, Clone, Debug, Deserialize)]
pub struct Covariates {
    covariates: BTreeMap<String, Covariate>,
}

impl Default for Covariates {
    fn default() -> Self {
        Covariates::new()
    }
}

impl Covariates {
    /// Create a new empty collection of covariates
    pub fn new() -> Self {
        Covariates {
            covariates: BTreeMap::new(),
        }
    }

    /// Create covariates from Pmetrics raw observations
    pub(crate) fn from_row_observations(
        raw_observations: &HashMap<String, Vec<(f64, f64)>>,
    ) -> Result<Self, CovariateError> {
        let mut covariates = Covariates::new();

        for (key, observations) in raw_observations {
            let (name, fixed) = key
                .strip_suffix('!')
                .map_or_else(|| (key.as_str(), false), |name| (name, true));
            let mut covariate = Covariate::new(name.to_string(), fixed);
            for &(time, value) in observations {
                covariate.add_observation(time, value)?;
            }
            covariates.add_covariate(name.to_string(), covariate);
        }

        Ok(covariates)
    }

    /// Get all covariates in this collection
    pub fn covariates(&self) -> HashMap<String, &Covariate> {
        self.covariates
            .iter()
            .map(|(k, v)| (k.clone(), v))
            .collect()
    }

    /// Validate all source observations before ODE construction or callbacks.
    pub(crate) fn validate_for_ode(&self) -> Result<(), CovariateError> {
        for covariate in self.covariates.values() {
            covariate.validate_for_ode()?;
        }
        Ok(())
    }

    /// Collect exact covariate discontinuity and derivative-knot times.
    pub(crate) fn ode_breakpoint_times(&self) -> Result<Vec<f64>, CovariateError> {
        let mut breakpoints = Vec::new();
        for covariate in self.covariates.values() {
            breakpoints.extend(covariate.ode_breakpoint_times()?);
        }
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup();
        Ok(breakpoints)
    }

    /// Collect exact covariate value-change times that require a solver
    /// history/Jacobian restart. Linear knots are integration boundaries only.
    pub(crate) fn ode_discontinuity_times(&self) -> Result<Vec<f64>, CovariateError> {
        let mut discontinuities = Vec::new();
        for covariate in self.covariates.values() {
            discontinuities.extend(covariate.ode_discontinuity_times()?);
        }
        discontinuities.sort_by(f64::total_cmp);
        discontinuities.dedup();
        Ok(discontinuities)
    }

    /// Set the session-local left-continuity boundary on every covariate.
    pub(crate) fn set_left_continuity_time(&self, time: Option<f64>) {
        for covariate in self.covariates.values() {
            covariate.set_left_continuity_time(time);
        }
    }

    /// Produce a content-based hash of all covariates.
    ///
    /// The internal `BTreeMap` guarantees deterministic iteration order.
    /// Numeric covariates hash exactly as in earlier versions. Categorical
    /// covariates hash their labels, never model codes.
    pub fn hash(&self) -> u64 {
        use std::hash::Hasher;
        let mut hasher = ahash::AHasher::default();
        for (name, covariate) in &self.covariates {
            covariate.hash_into(name, &mut hasher);
        }
        hasher.finish()
    }

    /// Add a covariate to the collection
    ///
    /// This method allows you to add a new covariate with a specific name and its associated data.
    pub fn add_covariate(&mut self, name: String, covariate: Covariate) {
        self.covariates.insert(name, covariate);
    }

    /// Get access to a specific covariate by name
    pub fn get_covariate(&self, name: &str) -> Option<&Covariate> {
        self.covariates.get(name)
    }

    /// Get access to a specific covariate by name
    pub fn get_covariate_mut(&mut self, name: &str) -> Option<&mut Covariate> {
        self.covariates.get_mut(name)
    }

    /// Remove a covariate by name
    pub fn remove_covariate(&mut self, name: &str) -> Option<Covariate> {
        self.covariates.remove(name)
    }

    /// Add an observation to a covariate, creating the covariate if it doesn't exist
    ///
    /// If a value already exists at the specified time, it will update that value silently.
    /// A new covariate is numeric (linearly interpolated) for a number and
    /// categorical for a label.
    ///
    /// # Errors
    ///
    /// The same as [`Covariate::add_observation`]. Nothing is added on error.
    pub fn add_observation(
        &mut self,
        name: &str,
        time: f64,
        value: impl Into<CovariateValue>,
    ) -> Result<(), CovariateError> {
        let value = value.into();
        if let Some(covariate) = self.covariates.get_mut(name) {
            covariate.add_observation(time, value)
        } else {
            let mut covariate = match value {
                CovariateValue::Numeric(_) => Covariate::new(name.to_string(), false),
                CovariateValue::Label(_) => Covariate::categorical(name),
            };
            covariate.add_observation(time, value)?;
            self.covariates.insert(name.to_string(), covariate);
            Ok(())
        }
    }

    /// Update an observation for a specific covariate.
    ///
    /// Returns `Ok(false)` if the covariate or the time does not exist.
    ///
    /// # Errors
    ///
    /// The same as [`Covariate::update_observation`]. When there is no
    /// covariate called `name`, the time and a label are still checked, but
    /// the kind is not, because no covariate fixes it.
    pub fn update_observation(
        &mut self,
        name: &str,
        time: f64,
        new_value: impl Into<CovariateValue>,
    ) -> Result<bool, CovariateError> {
        let new_value = new_value.into();
        if let Some(covariate) = self.covariates.get_mut(name) {
            return covariate.update_observation(time, new_value);
        }
        // Check the input as a new covariate of the value's own kind would.
        let probe = match new_value {
            CovariateValue::Numeric(_) => Covariate::new(name.to_string(), false),
            CovariateValue::Label(_) => Covariate::categorical(name),
        };
        probe.check_input(time, new_value)?;
        Ok(false)
    }

    /// Remove an observation from a specific covariate
    pub fn remove_observation(&mut self, name: &str, time: f64) -> bool {
        if let Some(covariate) = self.covariates.get_mut(name) {
            covariate.remove_observation(time)
        } else {
            false
        }
    }

    /// Set a covariate as fixed (use carry-forward interpolation)
    ///
    /// This is a common operation in pharmacokinetic modeling where you want
    /// to treat a covariate as constant.
    ///
    /// Returns whether a covariate called `name` exists. Categorical
    /// covariates are always carried forward, so for them this returns `true`
    /// but changes nothing.
    pub fn set_covariate_fixed(&mut self, name: &str, fixed: bool) -> bool {
        if let Some(covariate) = self.covariates.get_mut(name) {
            covariate.set_fixed(fixed);
            true
        } else {
            false
        }
    }

    /// The level of the categorical covariate `name` at `time`.
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::UnknownCovariate`] if there is no covariate
    /// called `name`, and otherwise the errors of [`Covariate::level_at`].
    pub fn level_at(&self, name: &str, time: f64) -> Result<&Level, CovariateError> {
        self.covariates
            .get(name)
            .ok_or_else(|| CovariateError::UnknownCovariate {
                name: name.to_string(),
            })?
            .level_at(time)
    }

    /// The values of all covariates at `time`, of either kind, by name.
    ///
    /// # Errors
    ///
    /// Returns the first error of [`Covariate::value_at`].
    pub fn values_at(
        &self,
        time: f64,
    ) -> Result<BTreeMap<&str, CovariateValueRef<'_>>, CovariateError> {
        self.covariates
            .iter()
            .map(|(name, covariate)| Ok((name.as_str(), covariate.value_at(time)?)))
            .collect()
    }

    /// Convert all covariates to a HashMap of values at a specific time
    ///
    /// # Arguments
    ///
    /// * `time` - The time at which to interpolate all covariate values
    ///
    /// # Returns
    ///
    /// A HashMap mapping covariate names to their interpolated values at the specified time
    ///
    /// # Errors
    ///
    /// Returns [`CovariateError::NotNumeric`] if any covariate is categorical.
    #[deprecated(
        since = "0.32.0",
        note = "use `Covariates::values_at`, which also returns categorical levels"
    )]
    pub fn to_hashmap(&mut self, time: f64) -> Result<HashMap<String, f64>, CovariateError> {
        self.covariates
            .iter_mut()
            .map(|(name, covariate)| {
                covariate
                    .interpolate(time)
                    .map(|value| (name.clone(), value))
            })
            .collect()
    }
}

impl fmt::Display for Covariates {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Covariates:")?;
        for covariate in self.covariates.values() {
            writeln!(f, "{}", covariate)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn test_covariate_linear_interpolation() {
        let segment = CovariateSegment {
            from: 0.0,
            to: Some(10.0),
            method: Interpolation::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
        };

        assert_eq!(segment.interpolate(0.0), Some(0.0));
        assert_eq!(segment.interpolate(5.0), Some(5.0));
        assert_eq!(segment.interpolate(10.0), None);
        assert_eq!(segment.interpolate(15.0), None);
    }

    #[test]
    fn test_covariate_carry_forward() {
        let segment = CovariateSegment {
            from: 0.0,
            to: Some(10.0),
            method: Interpolation::CarryForward { value: 5.0 },
        };

        assert_eq!(segment.interpolate(0.0), Some(5.0));
        assert_eq!(segment.interpolate(5.0), Some(5.0));
        assert_eq!(segment.interpolate(10.0), None);
        assert_eq!(segment.interpolate(15.0), None);
    }

    #[test]
    fn test_covariates() {
        let mut covariates = Covariates::new();

        // Create a covariate with observations
        let mut covariate1 = Covariate::new("covariate1".to_string(), false);
        covariate1.add_observation(0.0, 0.0).unwrap();
        covariate1.add_observation(10.0, 10.0).unwrap();

        covariates.add_covariate("covariate1".to_string(), covariate1);

        assert_eq!(
            covariates
                .get_covariate("covariate1")
                .unwrap()
                .interpolate(0.0)
                .unwrap(),
            0.0
        );
        assert_eq!(
            covariates
                .get_covariate("covariate1")
                .unwrap()
                .interpolate(5.0)
                .unwrap(),
            (5.0)
        );
        assert_eq!(
            covariates
                .get_covariate("covariate1")
                .unwrap()
                .interpolate(10.0)
                .unwrap(),
            (10.0)
        );
        assert_eq!(
            covariates
                .get_covariate("covariate1")
                .unwrap()
                .interpolate(15.0)
                .unwrap(),
            (10.0)
        );
    }

    #[test]
    fn test_covariate_data_new_api() {
        // Test the new API for collecting raw data and building segments
        let mut covariates = Covariates::new();

        // Add some raw observations
        covariates.add_observation("weight", 0.0, 70.0).unwrap();
        covariates.add_observation("weight", 12.0, 72.0).unwrap();
        covariates.add_observation("weight", 24.0, 75.0).unwrap();
        covariates.add_observation("age", 0.0, 35.0).unwrap();

        // Fixed covariate
        covariates.set_covariate_fixed("age", true);

        // Test weight interpolation (should be linear)
        let weight_cov = covariates.get_covariate("weight").unwrap();
        assert_eq!(weight_cov.interpolate(0.0).unwrap(), 70.0);
        assert_eq!(weight_cov.interpolate(6.0).unwrap(), 71.0); // Linear interpolation
        assert_eq!(weight_cov.interpolate(12.0).unwrap(), 72.0);
        assert_eq!(weight_cov.interpolate(18.0).unwrap(), 73.5); // Linear interpolation
        assert_eq!(weight_cov.interpolate(24.0).unwrap(), 75.0);
        assert_eq!(weight_cov.interpolate(30.0).unwrap(), 75.0); // Carry forward after last observation

        // Test age (fixed covariate, should be carry forward)
        let age_cov = covariates.get_covariate("age").unwrap();
        assert_eq!(age_cov.interpolate(0.0).unwrap(), 35.0);
        assert_eq!(age_cov.interpolate(12.0).unwrap(), 35.0); // Carry forward
        assert_eq!(age_cov.interpolate(100.0).unwrap(), 35.0); // Carry forward to infinity
    }

    #[test]
    fn covariate_deserialization_rebuilds_segments_from_observations() {
        let json = r#"{
            "name": "wt",
            "observations": [[10.0, 10.0], [0.0, 0.0]],
            "fixed": false
        }"#;
        let covariate: Covariate = serde_json::from_str(json).unwrap();
        assert_eq!(
            covariate.observations(),
            CovariateObservations::Numeric(&[(0.0, 0.0), (10.0, 10.0)])
        );
        assert_eq!(covariate.interpolate(5.0).unwrap(), 5.0);

        let serialized = serde_json::to_string(&covariate).unwrap();
        assert!(!serialized.contains("segments"));
        let round_tripped: Covariate = serde_json::from_str(&serialized).unwrap();
        assert_eq!(round_tripped.interpolate(5.0).unwrap(), 5.0);
    }

    #[test]
    fn covariate_deserialization_rejects_invalid_observations() {
        let duplicate = r#"{
            "name": "wt",
            "observations": [[0.0, 70.0], [0.0, 71.0]],
            "fixed": false
        }"#;
        assert!(serde_json::from_str::<Covariate>(duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate covariate observation"));

        let derived_segments = r#"{
            "name": "wt",
            "observations": [[0.0, 70.0]],
            "segments": [],
            "fixed": false
        }"#;
        assert!(serde_json::from_str::<Covariate>(derived_segments)
            .unwrap_err()
            .to_string()
            .contains("unknown field `segments`"));

        let nonfinite = r#"{
            "name": "wt",
            "observations": [[1e400, 70.0]],
            "fixed": false
        }"#;
        assert!(serde_json::from_str::<Covariate>(nonfinite).is_err());
    }

    #[test]
    fn test_covariate_data_update_functionality() {
        let mut covariates = Covariates::new();

        // Add initial observations
        covariates.add_observation("bmi", 0.0, 25.0).unwrap();
        covariates.add_observation("bmi", 12.0, 26.0).unwrap();

        // Test initial interpolation
        assert_eq!(
            covariates
                .get_covariate("bmi")
                .unwrap()
                .interpolate(6.0)
                .unwrap(),
            25.5
        );

        // Update an observation
        assert!(covariates.update_observation("bmi", 12.0, 27.0).unwrap());
        assert!(!covariates.update_observation("bmi", 18.0, 99.0).unwrap());
        assert!(!covariates
            .update_observation("missing", 12.0, 99.0)
            .unwrap());

        // Test updated interpolation
        assert_eq!(
            covariates
                .get_covariate("bmi")
                .unwrap()
                .interpolate(6.0)
                .unwrap(),
            26.0
        ); // Should be different now
        assert_eq!(
            covariates
                .get_covariate("bmi")
                .unwrap()
                .interpolate(12.0)
                .unwrap(),
            27.0
        ); // Updated value

        // Add a new observation
        covariates.add_observation("bmi", 24.0, 28.0).unwrap();

        assert_eq!(
            covariates
                .get_covariate("bmi")
                .unwrap()
                .interpolate(18.0)
                .unwrap(),
            27.5
        );
    }

    #[test]
    fn test_row_observation_parsing() {
        let mut raw_observations: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
        raw_observations.insert("weight".to_string(), vec![(0.0, 70.0), (12.0, 72.0)]);
        raw_observations.insert("age!".to_string(), vec![(0.0, 35.0)]);

        let covariates = Covariates::from_row_observations(&raw_observations).unwrap();

        // Weight should use linear interpolation
        let weight_cov = covariates.get_covariate("weight").unwrap();
        assert_eq!(weight_cov.interpolate(6.0).unwrap(), (71.0));

        // Age should use carry forward (fixed covariate)
        let age_cov = covariates.get_covariate("age").unwrap();
        assert_eq!(age_cov.interpolate(0.0).unwrap(), (35.0));
        assert_eq!(age_cov.interpolate(100.0).unwrap(), (35.0));
    }

    #[test]
    fn test_pmetrics_csv_covariate_interpolation() {
        use crate::data::parser::pmetrics::read_pmetrics;

        // Read the test CSV file with weight data
        let data_result = read_pmetrics("src/tests/data/covariate_test.csv");
        assert!(
            data_result.is_ok(),
            "Failed to read CSV file: {:?}",
            data_result.err()
        );

        let data = data_result.unwrap();

        // Get the first subject
        let binding = data.subjects();
        let subject1 = binding.first().expect("Should have at least one subject");

        // Get the covariates for subject 1
        let covariates = subject1.occasions().first().unwrap().covariates();

        // Header names are normalized to lowercase.
        let wt_cov = covariates
            .get_covariate("wt")
            .expect("wt covariate should exist");

        // Test interpolation at observation times
        assert_eq!(
            wt_cov.interpolate(0.0).unwrap(),
            70.0,
            "Weight at time 0 should be 70.0"
        );
        assert_eq!(
            wt_cov.interpolate(24.0).unwrap(),
            72.0,
            "Weight at time 24 should be 72.0"
        );
        assert_eq!(
            wt_cov.interpolate(48.0).unwrap(),
            74.0,
            "Weight at time 48 should be 74.0"
        );

        // Test linear interpolation between observations
        let interpolated_value = wt_cov.interpolate(12.0).unwrap();
        assert!(
            (interpolated_value - 70.4).abs() < 1e-8,
            "Weight at time 12 should be approximately 70.4 (linear interpolation), got {}",
            interpolated_value
        );
        assert_eq!(
            wt_cov.interpolate(36.0).unwrap(),
            73.0,
            "Weight at time 36 should be 73.0 (linear interpolation)"
        );

        // Test carry forward after last observation
        assert_eq!(
            wt_cov.interpolate(60.0).unwrap(),
            74.0,
            "Weight at time 60 should be 74.0 (carry forward)"
        );

        // Get the second subject
        let binding = data.subjects();
        let subject2 = binding.get(1).expect("Should have a second subject");
        let covariates2 = subject2.occasions().first().unwrap().covariates();
        let wt_cov2 = covariates2
            .get_covariate("wt")
            .expect("wt covariate should exist for subject 2");

        // Test subject 2 weight interpolation
        assert_eq!(
            wt_cov2.interpolate(0.0).unwrap(),
            65.0,
            "Subject 2 weight at time 0 should be 65.0"
        );
        assert_eq!(
            wt_cov2.interpolate(18.0).unwrap(),
            66.0,
            "Subject 2 weight at time 18 should be 66.0 (linear interpolation)"
        );
        assert_eq!(
            wt_cov2.interpolate(48.0).unwrap(),
            69.0,
            "Subject 2 weight at time 48 should be 69.0"
        );
    }

    #[test]
    fn covariates_hash_deterministic() {
        let mut covs = Covariates::new();
        let mut cov = Covariate::new("wt".into(), false);
        cov.add_observation(0.0, 70.0).unwrap();
        cov.add_observation(24.0, 72.0).unwrap();
        covs.add_covariate("wt".into(), cov);
        assert_eq!(covs.hash(), covs.hash());
    }

    #[test]
    fn covariates_hash_differs_on_value_change() {
        let mut covs_a = Covariates::new();
        let mut cov_a = Covariate::new("wt".into(), false);
        cov_a.add_observation(0.0, 70.0).unwrap();
        covs_a.add_covariate("wt".into(), cov_a);

        let mut covs_b = Covariates::new();
        let mut cov_b = Covariate::new("wt".into(), false);
        cov_b.add_observation(0.0, 80.0).unwrap();
        covs_b.add_covariate("wt".into(), cov_b);

        assert_ne!(covs_a.hash(), covs_b.hash());
    }

    #[test]
    fn covariates_hash_differs_on_name() {
        let mut covs_a = Covariates::new();
        let mut cov_a = Covariate::new("wt".into(), false);
        cov_a.add_observation(0.0, 70.0).unwrap();
        covs_a.add_covariate("wt".into(), cov_a);

        let mut covs_b = Covariates::new();
        let mut cov_b = Covariate::new("ht".into(), false);
        cov_b.add_observation(0.0, 70.0).unwrap();
        covs_b.add_covariate("ht".into(), cov_b);

        assert_ne!(covs_a.hash(), covs_b.hash());
    }

    #[test]
    fn covariates_hash_includes_fixed_semantics() {
        let mut linear = Covariates::new();
        let mut linear_covariate = Covariate::new("age".into(), false);
        linear_covariate.add_observation(0.0, 40.0).unwrap();
        linear.add_covariate("age".into(), linear_covariate);

        let mut fixed = Covariates::new();
        let mut fixed_covariate = Covariate::new("age".into(), true);
        fixed_covariate.add_observation(0.0, 40.0).unwrap();
        fixed.add_covariate("age".into(), fixed_covariate);

        assert_ne!(linear.hash(), fixed.hash());
    }

    #[test]
    fn locf_interpolation_uses_left_segment_only_at_active_boundary() {
        let mut covariate = Covariate::new("rate".into(), true);
        covariate.add_observation(0.0, 1.0).unwrap();
        covariate.add_observation(1.0, 2.0).unwrap();

        assert_eq!(covariate.interpolate(1.0).unwrap(), 2.0);
        covariate.set_left_continuity_time(Some(1.0));
        assert_eq!(covariate.interpolate(1.0).unwrap(), 1.0);
        assert_eq!(covariate.interpolate(1.0 + f64::EPSILON).unwrap(), 2.0);
        covariate.set_left_continuity_time(None);
        assert_eq!(covariate.interpolate(1.0).unwrap(), 2.0);
    }

    #[test]
    fn locf_breakpoints_exclude_repeated_equal_values() {
        let mut covariate = Covariate::new("rate".into(), true);
        covariate.add_observation(0.0, 1.0).unwrap();
        covariate.add_observation(1.0, 1.0).unwrap();
        covariate.add_observation(2.0, 2.0).unwrap();
        covariate.add_observation(3.0, 2.0).unwrap();
        covariate.add_observation(4.0, 3.0).unwrap();

        assert_eq!(covariate.ode_breakpoint_times().unwrap(), [2.0, 4.0]);
    }

    #[test]
    fn linear_breakpoints_include_endpoint_and_interior_knots_exactly() {
        let mut covariate = Covariate::new("rate".into(), false);
        covariate.add_observation(0.1, 1.0).unwrap();
        covariate.add_observation(1.1, 2.0).unwrap();
        covariate.add_observation(2.1, 4.0).unwrap();

        assert_eq!(covariate.ode_breakpoint_times().unwrap(), [0.1, 1.1, 2.1]);
    }

    #[test]
    fn ode_validation_rejects_nonfinite_observations() {
        let mut covariate = Covariate::new("rate".into(), true);
        covariate.add_observation(0.0, f64::NAN).unwrap();

        assert!(matches!(
            covariate.ode_breakpoint_times(),
            Err(CovariateError::NonFiniteObservation { .. })
        ));
    }

    #[test]
    fn covariates_remain_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<Covariate>();
        assert_send_sync::<Covariates>();
    }

    #[test]
    fn covariate_clone_resets_session_continuity_marker() {
        let mut original = Covariate::new("rate".into(), true);
        original.add_observation(0.0, 1.0).unwrap();
        original.add_observation(1.0, 2.0).unwrap();
        original.set_left_continuity_time(Some(1.0));

        let clone = original.clone();
        assert_eq!(original.interpolate(1.0).unwrap(), 1.0);
        assert_eq!(clone.interpolate(1.0).unwrap(), 2.0);
    }

    fn sex_covariate(observations: &[(f64, &str)]) -> Covariate {
        let mut covariate = Covariate::categorical("sex");
        for &(time, label) in observations {
            covariate.add_observation(time, label).unwrap();
        }
        covariate
    }

    /// Name, `fixed` flag and observations of a v0.31 numeric covariate.
    type LegacyCovariate<'a> = (&'a str, bool, &'a [(f64, f64)]);

    /// The v0.31 hashing loop, copied verbatim, over plain numeric data.
    fn legacy_numeric_hash(covariates: &[LegacyCovariate<'_>]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut sorted = covariates.to_vec();
        sorted.sort_by(|left, right| left.0.cmp(right.0));
        let mut hasher = ahash::AHasher::default();
        for (name, fixed, observations) in sorted {
            name.hash(&mut hasher);
            fixed.hash(&mut hasher);
            for (time, value) in observations {
                time.to_bits().hash(&mut hasher);
                value.to_bits().hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    #[test]
    fn numeric_hash_matches_legacy_hashing_loop() {
        let wt = [(0.0, 70.0), (12.0, 71.5), (24.0, 72.0)];
        let age = [(0.0, 40.0)];
        let neg = [(-1.0, -0.0), (3.0, 1e-300)];

        let mut covariates = Covariates::new();
        for &(time, value) in wt.iter().rev() {
            covariates.add_observation("wt", time, value).unwrap();
        }
        let mut age_covariate = Covariate::new("age".into(), true);
        age_covariate.add_observation(0.0, 40.0).unwrap();
        covariates.add_covariate("age".into(), age_covariate);
        for &(time, value) in &neg {
            covariates.add_observation("neg", time, value).unwrap();
        }

        assert_eq!(
            covariates.hash(),
            legacy_numeric_hash(&[
                ("wt", false, &wt),
                ("age", true, &age),
                ("neg", false, &neg)
            ])
        );
        assert_eq!(Covariates::new().hash(), legacy_numeric_hash(&[]));
    }

    #[test]
    fn categorical_hash_uses_labels_and_differs_from_numeric() {
        let hash_of = |covariate: Covariate| {
            let mut covariates = Covariates::new();
            covariates.add_covariate("sex".into(), covariate);
            covariates.hash()
        };

        let base = hash_of(sex_covariate(&[(0.0, "female"), (24.0, "male")]));
        assert_eq!(
            base,
            hash_of(sex_covariate(&[(24.0, "male"), (0.0, "female")]))
        );
        assert_ne!(
            base,
            hash_of(sex_covariate(&[(0.0, "female"), (24.0, "female")]))
        );
        assert_ne!(
            base,
            hash_of(sex_covariate(&[(0.0, "female"), (12.0, "male")]))
        );

        // Numeric 0/1 data and its categorical conversion hash differently.
        let mut numeric = Covariate::new("sex".into(), true);
        numeric.add_observation(0.0, 0.0).unwrap();
        numeric.add_observation(24.0, 1.0).unwrap();
        let categorical = numeric.clone().into_categorical().unwrap();
        assert_ne!(hash_of(numeric), hash_of(categorical));
    }

    #[test]
    fn categorical_reads_back_fill_and_step_at_knots() {
        let sex = sex_covariate(&[(10.0, "female"), (20.0, "male"), (30.0, "female")]);

        assert_eq!(sex.kind(), ValueKind::Categorical);
        assert_eq!(sex.level_at(-5.0).unwrap(), "female");
        assert_eq!(sex.level_at(10.0).unwrap(), "female");
        assert_eq!(sex.level_at(19.999).unwrap(), "female");
        assert_eq!(sex.level_at(20.0).unwrap(), "male");
        assert_eq!(sex.level_at(29.0).unwrap(), "male");
        assert_eq!(sex.level_at(30.0).unwrap(), "female");
        assert_eq!(sex.level_at(1e9).unwrap(), "female");
        for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                sex.level_at(time),
                Err(CovariateError::NonFiniteTime { .. })
            ));
        }
        assert_eq!(
            sex.value_at(25.0).unwrap(),
            CovariateValueRef::Level(&Level::new("male").unwrap())
        );
    }

    #[test]
    fn categorical_left_continuity_marker_matches_numeric_locf() {
        let sex = sex_covariate(&[(0.0, "female"), (1.0, "female"), (2.0, "male")]);
        let mut code = Covariate::new("code".into(), true);
        for (time, value) in [(0.0, 0.0), (1.0, 0.0), (2.0, 1.0)] {
            code.add_observation(time, value).unwrap();
        }
        let label_of = |value: f64| if value == 0.0 { "female" } else { "male" };

        for marker in [None, Some(0.0), Some(1.0), Some(2.0)] {
            sex.set_left_continuity_time(marker);
            code.set_left_continuity_time(marker);
            for time in [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.0 + f64::EPSILON, 3.0] {
                assert_eq!(
                    sex.level_at(time).unwrap(),
                    label_of(code.interpolate(time).unwrap()),
                    "marker {marker:?}, time {time}"
                );
            }
        }

        sex.set_left_continuity_time(Some(2.0));
        assert_eq!(sex.level_at(2.0).unwrap(), "female");
        assert_eq!(sex.clone().level_at(2.0).unwrap(), "male");
    }

    #[test]
    fn categorical_breakpoints_are_label_changes() {
        let sex = sex_covariate(&[
            (0.0, "female"),
            (1.0, "female"),
            (2.0, "male"),
            (3.0, "male"),
            (4.0, "female"),
        ]);
        assert_eq!(sex.ode_breakpoint_times().unwrap(), [2.0, 4.0]);
        assert_eq!(sex.ode_discontinuity_times().unwrap(), [2.0, 4.0]);

        let constant = sex_covariate(&[(0.0, "male"), (5.0, "male")]);
        assert!(constant.ode_breakpoint_times().unwrap().is_empty());

        let mut covariates = Covariates::new();
        covariates.add_covariate("sex".into(), sex);
        covariates.add_observation("wt", 3.0, 70.0).unwrap();
        covariates.add_observation("wt", 5.0, 72.0).unwrap();
        assert_eq!(
            covariates.ode_breakpoint_times().unwrap(),
            [2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(covariates.ode_discontinuity_times().unwrap(), [2.0, 4.0]);
    }

    #[test]
    fn categorical_mutation_rebuilds_steps() {
        let mut sex = sex_covariate(&[(0.0, "female"), (1.0, "male")]);
        assert!(sex.update_observation(1.0, "female").unwrap());
        assert!(sex.ode_breakpoint_times().unwrap().is_empty());
        assert!(!sex.update_observation(2.0, "male").unwrap());

        sex.add_observation(1.0, "male").unwrap();
        assert_eq!(sex.level_at(1.0).unwrap(), "male");
        assert!(sex.remove_observation(1.0));
        assert_eq!(sex.level_at(1.0).unwrap(), "female");
        assert!(!sex.remove_observation(1.0));

        assert!(sex.remove_observation(0.0));
        let error = sex.level_at(0.0).unwrap_err();
        assert!(
            matches!(error, CovariateError::NoObservations { ref name } if name == "sex"),
            "{error:?}"
        );
        assert!(error.to_string().contains("`sex`"), "{error}");
        assert!(sex.observations().is_empty());
    }

    #[test]
    fn observations_reject_nonfinite_times_for_both_kinds() {
        for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut numeric = Covariate::new("wt".into(), false);
            assert!(matches!(
                numeric.add_observation(time, 70.0),
                Err(CovariateError::NonFiniteTime { .. })
            ));
            assert!(matches!(
                numeric.update_observation(time, 70.0),
                Err(CovariateError::NonFiniteTime { .. })
            ));
            assert!(numeric.observations().is_empty());

            let mut categorical = Covariate::categorical("sex");
            assert!(matches!(
                categorical.add_observation(time, "male"),
                Err(CovariateError::NonFiniteTime { .. })
            ));
            assert!(matches!(
                categorical.update_observation(time, "male"),
                Err(CovariateError::NonFiniteTime { .. })
            ));
            assert!(categorical.observations().is_empty());
        }
    }

    #[test]
    fn observations_reject_other_kind_and_invalid_labels() {
        let mut numeric = Covariate::new("wt".into(), false);
        numeric.add_observation(0.0, 70.0).unwrap();
        let error = numeric.add_observation(1.5, "heavy").unwrap_err();
        assert!(matches!(
            error,
            CovariateError::KindMismatch {
                time: 1.5,
                expected: ValueKind::Numeric,
                found: ValueKind::Categorical,
                ..
            }
        ));
        assert!(error.to_string().contains("at time 1.5"), "{error}");
        assert!(matches!(
            numeric.update_observation(0.0, "heavy"),
            Err(CovariateError::KindMismatch { .. })
        ));

        let mut sex = sex_covariate(&[(0.0, "female")]);
        assert!(matches!(
            sex.add_observation(1.0, 1.0),
            Err(CovariateError::KindMismatch {
                expected: ValueKind::Categorical,
                found: ValueKind::Numeric,
                ..
            })
        ));
        for label in ["", " male", "ma\nle"] {
            assert!(matches!(
                sex.add_observation(1.0, label),
                Err(CovariateError::InvalidLevel { .. })
            ));
        }
        assert_eq!(sex.observations().len(), 1);
        let message = sex.add_observation(1.0, " m").unwrap_err().to_string();
        assert_eq!(message.matches("\" m\"").count(), 1, "{message}");

        assert!(matches!(
            sex.interpolate(0.0),
            Err(CovariateError::NotNumeric { .. })
        ));
        assert!(matches!(
            numeric.level_at(0.0),
            Err(CovariateError::NotCategorical { .. })
        ));
    }

    #[test]
    fn covariates_create_kind_from_first_value() {
        let mut covariates = Covariates::new();
        covariates.add_observation("wt", 0.0, 70.0).unwrap();
        covariates.add_observation("sex", 0.0, "female").unwrap();
        covariates
            .add_observation("sex", 12.0, String::from("male"))
            .unwrap();
        covariates
            .add_observation("site", 0.0, Level::new("oslo").unwrap())
            .unwrap();

        assert_eq!(
            covariates.get_covariate("wt").unwrap().kind(),
            ValueKind::Numeric
        );
        assert_eq!(covariates.level_at("sex", 12.0).unwrap(), "male");
        assert!(matches!(
            covariates.level_at("wt", 0.0),
            Err(CovariateError::NotCategorical { .. })
        ));
        assert!(matches!(
            covariates.level_at("missing", 0.0),
            Err(CovariateError::UnknownCovariate { .. })
        ));

        assert!(covariates.add_observation("bad", 0.0, "").is_err());
        assert!(covariates.get_covariate("bad").is_none());
        assert!(covariates.add_observation("wt", 1.0, "x").is_err());
        assert!(covariates.update_observation("sex", 12.0, 1.0).is_err());
        assert!(!covariates.update_observation("none", 0.0, "x").unwrap());
        assert!(!covariates.update_observation("none", 0.0, 1.0).unwrap());
        assert!(matches!(
            covariates.update_observation("none", f64::NAN, 1.0),
            Err(CovariateError::NonFiniteTime { .. })
        ));
        assert!(matches!(
            covariates.update_observation("none", 0.0, " x"),
            Err(CovariateError::InvalidLevel { .. })
        ));
        assert!(covariates.get_covariate("none").is_none());

        let values = covariates.values_at(6.0).unwrap();
        assert_eq!(values.len(), 3);
        assert_eq!(values["wt"], CovariateValueRef::Numeric(70.0));
        assert_eq!(
            values["sex"],
            CovariateValueRef::Level(&Level::new("female").unwrap())
        );
    }

    #[test]
    #[allow(deprecated)]
    fn to_hashmap_rejects_categoricals() {
        let mut covariates = Covariates::new();
        covariates.add_observation("wt", 0.0, 70.0).unwrap();
        assert_eq!(covariates.to_hashmap(0.0).unwrap()["wt"], 70.0);

        covariates.add_observation("sex", 0.0, "male").unwrap();
        assert!(matches!(
            covariates.to_hashmap(0.0),
            Err(CovariateError::NotNumeric { .. })
        ));
    }

    #[test]
    fn into_categorical_converts_integer_codes() {
        let mut code = Covariate::new("sex".into(), false);
        for (time, value) in [
            (0.0, 0.0),
            (1.0, -0.0),
            (2.0, 1.0),
            (3.0, -2.0),
            (4.0, 1e20),
        ] {
            code.add_observation(time, value).unwrap();
        }
        let sex = code.into_categorical().unwrap();
        assert_eq!(sex.kind(), ValueKind::Categorical);
        assert_eq!(sex.name(), "sex");
        let CovariateObservations::Categorical(observations) = sex.observations() else {
            panic!("expected categorical observations");
        };
        let labels: Vec<(f64, &str)> = observations
            .iter()
            .map(|(time, level)| (*time, level.as_str()))
            .collect();
        assert_eq!(
            labels,
            [
                (0.0, "0"),
                (1.0, "0"),
                (2.0, "1"),
                (3.0, "-2"),
                (4.0, "100000000000000000000")
            ]
        );
        // Linear interpolation of the codes is gone: the conversion steps.
        assert_eq!(sex.level_at(1.5).unwrap(), "0");
        assert_eq!(sex.ode_breakpoint_times().unwrap(), [2.0, 3.0, 4.0]);

        let unchanged = sex.clone().into_categorical().unwrap();
        assert_eq!(unchanged.observations(), sex.observations());

        for bad in [0.5, f64::NAN, f64::INFINITY] {
            let mut code = Covariate::new("sex".into(), true);
            code.add_observation(0.0, 1.0).unwrap();
            code.add_observation(1.0, bad).unwrap();
            assert!(matches!(
                code.into_categorical(),
                Err(CovariateError::NonIntegerCode { time, .. }) if time == 1.0
            ));
        }
    }

    #[test]
    fn numeric_json_is_unchanged() {
        let mut covariate = Covariate::new("wt".into(), true);
        covariate.add_observation(24.0, 72.5).unwrap();
        covariate.add_observation(0.0, 70.0).unwrap();
        assert_eq!(
            serde_json::to_string(&covariate).unwrap(),
            r#"{"name":"wt","observations":[[0.0,70.0],[24.0,72.5]],"fixed":true}"#
        );

        let old = r#"{"name":"wt","observations":[[0,70],[24.0,72.5]],"fixed":true}"#;
        let parsed: Covariate = serde_json::from_str(old).unwrap();
        assert_eq!(parsed.kind(), ValueKind::Numeric);
        assert!(parsed.fixed());
        assert_eq!(parsed.observations(), covariate.observations());
    }

    #[test]
    fn categorical_json_round_trips() {
        let sex = sex_covariate(&[(24.0, "male"), (0.0, "female")]);
        let json = serde_json::to_string(&sex).unwrap();
        assert_eq!(
            json,
            r#"{"name":"sex","kind":"categorical","observations":[[0.0,"female"],[24.0,"male"]]}"#
        );

        let parsed: Covariate = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.kind(), ValueKind::Categorical);
        assert_eq!(parsed.observations(), sex.observations());
        assert_eq!(parsed.level_at(30.0).unwrap(), "male");
        assert_eq!(parsed.ode_breakpoint_times().unwrap(), [24.0]);

        // Number-like labels stay labels.
        let numeric_labels = r#"{"name":"sex","kind":"categorical","observations":[[0,"1"]]}"#;
        let parsed: Covariate = serde_json::from_str(numeric_labels).unwrap();
        assert_eq!(parsed.level_at(0.0).unwrap(), "1");

        let mut covariates = Covariates::new();
        covariates.add_covariate("sex".into(), sex);
        covariates.add_observation("wt", 0.0, 70.0).unwrap();
        let json = serde_json::to_string(&covariates).unwrap();
        let parsed: Covariates = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.hash(), covariates.hash());
    }

    #[test]
    fn covariate_json_rejects_mismatched_payloads() {
        let rejects = |json: &str, message: &str| {
            let error = serde_json::from_str::<Covariate>(json)
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{json}: {error}");
        };

        rejects(
            r#"{"name":"wt","observations":[[0.0,70.0]]}"#,
            "missing field `fixed`",
        );
        rejects(
            r#"{"name":"wt","observations":[[0.0,"heavy"]],"fixed":false}"#,
            "categorical",
        );
        rejects(
            r#"{"name":"sex","kind":"categorical","observations":[[0.0,1.0]]}"#,
            "labels must be strings",
        );
        rejects(
            r#"{"name":"sex","kind":"categorical","observations":[[0.0,"male"]],"fixed":true}"#,
            "must not have a `fixed` field",
        );
        rejects(
            r#"{"name":"sex","kind":"categorical","observations":[[0.0," male"]]}"#,
            "whitespace",
        );
        rejects(
            r#"{"name":"sex","kind":"categorical","observations":[[0.0,"a"],[0.0,"b"]]}"#,
            "duplicate covariate observation",
        );
        rejects(
            r#"{"name":"sex","kind":"ordinal","observations":[]}"#,
            "unknown variant",
        );
        rejects(
            r#"{"name":"wt","observations":[[0.0,null]],"fixed":false}"#,
            "expected a number or a string label",
        );
        rejects(
            r#"{"name":"wt","observations":[[0.0,true]],"fixed":false}"#,
            "expected a number or a string label",
        );
        rejects(
            r#"{"name":"wt","observations":[[0.0,{"a":1}]],"fixed":false}"#,
            "expected a number or a string label",
        );
    }

    #[test]
    fn integer_literal_values_load_through_covariates_and_data() {
        let json =
            r#"{"covariates":{"wt":{"name":"wt","observations":[[0,70],[24,-3]],"fixed":false}}}"#;
        let covariates: Covariates = serde_json::from_str(json).unwrap();
        let wt = covariates.get_covariate("wt").unwrap();
        assert_eq!(
            wt.observations(),
            CovariateObservations::Numeric(&[(0.0, 70.0), (24.0, -3.0)])
        );

        let data = format!(
            r#"{{"subjects":[{{"id":"1","occasions":[{{"events":[],"covariates":{json},"index":0}}]}}]}}"#
        );
        let data: crate::Data = serde_json::from_str(&data).unwrap();
        let subjects = data.subjects();
        let occasion = &subjects[0].occasions()[0];
        assert_eq!(
            occasion
                .covariates()
                .get_covariate("wt")
                .unwrap()
                .interpolate(12.0)
                .unwrap(),
            33.5
        );
    }

    #[test]
    fn serialized_value_reads_serde_json_arbitrary_precision_numbers() {
        use serde::de::value::{Error as ValueError, MapDeserializer};

        let number = MapDeserializer::<_, ValueError>::new(std::iter::once((
            SERDE_JSON_NUMBER_TOKEN,
            "70.25",
        )));
        assert!(matches!(
            SerializedValue::deserialize(number),
            Ok(SerializedValue::Numeric(value)) if value == 70.25
        ));

        let other = MapDeserializer::<_, ValueError>::new(std::iter::once(("key", "70")));
        assert!(SerializedValue::deserialize(other).is_err());

        let malformed = MapDeserializer::<_, ValueError>::new(std::iter::once((
            SERDE_JSON_NUMBER_TOKEN,
            "seventy",
        )));
        assert!(SerializedValue::deserialize(malformed).is_err());
    }

    #[test]
    fn categorical_display_lists_steps() {
        let sex = sex_covariate(&[(0.0, "female"), (12.0, "female"), (24.0, "male")]);
        let text = sex.to_string();
        assert!(text.contains("Covariate 'sex' (categorical):"), "{text}");
        assert!(
            text.contains("Step 1: from 0.00 to 24.00, Level: female"),
            "{text}"
        );
        assert!(
            text.contains("Step 2: from 24.00 to ∞, Level: male"),
            "{text}"
        );
        assert!(!text.contains("Step 3"), "{text}");
    }
}
