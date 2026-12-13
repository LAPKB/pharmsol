//! Shared vocabulary for categorical covariates.
//!
//! A categorical value in data is a validated [`Level`] label such as
//! `"male"`. A model declares the ordered [`LevelSet`] it understands, and
//! code `i` always means the `i`-th declared level. Codes therefore depend
//! only on the declaration, never on the data.
//!
//! The order of a [`LevelSet`] is an internal detail. There is no reference
//! level: models handle every level explicitly.
//!
//! ```rust
//! use pharmsol_dsl::{LevelSet, LevelSpec};
//!
//! let sex = LevelSet::new([
//!     LevelSpec::new("female")?.alias("F")?.alias("0")?,
//!     LevelSpec::new("male")?.alias("M")?.alias("1")?,
//! ])?;
//!
//! assert_eq!(sex.code_of("female"), Some(0));
//! assert_eq!(sex.code_of("M"), Some(1));
//! assert_eq!(sex.code_of("Male"), None);
//! assert_eq!(sex.suggest("Male").map(|level| level.as_str()), Some("male"));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::borrow::{Borrow, Cow};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::Arc;

use serde::{Deserialize, Serialize, Serializer};

use crate::name_match::{best_match, is_high_confidence_match};
use crate::CovariateInterpolation;

/// A validated categorical label.
///
/// A label is non-empty, has no leading or trailing whitespace and contains
/// no control characters, line or paragraph separators, or invisible format
/// characters such as a zero-width space or a bidi override. Equality is
/// exact and case-sensitive. Cloning is cheap because the text is shared.
///
/// `"NA"` and `"."` are valid labels here; only the Pmetrics writer rejects
/// them, because that format reads them as missing values.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Deserialize)]
#[serde(try_from = "String")]
pub struct Level(Arc<str>);

impl Level {
    /// Validate `label` and wrap it.
    pub fn new(label: impl AsRef<str>) -> Result<Self, LevelError> {
        let label = label.as_ref();
        validate_label(label)?;
        Ok(Self(Arc::from(label)))
    }

    /// The label text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn validate_label(label: &str) -> Result<(), LevelError> {
    if label.is_empty() {
        return Err(LevelError::Empty);
    }
    if label.chars().any(is_disallowed_char) {
        return Err(LevelError::ControlCharacter {
            label: label.to_string(),
        });
    }
    let starts_with_space = label.chars().next().is_some_and(char::is_whitespace);
    let ends_with_space = label.chars().next_back().is_some_and(char::is_whitespace);
    if starts_with_space || ends_with_space {
        return Err(LevelError::SurroundingWhitespace {
            label: label.to_string(),
        });
    }
    Ok(())
}

/// Characters that break a message across lines, or that are invisible and so
/// make two labels look identical: Cc controls, the line and paragraph
/// separators, and the zero-width, bidi and byte-order-mark format characters.
fn is_disallowed_char(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FEFF}'
        )
}

impl Serialize for Level {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl AsRef<str> for Level {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for Level {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl FromStr for Level {
    type Err = LevelError;

    fn from_str(label: &str) -> Result<Self, Self::Err> {
        Self::new(label)
    }
}

impl TryFrom<String> for Level {
    type Error = LevelError;

    fn try_from(label: String) -> Result<Self, Self::Error> {
        validate_label(&label)?;
        Ok(Self(Arc::from(label)))
    }
}

impl TryFrom<&str> for Level {
    type Error = LevelError;

    fn try_from(label: &str) -> Result<Self, Self::Error> {
        Self::new(label)
    }
}

impl From<Level> for String {
    fn from(level: Level) -> Self {
        level.as_str().to_string()
    }
}

impl PartialEq<str> for Level {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Level {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Level {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<Level> for str {
    fn eq(&self, other: &Level) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<Level> for &str {
    fn eq(&self, other: &Level) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<Level> for String {
    fn eq(&self, other: &Level) -> bool {
        self.as_str() == other.as_str()
    }
}

/// Why a label is not a valid [`Level`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LevelError {
    /// The label is the empty string.
    #[error("a categorical level must not be empty")]
    Empty,
    /// The label starts or ends with Unicode whitespace.
    #[error("categorical level {label:?} has leading or trailing whitespace")]
    SurroundingWhitespace {
        /// The rejected label.
        label: String,
    },
    /// The label contains a control character, a line or paragraph
    /// separator, or an invisible format character such as U+200B or a bidi
    /// override.
    #[error("categorical level {label:?} contains a control or invisible character")]
    ControlCharacter {
        /// The rejected label.
        label: String,
    },
}

/// One declared level: a canonical name plus the other spellings accepted in
/// data, such as `"F"` or `"0"` for `"female"`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LevelSpec {
    name: Level,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    aliases: Vec<Level>,
}

impl LevelSpec {
    /// Create a level with the canonical name `name` and no aliases.
    pub fn new(name: impl AsRef<str>) -> Result<Self, LevelError> {
        Ok(Self {
            name: Level::new(name)?,
            aliases: Vec::new(),
        })
    }

    /// Add a spelling that data may use for this level.
    ///
    /// Duplicate spellings are reported by [`LevelSet::new`], which sees
    /// every level at once.
    pub fn alias(mut self, alias: impl AsRef<str>) -> Result<Self, LevelError> {
        self.aliases.push(Level::new(alias)?);
        Ok(self)
    }

    /// The canonical name.
    pub fn name(&self) -> &Level {
        &self.name
    }

    /// The accepted aliases, in declaration order.
    pub fn aliases(&self) -> &[Level] {
        &self.aliases
    }

    /// The canonical name followed by the aliases.
    fn spellings(&self) -> impl Iterator<Item = &Level> {
        std::iter::once(&self.name).chain(self.aliases.iter())
    }
}

impl From<Level> for LevelSpec {
    fn from(name: Level) -> Self {
        Self {
            name,
            aliases: Vec::new(),
        }
    }
}

/// An ordered, duplicate-free set of declared levels.
///
/// Code `i` is the `i`-th level. The order is an internal detail: there is no
/// reference level, and models handle every level explicitly.
///
/// Every spelling (name or alias) appears once. Two spellings that differ
/// only in ASCII case are rejected when they belong to different levels, so
/// `"female" | "F" | "f"` is allowed but separate levels `"Male"` and
/// `"male"` are not.
///
/// Cloning is cheap because the levels are shared. The
/// [`fingerprint`](Self::fingerprint) is computed once, on construction.
///
/// Serde reads and writes the list of [`LevelSpec`]s, and deserialization
/// runs the same validation as [`LevelSet::new`].
#[derive(Clone, Deserialize)]
#[serde(try_from = "Vec<LevelSpec>")]
pub struct LevelSet(Arc<LevelSetInner>);

struct LevelSetInner {
    specs: Box<[LevelSpec]>,
    /// Every spelling with its code, sorted by spelling for binary search.
    lookup: Box<[(Level, u32)]>,
    fingerprint: u64,
}

impl LevelSet {
    /// Build a set from levels in code order.
    pub fn new(levels: impl IntoIterator<Item = LevelSpec>) -> Result<Self, LevelSetError> {
        let specs: Box<[LevelSpec]> = levels.into_iter().collect();
        if specs.is_empty() {
            return Err(LevelSetError::Empty);
        }

        let mut lookup = Vec::new();
        let mut exact: HashMap<&str, u32> = HashMap::new();
        let mut folded: HashMap<String, (u32, &Level)> = HashMap::new();
        for (index, spec) in specs.iter().enumerate() {
            // Billions of levels would exhaust memory long before this fails.
            let code = u32::try_from(index).expect("a level set holds fewer than 2^32 levels");
            for spelling in spec.spellings() {
                if exact.insert(spelling.as_str(), code).is_some() {
                    return Err(LevelSetError::Duplicate {
                        label: spelling.clone(),
                    });
                }
                match folded.entry(spelling.as_str().to_ascii_lowercase()) {
                    Entry::Occupied(entry) => {
                        let (other_code, other) = *entry.get();
                        if other_code != code {
                            return Err(LevelSetError::CaseCollision {
                                first: other.clone(),
                                second: spelling.clone(),
                            });
                        }
                    }
                    Entry::Vacant(entry) => {
                        entry.insert((code, spelling));
                    }
                }
                lookup.push((spelling.clone(), code));
            }
        }
        lookup.sort_unstable_by(|lhs, rhs| lhs.0.cmp(&rhs.0));

        let fingerprint = fingerprint_of(&specs);
        Ok(Self(Arc::new(LevelSetInner {
            specs,
            lookup: lookup.into_boxed_slice(),
            fingerprint,
        })))
    }

    /// Build a set of levels without aliases, in code order.
    pub fn from_names<S: AsRef<str>>(
        names: impl IntoIterator<Item = S>,
    ) -> Result<Self, LevelSetError> {
        let specs = names
            .into_iter()
            .map(|name| LevelSpec::new(name))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(specs)
    }

    /// Number of levels. Never zero.
    pub fn len(&self) -> usize {
        self.0.specs.len()
    }

    /// Always `false`: a level set holds at least one level.
    pub fn is_empty(&self) -> bool {
        self.0.specs.is_empty()
    }

    /// Canonical names in code order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &Level> {
        self.0.specs.iter().map(LevelSpec::name)
    }

    /// The declared levels, with their aliases, in code order.
    pub fn specs(&self) -> &[LevelSpec] {
        &self.0.specs
    }

    /// The code of a data label, matched exactly against names and aliases.
    pub fn code_of(&self, data_label: &str) -> Option<u32> {
        self.0
            .lookup
            .binary_search_by(|(spelling, _)| spelling.as_str().cmp(data_label))
            .ok()
            .map(|index| self.0.lookup[index].1)
    }

    /// The canonical name for `code`.
    pub fn level(&self, code: u32) -> Option<&Level> {
        let index = usize::try_from(code).ok()?;
        self.0.specs.get(index).map(LevelSpec::name)
    }

    /// The canonical name of the level closest to an unknown label, for "did
    /// you mean" hints.
    ///
    /// Matching ignores ASCII case and considers names and aliases, so an
    /// alias maps to its canonical name. Returns `None` when nothing is close
    /// or when two different levels are equally close. A one-character label
    /// or spelling only matches when it differs in case alone, so `"U"` does
    /// not suggest a level with the alias `"F"`.
    pub fn suggest(&self, unknown: &str) -> Option<&Level> {
        let spellings = (0u32..).zip(self.0.specs.iter()).flat_map(|(code, spec)| {
            spec.spellings()
                .map(move |spelling| (spelling.as_str(), code))
        });
        let code = best_match(unknown, spellings, is_close_label)?;
        self.level(code)
    }

    /// A deterministic 64-bit fingerprint of the order, the names and the
    /// aliases.
    ///
    /// Computed once on construction. Equal sets have equal fingerprints;
    /// different sets almost always differ, so use it as a cache key and
    /// confirm a hit with `==`.
    pub fn fingerprint(&self) -> u64 {
        self.0.fingerprint
    }

    /// Whether both handles share the same allocation. Implies `==`.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The shared "did you mean" rule, except that a single character carries too
/// little signal for a typo hint, so it must match up to case.
fn is_close_label(needle: &str, candidate: &str, distance: usize, prefix: usize) -> bool {
    let single_char = |text: &str| text.chars().nth(1).is_none();
    if single_char(needle) || single_char(candidate) {
        return distance == 0;
    }
    is_high_confidence_match(needle, candidate, distance, prefix)
}

impl PartialEq for LevelSet {
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other)
            || (self.0.fingerprint == other.0.fingerprint && self.0.specs == other.0.specs)
    }
}

impl Eq for LevelSet {}

impl Hash for LevelSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.fingerprint.hash(state);
    }
}

impl fmt::Debug for LevelSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LevelSet")
            .field("levels", &self.0.specs)
            .field("fingerprint", &format_args!("{:#018x}", self.0.fingerprint))
            .finish()
    }
}

impl Serialize for LevelSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.specs.iter())
    }
}

impl TryFrom<Vec<LevelSpec>> for LevelSet {
    type Error = LevelSetError;

    fn try_from(specs: Vec<LevelSpec>) -> Result<Self, Self::Error> {
        Self::new(specs)
    }
}

/// FNV-1a over a length-prefixed encoding, so the value is the same on every
/// platform and run, and `["ab", "c"]` cannot collide with `["a", "bc"]` by
/// construction.
fn fingerprint_of(specs: &[LevelSpec]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn write(state: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *state ^= u64::from(*byte);
            *state = state.wrapping_mul(PRIME);
        }
    }
    fn write_len(state: &mut u64, len: usize) {
        write(state, &(len as u64).to_le_bytes());
    }
    fn write_label(state: &mut u64, label: &Level) {
        write_len(state, label.as_str().len());
        write(state, label.as_str().as_bytes());
    }

    let mut state = OFFSET;
    write_len(&mut state, specs.len());
    for spec in specs {
        write_label(&mut state, spec.name());
        write_len(&mut state, spec.aliases().len());
        for alias in spec.aliases() {
            write_label(&mut state, alias);
        }
    }
    state
}

/// Why a list of levels is not a valid [`LevelSet`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LevelSetError {
    /// No levels were given.
    #[error("a categorical covariate needs at least one level")]
    Empty,
    /// A spelling appears twice: two names, two aliases, or an alias equal
    /// to any name, its own level's included.
    #[error("categorical level `{label}` is declared more than once")]
    Duplicate {
        /// The repeated spelling.
        label: Level,
    },
    /// Spellings of two different levels are equal after ASCII case folding.
    /// Case variants within one level are allowed.
    #[error(
        "categorical levels `{first}` and `{second}` differ only in letter case; \
         spellings of different levels must differ by more than case"
    )]
    CaseCollision {
        /// The spelling declared first.
        first: Level,
        /// The later spelling that collides with `first`.
        second: Level,
    },
    /// A name or alias is not a valid [`Level`].
    #[error(transparent)]
    InvalidLevel(#[from] LevelError),
}

/// What kind of values a declared covariate holds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CovariateKind {
    /// Numeric values, read with the given interpolation policy.
    Continuous {
        interpolation: Option<CovariateInterpolation>,
    },
    /// Labels from a declared level set. Always last observation carried
    /// forward.
    Categorical { levels: LevelSet },
}

/// The canonical spelling of a categorical label read from numeric-looking
/// text.
///
/// A label that matches the strict numeric grammar of [`is_numeric_label`]
/// and denotes an integer is written
/// as that integer, so `"1.0"`, `"01"`, `"+1"` and `"1e0"` all become `"1"`,
/// and `"-0"` becomes `"0"`. Every other label is returned unchanged,
/// including non-integers such as `"1.5"`, words such as `"inf"` or `"NaN"`,
/// and integers with more than 18 digits.
///
/// The conversion is exact: it works on the decimal digits, never through
/// `f64`.
pub fn canonical_label(label: &str) -> Cow<'_, str> {
    match canonical_integer(label) {
        Some(canonical) if canonical != label => Cow::Owned(canonical),
        _ => Cow::Borrowed(label),
    }
}

/// Whether `label` matches the strict numeric grammar
/// `[+-]digits[.digits][(e|E)[+-]digits]`, where `digits` is one or more ASCII
/// digits.
///
/// [`canonical_label`] rewrites only labels that match. The grammar never
/// matches `inf`, `nan`, `infinity`, `".5"`, `"1."` or surrounding
/// whitespace, so a label such as `"INF"` is never read as a number.
pub fn is_numeric_label(label: &str) -> bool {
    parse_numeric(label).is_some()
}

/// The parts of a label that matches the numeric grammar.
struct NumericParts<'a> {
    negative: bool,
    int_digits: &'a str,
    frac_digits: &'a str,
    /// Sign and digits of the exponent, if any.
    exponent: Option<(bool, &'a str)>,
}

/// Integers with more digits than this are left unchanged; this bounds the
/// output for inputs such as `"1e999999"`.
const MAX_CANONICAL_DIGITS: usize = 18;

fn parse_numeric(label: &str) -> Option<NumericParts<'_>> {
    let bytes = label.as_bytes();
    let mut pos = 0;

    let negative = match bytes.first() {
        Some(b'-') => {
            pos += 1;
            true
        }
        Some(b'+') => {
            pos += 1;
            false
        }
        _ => false,
    };

    let int_digits = take_digits(bytes, &mut pos)?;
    let frac_digits = if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        take_digits(bytes, &mut pos)?
    } else {
        ""
    };
    let exponent = if matches!(bytes.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        let exp_negative = match bytes.get(pos) {
            Some(b'-') => {
                pos += 1;
                true
            }
            Some(b'+') => {
                pos += 1;
                false
            }
            _ => false,
        };
        let digits = take_digits(bytes, &mut pos)?;
        Some((exp_negative, digits))
    } else {
        None
    };
    if pos != bytes.len() {
        return None;
    }
    Some(NumericParts {
        negative,
        int_digits,
        frac_digits,
        exponent,
    })
}

fn canonical_integer(label: &str) -> Option<String> {
    let NumericParts {
        negative,
        int_digits,
        frac_digits,
        exponent,
    } = parse_numeric(label)?;

    // value = significand * 10^scale, with significand = int_digits ++ frac_digits.
    let significand = format!("{int_digits}{frac_digits}");
    let significand = significand.trim_start_matches('0');
    if significand.is_empty() {
        return Some("0".to_string());
    }
    let trimmed = significand.trim_end_matches('0');
    let trailing_zeros = (significand.len() - trimmed.len()) as i64;

    // Exponents beyond this bound only ever give non-integers or integers far
    // longer than MAX_CANONICAL_DIGITS, so both cases leave the label alone.
    const EXPONENT_BOUND: i64 = 1_000_000;
    let exponent = match exponent {
        None => 0,
        Some((exp_negative, digits)) => {
            let digits = digits.trim_start_matches('0');
            if digits.len() > 7 {
                return None;
            }
            let magnitude = digits.parse::<i64>().unwrap_or(0);
            if magnitude > EXPONENT_BOUND {
                return None;
            }
            if exp_negative {
                -magnitude
            } else {
                magnitude
            }
        }
    };
    let scale = exponent - frac_digits.len() as i64;

    // Integer iff the trailing zeros absorb a negative scale.
    let zeros_to_append = scale + trailing_zeros;
    if zeros_to_append < 0 {
        return None;
    }
    let total_digits = trimmed.len() as i64 + zeros_to_append;
    if total_digits > MAX_CANONICAL_DIGITS as i64 {
        return None;
    }

    let mut canonical = String::with_capacity(total_digits as usize + 1);
    if negative {
        canonical.push('-');
    }
    canonical.push_str(trimmed);
    canonical.extend(std::iter::repeat_n('0', zeros_to_append as usize));
    Some(canonical)
}

/// Consume one or more ASCII digits starting at `pos`.
fn take_digits<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let start = *pos;
    while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
        *pos += 1;
    }
    if *pos == start {
        return None;
    }
    // Only ASCII digits were consumed, so the slice is valid UTF-8.
    std::str::from_utf8(&bytes[start..*pos]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    // Level sets are shared across rayon workers.
    const _: fn() = || {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Level>();
        assert_send_sync::<LevelSpec>();
        assert_send_sync::<LevelSet>();
        assert_send_sync::<CovariateKind>();
    };

    fn sex() -> LevelSet {
        LevelSet::new([
            LevelSpec::new("female")
                .and_then(|s| s.alias("F"))
                .and_then(|s| s.alias("f"))
                .and_then(|s| s.alias("0"))
                .unwrap(),
            LevelSpec::new("male")
                .and_then(|s| s.alias("M"))
                .and_then(|s| s.alias("1"))
                .unwrap(),
        ])
        .unwrap()
    }

    fn level(label: &str) -> Level {
        Level::new(label).unwrap()
    }

    #[test]
    fn level_accepts_ordinary_labels() {
        for label in [
            "male",
            "F",
            "0",
            "NA",
            ".",
            "two words",
            "INF",
            "é",
            "a-b_c",
        ] {
            assert_eq!(Level::new(label).unwrap().as_str(), label);
        }
    }

    #[test]
    fn level_rejects_empty_whitespace_and_control_characters() {
        assert_eq!(Level::new(""), Err(LevelError::Empty));
        for label in [" male", "male ", "\u{a0}male", "male\u{3000}"] {
            assert!(
                matches!(
                    Level::new(label),
                    Err(LevelError::SurroundingWhitespace { .. })
                ),
                "{label:?}"
            );
        }
        for label in ["ma\nle", "ma\tle", "\u{7f}", "a\u{0}b", "\tmale"] {
            assert!(
                matches!(Level::new(label), Err(LevelError::ControlCharacter { .. })),
                "{label:?}"
            );
        }
        assert!(Level::new(" ").is_err());
    }

    #[test]
    fn level_rejects_invisible_and_line_breaking_characters() {
        for label in [
            "male\u{200B}",
            "ma\u{200B}le",
            "\u{FEFF}male",
            "ma\u{200D}le",
            "a\u{202E}b",
            "a\u{2066}b",
            "a\u{2069}b",
            "a\u{2060}b",
            "a\u{00AD}b",
            "a\u{2028}b",
            "a\u{2029}b",
            "male\u{2028}",
        ] {
            assert!(
                matches!(Level::new(label), Err(LevelError::ControlCharacter { .. })),
                "{label:?}"
            );
        }
        assert_eq!(
            LevelError::ControlCharacter {
                label: "a\u{2028}b".to_string()
            }
            .to_string(),
            "categorical level \"a\\u{2028}b\" contains a control or invisible character"
        );
    }

    #[test]
    fn level_conversions_validate() {
        assert_eq!(Level::try_from("male").unwrap(), "male");
        assert_eq!(Level::try_from(String::from("male")).unwrap(), "male");
        assert_eq!("male".parse::<Level>().unwrap(), "male");
        assert!(Level::try_from(String::from(" male")).is_err());
        assert!("".parse::<Level>().is_err());
        assert_eq!(String::from(level("male")), "male");
    }

    #[test]
    fn level_compares_with_strings_in_both_directions() {
        let male = level("male");
        let owned = String::from("male");
        assert!(male == *"male");
        assert!(male == "male");
        assert!(male == owned);
        assert!(*"male" == male);
        assert!("male" == male);
        assert!(owned == male);
        assert!(male != "Male");
        assert!("Male" != male);
        assert_ne!(male, level("Male"));
    }

    #[test]
    fn level_display_borrow_and_order() {
        let male = level("male");
        assert_eq!(male.to_string(), "male");
        assert_eq!(format!("{male:>6}|{male:<6}|"), "  male|male  |");
        assert_eq!(male.as_ref() as &str, "male");

        let mut map = HashMap::new();
        map.insert(level("male"), 1);
        assert_eq!(map.get("male"), Some(&1));
        assert_eq!(map.get("female"), None);

        let mut levels = vec![level("b"), level("a"), level("B")];
        levels.sort();
        assert_eq!(levels, ["B", "a", "b"]);
    }

    #[test]
    fn level_spec_records_name_and_aliases() {
        let spec = LevelSpec::new("female")
            .unwrap()
            .alias("F")
            .unwrap()
            .alias("0")
            .unwrap();
        assert_eq!(spec.name(), "female");
        assert_eq!(spec.aliases(), ["F", "0"]);
        assert!(matches!(
            LevelSpec::new(" female"),
            Err(LevelError::SurroundingWhitespace { .. })
        ));
        assert_eq!(
            LevelSpec::new("female").unwrap().alias(""),
            Err(LevelError::Empty)
        );
        assert_eq!(
            LevelSpec::from(level("male")),
            LevelSpec::new("male").unwrap()
        );
    }

    #[test]
    fn level_set_codes_follow_declaration_order() {
        let set = sex();
        assert_eq!(set.len(), 2);
        assert!(!set.is_empty());
        assert_eq!(set.names().len(), 2);
        assert_eq!(set.names().collect::<Vec<_>>(), ["female", "male"]);
        assert_eq!(set.level(0).unwrap(), "female");
        assert_eq!(set.level(1).unwrap(), "male");
        assert_eq!(set.level(2), None);
        assert_eq!(set.level(u32::MAX), None);
        assert_eq!(set.specs()[0].aliases(), ["F", "f", "0"]);
    }

    #[test]
    fn code_of_matches_names_and_aliases_exactly() {
        let set = sex();
        for (label, code) in [
            ("female", 0),
            ("F", 0),
            ("f", 0),
            ("0", 0),
            ("male", 1),
            ("M", 1),
            ("1", 1),
        ] {
            assert_eq!(set.code_of(label), Some(code), "{label}");
        }
        for label in ["Male", "m", "MALE", "2", "", " male", "0.0", "fe"] {
            assert_eq!(set.code_of(label), None, "{label}");
        }
    }

    #[test]
    fn from_names_builds_alias_free_sets() {
        let set = LevelSet::from_names(["oral", "INF", "iv"]).unwrap();
        assert_eq!(set.names().collect::<Vec<_>>(), ["oral", "INF", "iv"]);
        assert_eq!(set.code_of("INF"), Some(1));
        assert!(set.specs().iter().all(|spec| spec.aliases().is_empty()));
        assert_eq!(
            set,
            LevelSet::new([
                LevelSpec::new("oral").unwrap(),
                LevelSpec::new("INF").unwrap(),
                LevelSpec::new("iv").unwrap(),
            ])
            .unwrap()
        );

        let names = vec![String::from("a"), String::from("b")];
        assert_eq!(LevelSet::from_names(&names).unwrap().len(), 2);
    }

    #[test]
    fn from_names_reports_invalid_labels() {
        assert_eq!(
            LevelSet::from_names(["a", ""]),
            Err(LevelSetError::InvalidLevel(LevelError::Empty))
        );
        assert!(matches!(
            LevelSet::from_names(["a", "b\n"]),
            Err(LevelSetError::InvalidLevel(
                LevelError::ControlCharacter { .. }
            ))
        ));
    }

    #[test]
    fn empty_level_set_is_rejected() {
        assert_eq!(LevelSet::new([]), Err(LevelSetError::Empty));
        assert_eq!(
            LevelSet::from_names(Vec::<&str>::new()),
            Err(LevelSetError::Empty)
        );
    }

    #[test]
    fn single_level_is_allowed() {
        let set = LevelSet::from_names(["only"]).unwrap();
        assert_eq!(set.len(), 1);
        assert_eq!(set.code_of("only"), Some(0));
    }

    #[test]
    fn duplicate_spellings_are_rejected() {
        let duplicate = |label: &str| {
            Err::<LevelSet, _>(LevelSetError::Duplicate {
                label: level(label),
            })
        };

        // Same name twice.
        assert_eq!(LevelSet::from_names(["a", "b", "a"]), duplicate("a"));
        // Alias equal to its own name.
        assert_eq!(
            LevelSet::new([LevelSpec::new("a").unwrap().alias("a").unwrap()]),
            duplicate("a")
        );
        // Same alias twice on one level.
        assert_eq!(
            LevelSet::new([LevelSpec::new("a")
                .unwrap()
                .alias("x")
                .unwrap()
                .alias("x")
                .unwrap()]),
            duplicate("x")
        );
        // Alias equal to another level's name.
        assert_eq!(
            LevelSet::new([
                LevelSpec::new("a").unwrap().alias("b").unwrap(),
                LevelSpec::new("b").unwrap(),
            ]),
            duplicate("b")
        );
        // Same alias on two levels.
        assert_eq!(
            LevelSet::new([
                LevelSpec::new("a").unwrap().alias("x").unwrap(),
                LevelSpec::new("b").unwrap().alias("x").unwrap(),
            ]),
            duplicate("x")
        );
    }

    #[test]
    fn case_variants_are_allowed_within_one_level() {
        let set = LevelSet::new([
            LevelSpec::new("female")
                .unwrap()
                .alias("F")
                .unwrap()
                .alias("f")
                .unwrap()
                .alias("Female")
                .unwrap()
                .alias("FEMALE")
                .unwrap(),
            LevelSpec::new("male").unwrap(),
        ])
        .unwrap();
        assert_eq!(set.code_of("FEMALE"), Some(0));
        assert_eq!(set.code_of("MALE"), None);
    }

    #[test]
    fn case_collisions_across_levels_are_rejected() {
        assert_eq!(
            LevelSet::from_names(["Male", "male"]),
            Err(LevelSetError::CaseCollision {
                first: level("Male"),
                second: level("male"),
            })
        );
        // Alias of one level against the name of another.
        assert_eq!(
            LevelSet::new([
                LevelSpec::new("female").unwrap().alias("M").unwrap(),
                LevelSpec::new("m").unwrap(),
            ]),
            Err(LevelSetError::CaseCollision {
                first: level("M"),
                second: level("m"),
            })
        );
        // Two aliases on different levels.
        assert!(matches!(
            LevelSet::new([
                LevelSpec::new("a").unwrap().alias("xY").unwrap(),
                LevelSpec::new("b").unwrap().alias("Xy").unwrap(),
            ]),
            Err(LevelSetError::CaseCollision { .. })
        ));
    }

    #[test]
    fn case_folding_is_ascii_only() {
        // Non-ASCII letters are not folded, so these are distinct levels.
        let set = LevelSet::from_names(["é", "É"]).unwrap();
        assert_eq!(set.code_of("é"), Some(0));
        assert_eq!(set.code_of("É"), Some(1));
    }

    #[test]
    fn suggest_finds_close_levels() {
        let set = LevelSet::from_names(["female", "male", "unknown"]).unwrap();
        assert_eq!(set.suggest("femal").unwrap(), "female");
        assert_eq!(set.suggest("mael").unwrap(), "male");
        assert_eq!(set.suggest("unknwn").unwrap(), "unknown");
        assert_eq!(set.suggest("Male").unwrap(), "male");
        assert_eq!(set.suggest("FEMALE").unwrap(), "female");
        assert_eq!(set.suggest("weight"), None);
        assert_eq!(set.suggest(""), None);
    }

    #[test]
    fn suggest_maps_aliases_to_canonical_names() {
        let set = sex();
        assert_eq!(set.suggest("M").unwrap(), "male");
        assert_eq!(set.suggest("m").unwrap(), "male");
        assert_eq!(set.suggest("f").unwrap(), "female");
        assert_eq!(set.suggest("0").unwrap(), "female");
    }

    #[test]
    fn suggest_refuses_ties_between_levels() {
        let set = LevelSet::from_names(["ab", "ac"]).unwrap();
        assert_eq!(set.suggest("ad"), None);
    }

    #[test]
    fn suggest_needs_a_case_match_for_single_characters() {
        // One edit away, but a single character is no evidence of a typo.
        assert_eq!(sex().suggest("2"), None);
        assert_eq!(sex().suggest("7"), None);

        let route = LevelSet::new([
            LevelSpec::new("oral").unwrap().alias("O").unwrap(),
            LevelSpec::new("iv").unwrap(),
        ])
        .unwrap();
        assert_eq!(route.suggest("2"), None);
        assert_eq!(route.suggest("X"), None);
        assert_eq!(route.suggest("o").unwrap(), "oral");

        let sex = LevelSet::new([
            LevelSpec::new("female").unwrap().alias("F").unwrap(),
            LevelSpec::new("male").unwrap(),
        ])
        .unwrap();
        assert_eq!(sex.suggest("U"), None);
        assert_eq!(sex.suggest("f").unwrap(), "female");
        // A two-character label still gets ordinary typo hints.
        assert_eq!(
            LevelSet::from_names(["iv"]).unwrap().suggest("vi").unwrap(),
            "iv"
        );
    }

    #[test]
    fn fingerprint_is_deterministic() {
        let set = sex();
        assert_eq!(set.fingerprint(), sex().fingerprint());
        assert_eq!(set.fingerprint(), set.clone().fingerprint());
    }

    #[test]
    fn fingerprint_is_pinned() {
        // The fingerprint keys caches; changing the encoding must be deliberate.
        assert_eq!(sex().fingerprint(), 0x66a2_47eb_40a8_1100);
        assert_eq!(
            LevelSet::from_names(["a"]).unwrap().fingerprint(),
            0x09b8_d0ba_d014_bcac
        );
    }

    #[test]
    fn fingerprint_covers_order_names_and_aliases() {
        let base = sex().fingerprint();
        let reordered = LevelSet::new(sex().specs().iter().rev().cloned()).unwrap();
        assert_ne!(base, reordered.fingerprint());

        let renamed = LevelSet::new([
            LevelSpec::new("female")
                .unwrap()
                .alias("F")
                .unwrap()
                .alias("f")
                .unwrap()
                .alias("0")
                .unwrap(),
            LevelSpec::new("man")
                .unwrap()
                .alias("M")
                .unwrap()
                .alias("1")
                .unwrap(),
        ])
        .unwrap();
        assert_ne!(base, renamed.fingerprint());

        let fewer_aliases = LevelSet::new([
            LevelSpec::new("female").unwrap().alias("F").unwrap(),
            LevelSpec::new("male")
                .unwrap()
                .alias("M")
                .unwrap()
                .alias("1")
                .unwrap(),
        ])
        .unwrap();
        assert_ne!(base, fewer_aliases.fingerprint());

        let no_aliases = LevelSet::from_names(["female", "male"]).unwrap();
        assert_ne!(base, no_aliases.fingerprint());

        // An alias moved from one level to the other.
        let a = LevelSet::new([
            LevelSpec::new("a").unwrap().alias("x").unwrap(),
            LevelSpec::new("b").unwrap(),
        ])
        .unwrap();
        let b = LevelSet::new([
            LevelSpec::new("a").unwrap(),
            LevelSpec::new("b").unwrap().alias("x").unwrap(),
        ])
        .unwrap();
        assert_ne!(a.fingerprint(), b.fingerprint());

        // Alias order counts too.
        let xy = LevelSet::new([LevelSpec::new("a")
            .unwrap()
            .alias("x")
            .unwrap()
            .alias("y")
            .unwrap()])
        .unwrap();
        let yx = LevelSet::new([LevelSpec::new("a")
            .unwrap()
            .alias("y")
            .unwrap()
            .alias("x")
            .unwrap()])
        .unwrap();
        assert_ne!(xy.fingerprint(), yx.fingerprint());
    }

    #[test]
    fn fingerprint_separates_label_boundaries() {
        let ab_c = LevelSet::from_names(["ab", "c"]).unwrap();
        let a_bc = LevelSet::from_names(["a", "bc"]).unwrap();
        assert_ne!(ab_c.fingerprint(), a_bc.fingerprint());

        // A name versus the same text split into name and alias.
        let one = LevelSet::from_names(["a", "b"]).unwrap();
        let two = LevelSet::new([LevelSpec::new("a").unwrap().alias("b").unwrap()]).unwrap();
        assert_ne!(one.fingerprint(), two.fingerprint());
    }

    #[test]
    fn equality_and_hash_agree() {
        let a = sex();
        let b = sex();
        assert!(!a.ptr_eq(&b));
        assert_eq!(a, b);
        assert!(a.clone().ptr_eq(&a));

        let other = LevelSet::from_names(["female", "male"]).unwrap();
        assert_ne!(a, other);

        let set: HashSet<LevelSet> = [a.clone(), b, other.clone()].into_iter().collect();
        assert_eq!(set.len(), 2);
        assert!(set.contains(&a));
        assert!(set.contains(&other));
    }

    #[test]
    fn debug_lists_levels() {
        let debug = format!("{:?}", LevelSet::from_names(["a", "b"]).unwrap());
        assert!(debug.starts_with("LevelSet"), "{debug}");
        assert!(
            debug.contains("\"a\"") && debug.contains("\"b\""),
            "{debug}"
        );
        assert!(debug.contains("fingerprint: 0x"), "{debug}");
    }

    #[test]
    fn level_serde_validates() {
        let male = level("male");
        assert_eq!(serde_json::to_string(&male).unwrap(), "\"male\"");
        assert_eq!(serde_json::from_str::<Level>("\"male\"").unwrap(), male);
        for json in ["\"\"", "\" male\"", "\"a\\nb\"", "1", "null"] {
            assert!(serde_json::from_str::<Level>(json).is_err(), "{json}");
        }
    }

    #[test]
    fn level_spec_serde_shape() {
        let spec = LevelSpec::new("female").unwrap().alias("F").unwrap();
        let json = serde_json::to_string(&spec).unwrap();
        assert_eq!(json, r#"{"name":"female","aliases":["F"]}"#);
        assert_eq!(serde_json::from_str::<LevelSpec>(&json).unwrap(), spec);

        let bare = LevelSpec::new("male").unwrap();
        assert_eq!(serde_json::to_string(&bare).unwrap(), r#"{"name":"male"}"#);
        assert_eq!(
            serde_json::from_str::<LevelSpec>(r#"{"name":"male"}"#).unwrap(),
            bare
        );

        for json in [
            r#"{"name":""}"#,
            r#"{"name":"male","aliases":[" M"]}"#,
            r#"{"aliases":["M"]}"#,
            r#"{"name":"male","code":1}"#,
        ] {
            assert!(serde_json::from_str::<LevelSpec>(json).is_err(), "{json}");
        }
    }

    #[test]
    fn level_set_serde_round_trips() {
        let set = sex();
        let json = serde_json::to_string(&set).unwrap();
        assert_eq!(
            json,
            r#"[{"name":"female","aliases":["F","f","0"]},{"name":"male","aliases":["M","1"]}]"#
        );
        let back: LevelSet = serde_json::from_str(&json).unwrap();
        assert_eq!(back, set);
        assert_eq!(back.fingerprint(), set.fingerprint());
        assert_eq!(back.code_of("M"), Some(1));
    }

    #[test]
    fn level_set_serde_validates() {
        for json in [
            "[]",
            r#"[{"name":"a"},{"name":"a"}]"#,
            r#"[{"name":"Male"},{"name":"male"}]"#,
            r#"[{"name":"a","aliases":["b"]},{"name":"b"}]"#,
            r#"[{"name":"a "}]"#,
        ] {
            assert!(serde_json::from_str::<LevelSet>(json).is_err(), "{json}");
        }
        let error = serde_json::from_str::<LevelSet>(r#"[{"name":"Male"},{"name":"male"}]"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("differ only in letter case"), "{error}");
    }

    #[test]
    fn errors_render_readably() {
        assert_eq!(
            LevelSetError::Duplicate { label: level("a") }.to_string(),
            "categorical level `a` is declared more than once"
        );
        assert_eq!(
            LevelSetError::CaseCollision {
                first: level("Male"),
                second: level("male"),
            }
            .to_string(),
            "categorical levels `Male` and `male` differ only in letter case; \
             spellings of different levels must differ by more than case"
        );
        assert_eq!(
            LevelError::SurroundingWhitespace {
                label: " a".to_string()
            }
            .to_string(),
            "categorical level \" a\" has leading or trailing whitespace"
        );
        // Non-ASCII whitespace is escaped so the offending character shows.
        assert_eq!(
            LevelError::SurroundingWhitespace {
                label: "a\u{a0}".to_string()
            }
            .to_string(),
            "categorical level \"a\\u{a0}\" has leading or trailing whitespace"
        );
        // Control characters are escaped so the message stays on one line.
        assert_eq!(
            LevelError::ControlCharacter {
                label: "a\nb".to_string()
            }
            .to_string(),
            "categorical level \"a\\nb\" contains a control or invisible character"
        );
        assert_eq!(
            LevelSetError::from(LevelError::Empty).to_string(),
            LevelError::Empty.to_string()
        );
    }

    #[test]
    fn covariate_kind_holds_interpolation_or_levels() {
        let continuous = CovariateKind::Continuous {
            interpolation: Some(CovariateInterpolation::Linear),
        };
        let categorical = CovariateKind::Categorical { levels: sex() };
        assert_ne!(continuous, categorical);
        assert_eq!(
            categorical.clone(),
            CovariateKind::Categorical { levels: sex() }
        );
        match categorical {
            CovariateKind::Categorical { levels } => assert_eq!(levels.len(), 2),
            CovariateKind::Continuous { .. } => panic!("expected a categorical kind"),
        }
    }

    #[test]
    fn canonical_label_normalizes_integers() {
        for (input, expected) in [
            ("1", "1"),
            ("1.0", "1"),
            ("1.000", "1"),
            ("01", "1"),
            ("001.00", "1"),
            ("+1", "1"),
            ("1e0", "1"),
            ("1E0", "1"),
            ("1e+0", "1"),
            ("10e-1", "1"),
            ("0.1e1", "1"),
            ("1e2", "100"),
            ("1.5e1", "15"),
            ("2.50e1", "25"),
            ("-1", "-1"),
            ("-1.0", "-1"),
            ("-01", "-1"),
            ("0", "0"),
            ("00", "0"),
            ("0.0", "0"),
            ("-0", "0"),
            ("+0.000", "0"),
            ("0e99999999999999999999", "0"),
            ("10", "10"),
            ("100", "100"),
            ("120e-1", "12"),
            ("999999999999999999", "999999999999999999"),
            ("1e17", "100000000000000000"),
        ] {
            assert_eq!(canonical_label(input), expected, "{input}");
        }
    }

    #[test]
    fn canonical_label_leaves_other_labels_unchanged() {
        for input in [
            "male",
            "F",
            "1.5",
            "0.5",
            "-1.25",
            "1e-1",
            "15e-1",
            "1.",
            ".5",
            "-",
            "+",
            "e1",
            "1e",
            "1e+",
            "1.e1",
            "1 ",
            " 1",
            "1_000",
            "1,0",
            "0x10",
            "inf",
            "INF",
            "-inf",
            "infinity",
            "Infinity",
            "nan",
            "NaN",
            "NA",
            ".",
            "",
            "1e2.5",
            "1..0",
            "--1",
            "+-1",
            "１",
            // More than MAX_CANONICAL_DIGITS digits, or huge exponents.
            "1000000000000000000",
            "1e18",
            "1e999999",
            "1e99999999999999999999",
            "1.0e-99999999999999999999",
        ] {
            assert_eq!(canonical_label(input), input, "{input:?}");
        }
    }

    #[test]
    fn is_numeric_label_matches_the_strict_grammar() {
        for label in [
            "1", "-1", "+1", "01", "1.5", "1e5", "1E5", "1e-5", "1.0E+2", "1e999999",
        ] {
            assert!(is_numeric_label(label), "{label:?}");
        }
        for label in [
            "", "inf", "NaN", "infinity", ".5", "1.", "1e", " 1", "1 ", "0x10", "1_000", "--1",
        ] {
            assert!(!is_numeric_label(label), "{label:?}");
        }
    }

    #[test]
    fn canonical_label_only_rewrites_numeric_labels() {
        for label in ["1.0", "01", "1E0", "1.5", "male", ".5", "1e999999"] {
            if canonical_label(label) != label {
                assert!(is_numeric_label(label), "{label:?}");
            }
        }
    }

    #[test]
    fn canonical_label_borrows_when_unchanged() {
        assert!(matches!(canonical_label("1"), Cow::Borrowed("1")));
        assert!(matches!(canonical_label("male"), Cow::Borrowed("male")));
        assert!(matches!(canonical_label("1.0"), Cow::Owned(_)));
    }

    #[test]
    fn canonical_label_agrees_with_f64_display_for_integers() {
        for value in [0.0, 1.0, -1.0, 2.0, 10.0, 123456.0, -987654321.0] {
            let display = format!("{value}");
            assert_eq!(canonical_label(&display), display);
            assert_eq!(canonical_label(&format!("{value:.1}")), display);
            assert_eq!(canonical_label(&format!("{value:e}")), display);
        }
    }
}
