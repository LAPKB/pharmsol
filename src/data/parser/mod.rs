//! File-based parsers and parser-facing row utilities.
//!
//! Use this module when your source data starts as files or parser-shaped rows.
//! Choose [`read_pmetrics`], [`read_monolix`] or [`read_nonmem`] for a data
//! file. Use [`DataRow`] and [`build_data`] for custom column mappings.
//!
//! The Monolix and NONMEM readers import **headered event tables**. Apply
//! project or control-file column assignments, exclusions and transformations
//! before importing. The readers do not interpret model code.
//!
//! ## Shared Monolix and NONMEM conventions
//!
//! - Use a single case-insensitive header row and numeric times. Commas, tabs,
//!   semicolons and runs of spaces are supported. Use `.` or `NA` for missing
//!   values. Empty cells also work with commas, tabs and semicolons.
//!   Convert dates to elapsed time and expand steady-state regimens first.
//! - `EVID` selects observation (0), dose (1), covariates only (2), reset (3)
//!   or reset with dose (4). In Monolix, 3 and 4 can both include a dose.
//!   Resets start a new pharmsol occasion. `ADDL` repeats a dose every `II`.
//! - Ignored observations retain covariates. An explicit `EVID=0` with a
//!   missing value and no exclusion flag creates a prediction-only time point.
//!   `-99` is a real measurement. `CENS=1` or `-1` uses the measured field as
//!   the lower or upper quantification limit. Two-sided intervals are unsupported.
//! - Other columns are numeric covariates. Remove unused columns and encode
//!   categories as numbers. Names are lowercased. Interpolation is linear
//!   unless the name ends in `!` for carry-forward.
//!
//! Check route and output labels against your model. At identical times
//! pharmsol evaluates observations before doses. The readers reject conflicting
//! event orders within an occasion, including doses expanded from `ADDL`.
//!
//! - Monolix gives doses priority, so a dose and observation cannot share
//!   a time, even on separate rows. Interleaved subject IDs are allowed.
//! - NONMEM uses record order. At a shared time, all observations must precede
//!   all doses. Each subject must have a unique ID in one contiguous block.

mod event_table;
pub mod pmetrics;

pub use event_table::{read_monolix, read_nonmem};
pub use pmetrics::*;
