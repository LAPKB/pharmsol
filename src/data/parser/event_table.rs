//! Headered Monolix and NONMEM tables share the same event assembly path.

use super::{
    pmetrics::{build_data_checked, normalize_numeric_label},
    DataError, DataRow,
};
use crate::data::{Censor, Data, Event};
use csv::{ReaderBuilder, StringRecord, Trim};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Read a NONMEM event table with an optional `#` before the header.
///
/// Supply `ID`, `TIME` and at least one of `AMT` and `DV`. Apply `$INPUT`
/// mappings and `$DATA` filters first. Control streams, compartment switching
/// and model-defined rates are unsupported.
///
/// Each individual needs a unique `ID` in one contiguous block. At a shared
/// time, only observations recorded before the dose can be imported.
///
/// `CMT` labels the dose input or observation output. A supplied `DVID`
/// takes precedence on observations. Absent or zero compartments use label
/// `"1"`. Without `EVID`, nonzero `AMT` indicates a dose. A positive `RATE`
/// sets the duration to `AMT / RATE`. `MDV=1` excludes the measured value.
///
/// See the [parser module](super) for shared conventions.
///
/// ```no_run
/// use pharmsol::prelude::data::read_nonmem;
/// let data = read_nonmem("study.csv")?;
/// # Ok::<(), pharmsol::data::parser::DataError>(())
/// ```
pub fn read_nonmem(path: impl AsRef<Path>) -> Result<Data, DataError> {
    Data::from_nonmem_csv_bytes(&std::fs::read(path).map_err(csv_error)?)
}

/// Read a Monolix data table after applying project column tags and filters.
///
/// Supply `ID`, `TIME` and at least one of `AMT` (`AMOUNT`) and `Y` (`DV`,
/// `OBS`, `OBSERVATION`, `CONC`). `ADM` (`ADMID`) labels the input and `YTYPE`
/// (`OBSID`, `DVID`) labels the output. Both default to `"1"`.
///
/// Monolix doses before observing at a shared time. The reader rejects such
/// pairs, including a dose and a measurement on one row without `EVID`.
///
/// Use `TINF` (`DUR`, `DURATION`) or `RATE` for infusions. Nonpositive
/// values indicate a bolus. `MDV=1` or `2` ignores the observation while
/// keeping doses and covariates.
///
/// For a single `OCC` column, order each subject's rows by time within
/// each occasion. A change of `OCC` resets the state only when times overlap
/// or the row explicitly requests a reset. The original codes are available
/// as the carry-forward covariate `occ`.
///
/// See the [parser module](super) for shared conventions and event ordering.
///
/// ```no_run
/// use pharmsol::prelude::data::read_monolix;
/// let data = read_monolix("study.txt")?;
/// # Ok::<(), pharmsol::data::parser::DataError>(())
/// ```
pub fn read_monolix(path: impl AsRef<Path>) -> Result<Data, DataError> {
    Data::from_monolix_csv_bytes(&std::fs::read(path).map_err(csv_error)?)
}

impl Data {
    /// Read a table from memory using the conventions of [`read_nonmem`].
    pub fn from_nonmem_csv_bytes(bytes: &[u8]) -> Result<Self, DataError> {
        read_table(bytes, Format::Nonmem)
    }

    /// Read a table from memory using the conventions of [`read_monolix`].
    pub fn from_monolix_csv_bytes(bytes: &[u8]) -> Result<Self, DataError> {
        read_table(bytes, Format::Monolix)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Nonmem,
    Monolix,
}

fn csv_error(error: impl std::fmt::Display) -> DataError {
    DataError::CSVError(error.to_string())
}

fn read_table(bytes: &[u8], format: Format) -> Result<Data, DataError> {
    let text = std::str::from_utf8(bytes).map_err(csv_error)?;
    let text = text.trim_start_matches('\u{feff}').trim_start();
    let text = text.strip_prefix('#').unwrap_or(text).trim_start();
    let header = text.lines().next().unwrap_or_default();
    let delimiter = b",\t;"
        .iter()
        .copied()
        .find(|byte| header.as_bytes().contains(byte))
        .unwrap_or(b' ');
    let mut reader = ReaderBuilder::new()
        .delimiter(delimiter)
        .trim(Trim::All)
        .comment((format == Format::Nonmem).then_some(b'#'))
        .has_headers(false)
        .flexible(delimiter == b' ')
        .from_reader(text.as_bytes());
    // Repeated spaces separate fields. In delimited files empty cells matter.
    let mut records = reader.records().map(|record| -> Result<_, DataError> {
        let record = record.map_err(csv_error)?;
        Ok(if delimiter == b' ' {
            record.iter().filter(|s| !s.is_empty()).collect()
        } else {
            record
        })
    });
    let header = records.next().transpose()?.unwrap_or_default();
    let columns = Columns::new(&header, format)?;
    let mut rows = Vec::new();
    let mut last_occasion = HashMap::new();
    for (index, record) in records.enumerate() {
        let record = record?;
        if record.len() != header.len() {
            return Err(csv_error(format!("wrong field count on row {}", index + 2)));
        }
        let source = Record {
            columns: &columns,
            values: &record,
            format,
        };
        source
            .append(&mut rows, &mut last_occasion)
            .map_err(|why| DataError::InvalidDataRow(format!("row {}: {why}", index + 2)))?;
    }
    if format == Format::Nonmem {
        // NONMEM starts a new individual at each change of ID. Grouping by ID
        // would otherwise combine distinct individuals and their dose histories.
        let mut ids = HashSet::new();
        for block in rows.chunk_by(|a, b| a.id == b.id) {
            let id = block[0].id();
            if !ids.insert(id) {
                return Err(DataError::InvalidDataRow(format!(
                    "NONMEM ID `{id}` starts another block. Assign each individual a unique ID before import"
                )));
            }
        }
    }
    build_data_checked(rows, |id, occasion, events| {
        check_event_order(format, id, occasion, events)
    })
}

fn check_event_order(
    format: Format,
    id: &str,
    occasion: usize,
    events: &[Event],
) -> Result<(), DataError> {
    // At a shared time Monolix always doses first. NONMEM follows record
    // order, so only an observation followed by a dose can be represented.
    let mut last_was_dose = HashMap::new();
    for event in events {
        let time = event.time();
        let is_dose = !matches!(event, Event::Observation(_));
        let Some(was_dose) = last_was_dose.insert(time.to_bits(), is_dose) else {
            continue;
        };
        if was_dose == is_dose || (format == Format::Nonmem && is_dose) {
            continue;
        }
        return Err(DataError::InvalidDataRow(format!(
            "cannot import a post-dose observation for subject `{id}` in occasion {occasion} at time {time}. At equal times pharmsol evaluates observations before doses"
        )));
    }
    Ok(())
}

struct Columns {
    fields: HashMap<String, usize>,
    covariates: Vec<(usize, String)>,
}

impl Columns {
    fn new(headers: &StringRecord, format: Format) -> Result<Self, DataError> {
        if headers
            .get(0)
            .is_some_and(|s| s.starts_with(['$', '<', '[']))
            || !["ID", "TIME"]
                .iter()
                .all(|key| headers.iter().any(|h| h.eq_ignore_ascii_case(key)))
        {
            return Err(csv_error(
                "expected a data table with ID and TIME headers. Control and project files are unsupported",
            ));
        }
        let mut fields = HashMap::new();
        let mut covariates = Vec::new();
        let mut names = HashSet::new();
        for (i, header) in headers.iter().enumerate() {
            let base = header.strip_suffix('!').unwrap_or(header);
            if base.is_empty() || base.contains('!') || !names.insert(base.to_lowercase()) {
                return Err(csv_error(format!("invalid or duplicate header `{header}`")));
            }
            let name = base.to_ascii_uppercase();
            let field = match (format, name.as_str()) {
                (
                    _,
                    "ID" | "TIME" | "EVID" | "MDV" | "AMT" | "RATE" | "ADDL" | "II" | "SS" | "DV"
                    | "DVID" | "CENS" | "LIMIT",
                ) => name.as_str(),
                (Format::Nonmem, "CMT") => "CMT",
                (Format::Monolix, "Y" | "OBS" | "OBSERVATION" | "CONC") => "DV",
                (Format::Monolix, "YTYPE" | "OBSID") => "DVID",
                (Format::Monolix, "AMOUNT") => "AMT",
                (Format::Monolix, "ADM" | "ADMID") => "ADM",
                (Format::Monolix, "TINF" | "DUR" | "DURATION") => "TINF",
                (Format::Monolix, "CENSORING") => "CENS",
                (Format::Monolix, "OCC" | "OCCASION") => "OCC",
                (_, "DATE" | "DAT1" | "DAT2" | "DAT3") => {
                    return Err(csv_error("convert dates to numeric TIME before importing"));
                }
                _ => {
                    covariates.push((i, header.to_lowercase()));
                    continue;
                }
            };
            if header.ends_with('!') {
                return Err(csv_error(format!(
                    "unexpected ! on event column `{header}`"
                )));
            }
            if fields.insert(field.to_owned(), i).is_some() {
                return Err(csv_error(format!("duplicate column `{field}`")));
            }
        }
        if !fields.contains_key("AMT") && !fields.contains_key("DV") {
            return Err(csv_error(
                "expected an amount (AMT) or observation (DV) column",
            ));
        }
        Ok(Self { fields, covariates })
    }
}

struct Record<'a> {
    columns: &'a Columns,
    values: &'a StringRecord,
    format: Format,
}

impl Record<'_> {
    fn field(&self, key: &str) -> Option<&str> {
        let i = self.columns.fields.get(key)?;
        let value = &self.values[*i];
        (!missing(value)).then_some(value)
    }

    fn number(&self, key: &str) -> Result<Option<f64>, String> {
        self.field(key).map(|value| numeric(key, value)).transpose()
    }

    fn append(
        &self,
        rows: &mut Vec<DataRow>,
        last_occasion: &mut HashMap<String, (f64, f64)>,
    ) -> Result<(), String> {
        let id = self.field("ID").ok_or("missing ID")?;
        let time = self.number("TIME")?.ok_or("missing TIME")?;
        // Treat -0 and 0 as the same instant for both validation and sorting.
        let time = if time == 0.0 { 0.0 } else { time };
        let mlx = self.format == Format::Monolix;
        let mdv = self.number("MDV")?.unwrap_or(0.0);
        if !matches!(mdv, 0.0 | 1.0) && !(mlx && mdv == 2.0) {
            return Err(format!("unsupported MDV={mdv}"));
        }
        if self.number("SS")?.unwrap_or_default() != 0.0 {
            return Err("steady-state dosing (SS) is unsupported".into());
        }

        let explicit = self.number("EVID")?;
        let amount = if mlx && matches!(explicit, Some(0.0 | 2.0)) {
            None
        } else {
            self.number("AMT")?
        };
        let has_dose = amount.unwrap_or_default() != 0.0;
        let evid = match explicit {
            None if has_dose => 1,
            None | Some(0.0) if mdv != 0.0 => 2,
            None | Some(0.0) if !self.columns.fields.contains_key("DV") => {
                return Err("missing observation column. Map the measured value to DV".into());
            }
            None | Some(0.0) => 0,
            Some(1.0) => 1,
            Some(2.0) => 2,
            // Both Monolix resets can include a dose. A zero amount means reset only.
            Some(3.0 | 4.0) if mlx && amount == Some(0.0) => 3,
            Some(3.0) if mlx && has_dose => 4,
            Some(3.0) => 3,
            Some(4.0) => 4,
            Some(value) => return Err(format!("unsupported EVID={value}")),
        };
        let mut row = DataRow::builder(id, time).evid(evid).build();
        if self.columns.fields.contains_key("OCC") {
            let occ = self
                .number("OCC")?
                .filter(|v| v.fract() == 0.0)
                .ok_or("expected an integer OCC")?;
            if let Some((last_occ, last_time)) = last_occasion.insert(id.to_owned(), (occ, time)) {
                // A new period on a continuous clock does not imply a washout.
                if occ != last_occ && time <= last_time && !row.is_occasion_reset() {
                    rows.push(DataRow::builder(id, time).evid(3).build());
                } else if occ == last_occ && time < last_time && !row.is_occasion_reset() {
                    return Err("TIME decreases within OCC without a reset".into());
                }
            }
            row.covariates.insert("occ!".into(), occ);
        }
        for (i, name) in &self.columns.covariates {
            let value = &self.values[*i];
            if !missing(value) {
                row.covariates.insert(name.clone(), numeric(name, value)?);
            }
        }
        let cmt = self.field("CMT").map(|s| normalize_numeric_label(s.into()));
        let cmt = cmt.as_deref().filter(|s| *s != "0");
        if cmt.is_some_and(|s| s.starts_with('-') || matches!(explicit, Some(2.0 | 3.0))) {
            return Err("compartment switching with CMT is unsupported".into());
        }
        let cmt = cmt.unwrap_or("1");
        if matches!(evid, 1 | 4) {
            self.dose(&mut row, amount.ok_or("dose requires AMT")?, cmt)?;
            // Keep both events on a combined Monolix line so the ordering
            // check catches the same conflict as it would on separate lines.
            if mlx && explicit.is_none() && mdv == 0.0 && self.field("DV").is_some() {
                rows.push(row);
                row = DataRow::builder(id, time).build();
            }
        } else if !mlx
            && (has_dose
                || self.number("RATE")?.unwrap_or_default() != 0.0
                || self.number("ADDL")?.unwrap_or_default() != 0.0)
        {
            return Err(format!("dose information conflicts with EVID={evid}"));
        }
        if row.evid == 0 {
            self.observation(&mut row, cmt)?;
            if explicit.is_none() && row.out.is_none() {
                row.evid = 2;
            }
        }
        rows.push(row);
        Ok(())
    }

    fn dose(&self, row: &mut DataRow, amount: f64, cmt: &str) -> Result<(), String> {
        if amount <= 0.0 {
            return Err("dose requires a positive AMT".into());
        }
        let rate = self.number("RATE")?.unwrap_or(0.0);
        let duration = self.number("TINF")?.unwrap_or(0.0);
        if self.format == Format::Nonmem && rate < 0.0 {
            return Err("negative RATE requires a model-defined infusion".into());
        }
        if rate > 0.0 && duration > 0.0 {
            return Err("specify only one of RATE and TINF".into());
        }
        if rate > 0.0 {
            let duration = amount / rate;
            if !duration.is_finite() || duration == 0.0 {
                return Err("AMT / RATE must be a finite positive duration".into());
            }
            row.dur = Some(duration);
        } else if duration > 0.0 {
            row.dur = Some(duration);
        }
        let addl = self.number("ADDL")?.unwrap_or(0.0);
        if addl.fract() != 0.0 || !(0.0..=u32::MAX as f64).contains(&addl) {
            return Err("ADDL must be a nonnegative integer".into());
        }
        row.dose = Some(amount);
        row.input = Some(normalize_numeric_label(self.field("ADM").unwrap_or(cmt).into()).into());
        row.addl = Some(addl as i64);
        row.ii = self.number("II")?;
        Ok(())
    }

    fn observation(&self, row: &mut DataRow, cmt: &str) -> Result<(), String> {
        row.out = self.number("DV")?;
        row.outeq = Some(normalize_numeric_label(self.field("DVID").unwrap_or(cmt).into()).into());
        row.cens = match self.number("CENS")?.unwrap_or(0.0) {
            0.0 => None,
            1.0 => Some(Censor::BLOQ),
            -1.0 => Some(Censor::ALOQ),
            flag => return Err(format!("unsupported CENS={flag}")),
        };
        if row.cens.is_some() && (row.out.is_none() || self.field("LIMIT").is_some()) {
            return Err("CENS requires one bound in the observation and no second LIMIT".into());
        }
        Ok(())
    }
}

fn missing(value: &str) -> bool {
    matches!(value, "" | "." | "NA")
}

fn numeric(name: &str, value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("expected a finite number in {name}, got `{value}`"))
}
