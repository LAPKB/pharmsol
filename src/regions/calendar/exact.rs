//! Equality of enclosures is sufficient for sharing numerical work.
//! A statement about exact, common predictions additionally requires
//! equal source inputs, before interpolation or directed rounding.
use super::{Action, Calendars, Plan, I};
use crate::{regions::RegionalModel, Censor, Data, Event, Occasion};
use std::collections::HashMap;

#[derive(Eq, PartialEq, Hash)]
enum SourceEvent {
    Bolus(u64, String, u64),
    Infusion(u64, String, u64, u64),
    Score(u64, String, bool),
}
#[derive(Eq, PartialEq, Hash)]
struct Covariate {
    label: String,
    name: String,
    fixed: bool,
    knots: Vec<(u64, u64)>,
}
#[derive(Eq, PartialEq, Hash)]
struct Source {
    index: usize,
    events: Vec<SourceEvent>,
    covariates: Vec<Covariate>,
}
fn bits(x: f64) -> Option<u64> {
    x.is_finite().then_some(x.to_bits())
}

fn source(o: &Occasion) -> Option<Source> {
    let events = o
        .events()
        .iter()
        .map(|event| {
            Some(match event {
                Event::Bolus(b) => SourceEvent::Bolus(
                    bits(b.time())?,
                    b.input().as_str().to_owned(),
                    bits(b.amount())?,
                ),
                Event::Infusion(b) => SourceEvent::Infusion(
                    bits(b.time())?,
                    b.input().as_str().to_owned(),
                    bits(b.amount())?,
                    bits(b.duration())?,
                ),
                Event::Observation(y) => SourceEvent::Score(
                    bits(y.time())?,
                    y.outeq().as_str().to_owned(),
                    y.value().is_some(),
                ),
            })
        })
        .collect::<Option<_>>()?;
    let mut covariates = o
        .covariates()
        .covariates()
        .into_iter()
        .map(|(label, c)| {
            let knots = c
                .observations()
                .into_iter()
                .map(|(t, y)| Some((bits(t)?, bits(y)?)))
                .collect::<Option<_>>()?;
            Some(Covariate {
                label,
                name: c.name().to_owned(),
                fixed: c.fixed(),
                knots,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    covariates.sort_by(|a, b| a.label.cmp(&b.label));
    Some(Source {
        index: o.index(),
        events,
        covariates,
    })
}

impl Calendars {
    pub(in crate::regions) fn with_sources(mut self, data: &Data) -> Self {
        self.exact = self.exact_matches(data);
        self
    }
    fn exact_matches(&self, data: &Data) -> Option<Vec<Vec<usize>>> {
        let mut keys = HashMap::new();
        let mut groups = Vec::new();
        for (i, s) in data.iter().enumerate() {
            let occasions = s
                .occasions()
                .iter()
                .map(source)
                .collect::<Option<Vec<_>>>()?;
            let key = (*self.class.get(i)?, occasions);
            let j = *keys.entry(key).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[j].push(i);
        }
        (groups.len() < self.class.len()
            && groups.iter().map(Vec::len).sum::<usize>() == self.class.len())
        .then_some(groups)
    }
}

/// One scored output in a repeated design, with its own fixed error.
#[derive(Clone, Debug)]
pub struct OdeDesignReading {
    pub output: usize,
    pub observed: f64,
    pub inv_sd: I,
    pub log_peak: I,
    pub censor: Censor,
}

/// Patients in one class share an exact prediction vector at every
/// parameter site where the model is well-defined. Each patient still
/// contributes a separate log of a mixture. Classes partition the cohort.
#[derive(Clone, Debug)]
pub struct OdeRepeatedDesign {
    pub classes: Vec<Vec<usize>>,
    pub rows: Vec<Vec<OdeDesignReading>>,
}

impl RegionalModel {
    /// Detect shared inputs and output clocks in an original fixed ODE
    /// model. Projection, moving calendars or an empty match give None.
    /// No equality of observed concentrations or assay models is assumed.
    pub fn ode_repeated_design(&self) -> Option<OdeRepeatedDesign> {
        let classes = self.calendars.as_ref()?.exact.clone()?;
        let mut rows = Vec::new();
        for (_, plans) in &self.subjects {
            let mut row = Vec::new();
            for plan in plans {
                let Plan::Fixed(timeline) = plan else {
                    return None;
                };
                for a in &timeline.actions {
                    if let Action::Score {
                        output,
                        y,
                        inv_sd,
                        log_sd,
                        censor,
                        ..
                    } = a
                    {
                        let log_peak = if *censor == Censor::None {
                            -self.normalizer - (*log_sd)?
                        } else {
                            I::ZERO
                        };
                        if !log_peak.is_valid() || !inv_sd.is_valid() || inv_sd.lower() <= 0. {
                            return None;
                        }
                        row.push(OdeDesignReading {
                            output: *output,
                            observed: *y,
                            inv_sd: *inv_sd,
                            log_peak,
                            censor: *censor,
                        });
                    }
                }
            }
            rows.push(row);
        }
        Some(OdeRepeatedDesign { classes, rows })
    }
}
