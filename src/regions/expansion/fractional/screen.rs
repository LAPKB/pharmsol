//! Direct likelihood enclosures for fixed, scalar schedules. This cheap
//! screen is optional. Refuse the whole box if any case needs a more
//! general integrator, including a failure after an earlier valid score.
use super::super::bands::{Band, OdeBands};
use super::{
    comparison::{Field, Scratch},
    Program, ScalarMap, Settings, I,
};
use crate::regions::{Action, Lag, Plan, RegionalModel, Timeline};

#[cfg(test)]
#[path = "multitest.rs"]
mod multitest;

impl RegionalModel {
    pub(in crate::regions) fn scalar_bands(&self, bounds: &[(f64, f64)]) -> Option<OdeBands> {
        let eq = &self.equations;
        if eq.info.analytical.is_some()
            || eq.info.state_len != 1
            || !matches!(eq.lag, Lag::Fixed(_))
        {
            return None;
        }
        let map = self.scalar_map.as_ref()?;
        let params = bounds
            .iter()
            .map(|&(l, h)| I::new(l, h))
            .collect::<Vec<_>>();
        let mut screen = Screen {
            model: self,
            map,
            params: &params,
            last: Vec::with_capacity(4),
            scratch: Scratch::for_box(&params),
        };
        Some(OdeBands {
            rows: self
                .subjects
                .iter()
                .map(|(_, plans)| screen.patient(plans))
                .collect::<Option<_>>()?,
        })
    }
}

struct Screen<'a> {
    model: &'a RegionalModel,
    map: &'a ScalarMap,
    params: &'a [I],
    last: Vec<Rest<'a>>,
    scratch: Scratch,
}

// The compiler excludes explicit time and the field excludes varying
// covariates. Identical rates and covariates therefore identify the same
// field on this parameter box. A cached endpoint additionally requires
// identical initial-state and duration enclosures.
struct Rest<'a> {
    covariates: &'a [(I, I)],
    rates: &'a [I],
    field: Field,
    h: I,
    x: I,
    result: I,
}

impl<'a> Screen<'a> {
    fn patient(&mut self, plans: &'a [Plan]) -> Option<Vec<Band>> {
        let mut rows = vec![];
        for plan in plans {
            let Plan::Fixed(t) = plan else { return None };
            self.occasion(t, &mut rows)?;
        }
        Some(rows)
    }

    fn value(&mut self, p: &Program, at: &Settings, x: I, index: usize) -> Option<I> {
        self.scratch.value(p, at, self.params, x, index)
    }

    fn advance(&mut self, at: &'a Settings, h: I, x: I) -> Option<I> {
        let rhs = &self.model.equations.rhs;
        if self
            .last
            .first()
            .is_some_and(|f| f.covariates != at.covariates)
        {
            self.last.clear();
        }
        if let Some(entry) = self.last.iter_mut().find(|f| f.rates == at.rates) {
            if entry.h != h || entry.x != x {
                entry.result = entry.field.advance(h, x)?;
                entry.h = h;
                entry.x = x;
            }
            return Some(entry.result);
        }
        let field = self.map.field(rhs, at, self.params, &mut self.scratch)?;
        let result = field.advance(h, x)?;
        if self.last.len() == 4 {
            self.last.remove(0);
        }
        self.last.push(Rest {
            covariates: &at.covariates,
            rates: &at.rates,
            field,
            h,
            x,
            result,
        });
        Some(result)
    }

    fn occasion(&mut self, t: &'a Timeline, rows: &mut Vec<Band>) -> Option<()> {
        let eq = &self.model.equations;
        let mut x = self.value(&eq.init, &t.initial, I::ZERO, 0)?;
        if x.lower() < 0. || !t.lag_clocks.is_empty() {
            return None;
        }
        for action in &t.actions {
            match action {
                Action::Bolus {
                    state,
                    input,
                    amount,
                    at,
                } => {
                    // Bioavailability sees the original zero state and
                    // zero infusion rates at the resolved delivery time.
                    if *state != 0 || !amount.is_finite() {
                        return None;
                    }
                    let mut dose = I::point(*amount);
                    if let Some(bio) = &eq.bioavailability {
                        dose = dose * self.value(bio, at, I::ZERO, *input)?;
                    }
                    x = x + dose;
                    if !x.is_valid() || x.lower() < 0. {
                        return None;
                    }
                }
                Action::Advance(at, to) => {
                    let h = match at.scalar_duration {
                        None => to.range() - at.time.range(),
                        Some(crate::regions::schedule::CertifiedDuration::Fixed(h)) => h,
                        _ => return None,
                    };
                    if !h.is_valid() || h.lower() <= 0. {
                        return None;
                    }
                    x = self.advance(at, h, x)?;
                }
                Action::Analytical(..) => return None,
                Action::Score {
                    at,
                    output,
                    y,
                    inv_sd,
                    log_sd,
                    censor,
                } => {
                    let pred = self.value(&eq.outputs, at, x, *output)?;
                    rows.push(Band {
                        y: *y,
                        prediction: pred,
                        inv_sd: *inv_sd,
                        log_sd: *log_sd,
                        censor: *censor,
                    });
                }
            }
        }
        Some(())
    }
}
