//! A closed subsystem gives a relaxation of the *whole-law* likelihood.
//! For every well-defined support point, all retained observations have
//! precisely the same predictions after deleting unused coordinates. The
//! omitted readings are bounded by their log assay peaks b_i, so
//! k_i(x) <= exp(b_i) k'_i(Px). Integrating against the same law and
//! pushing it forward by P preserves this inequality. No independence
//! between the fitted parameters or between the two laws is assumed.
//!
//! The relaxation may admit extra trajectories on which a discarded
//! expression would be undefined. It neither certifies existence of the
//! original model nor supplies a feasible point for that model.

use super::{
    check_arithmetic, Action, AffinePlan, Invalid, Lag, Op, Plan, Program,
    RegionError::Unsupported, RegionalModel, Result, ScalarMap, Unresolved, I,
};
use crate::regions::{compiler::Equations, schedule::EventList};
use crate::{Censor, Event, Observation};
use pharmsol_dsl::RouteKind;
mod order;
mod pairs;

/// A smaller model and the corresponding omitted Gaussian log peaks.
/// All maps go from the projected ordering back to the immediate source.
pub struct OdeProjection {
    /// The closed subsystem with unchanged patient order.
    pub model: RegionalModel,
    /// Original parameter indices. Select these same coordinates from the
    /// original parameter domain and from each original support point.
    pub parameters: Vec<usize>,
    /// Original output indices in projected order.
    pub outputs: Vec<usize>,
    /// Original state offsets in projected order.
    pub states: Vec<usize>,
    /// Directed enclosures of the omitted log peaks, in patient order.
    /// A density can exceed one. These constants can have either sign.
    pub omitted: Vec<I>,
    /// Proven lower limits on the omitted half squared residual costs in
    /// patient order, in total log-likelihood units. Zero unless an order
    /// projection established an improvement over the pure assay peaks.
    pub order_gain: Vec<f64>,
    /// Number of retained, scored observations per patient.
    pub retained: Vec<usize>,
    offset: I,
    // Any order improvement is local to this original box.
    domain: Option<Vec<(f64, f64)>>,
    source_dimension: usize,
    retained_map: Vec<usize>,
}
impl OdeProjection {
    /// Domain in original parameter order on which the omitted loss
    /// improvement is proved. None for a pure assay ceiling.
    pub fn source_domain(&self) -> Option<&[(f64, f64)]> {
        self.domain.as_deref()
    }

    /// Check the full requested domain against both the loss proof and
    /// the projected bound before lifting. The caller must still supply
    /// a proved upper for the specified projected domain.
    pub fn lift_on(
        &self,
        full: &[(f64, f64)],
        projected: &[(f64, f64)],
        upper: f64,
    ) -> Result<f64> {
        super::validate(full, self.source_dimension)?;
        super::validate(projected, self.retained_map.len())?;
        if self.parameters != self.retained_map {
            return Err(Invalid("modified ODE projection parameter order".into()));
        }
        if self
            .domain
            .as_ref()
            .is_some_and(|b| b.iter().zip(full).any(|(&(a, b), &(l, h))| l < a || h > b))
            || self
                .parameters
                .iter()
                .zip(projected)
                .any(|(&j, &(a, b))| full.get(j).is_none_or(|&(l, h)| l < a || h > b))
        {
            return Err(Invalid(
                "requested domain exceeds ODE projection proof".into(),
            ));
        }
        self.lift(upper)
    }

    /// Add the omitted assay peaks, subtracting any proven order gain,
    /// with outward rounding. The supplied
    /// number must be a proved upper on the projected problem over the
    /// entire projected domain. A fitted likelihood alone is insufficient.
    /// The result applies only to [Self::source_domain] if one is set.
    /// Use [Self::lift_on] to check both domains explicitly.
    pub fn lift(&self, projected_upper: f64) -> Result<f64> {
        check_arithmetic()?;
        let upper = I::point(projected_upper) + self.offset;
        if !projected_upper.is_finite() || !upper.is_valid() {
            return Err(Invalid("non-finite projected likelihood upper".into()));
        }
        Ok(upper.upper())
    }
}

fn indices(mask: &[bool]) -> Vec<usize> {
    (0..mask.len()).filter(|&j| mask[j]).collect()
}
fn select(code: &Program, keep: &[usize]) -> Program {
    code.slice(&keep.iter().map(|&j| code.results[j]).collect::<Vec<_>>())
}

struct Slice {
    equations: Equations,
    states: Vec<usize>,
    parameters: Vec<usize>,
}

fn dense(keep: &[usize], j: usize) -> Result<usize> {
    keep.binary_search(&j)
        .map_err(|_| Invalid("incomplete ODE projection".into()))
}

// Slice the actual lowered programs. Program::slice follows derived values,
// branch guards, both alternatives and the paired sin/cos recurrences.
// Feedback paths are closed by iteration, including initial conditions.
fn closure(eq: &Equations, keep: &[usize]) -> Result<Slice> {
    let mut info = eq.info.clone();
    if info.analytical.is_some() {
        return Err(Unsupported("output projection requires an ODE".into()));
    }
    let mut outputs = select(&eq.outputs, keep);
    let mut live = vec![false; info.state_len];
    let mut used = vec![false; info.parameters.len()];
    let mut lag = match &eq.lag {
        Lag::Fixed(t) => Lag::Fixed(t.clone()),
        Lag::Dynamic(_) if keep.is_empty() => Lag::Fixed(vec![0.; info.route_len]),
        Lag::Dynamic(p) => {
            // A lag on an otherwise unused route can change the first
            // event, and hence initialization of *all* states. Retain the
            // full calendar and route destinations for moving schedules.
            for r in &info.routes {
                live[r.destination_offset] = true;
            }
            Lag::Dynamic(p.clone())
        }
    };
    let (states, mut init, mut rhs, mut bioavailability) = loop {
        let states = indices(&live);
        let init = select(&eq.init, &states);
        let rhs = select(&eq.rhs, &states);
        // Keep route indices, including explicit rate reads in any retained
        // equation. Drop only bioavailability results for discarded jumps.
        let bio = if let Some(p) = &eq.bioavailability {
            let mut ids = vec![0; info.route_len];
            if !matches!(p.ops.first(),Some(Op::Constant(c)) if *c==0.) {
                return Err(Unsupported("missing route placeholder".into()));
            }
            for route in &info.routes {
                // Boluses and infusions have independent dense index spaces.
                // A retained infusion at slot j does not use a possibly
                // unrelated discarded bolus' bioavailability at slot j.
                if route.kind != Some(RouteKind::Infusion) && live[route.destination_offset] {
                    ids[route.index] = p.results[route.index];
                }
            }
            Some(p.slice(&ids))
        } else {
            None
        };
        let clocks = match &lag {
            Lag::Dynamic(p) => Some(p),
            _ => None,
        };
        for p in [&outputs, &init, &rhs]
            .into_iter()
            .chain(bio.as_ref())
            .chain(clocks)
        {
            for op in &p.ops {
                match *op {
                    Op::Parameter(j) => used[j] = true,
                    Op::State(j) => live[j] = true,
                    _ => {}
                }
            }
        }
        if states.len() == live.iter().filter(|&&b| b).count() {
            break (states, init, rhs, bio);
        }
    };
    let parameters = indices(&used);
    let clocks = match &mut lag {
        Lag::Dynamic(p) => Some(p),
        _ => None,
    };
    for p in [&mut outputs, &mut init, &mut rhs]
        .into_iter()
        .chain(bioavailability.as_mut())
        .chain(clocks)
    {
        for op in &mut p.ops {
            match op {
                Op::State(j) => *j = dense(&states, *j)?,
                Op::Parameter(j) => *j = dense(&parameters, *j)?,
                _ => {}
            }
        }
    }
    info.parameters = parameters
        .iter()
        .map(|&i| info.parameters[i].clone())
        .collect();
    info.outputs
        .retain(|o| keep.binary_search(&o.index).is_ok());
    for o in &mut info.outputs {
        o.index = dense(keep, o.index)?;
    }
    info.output_len = keep.len();
    info.states.retain(|s| live[s.offset]);
    for s in &mut info.states {
        s.offset = dense(&states, s.offset)?;
    }
    info.state_len = states.len();
    info.routes.retain(|r| live[r.destination_offset]);
    for r in &mut info.routes {
        r.destination_offset = dense(&states, r.destination_offset)?;
    }
    let equations = Equations {
        info,
        init,
        rhs,
        outputs,
        bioavailability,
        lag,
    };
    Ok(Slice {
        equations,
        states,
        parameters,
    })
}

impl RegionalModel {
    /// Extend a scaling of a closed subsystem to the full equations.
    /// The argument uses projected parameter indices. The returned map
    /// uses full parameter indices. A missing proof returns `None`.
    ///
    /// If V is the pivot, evaluate the equations at the returned
    /// transformed coordinates with the pivot replaced by **one**.
    /// The omitted outputs are unchanged. The retained outputs must be
    /// multiplied by 1/V. Hidden states may carry nonzero degrees, so this
    /// is not a scaling of the entire model's outputs by a common factor.
    /// The proof includes all clocks, jumps, initial values and fields.
    /// It applies pointwise to well-defined original trajectories.
    pub fn ode_projection_scaling(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        scale: super::OdeScale,
    ) -> Result<Option<super::OdeScaling>> {
        super::validate(domain, self.parameters().len())?;
        let projection = self.ode_projection(keep)?;
        let parameters = &projection.parameters;
        let bounds = parameters.iter().map(|&i| domain[i]).collect::<Vec<_>>();
        scale.transform(&bounds)?;
        if scale.check(&projection.model, parameters.len()).is_err() {
            return Ok(None);
        }
        let prescribed = parameters
            .iter()
            .enumerate()
            .map(|(i, &j)| {
                let w = if i == scale.pivot {
                    1
                } else if Some(i) == scale.paired {
                    if scale.ratio {
                        1
                    } else {
                        -1
                    }
                } else {
                    0
                };
                (j, w)
            })
            .collect::<Vec<_>>();
        let Some(weights) =
            super::scale::projection_weights(self, domain, &projection.outputs, &prescribed)
        else {
            return Ok(None);
        };
        let pivot = parameters[scale.pivot];
        let partners = weights
            .into_iter()
            .enumerate()
            .filter(|&(i, w)| i != pivot && w != 0)
            .map(|(i, w)| (i, w == 1))
            .collect();
        let full = super::OdeScaling { pivot, partners };
        Ok(full.transform(domain).is_ok().then_some(full))
    }

    /// Output labels in the dense index order used by ode_projection.
    /// Labels such as "1" are literal labels, not indices.
    pub fn ode_output_names(&self) -> Vec<&str> {
        let mut names = vec![""; self.equations.info.output_len];
        for o in &self.equations.info.outputs {
            names[o.index] = o.name.as_str();
        }
        names
    }

    /// Retain the specified exact labels. A repeated or absent label is
    /// rejected. Output ordering follows the source, not the argument.
    pub fn ode_projection_named(&self, keep: &[&str]) -> Result<OdeProjection> {
        let names = self.ode_output_names();
        let indices = keep
            .iter()
            .map(|name| {
                names
                    .iter()
                    .position(|v| v == name)
                    .ok_or_else(|| Invalid(format!("unknown ODE output {name}")))
            })
            .collect::<Result<Vec<_>>>()?;
        self.ode_projection(&indices)
    }

    /// Single-output candidates that save parameters and retain scored data.
    /// An empty list need not imply that all parameters are identifiable.
    pub fn ode_projections(&self) -> Result<Vec<OdeProjection>> {
        let mut choices = vec![];
        for j in 0..self.equations.info.output_len {
            let p = self.ode_projection(&[j])?;
            if p.parameters.len() < self.parameters().len() && p.retained.iter().any(|&n| n > 0) {
                choices.push(p);
            }
        }
        Ok(choices)
    }

    /// Retain a subset of dense output indices, with patient order, input
    /// rates, covariate pieces, occasion boundaries and the original time
    /// origin. With no outputs the projected log likelihood is identically
    /// zero; lifting zero gives the independent assay ceiling.
    pub fn ode_projection(&self, keep: &[usize]) -> Result<OdeProjection> {
        check_arithmetic()?;
        let source = &self.equations.info;
        let mut outputs = keep.to_vec();
        outputs.sort_unstable();
        if outputs.iter().any(|&i| i >= source.output_len)
            || outputs.windows(2).any(|p| p[0] == p[1])
        {
            return Err(Invalid("invalid or duplicate ODE output index".into()));
        }
        let Slice {
            equations,
            states,
            parameters,
        } = closure(&self.equations, &outputs)?;
        let mut subjects = Vec::with_capacity(self.subjects.len());
        let mut retained = Vec::with_capacity(self.subjects.len());
        let mut omitted = Vec::with_capacity(self.subjects.len());
        let replacement = equations.info.outputs.first().map(|o| o.name.as_str());
        let nominal = Lag::Fixed(vec![0.; source.route_len]);
        for (id, plans) in &self.subjects {
            let mut next = vec![];
            let mut peak = I::ZERO;
            let mut n = 0;
            let mut score = |output, log_sd: Option<I>| {
                if let Ok(j) = outputs.binary_search(&output) {
                    n += 1;
                    Some(j)
                } else {
                    // Either tail probability is at most one. A density
                    // contributes its complete log normalizer at zero error.
                    if let Some(sd) = log_sd {
                        peak = peak - self.normalizer - sd;
                    }
                    None
                }
            };
            for plan in plans {
                match plan {
                    Plan::Fixed(t) => {
                        let mut t = t.clone();
                        // All advance actions remain, including steps to an
                        // omitted observation or to an unused bolus.
                        t.actions.retain_mut(|a| match a {
                            Action::Bolus { state, .. } => match states.binary_search(state) {
                                Ok(s) => {
                                    *state = s;
                                    true
                                }
                                Err(_) => false,
                            },
                            Action::Score { output, log_sd, .. } => match score(*output, *log_sd) {
                                Some(j) => {
                                    *output = j;
                                    true
                                }
                                None => false,
                            },
                            _ => true,
                        });
                        if !outputs.is_empty() {
                            next.push(Plan::Fixed(t));
                        }
                    }
                    Plan::Moving(occ) => {
                        // Check the original labels without choosing any
                        // realized parameter-dependent dose ordering.
                        let events = EventList::resolve(source, &nominal, &[], occ)?;
                        crate::simulator::equation::model::finish_schedule(
                            events.steps,
                            events.infusions,
                        )
                        .map_err(|e| Invalid(e.to_string()))?;
                        let mut occ = occ.clone();
                        let index = occ.index();
                        for event in &mut occ.events {
                            let Event::Observation(o) = event else {
                                continue;
                            };
                            let j = source
                                .outputs
                                .iter()
                                .find(|r| r.name == o.outeq().as_str())
                                .ok_or_else(|| Invalid("unresolved moving output".into()))?
                                .index;
                            if let Some((_, _, log_sd)) = self.errors.reading(o)? {
                                score(j, log_sd);
                            }
                            if outputs.binary_search(&j).is_err() {
                                if let Some(name) = replacement {
                                    // A missing event still participates in
                                    // clock order and sample-before-dose ties.
                                    *o = Observation::new(
                                        o.time(),
                                        None,
                                        name,
                                        None,
                                        index,
                                        Censor::None,
                                    );
                                }
                            }
                        }
                        if !outputs.is_empty() {
                            next.push(Plan::Moving(occ));
                        }
                    }
                }
            }
            if !peak.is_valid() {
                return Err(Unresolved("omitted assay peaks".into()));
            }
            subjects.push((*id, next));
            retained.push(n);
            omitted.push(peak);
        }
        let offset = omitted.iter().copied().fold(I::ZERO, |a, b| a + b);
        if !offset.is_valid() {
            return Err(Unresolved("omitted assay sum".into()));
        }
        let errors = self.errors.clone();
        // A projection is a different statistical objective even when the
        // resulting parameter names, dimensions and optimum happen to match.
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"pharmsol.regions.projection.v1\0");
        h.update(self.input_hash);
        for &j in &outputs {
            h.update((j as u64).to_le_bytes());
        }
        let model = RegionalModel {
            input_hash: h.finalize().into(),
            trial_affine: Default::default(),
            affine_plan: AffinePlan::compile(&equations, &subjects, &errors),
            scalar_map: ScalarMap::compile(&equations.rhs),
            calendars: super::super::calendar::Calendars::compile(&equations, &subjects),
            equations,
            subjects,
            errors,
            normalizer: self.normalizer,
            config: self.config,
            patch_control: self.patch_control,
        };
        Ok(OdeProjection {
            model,
            retained_map: parameters.clone(),
            parameters,
            outputs,
            states,
            order_gain: vec![0.; omitted.len()],
            omitted,
            retained,
            offset,
            domain: None,
            source_dimension: self.parameters().len(),
        })
    }
}
