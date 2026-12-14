//! Homogeneous output groups with possibly different state units.
//! Divide one group of predictions by a positive factor while leaving
//! every other group invariant. Repeat on a disjoint parameter set.
use super::{degrees, validate, Invalid, RegionalModel, Result, Unresolved, I};
use crate::regions::{Action, Plan};

/// Two independently scaled groups of readings in a fixed calendar.
/// The grouping and the private integer weights apply only to the
/// model and subject order for which they were proved.
#[derive(Clone, Debug)]
pub struct OdeResponsePair {
    pivots: [usize; 2],
    powers: [Vec<i32>; 2],
    second: Vec<Vec<bool>>,
}
impl OdeResponsePair {
    /// Physical coordinate indices repurposed as positive multipliers.
    pub fn pivots(&self) -> [usize; 2] {
        self.pivots
    }
    /// Row g gives a degree -1 on output group g and zero on the
    /// other group. Unobserved compartments may scale as well.
    pub fn powers(&self) -> [&[i32]; 2] {
        [&self.powers[0], &self.powers[1]]
    }
    /// Second-group flags by patient, in score order, including tails.
    pub fn second(&self) -> &[Vec<bool>] {
        &self.second
    }
    /// Outward rectangular image. A physical component k with degree
    /// +1 becomes H = k*s. Degree -1 gives H = k/s. At the pivot
    /// these normalized shapes are exactly one, so store s instead.
    pub fn transform(&self, domain: &[(f64, f64)]) -> Result<Vec<(f64, f64)>> {
        validate(domain, self.powers[0].len())?;
        let mut cell = domain.to_vec();
        for (&p, w) in self.pivots.iter().zip(&self.powers) {
            let mut s = I::new(domain[p].0, domain[p].1);
            if w[p] == 1 {
                s = s.reciprocal();
            }
            if !s.is_valid() || s.lower() <= 0. {
                return Err(Invalid("positive response scale required".into()));
            }
            for (j, &d) in w.iter().enumerate() {
                if d == 0 {
                    continue;
                }
                let h = I::new(domain[j].0, domain[j].1);
                if h.lower() <= 0. {
                    return Err(Invalid("positive response partner required".into()));
                }
                let u = if j == p {
                    s
                } else if d == 1 {
                    h * s
                } else {
                    h / s
                };
                if !u.is_valid() || u.lower() <= 0. || !(u.upper() - u.lower()).is_finite() {
                    return Err(Unresolved("response coordinate range".into()));
                }
                cell[j] = (u.lower(), u.upper());
            }
        }
        Ok(cell)
    }
}
impl RegionalModel {
    /// Recognize disjoint positive rescalings of a single response
    /// against all remaining responses. The parameter and state degrees
    /// are solved and then checked on all compiled expressions. Failure
    /// only declines this shortcut. No experiment labels are inspected.
    pub fn ode_response_pair(&self, domain: &[(f64, f64)]) -> Result<Option<OdeResponsePair>> {
        validate(domain, self.parameters().len())?;
        let outputs = self.output_count();
        if !(2..=32).contains(&outputs) || domain.len() < 2 {
            return Ok(None);
        }
        let mut groups = Vec::new();
        for (_, plans) in &self.subjects {
            let mut patient = Vec::new();
            for plan in plans {
                let Plan::Fixed(t) = plan else {
                    return Ok(None);
                };
                for a in &t.actions {
                    if let Action::Score { output, .. } = a {
                        patient.push(*output);
                    }
                }
            }
            groups.push(patient);
        }
        let pivot = |w: &[i32]| {
            (0..w.len()).filter(|&j| w[j] != 0).min_by(|&i, &j| {
                // A narrow pivot avoids unnecessarily broad partner ranges.
                let span = |k: usize| domain[k].1.ln() - domain[k].0.ln();
                span(i).total_cmp(&span(j))
            })
        };
        let parts = if outputs == 2 { 1 } else { outputs };
        for chosen in 0..parts {
            let Some(first) = degrees::projection_weights(self, domain, &[chosen], &[]) else {
                continue;
            };
            let rest = (0..outputs).filter(|&i| i != chosen).collect::<Vec<_>>();
            let Some(other) = degrees::projection_weights(self, domain, &rest, &[]) else {
                continue;
            };
            if first.iter().zip(&other).any(|(&i, &j)| i != 0 && j != 0) {
                continue;
            }
            let used = |w: &[i32]| w.iter().filter(|&&d| d != 0).count();
            let flip = used(&first) < used(&other);
            let powers = if flip { [other, first] } else { [first, other] };
            let (Some(p), Some(q)) = (pivot(&powers[0]), pivot(&powers[1])) else {
                continue;
            };
            let second = groups
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&i| (i == chosen) == flip)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            if !second.iter().flatten().any(|&f| f) || !second.iter().flatten().any(|&f| !f) {
                continue;
            }
            let map = OdeResponsePair {
                pivots: [p, q],
                powers,
                second,
            };
            if map.transform(domain).is_ok() {
                return Ok(Some(map));
            }
        }
        Ok(None)
    }
}

impl RegionalModel {
    /// Restrict a patient response expansion to an affine coordinate
    /// slice of a fixed calendar. Coordinates with identical endpoints
    /// are *constants*. Their (zero) derivative channels are those of
    /// the restriction, never physical derivatives across the slice.
    /// Use [Self::ode_patch] when differentiating at a fixed point.
    pub fn ode_slice_patch(
        &self,
        cell: &[(f64, f64)],
        anchor: &[f64],
    ) -> Result<super::super::OdePatch> {
        use super::super::{algebra, shifted, RegionError, J};
        validate(cell, self.parameters().len())?;
        if !self.ode_fixed_calendar() {
            return Err(RegionError::Unsupported(
                "response slices require a fixed calendar".into(),
            ));
        }
        if cell.len() != anchor.len()
            || cell
                .iter()
                .zip(anchor)
                .any(|(&(l, h), &m)| !(l <= m && m <= h))
        {
            return Err(Invalid("outside response slice".into()));
        }
        let live = cell.iter().map(|&(l, h)| l != h).collect::<Vec<_>>();
        let mut v = Vec::new();
        let d = live.iter().filter(|&&r| r).count();
        let params = anchor
            .iter()
            .zip(&live)
            .zip(shifted(cell, anchor))
            .map(|((&x, &present), delta)| {
                if !present {
                    return J::constant(I::point(x));
                }
                let k = v.len();
                v.push(delta);
                J::parameter(x, k, d)
            })
            .collect::<Vec<_>>();
        let mut patch = self.run_patch(cell, anchor, d > 0, None, &v, &params, None)?;
        if d < live.len() {
            for row in patch.patients.iter_mut().flatten() {
                let z = &mut row.z;
                let mut g = z.gradient.iter();
                let mut c = z.curvature.iter();
                z.gradient = live
                    .iter()
                    .map(|&a| if a { *g.next().unwrap() } else { I::ZERO })
                    .collect();
                z.curvature = algebra::pairs(live.len())
                    .map(|(i, j)| {
                        if live[i] && live[j] {
                            *c.next().unwrap()
                        } else {
                            I::ZERO
                        }
                    })
                    .collect();
            }
        }
        Ok(patch)
    }
}
