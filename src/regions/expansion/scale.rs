//! Prove a one-parameter scaling symmetry directly on the compiled DSL.
//! For t > 0, replace V by t V and each partner K by K/t or t K.
//! An expression of degree k is multiplied by t^k on the same real domain.
//! Degree zero initial values, jump rules, clocks and fields preserve
//! the entire state path. Every declared readout must have degree -1.
//! Setting t = 1/V gives the normalized model with V = 1, K = K V or K/V.
//! Multiply its readouts by s = 1/V to recover the original predictions.
use super::super::{
    check_arithmetic,
    compiler::{Op, Program},
    Invalid, Lag,
    RegionError::Unsupported,
    RegionalModel, Result, Unresolved, I,
};
use super::validate;
mod degrees;
pub(super) use degrees::projection_weights;
mod group;
mod responses;
pub use group::OdeScaling;
pub use responses::OdeResponsePair;

/// A possible change of coordinates for a deterministic ODE.
///
/// The pivot V becomes s = 1/V. If present, the paired parameter K
/// becomes H = K V or H = K/V. All other coordinates retain their indices.
/// Public indices describe a map only. Model-specific uses must recheck
/// its structural proof against the model being evaluated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OdeScale {
    /// Index of the positive divisor V.
    pub pivot: usize,
    /// Index of the optional positive parameter K.
    pub paired: Option<usize>,
    /// If true the paired coordinate is H=K/V (K=H/s), otherwise H=K V (K=H s).
    pub ratio: bool,
}

impl OdeScale {
    fn indices(&self, n: usize) -> Result<()> {
        if self.pivot >= n
            || (self.ratio && self.paired.is_none())
            || self.paired.is_some_and(|k| k >= n || k == self.pivot)
        {
            return Err(Invalid("invalid ODE scale indices".into()));
        }
        Ok(())
    }

    /// Outward rectangular enclosure of the image of a physical box.
    ///
    /// For a pair also require physical K = H s or K = H/s in its box.
    /// Ignoring this constraint enlarges the search region. A candidate for
    /// the original problem must still meet its original bounds.
    pub fn transform(&self, domain: &[(f64, f64)]) -> Result<Vec<(f64, f64)>> {
        validate(domain, domain.len())?;
        self.indices(domain.len())?;
        let positive = |i: usize| {
            let (l, h) = domain[i];
            if l <= 0. {
                Err(Invalid("ODE scale requires positive coordinates".into()))
            } else {
                Ok(I::new(l, h))
            }
        };
        let bounds = |z: I| {
            if z.is_valid() && z.lower() > 0. {
                Ok((z.lower(), z.upper()))
            } else {
                Err(Unresolved("ODE scale range overflow or underflow".into()))
            }
        };
        let v = positive(self.pivot)?;
        let mut result = domain.to_vec();
        result[self.pivot] = bounds(v.reciprocal())?;
        if let Some(k) = self.paired {
            result[k] = bounds(if self.ratio {
                positive(k)? / v
            } else {
                positive(k)? * v
            })?;
        }
        Ok(result)
    }

    /// Rounded coordinates for proposing an anchor or partitioning sites.
    /// For an enclosure use [Self::transform] on a singleton box instead.
    /// Re-evaluate the original physical site when checking a fitted law.
    pub fn forward(&self, site: &[f64]) -> Result<Vec<f64>> {
        check_arithmetic()?;
        self.indices(site.len())?;
        let v = site[self.pivot];
        if site.iter().any(|x| !x.is_finite())
            || v <= 0.
            || self.paired.is_some_and(|k| site[k] <= 0.)
        {
            return Err(Invalid("invalid physical ODE scale site".into()));
        }
        let mut result = site.to_vec();
        result[self.pivot] = v.recip();
        if let Some(k) = self.paired {
            if self.ratio {
                result[k] /= v;
            } else {
                result[k] *= v;
            }
        }
        if std::iter::once(self.pivot)
            .chain(self.paired)
            .any(|k| !result[k].is_finite() || result[k] <= 0.)
        {
            return Err(Unresolved("ODE scale site overflow or underflow".into()));
        }
        Ok(result)
    }

    // Analyze the actual instruction graph, including both arguments of
    // every division. Only add or select equally scaled quantities. For
    // min and max a positive multiplier preserves ordering, including ties.
    fn degree(&self, p: &Program, wanted: i32) -> bool {
        let mut degree = Vec::<i32>::with_capacity(p.ops.len());
        let zero = |j| matches!(p.ops[j], Op::Constant(0.));
        for &op in &p.ops {
            let k = match op {
                // Covariate pieces are fixed functions of physical time.
                // Dose times are checked separately, including moving lags.
                Op::Time | Op::State(_) | Op::Covariate(_) | Op::Rate(_) | Op::Constant(_) => 0,
                Op::Parameter(i) => {
                    i32::from(i == self.pivot)
                        + if self.ratio { 1 } else { -1 } * i32::from(Some(i) == self.paired)
                }
                Op::Add(a, b) | Op::Sub(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
                    if degree[a] == degree[b] || zero(b) {
                        degree[a]
                    } else if zero(a) {
                        degree[b]
                    } else {
                        return false;
                    }
                }
                Op::Mul(a, b) => {
                    let Some(k) = degree[a].checked_add(degree[b]) else {
                        return false;
                    };
                    k
                }
                Op::Div(a, b) => {
                    let Some(k) = degree[a].checked_sub(degree[b]) else {
                        return false;
                    };
                    k
                }
                Op::Square(a) => {
                    let Some(k) = degree[a].checked_mul(2) else {
                        return false;
                    };
                    k
                }
                Op::Ln(a) | Op::Exp(a) | Op::Sqrt(a) | Op::Sin(a, _) | Op::Cos(a, _)
                    if degree[a] == 0 =>
                {
                    0
                }
                Op::PowLog(a, b) if degree[a] == 0 && degree[b] == 0 => 0,
                _ => return false,
            };
            degree.push(k);
        }
        p.results.iter().all(|&j| degree[j] == wanted)
    }

    /// Validate the structural identity. Callers must also check that the
    /// transformed coordinates are positive and that each solve succeeds.
    pub(in crate::regions) fn check(&self, model: &RegionalModel, dimension: usize) -> Result<()> {
        self.indices(dimension)?;
        if dimension != model.parameters().len() {
            return Err(Invalid("ODE scale dimension mismatch".into()));
        }
        let eq = &model.equations;
        if eq.info.analytical.is_some()
            || eq.outputs.results.is_empty()
            || !self.degree(&eq.init, 0)
            || !self.degree(&eq.rhs, 0)
            || !self.degree(&eq.outputs, -1)
            || matches!(&eq.lag, Lag::Dynamic(p) if !self.degree(p, 0))
            || eq
                .bioavailability
                .as_ref()
                .is_some_and(|p| !self.degree(p, 0))
        {
            return Err(Unsupported("unproved ODE scaling symmetry".into()));
        }
        Ok(())
    }
}

impl RegionalModel {
    /// List proven common inverse scales with a positive, representable
    /// transformed box. A missing scale says nothing about identifiability.
    /// The identity does not itself prove regularity or ODE existence.
    pub fn ode_scales(&self, domain: &[(f64, f64)]) -> Result<Vec<OdeScale>> {
        let n = self.parameters().len();
        validate(domain, n)?;
        let mut scales = Vec::new();
        for paired in std::iter::once(None).chain((0..n).map(Some)) {
            for pivot in 0..n {
                for ratio in [false, true] {
                    let map = OdeScale {
                        pivot,
                        paired,
                        ratio,
                    };
                    if map.check(self, n).is_ok() && map.transform(domain).is_ok() {
                        scales.push(map);
                    }
                }
            }
        }
        Ok(scales)
    }
}
