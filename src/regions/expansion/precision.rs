//! Optional mesh controller for regional Taylor integration.
//! The selector never decides containment. Every accepted prefix keeps
//! all of its directed remainder, including on coarsely integrated cells.
use super::{Invalid, RegionalModel, Result, I, J};
use crate::regions::Integration;

/// Allocate more time discretization error on wide parameter cells.
/// Construct a [RegionalModel] normally and opt in with
/// [RegionalModel::with_ode_patch_control]. The fixed-site evaluator,
/// approximate proposal solver and first-order contracted path are unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdePatchControl {
    /// Maximum Taylor order on nonsingleton regions (2..=16).
    pub order: usize,
    /// Proposed local relative tail per squared relative parameter radius.
    pub rate: f64,
    /// Upper limit on the additional local relative tail allowance.
    pub ceiling: f64,
}

impl Default for OdePatchControl {
    fn default() -> Self {
        Self {
            order: 5,
            rate: 1e-3,
            ceiling: 1e-4,
        }
    }
}

impl RegionalModel {
    /// Permit a larger time remainder on broad second-order ODE cells.
    ///
    /// The local tolerance becomes the larger of the initial integration
    /// target and `min(ceiling, rate * R²)`. For parameter map `p=c+Mz`
    /// and chart displacement radii `r`, `R` is the maximum over rows of
    /// `sum_j |M_ij| r_j / max(1, |c_i|)`. A smaller requested integration
    /// order or maximum attempt count is always respected. On physically
    /// tiny cells (R <= 1e-10) keep the original controls.
    pub fn with_ode_patch_control(mut self, setting: OdePatchControl) -> Result<Self> {
        if !(2..=16).contains(&setting.order)
            || !(setting.rate > 0. && setting.rate.is_finite())
            || !(setting.ceiling > 0. && setting.ceiling.is_finite())
        {
            return Err(Invalid("invalid regional ODE controls".into()));
        }
        self.patch_control = Some(setting);
        Ok(self)
    }
}

/// First try Taylor integration on short, smooth intervals. If it cannot
/// certify this occasion we can retry from the original state with defect
/// enclosures enabled on these intervals too. The attempt counter survives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Dispatch {
    #[default]
    Ordinary,
    Deferred,
    // Only a failed integration can activate the retry. Scoring a
    // calendar leader must never select the shared integration path.
    Retry,
    Rescue,
}

impl Dispatch {
    pub(super) fn defect(&mut self, rigidity: f64, derivative_probe: bool) -> bool {
        if rigidity >= 12. {
            return true;
        }
        if derivative_probe {
            return false;
        }
        if *self == Self::Rescue {
            return true;
        }
        *self = Self::Deferred;
        false
    }
}

/// One fresh controller per occasion. The history proposes the first
/// trial of a later segment. It never allows a step to cross an event.
#[derive(Default)]
pub(super) struct Mesh {
    pub config: Option<Integration>,
    pub next_duration: f64,
    pub transfer: Vec<I>,
    pub dispatch: Dispatch,
}

impl Mesh {
    pub(super) fn new(
        mut original: Integration,
        control: Option<OdePatchControl>,
        params: &[J],
        v: &[I],
    ) -> Self {
        let Some(setting) = control else {
            return Self::default();
        };
        if v.is_empty() {
            return Self::default();
        }
        let mut r = 0_f64;
        for param in params {
            let span = param
                .gradient
                .iter()
                .zip(v)
                .map(|(g, u)| g.magnitude() * u.magnitude())
                .sum::<f64>();
            let radius = span / param.value.magnitude().max(1.);
            if !radius.is_finite() {
                return Self::default();
            }
            r = r.max(radius);
        }
        if r <= 1e-10 {
            return Self::default();
        }
        let trial = (setting.rate * r * r).min(setting.ceiling);
        original.remainder_target = original.remainder_target.max(trial);
        original.order = original.order.min(setting.order);
        Self {
            config: Some(original),
            next_duration: 0.,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn step_budget_uses_physical_parameters_and_keeps_fine_replays() {
        let cfg = Integration {
            order: 4,
            max_attempts: 7,
            remainder_target: 1e-12,
        };
        let set = Some(OdePatchControl::default());
        let mut p = J::parameter(200., 0, 2);
        p.gradient = vec![I::point(-4.), I::point(2.)];
        let pars = [p];
        for v in [vec![], vec![I::ZERO; 2], vec![I::symmetric(1e-12); 2]] {
            assert!(Mesh::new(cfg, set, &pars, &v).config.is_none());
        }
        let v = [I::symmetric(0.5), I::symmetric(1.)];
        assert!(Mesh::new(cfg, None, &pars, &v).config.is_none());
        let z = Mesh::new(cfg, set, &pars, &v).config.unwrap();
        assert_eq!((z.order, z.max_attempts), (4, 7));
        assert!((z.remainder_target - 4e-7).abs() < 1e-20);
        let v = [I::symmetric(100.); 2];
        let z = Mesh::new(cfg, set, &pars, &v).config.unwrap();
        assert_eq!(z.remainder_target, 1e-4);
    }
}
