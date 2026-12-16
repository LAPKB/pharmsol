//! State carried between verified steps of one occasion.
use super::I;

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
    pub transfer: Vec<I>,
    pub dispatch: Dispatch,
}
