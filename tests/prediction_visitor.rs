//! Visitors borrow cached predictions without cloning the trajectory.
use pharmsol::{prelude::*, PharmsolError};

#[derive(Default)]
struct BorrowCheck(Vec<(usize, usize)>);
impl PredictionVisitor for BorrowCheck {
    type Error = PharmsolError;
    fn trajectory(&mut self, rows: &[Prediction]) -> Result<(), Self::Error> {
        assert_eq!(rows.len(), 2);
        assert!(rows[0].prediction().is_finite());
        assert_eq!(rows[1].observation(), None);
        self.0
            .push((rows.as_ptr() as usize, rows[0].state().as_ptr() as usize));
        Ok(())
    }
}

fn check_cache(eq: impl Equation) {
    let subject = Subject::builder("p")
        .bolus(0., 4., "iv")
        .observation(0.5, 1., "cp")
        .missing_observation(2., "cp")
        .build();
    let mut visit = BorrowCheck::default();
    for _ in 0..2 {
        eq.visit_predictions(&subject, &[0.2], &mut visit).unwrap();
    }
    assert_eq!(visit.0.len(), 2);
    assert_eq!(visit.0[0], visit.0[1]);
}

#[test]
fn both_deterministic_drivers_borrow_cached_rows_and_states() {
    check_cache(analytical! {
        name: "visit_analytical", params: [ke], states: [central], outputs: [cp],
        routes: [bolus(iv) -> central],
        structure: one_compartment,
        out: |x, _t, y| { y[cp] = x[central]; },
    });
    check_cache(ode! {
        name: "visit_ode", params: [ke], states: [central], outputs: [cp],
        diffeq: |x, _t, dx| { dx[central] = bolus[iv] - ke * x[central]; },
        out: |x, _t, y| { y[cp] = x[central]; },
    });
}
