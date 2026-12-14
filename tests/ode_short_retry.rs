//! The short-panel Taylor verifier can fail late on a broad parameter box.
//! Its retry must leave one observation per slot, also for a shared calendar.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const SOURCE: &str = r#"
name = saturation
kind = ode
params = k, v, q, half
states = central, peripheral
outputs = cp
init(central) = 0.875
c = central / v
transfer = q * (1.0 + 0.1 * time) * (c - peripheral)
dx(central) = -k * c / (half + c) - transfer
dx(peripheral) = transfer
out(cp) = c
"#;

fn setup(n: usize, max_attempts: usize) -> RegionalModel {
    let people = (0..n)
        .map(|i| {
            let y = 0.25 * i as f64;
            Subject::builder(format!("p{i}"))
                .observation(0., y + 0.125, "cp")
                .reset()
                .observation(0., y + 0.25, "cp")
                .observation(0.125, y + 0.5, "cp")
                .observation(0.5, y, "cp")
                .observation(1., y - 0.125, "cp")
                .build()
        })
        .collect();
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.5, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        SOURCE,
        &Data::new(people),
        &errors,
        Integration {
            order: 10,
            remainder_target: 1e-7,
            max_attempts,
        },
    )
    .unwrap()
}

#[test]
fn retry_preserves_completed_occasions_and_counts_only_one_copy_of_each_reading() {
    let center = [0.675, 0.914, 0.311, 0.634];
    let cell = [(0.4, 0.986), (0.85, 1.2), (0.18, 0.55), (0.45, 0.8)];
    let m = setup(2, 256);
    let patch = m.ode_patch(&cell, &center).unwrap();
    let calls = patch.attempts();
    let single = setup(1, 256).ode_patch(&cell, &center).unwrap();
    assert_eq!(single.attempts(), calls);
    assert_eq!(patch.retries(), 1);
    assert_eq!(single.retries(), 1);
    assert!(calls > 3 && calls < 256);
    let ll = patch.anchor_logs().unwrap();
    assert_eq!(ll.len(), 2);
    assert_eq!(single.anchor_logs().unwrap()[0], ll[0]);
    assert_ne!(ll[0], ll[1]);
    let exact = m.ode_values(&center).unwrap().0;
    for (a, b) in ll.iter().zip(&exact) {
        assert!(
            a.lower() <= b.upper() && b.lower() <= a.upper(),
            "{a:?} {b:?}"
        );
        assert!(a.upper() - a.lower() < 0.001);
    }
    // Both attempts share one budget. No uncharged restart.
    assert_eq!(
        setup(2, calls)
            .ode_patch(&cell, &center)
            .unwrap()
            .anchor_logs()
            .unwrap(),
        ll
    );
    assert!(setup(2, calls - 1).ode_patch(&cell, &center).is_err());
    let scores = patch.scores(&cell).unwrap();
    for mask in 0..16 {
        let p: [f64; 4] = std::array::from_fn(|j| {
            if mask & (1 << j) == 0 {
                cell[j].0
            } else {
                cell[j].1
            }
        });
        for (a, b) in scores.iter().zip(m.ode_values(&p).unwrap().0) {
            assert!(a.bound.lower() <= b.lower() && a.bound.upper() >= b.upper());
        }
    }
}
