//! Saturation at fast time scales. These use no model-specific enclosure.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(source: &str, subject: Subject, limit: usize) -> RegionalModel {
    let assay = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &assay,
        Integration {
            order: 8,
            remainder_target: 1e-11,
            max_attempts: limit,
        },
    )
    .unwrap()
}
fn saturation(limit: usize) -> RegionalModel {
    let source = r#"
name = fast_saturation
kind = ode
params = p, k
states = amount, monitor
outputs = cp
dx(amount) = infusion(iv) * k * p - k * amount / (1.0 + amount)
dx(monitor) = amount - monitor
out(cp) = amount
"#;
    let subject = Subject::builder("p")
        .infusion(0., 2., "iv", 2.)
        .observation(1., 1., "cp")
        .build();
    model(source, subject, limit)
}

fn overlap(x: I, y: I) {
    assert!(
        x.is_valid() && y.is_valid() && x.lower() <= y.upper() && y.lower() <= x.upper(),
        "{x:?}, {y:?}"
    );
}

#[test]
fn stiff_box_encloses_values_derivatives_and_unseen_subcells() {
    let m = saturation(512);
    for e in [10, 18, 26, 34] {
        let k = 2_f64.powi(e);
        let domain = [(0.21875, 0.28125), (k * 0.875, k * 1.125)];
        let patch = m.ode_patch(&domain, &[0.25, k]).unwrap();
        let base = patch.scores(&domain).unwrap();
        // x∞ = p/(1-p), 0 ≤ x∞-x(1) ≤ x∞ exp(-k(1-p)^2).
        // Differentiate the ODE and use 0 ≤ (1+x)^−2-(1+x∞)^−2 ≤ 2(x∞−x).
        // Then 0 ≤ x∞'−x_p(1) ≤ x∞'(1+2 k x∞) exp(-k(1-p)^2).
        // At t=1, x_k = p - x/(1+x). Here k >= 896, (1-p)^2 >= 0.516,
        // x∞ < 0.4, x∞' < 2. Bound (1+k)exp(-0.516 k) at k=896
        // since it decreases. Both value and slope errors in the log
        // score -0.5*(1-x)^2 + const are then below 1e-170.
        let tail = I::symmetric(1e-170);
        let g = I::point(32.) / I::point(27.);
        overlap(base[0].log.gradient[0], g + tail);
        overlap(base[0].log.gradient[1], tail);
        assert!(base[0].log.gradient[0].magnitude() < 1.3);
        assert!(patch.attempts() < 256);
        for j in -8..=8 {
            let p = 0.25 + (j as f64) / 256.;
            let x = I::point(p) / I::point(1. - p);
            let ll = -((I::point(2.) * I::pi()).ln() + (I::ONE - x).square()) * I::point(0.5);
            for f in [0.875, 0.96875, 1., 1.125] {
                let query = [(p, p), (f * k, f * k)];
                let b = patch.scores(&query).unwrap()[0].bound;
                overlap(b, ll + tail);
                assert!(b.upper() - b.lower() < 0.25, "{e}: {b:?}");
            }
        }
    }
}

#[test]
fn cannot_certify_after_exhausting_the_budget() {
    let k = 2_f64.powi(20);
    assert!(saturation(2)
        .ode_patch(&[(0.20, 0.30), (k, k)], &[0.25, k])
        .is_err());
}
