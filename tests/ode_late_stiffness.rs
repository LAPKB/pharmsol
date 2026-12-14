//! Late stiffening can be intrinsic to time even on a narrow parameter cell.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, OdePatchControl, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

#[test]
fn rapid_late_input_is_not_regional_collapse() {
    // sigma = logistic(64(t - 1/2)), d(1/x)/dt = p sigma'.
    let source = r#"
name = narrow_signal
kind = ode
params = p
states = amount, side
outputs = cp
init(side) = p - 0.499
dx(side) = 0.0 * amount
a = 64.0 * (time - 0.5)
signal = exp(a) / ((1.0 + exp(a)) * (1.0 + exp(a)))
dx(amount) = bolus(iv) - p * 64.0 * signal * amount * amount
out(cp) = amount
"#;
    let patient = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0.6, "cp")
        .build();
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
        )
        .unwrap();
    let model = RegionalModel::new(
        source,
        &Data::new(vec![patient]),
        &errors,
        Integration {
            order: 8,
            remainder_target: 1e-10,
            ..Default::default()
        },
    )
    .unwrap()
    .with_ode_patch_control(OdePatchControl::default())
    .unwrap();
    let (a, b) = (0.484375, 0.515625);
    let patch = model.ode_patch(&[(a, b)], &[0.5]).unwrap();
    let e = I::point(-32.).exp();
    let area = (I::ONE - e) / (I::ONE + e);
    let norm = (I::point(2.) * I::pi()).ln() / I::point(2.) + I::point(0.1).ln();
    for p in [a, 0.5, b] {
        let x = I::ONE / (I::ONE + I::point(p) * area);
        let target = -norm - I::point(0.5) * ((I::point(0.6) - x) / I::point(0.1)).square();
        let z = patch.scores(&[(p, p)]).unwrap()[0].bound;
        assert!(
            target.lower() <= z.upper() && z.lower() <= target.upper(),
            "{target:?}, {z:?}"
        );
    }
}
