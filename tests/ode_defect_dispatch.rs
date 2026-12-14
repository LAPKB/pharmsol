//! Public-API regression for the order of the validated shortcuts.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

#[test]
fn tiny_clocked_transfer_matrix_entry_has_a_precise_normalized_likelihood() {
    // At T=1, x=2^-16 and y/s=4.25*2^-17. Put both observations
    // exactly one conditional SD above the known physical endpoint.
    let model = "\
name = scaled_clock
kind = ode
params = s
states = x, y
outputs = cp, marker
init(x) = 1.0
init(y) = 0.25 * s
dx(x) = -16.0 * x / (1.0 + time)
dx(y) = (4.0 * s * x - 17.0 * y) / (1.0 + time)
out(cp) = x
out(marker) = y / s
";
    let patient = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(1., 1. + 1. / 65536., "cp")
        .observation(1., 1. + 4.25 / 131072., "marker")
        .build();
    let mut errors = Errors::new();
    for label in ["cp", "marker"] {
        errors = errors
            .add(
                label,
                Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    let config = Integration {
        remainder_target: 1e-12,
        ..Default::default()
    };
    let m = RegionalModel::new(model, &Data::new(vec![patient]), &errors, config).unwrap();
    let truth = I::point(-1.) - (I::point(2.) * I::pi()).ln();
    for k in [-80, -48, 0, 48, 80] {
        let s = f64::from_bits(((1023 + k) as u64) << 52);
        let (ll, attempts) = m.ode_values(&[s]).unwrap();
        let value = ll[0];
        assert!(value.lower() <= truth.upper() && value.upper() >= truth.lower());
        assert!(value.upper() - value.lower() < 1e-8, "{k} {value:?}");
        assert!(attempts <= 64, "{k} {attempts}");
    }
}
