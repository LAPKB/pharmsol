#![cfg(feature = "regions")]
use pharmsol::prelude::*;
use pharmsol::regions::{OdeImpulseInput as Input, RegionalModel};
use pharmsol::Censor;

const STAR: &str = r#"
name = driven_star
kind = ode
params = clearance, volume, forward, backward, exponent
covariates = marker, size
states = leaf, root
outputs = cp, tissue, amount
v = volume * size
k = clearance * pow(marker, exponent) / v
dx(leaf) = forward * root - backward * leaf
dx(root) = bolus(load) + infusion(drip) - (k + forward) * root + backward * leaf
out(cp) = root / v
out(tissue) = leaf / volume
out(amount) = root
"#;
type ErrBox = Box<dyn std::error::Error>;

fn model(dsl: &str) -> Result<RegionalModel, ErrBox> {
    let data = Data::new(
        [(1., 2., 2.), (4., 6., 1.)]
            .into_iter()
            .enumerate()
            .map(|(i, (m, n, s))| {
                Subject::builder(i.to_string())
                    .covariate("marker", 0., m)
                    .covariate("marker", 2., n)
                    .covariate("size", 0., s)
                    .bolus(0., 2., "load")
                    .infusion(0., 4., "drip", 2.)
                    .observation(1., 1., "cp")
                    .censored_observation(2., 2., "tissue", Censor::BLOQ)
                    .censored_observation(3., 3., "cp", Censor::ALOQ)
                    .build()
            })
            .collect(),
    );
    let mut errors = AssayErrorModels::new();
    for label in ["cp", "tissue", "amount"] {
        errors = errors.add(
            label,
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.5, 0., 0., 0.), 0.),
        )?;
    }
    Ok(RegionalModel::new(dsl, &data, &errors, Default::default())?)
}
const BOX: [(f64, f64); 5] = [(0.01, 100.), (0.5, 200.), (0., 4.), (0., 3.), (0., 2.)];

#[test]
fn shared_rates_cancel_across_subjects_and_over_time() -> Result<(), ErrBox> {
    let model = model(STAR)?;
    let cone = model.ode_impulse_cone(&BOX)?.unwrap();
    let row = &cone.readings()[0];
    assert_eq!(row.len(), 3);
    assert_eq!((row[0].state, row[0].power), (1, 0));
    assert_eq!((row[1].state, row[1].power), (0, 1));
    assert_eq!(row[1].censor, Censor::BLOQ);
    assert_eq!(row[2].censor, Censor::ALOQ);
    assert!(row[1].log_sd.is_none() && row[1].inv_sd.contains(2.));
    assert!(row[1].mass_upper >= 8. && row[1].mass_upper < 8.001);
    assert!(row[0].decay_upper >= 8. && row[0].decay_upper.is_finite());
    assert!(cone.gain_ratio((0, 0), (0, 1)).is_none());
    assert!(cone.killing_ratio((9, 0), (0, 1)).is_none());
    let g = cone.gain_ratio((0, 2), (1, 2)).unwrap();
    assert!(g.contains(0.5) && g.upper() < 0.50001);
    let r = cone.killing_ratio((0, 2), (1, 2)).unwrap();
    // At fixed exponent x the ratio lies between (1/6)^x/2 and (2/4)^x/2.
    assert!(r.contains(1. / 72.) && r.contains(0.5) && r.upper() < 0.50001);
    let varying = cone.killing_ratio((0, 2), (0, 2)).unwrap();
    assert!(varying.contains(4.) && varying.contains(0.25));
    let mut slab = BOX;
    slab[4] = (1., 2.);
    let narrow = model.ode_impulse_cone(&slab)?.unwrap();
    let r = narrow.killing_ratio((0, 2), (1, 2)).unwrap();
    assert!(r.contains(0.25) && r.upper() < 0.25001);
    // The global transfer and loss bounds apply over the whole input history.
    let mut sent = 0.;
    for input in &row[2].inputs {
        match *input {
            Input::Bolus { age, amount } => {
                assert!(age.contains(3.));
                sent += amount.midpoint();
            }
            Input::Infusion { young, old, rate } => {
                assert!(young.lower() >= 0. && old.upper() <= 3.001);
                sent += rate.midpoint() * (old.midpoint() - young.midpoint());
            }
        }
    }
    assert!((sent - 6.).abs() < 1e-10);
    slab[0] = (0., 0.);
    let zero = model.ode_impulse_cone(&slab)?.unwrap();
    assert_eq!(zero.killing_ratio((0, 2), (1, 2)).unwrap().upper(), 1.);
    Ok(())
}

#[test]
fn structural_failures_are_declined() -> Result<(), ErrBox> {
    // Exact conservation alone does not permit a moving exchange rate.
    for source in [
        STAR.replace("backward * leaf", "backward * marker * leaf"),
        STAR.replace("forward * root", "forward * root * root"),
        STAR.replace("root / v", "root / v + leaf"),
        STAR.replace(
            "backward * leaf\nout(cp)",
            "backward * leaf + 0.000001 * leaf\nout(cp)",
        ),
        STAR.replace("infusion(drip) -", "infusion(drip) + 1.0 * root -"),
    ] {
        assert_ne!(source, STAR);
        assert!(
            model(&source)?.ode_impulse_cone(&BOX)?.is_none(),
            "{source}"
        );
    }
    let mut signed = BOX;
    signed[2] = (-1., 4.);
    assert!(model(STAR)?.ode_impulse_cone(&signed)?.is_none());
    Ok(())
}

#[test]
fn suffix_windows_include_every_later_slab_and_stop_at_resets() -> Result<(), ErrBox> {
    let dsl = r#"
name=window
kind=ode
params=clearance
covariates=marker
states=x
outputs=cp
dx(x)=bolus(load)-clearance*marker*x
out(cp)=x
"#;
    let data = Data::new(vec![Subject::builder("p")
        .covariate("marker", 0., 4.)
        .covariate("marker", 2., 1.)
        .covariate("marker", 4., 2.)
        .covariate("marker", 6., 3.)
        .bolus(0., 2., "load")
        .observation(1., 1., "cp")
        .bolus(2., 2., "load")
        .observation(4., 1., "cp")
        .observation(6., 1., "cp")
        .reset()
        .covariate("marker", 0., 1.)
        .bolus(0., 1., "load")
        .observation(1., 1., "cp")
        .build()]);
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    let m = RegionalModel::new(dsl, &data, &errors, Default::default())?;
    let c = m.ode_impulse_cone(&[(0., 5.)])?.unwrap();
    let r = &c.readings()[0];
    assert_eq!(r.len(), 4);
    assert_eq!(r[0].recent_start(), None);
    assert_eq!(r[1].recent_start(), Some(1));
    assert_eq!(r[2].recent_start(), Some(1));
    assert_eq!(r[3].recent_start(), None);
    for (j, mx) in [(1, 2.), (2, 3.)] {
        let full = c.killing_ratio((0, j), (0, 3)).unwrap();
        let short = c.recent_killing_ratio((0, j), (0, 3), true, false).unwrap();
        assert!(full.contains(4.) && full.contains(1.));
        assert!(short.contains(1.) && short.contains(mx) && short.upper() < mx + 1e-8);
        let back = c.recent_killing_ratio((0, 3), (0, j), false, true).unwrap();
        assert!(back.contains(1. / mx) && back.contains(1.));
        assert!(c.recent_killing_ratio((0, j), (0, 3), true, true).is_none());
    }
    Ok(())
}
