#![cfg(feature = "regions")]
use pharmsol::prelude::*;
use pharmsol::regions::{Interval as I, OdeImpulseInput as Input, RegionalModel};

type Error = Box<dyn std::error::Error>;
const MM: &str = r#"
name=positive_removal
kind=ode
params=vm, half, vol, available
states=x
outputs=cp
init(x)=1.0
c=max(x,0.0)/vol
dx(x)=available*bolus(load)+infusion(drip)-vm*c/(half+c)
out(cp)=x/vol
"#;
const FIX: [(f64, f64); 4] = [(2., 2.), (1., 1.), (2., 2.), (0.5, 0.5)];

fn build(src: &str, patients: Vec<Subject>) -> Result<RegionalModel, Error> {
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    Ok(RegionalModel::new(
        src,
        &Data::new(patients),
        &errors,
        Default::default(),
    )?)
}
fn history(id: &str) -> Subject {
    Subject::builder(id)
        .bolus(0., 4., "load")
        .infusion(0., 6., "drip", 3.)
        .infusion(1., 4., "drip", 2.)
        .observation(0.5, 1., "cp")
        .observation(2., 1., "cp")
        .observation(4., 1., "cp")
        .reset()
        .missing_observation(0., "cp")
        .observation(2., 1., "cp")
        .reset()
        .observation(2., 1., "cp")
        .build()
}

#[test]
fn positive_feedback_encloses_partial_overlapping_and_reset_exposures() -> Result<(), Error> {
    let m = build(MM, vec![history("p"), history("q")])?;
    let c = m.ode_impulse_cone(&FIX)?.unwrap();
    for (k, &amount) in [4., 9., 13., 1.].iter().enumerate() {
        let r = &c.readings()[0][k];
        assert!(r.ordered);
        let total = r.inputs.iter().fold(I::ZERO, |z, input| {
            z + match *input {
                Input::Bolus { amount, .. } => amount,
                Input::Infusion { old, young, rate } => (old - young) * rate,
            }
        });
        assert!(total.contains(amount));
        assert!(r.killing.contains(1.) && r.killing.contains(2. / (2. + amount)));
        assert!(r.killing.lower() > 2. / (2. + amount) - 1e-10);
        let ratio = c.killing_ratio((0, k), (1, k)).unwrap();
        assert!(ratio.contains((2. + amount) / 2.) && ratio.contains(2. / (2. + amount)));
        // Identical state *ranges* still permit different instantaneous
        // losses. Only a separate, ordered state comparison can cancel them.
        assert!(c.scalar_contrast((0, k), (1, k), 1.).is_some());
    }
    let instant = &c.readings()[0][4];
    assert_eq!(instant.killing, I::ZERO);
    assert!(!instant.ordered);
    for (q, v) in [(0., 0.), (0., 3.)] {
        let mut box_ = FIX;
        box_[0] = (q, v);
        let c = m.ode_impulse_cone(&box_)?.unwrap();
        assert!(c.readings()[0][1].killing.contains(0.));
        let ratio = c.killing_ratio((0, 1), (1, 1)).unwrap();
        assert!(ratio.contains(1.));
        if v == 0. {
            assert!(ratio.upper() <= 1.);
        }
    }
    Ok(())
}

#[test]
fn sign_and_state_domain_checks_precede_any_cancellation() -> Result<(), Error> {
    for (index, range) in [
        (0, (-1., 2.)),
        (1, (0., 1.)),
        (2, (0., 2.)),
        (3, (-0.5, 0.5)),
    ] {
        let mut domain = FIX;
        domain[index] = range;
        assert!(build(MM, vec![history("p")])?
            .ode_impulse_cone(&domain)?
            .is_none());
    }
    for text in [
        MM.replace("half+c", "half-c"),
        MM.replace("half+c", "half-c").replace("vm*c", "0.0*vm*c"),
        MM.replace("vm*c/(half+c)", "vm*c*sqrt(x)"),
        MM.replace("out(cp)=x/vol", "out(cp)=ln(1.0+x/vol)"),
    ] {
        assert_ne!(text, MM);
        assert!(build(&text, vec![history("p")])?
            .ode_impulse_cone(&FIX)?
            .is_none());
    }
    let source = MM.replace("(half+c)", "((half+c)*(half+c))");
    let c = build(&source, vec![history("p")])?
        .ode_impulse_cone(&FIX)?
        .unwrap();
    assert!(!c.readings()[0][0].ordered);
    assert!(c.scalar_contrast((0, 1), (0, 0), 1.).is_none());
    Ok(())
}

#[test]
fn scalar_comparisons_survive_an_exact_nonautonomous_quadratic_flow() -> Result<(), Error> {
    let dsl = r#"
name=quadratic
kind=ode
params=ke
covariates=size
states=x
outputs=cp
dx(x)=bolus(iv)-ke*(1.0+time)*x*x/size
out(cp)=x/size
"#;
    let calendar = [(1., 2., 0.125), (10., 0.5, 2.), (0.5, 4., 3.), (1., 2., 1.)];
    let m = build(
        dsl,
        calendar
            .iter()
            .enumerate()
            .map(|(i, &(dose, v, t))| {
                Subject::builder(i.to_string())
                    .covariate("size", 0., v)
                    .bolus(0., dose, "iv")
                    .observation(t, 1., "cp")
                    .build()
            })
            .collect(),
    )?;
    let c = m.ode_impulse_cone(&[(0., 4.)])?.unwrap();
    let value = |i: usize, k: f64| {
        let (dose, v, t) = calendar[i];
        dose / (v + k * dose * (t + 0.5 * t * t))
    };
    let mut active = 0;
    for i in 0..calendar.len() {
        for j in 0..calendar.len() {
            let pair = ((i, 0), (j, 0));
            for scale in [0.01, 0.125, 0.5, 1., 2., 8., 100.] {
                let (s, b) = c.scalar_contrast(pair.0, pair.1, scale).unwrap();
                for k in [0., 1e-12, 0.1, 0.25, 0.75, 2., 4.] {
                    assert!(value(i, k) <= s * value(j, k) + b + 1e-12);
                }
                if i != j && b < 1e-8 {
                    active += 1;
                }
            }
            for bad in [0., -1., f64::INFINITY, f64::NAN] {
                assert!(c.scalar_contrast(pair.0, pair.1, bad).is_none());
            }
        }
    }
    assert!(active > 0);
    Ok(())
}

#[test]
fn nonlinear_center_with_feedback_keeps_the_exchange_matrix_fixed() -> Result<(), Error> {
    let source = r#"
name=exchange
kind=ode
params=vm, half, a, b
states=x,hidden
outputs=cp
dx(x)=bolus(load)+infusion(drip)-vm*x/(half+hidden)-a*x+b*hidden
dx(hidden)=a*x-b*hidden
out(cp)=x
"#;
    let m = build(source, vec![history("p")])?;
    let domain = [(0., 2.), (1., 1.), (0., 2.), (0., 2.)];
    let c = m.ode_impulse_cone(&domain)?.unwrap();
    let x = &c.readings()[0][0];
    assert!(!x.ordered && x.killing.contains(0.) && x.killing.contains(2.));
    assert!(c.scalar_contrast((0, 0), (0, 1), 1.).is_none());
    for varied in [
        source.replace("a*x", "a*x*x"),
        source.replace("a*x", "a*x*(1.0+time)"),
    ] {
        assert!(build(&varied, vec![history("p")])?
            .ode_impulse_cone(&domain)?
            .is_none());
    }
    Ok(())
}

#[test]
fn feedback_product_order_does_not_change_the_elimination_column() -> Result<(), Error> {
    let source = r#"
name=feedback
kind=ode
params=k,q
states=y,x
outputs=cp
dx(x)=bolus(load)+infusion(drip)-k*x-(q*y)*x
dx(y)=k*x
out(cp)=x
"#;
    let domain = [(0., 2.), (0., 3.)];
    for expression in [
        "(q*y)*x", "x*(q*y)", "(q*x)*y", "y*(q*x)", "q*(x*y)", "q*(y*x)",
    ] {
        let src = source.replace("(q*y)*x", expression);
        let m = build(&src, vec![history("p")])?;
        let c = m
            .ode_impulse_cone(&domain)?
            .unwrap_or_else(|| panic!("{expression}"));
        let r = &c.readings()[0][0];
        assert_eq!((r.state, r.power), (1, 0));
        assert!(r.killing.contains(0.) && r.killing.contains(12.));
        assert!(!r.ordered);
    }
    // A gain instead of a loss, a pole at zero or a moving secondary
    // compartment remains unsupported regardless of representation.
    for src in [
        source.replace("-(q*y)*x", "+(q*y)*x"),
        source.replace("(q*y)*x", "(q*y)*x/y"),
        source.replace("dx(y)=k*x", "dx(y)=k*x-(q*x)*y"),
    ] {
        assert!(build(&src, vec![history("p")])?
            .ode_impulse_cone(&domain)?
            .is_none());
    }
    Ok(())
}
