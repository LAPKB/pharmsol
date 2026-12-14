#![cfg(feature = "regions")]
use pharmsol::prelude::*;
use pharmsol::regions::{OdeImpulseCone, RegionalModel};

type ErrBox = Box<dyn std::error::Error>;

fn cone(src: &str, domain: &[(f64, f64)]) -> Result<Option<OdeImpulseCone>, ErrBox> {
    let data = Data::new(
        [1., 3.]
            .iter()
            .enumerate()
            .map(|(i, &scale)| {
                Subject::builder(format!("p{i}"))
                    .covariate("marker", 0., scale)
                    .bolus(0., 2. * scale, "load")
                    .observation(1., 1., "cp")
                    .bolus(2., 4., "load")
                    .observation(4., 1., "cp")
                    .build()
            })
            .collect(),
    );
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
    )?;
    let m = RegionalModel::new(src, &data, &assay, Default::default())?;
    let c = m.ode_path_impulse_cone(domain)?;
    if c.as_ref().is_some_and(|x| {
        x.readings()
            .iter()
            .flatten()
            .any(|r| !r.extra_powers().is_empty())
    }) {
        assert!(m.ode_impulse_cone(domain)?.is_none());
    }
    Ok(c)
}

const TREE: &str = r#"
name=tree
kind=ode
params=a,b,c,r,q
covariates=marker
states=y,x,z,u,w
outputs=cp
dx(x)=bolus(load)-(a+q*marker)*x+r*y
dx(y)=a*x-(b+r+a)*y+r*z+r*w
dx(w)=a*y-r*w
dx(z)=b*y-(c+r)*z+r*u
dx(u)=c*z-r*u
out(cp)=u/marker
"#;

#[test]
fn three_transfer_path_with_feedback_and_one_way_limits() -> Result<(), ErrBox> {
    let mut domain = [(0., 2.), (0., 3.), (0., 4.), (0., 5.), (0., 1.)];
    for backward in [(0., 5.), (0., 0.), (1., 1.)] {
        domain[3] = backward;
        let c = cone(TREE, &domain)?.unwrap();
        assert_eq!(c.input_feedback(), backward.1 > 0.);
        let p = &c.readings()[0][0];
        let q = &c.readings()[1][1];
        assert_eq!((p.state, p.power), (3, 3));
        assert!(p.extra_powers().is_empty() && q.extra_powers().is_empty());
        assert_eq!(q.power, 3);
        // Only x -> y -> z -> u contributes to the product. The
        // y -> w side branch contributes through a diagonal return.
        assert!((4. ..4.000001).contains(&p.mass_upper));
        assert!((4. / 3. ..1.333334).contains(&q.mass_upper));
        assert!(p.decay_upper.is_finite() && p.decay_upper >= 8.);
        let g = c.gain_ratio((0, 0), (1, 1)).unwrap();
        assert!(g.contains(3.) && g.upper() < 3.00001);
    }
    domain[2] = (0., 0.);
    let c = cone(TREE, &domain)?.unwrap();
    assert_eq!(c.readings()[0][0].mass_upper, 0.);
    Ok(())
}

#[test]
fn nonlinear_killing_can_vary_but_exchange_must_stay_shared() -> Result<(), ErrBox> {
    let mm = TREE.replace("q*marker", "q*marker/(1.0+u)");
    let domain = [(1., 1.); 5];
    let c = cone(&mm, &domain)?.unwrap();
    let p = &c.readings()[0][0];
    let q = &c.readings()[1][0];
    assert_eq!(p.power, 3);
    assert!(!p.ordered && !q.ordered);
    // Same state index on two subjects has different admissible amounts.
    let ratio = c.killing_ratio((0, 0), (1, 0)).unwrap();
    assert!(ratio.contains(1. / 9.) && ratio.contains(7. / 3.));
    for moving in ["b*marker", "b/(1.0+w)"] {
        let changed = mm
            .replace("b*y", &format!("{moving}*y"))
            .replace("(b+r+a)", &format!("({moving}+r+a)"));
        assert!(cone(&changed, &domain)?.is_none());
    }
    Ok(())
}

const DIAMOND: &str = r#"
name=diamond
kind=ode
params=a,b,c,d,q
covariates=marker
states=x,y,z,u
outputs=cp
dx(x)=bolus(load)-(a+b+q*marker)*x
dx(y)=a*x-c*y
dx(z)=b*x-d*z
dx(u)=c*y+d*z
out(cp)=u
"#;

#[test]
fn equal_length_route_products_add_and_a_shortcut_keeps_its_own_power() -> Result<(), ErrBox> {
    let domain = [(0., 2.), (0., 3.), (0., 5.), (0., 7.), (0., 1.)];
    let c = cone(DIAMOND, &domain)?.unwrap();
    assert!(!c.input_feedback());
    let r = &c.readings()[0][0];
    assert_eq!(r.power, 2);
    // (2*5 + 3*7) / 2!
    assert!((15.5..15.500001).contains(&r.mass_upper));
    let mixed = DIAMOND
        .replace("(a+b+q", "(a+a+b+q")
        .replace("c*y+d*z", "c*y+d*z+a*x");
    let c = cone(&mixed, &domain)?.unwrap();
    let additional = c.readings()[0][0].extra_powers();
    assert_eq!(additional.len(), 1);
    let (power, scale) = additional[0];
    assert_eq!(power, 2);
    assert!(scale > 0. && scale.is_finite());
    // Direct rate 2 and length-two product mass 15.5. The same
    // normalization must hold at both ages for every patient.
    for r in c.readings().iter().flatten() {
        assert_eq!(r.power, 1);
        assert_eq!(r.extra_powers(), additional);
        let exact = 2. + 15.5 * scale;
        assert!(r.mass_upper >= exact && r.mass_upper < exact + 1e-8);
    }
    Ok(())
}

const CYCLE: &str = r#"
name=cycle
kind=ode
params=a,b,c,d
covariates=marker
states=x,y,z
outputs=cp
dx(x)=bolus(load)-(a+c+marker)*x+b*y+b*z
dx(y)=a*x-(b+c)*y+a*z
dx(z)=c*x+c*y-(b+a)*z
out(cp)=x
"#;

#[test]
fn cycle_balance_is_symbolic_and_survives_parameter_zeros() -> Result<(), ErrBox> {
    let domain = [(0., 4.); 4];
    // Plus and minus cycle products both equal a*b*c.
    let c = cone(CYCLE, &domain)?.unwrap();
    assert!(c.input_feedback());
    assert_eq!(c.readings()[0][0].power, 0);
    // Same nonsingleton interval, independent symbol.
    let broken = CYCLE
        .replace("b*y+b*z", "b*y+d*z")
        .replace("(b+a)*z", "(d+a)*z");
    assert!(cone(&broken, &domain)?.is_none());
    // Positive clockwise cycle with no reverse edges.
    let directed = CYCLE
        .replace("(a+c+marker)*x+b*y+b*z", "(a+marker)*x+b*z")
        .replace("(b+c)*y+a*z", "c*y")
        .replace("c*x+c*y-(b+a)*z", "c*y-b*z");
    assert!(cone(&directed, &domain)?.is_none());
    // This readout has powers one and two in a reversible component.
    let c = cone(&CYCLE.replace("out(cp)=x", "out(cp)=z"), &domain)?.unwrap();
    let y = &c.readings()[0][0];
    assert_eq!(y.power, 1);
    assert_eq!(y.extra_powers()[0].0, 2);
    Ok(())
}

#[test]
fn all_depths_of_a_billion_route_feedforward_graph() -> Result<(), ErrBox> {
    let n = 32;
    let states = (0..n)
        .map(|i| format!("x{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut src = format!("name=paths\nkind=ode\nparams=k\nstates={states}\noutputs=cp\n");
    for i in 0..n {
        let mut dx = if i == 0 {
            "bolus(load)".to_string()
        } else {
            "0.0".to_string()
        };
        for j in 0..i {
            dx.push_str(&format!("+k*x{j}"));
        }
        for _ in i + 1..n {
            dx.push_str(&format!("-k*x{i}"));
        }
        src.push_str(&format!("dx(x{i})={dx}\n"));
    }
    src.push_str("out(cp)=x31\n");
    let c = cone(&src, &[(1., 1.)])?.unwrap();
    let r = &c.readings()[0][0];
    assert!(!c.input_feedback());
    // Each subset of 30 interior vertices gives exactly one simple
    // directed path in increasing order. Depth m has C(30,m-1) paths.
    assert_eq!(r.power, 1);
    assert_eq!(r.extra_powers().len(), 30);
    let (mut count, mut denom, mut expected) = (1., 1., 1.);
    for &(p, scale) in r.extra_powers() {
        count *= f64::from(32 - p) / f64::from(p - 1);
        denom *= f64::from(p);
        expected += count * scale / denom;
    }
    assert!(r.mass_upper >= expected * (1. - 1e-14) && r.mass_upper < expected * (1. + 1e-10));
    Ok(())
}
