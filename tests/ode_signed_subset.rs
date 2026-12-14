//! A two-state transfer block forced by an external state with known flow.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

// The x,y column sums in their block are -loss. The full z column
// sums to m*(k+l)-loss > 0. External z has nonzero r² and r*z0 terms.
const SOURCE: &str = r#"
name = generated_block
kind = ode
params = k, l, r, m, p, q, z0
states = x, y, z
outputs = cp
loss = r / (1 + r * time)
dx(x) = bolus(a) * p - k * x + l * y - loss * x + m * l * z
dx(y) = bolus(b) * q + k * x - l * y - loss * y + m * k * z
dx(z) = bolus(c) * z0 - loss * z
out(cp) = x
"#;

// Factoring (1+r*t) out of the three trajectories leaves constant
// exchange with forcing parallel to the stationary vector (l,k).
fn exact(site: [f64; 7]) -> (I, I) {
    let [k, l, r, m, p, q, z0] = site.map(I::point);
    let s = k + l;
    let u = l * (p + q) / s;
    let mut ll = -I::point(12.) * (I::point(2.) * I::pi()).ln();
    let mut dr = I::ZERO;
    for j in 1..=24 {
        let t = I::point(2. * f64::from(j));
        let den = I::ONE + r * t;
        let x = (u + (p - u) * (-s * t).exp() + m * l * z0 * t) / den;
        ll = ll - I::point(0.5) * x.square();
        dr = dr + x.square() * t / den;
    }
    (ll, dr)
}

fn encloses(outer: I, inner: I) {
    assert!(
        outer.is_valid()
            && inner.is_valid()
            && outer.contains(inner.lower())
            && outer.contains(inner.upper()),
        "{outer:?} misses {inner:?}"
    );
}

#[test]
fn signed_exchange_with_external_forcing_on_finite_boxes() {
    check(SOURCE);
}

#[test]
fn signed_exchange_with_nonlinear_external_state() {
    // z' = -r z²/z0 still gives z(t) = z0/(1+r*t). The full z
    // column now sums to m*(k+l) - 2*r*z/z0, positive on the solution.
    let nonlinear = SOURCE.replace("loss * z", "(r / z0) * z * z");
    assert_ne!(nonlinear, SOURCE);
    check(&nonlinear);
}

fn check(source: &str) {
    let mut subject = Subject::builder("A")
        .bolus(0., 1., "a")
        .bolus(0., 1., "b")
        .bolus(0., 1., "c");
    for j in 1..=24 {
        subject = subject.observation(2. * f64::from(j), 0., "cp");
    }
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let config = Integration {
        order: 10,
        remainder_target: 1e-10,
        max_attempts: 1024,
    };
    let model =
        RegionalModel::new(source, &Data::new(vec![subject.build()]), &errors, config).unwrap();
    // Fixed synthetic control, relative radius 1% in every coordinate.
    let a = [
        9.244927712015201,
        11.35718420923306,
        0.02408144200793188,
        0.03255020645063309,
        0.5084550322602246,
        0.7759802599945473,
        0.8539530318123483,
    ];
    let cell = a.map(|p| (0.99 * p, 1.01 * p));
    let patch = model.ode_patch(&cell, &a).unwrap();
    let root = &patch.scores(&cell).unwrap()[0];
    let (value, dr) = exact(a);
    encloses(root.log.value, value);
    encloses(root.log.gradient[2], dr);
    let width = root.bound.upper() - root.bound.lower();
    assert!(width < 60., "full log-likelihood width {width}");

    // Every orthant is a non-point box. Check both ends of each
    // diagonal and the projected corner, all with the same patch.
    for mask in 0..128usize {
        let corner = std::array::from_fn(|j| {
            if mask & (1 << j) == 0 {
                cell[j].0
            } else {
                cell[j].1
            }
        });
        let child = std::array::from_fn::<_, 7, _>(|j| (a[j].min(corner[j]), a[j].max(corner[j])));
        let truth = exact(corner).0;
        encloses(root.bound, truth);
        let b = patch.centered_scores(&child).unwrap().0[0].bound;
        encloses(b, value);
        encloses(b, truth);
        assert!(b.upper() - b.lower() < 32., "{mask} {b:?}");
        let single = corner.map(|x| (x, x));
        encloses(patch.scores(&single).unwrap()[0].bound, truth);
    }
    // Axis sites isolate diagonal remainder terms, including r².
    for j in 0..7 {
        for p in [cell[j].0, cell[j].1] {
            let mut site = a;
            site[j] = p;
            encloses(
                patch.scores(&site.map(|x| (x, x))).unwrap()[0].bound,
                exact(site).0,
            );
        }
    }
}
