#![cfg(feature = "regions")]
//! A nonautonomous nonlinear flow with a moving origin, a variable
//! duration and a parameter-dependent jump. The generic Taylor solver
//! must carry both clock derivatives through the same time polynomial.
use pharmsol::{
    regions::{Integration, Interval as I, OdeScore, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const END: f64 = 1.2;
const SOURCE: &str = r#"
name = delayed_riccati
kind = ode
params = p, delay
states = central
outputs = cp
lag(oral) = delay
dx(central) = p * bolus(oral) + sin(time) * central * central
out(cp) = ln(central)
"#;

fn model(source: &str) -> RegionalModel {
    model_with_target(source, 1e-13)
}

fn model_with_target(source: &str, remainder_target: f64) -> RegionalModel {
    let subject = Subject::builder("0")
        .bolus(0., 1., "oral")
        .observation(END, 1., "cp")
        .build();
    let assay = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let config = Integration {
        order: 10,
        remainder_target,
        max_attempts: 512,
    };
    RegionalModel::new(source, &Data::new(vec![subject]), &assay, config).unwrap()
}

// Independent trigonometric reference. The absolute Taylor remainders
// after degrees 22 (cos) and 23 (sin) are at most 1.25^23 / 23! < 1e-20.
fn trig(x: f64, sine: bool) -> I {
    assert!(x.abs() <= 1.25);
    let x = I::point(x);
    let mut term = if sine { x } else { I::ONE };
    let mut sum = term;
    for k in 1..=11 {
        let n = 2 * k + usize::from(sine);
        term = -term * x.square() / I::point((n * (n - 1)) as f64);
        sum = sum + term;
    }
    sum + I::symmetric(1e-20)
}

struct Reference {
    value: I,
    gradient: [I; 2],
    curvature: [I; 3],
}

// (1/x)' = −sin(t), with x(delay+) = p. Before the first pole,
// F = 1/x(END) = 1/p + cos(END) − cos(delay), and g = ln x = −ln F.
// The measured log density is L=−(1−g)^2/2−ln(2π)/2, so
// L_jk = (1−g) g_jk − g_j g_k. Packed coefficients are half Hessians.
fn reference([p, delay]: [f64; 2]) -> Reference {
    let p = I::point(p);
    let half = I::point(0.5);
    let f = p.reciprocal() + trig(END, false) - trig(delay, false);
    assert!(f.lower() > 0. && delay < END);
    let r = I::ONE + f.ln();
    let df = [-p.square().reciprocal(), trig(delay, true)];
    let dg = df.map(|b| -b / f);
    let second = |j: usize, k: usize, ddf: I| {
        let ddg = df[j] * df[k] / f.square() - ddf / f;
        half * (r * ddg - dg[j] * dg[k])
    };
    Reference {
        value: -half * (r.square() + (I::point(2.) * I::pi()).ln()),
        gradient: dg.map(|g| r * g),
        curvature: [
            second(0, 0, I::point(2.) / (p.square() * p)),
            second(0, 1, I::ZERO),
            second(1, 1, trig(delay, false)),
        ],
    }
}

fn encloses(x: I, y: I) {
    assert!(
        x.is_valid() && y.is_valid() && x.lower() <= y.lower() && y.upper() <= x.upper(),
        "{x:?} versus {y:?}"
    );
}

fn tight(x: I, y: I) {
    encloses(x, y);
    assert!(x.upper() - x.lower() < 1e-8, "loose enclosure {x:?}");
}

fn check_projection(row: &OdeScore, center: [f64; 2], point: [f64; 2]) {
    let [u, v] = std::array::from_fn(|i| I::point(point[i]) - I::point(center[i]));
    let l = &row.log;
    let projected = l.value
        + l.gradient[0] * u
        + l.gradient[1] * v
        + l.curvature[0] * u.square()
        + I::point(2.) * l.curvature[1] * u * v
        + l.curvature[2] * v.square();
    let expected = reference(point).value;
    encloses(projected, expected);
    encloses(row.bound, expected);
}

#[test]
fn clock_origin_duration_and_mixed_variation_match_closed_form() {
    check_derivatives(&model(SOURCE));
}

#[test]
fn narrow_lag_patch_retains_full_gradient_and_hessian_precision() {
    check_derivatives(&model_with_target(SOURCE, 1e-10));
}

fn check_derivatives(m: &RegionalModel) {
    for point in [[0.25, 0.2], [0.375, 0.45], [0.5, 0.7]] {
        let exact = reference(point);
        let cell = point.map(|x| (x, x));
        let patch = m.ode_patch(&cell, &point).unwrap();
        assert!(patch.attempts() > 1);
        let scores = patch.scores(&cell).unwrap();
        let r = &scores[0].log;
        tight(r.value, exact.value);
        tight(m.ode_values(&point).unwrap().0[0], exact.value);
        for j in 0..2 {
            tight(r.gradient[j], exact.gradient[j]);
        }
        for k in 0..3 {
            tight(r.curvature[k], exact.curvature[k]);
        }
        // Omitting the moving origin gives sin(END) in place of
        // sin(delay). Ignoring the variable duration reverses the sign.
        let wrong = exact.gradient[1] * trig(END, true) / trig(point[1], true);
        assert!(wrong.upper() < r.gradient[1].lower() && r.gradient[1].upper() < 0.);
        assert!(r.curvature[1].upper() < 0.);
    }
}

#[test]
fn one_patch_covers_joint_variation_including_off_anchor_children() {
    let m = model(SOURCE);
    let full = [(0.25, 0.5), (0.2, 0.7)];
    let center = [0.375, 0.45];
    let patch = m.ode_patch(&full, &center).unwrap();
    for cell in [
        full,
        [(0.25, 0.3125), (0.5, 0.7)],
        [(0.4375, 0.5), (0.2, 0.35)],
    ] {
        let scores = patch.scores(&cell).unwrap();
        let [(a, b), (l, h)] = cell;
        for p in [a, a.midpoint(b), b] {
            for delay in [l, l.midpoint(h), h] {
                check_projection(&scores[0], center, [p, delay]);
            }
        }
    }
}

#[test]
fn pole_before_sample_cannot_be_crossed_by_the_formal_reciprocal() {
    // At p=2, delay=0.2 the analytic continuation has F(END)<0.
    // Read the state itself, so no log-domain check can hide a missed pole.
    let m = model(&SOURCE.replace("ln(central)", "central"));
    let f = I::point(0.5) + trig(END, false) - trig(0.2, false);
    assert!(f.upper() < 0.);
    assert!(m.ode_values(&[0.5, 0.2]).is_ok());
    assert!(m.ode_values(&[2., 0.2]).is_err());
    assert!(m.ode_patch(&[(0.5, 2.), (0.2, 0.25)], &[0.5, 0.2]).is_err());
}

#[test]
fn observation_on_the_lag_face_must_not_see_the_jump() {
    let m = model(SOURCE);
    // At a true tie the pre-dose log would require ln(0).
    assert!(m.ode_values(&[0.5, END]).is_err());
    assert!(m.ode_patch(&[(0.4, 0.5), (1., END)], &[0.5, 1.]).is_err());
}
