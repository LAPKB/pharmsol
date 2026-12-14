//! Synthetic checks of the contracted residual proof. Closed forms for
//! point values, anchor derivatives and all corners avoid depending on the
//! full-matrix implementation as the only oracle.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, OdeAffineResidual, OdeScore, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};
use std::{f64::consts::TAU, time::Instant};

fn model(source: &str, patients: Vec<Subject>, cfg: Integration) -> RegionalModel {
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &Data::new(patients), &errors, cfg).unwrap()
}
fn encloses(x: I, y: f64) {
    let tol = 5e-14 * (1. + y.abs());
    assert!(
        x.is_valid() && x.lower() - tol <= y && x.upper() + tol >= y,
        "{x:?} excludes {y}"
    );
}
fn narrow(x: I, y: f64) {
    encloses(x, y);
    assert!(x.upper() - x.lower() < 1e-7 * (1. + y.abs()), "{x:?}");
}
fn enclose(row: &OdeAffineResidual, v: &[I]) -> I {
    assert_eq!(v.len(), row.gradient.len());
    row.gradient
        .iter()
        .zip(v)
        .fold(row.value + row.remainder, |s, (&g, &d)| s + g * d)
}
fn polynomial(s: &OdeScore, v: &[I]) -> I {
    let c = &s.log;
    assert_eq!(c.gradient.len(), v.len());
    assert_eq!(c.curvature.len(), v.len() * (v.len() + 1) / 2);
    let mut total = c.value;
    let mut next = 0;
    for (i, &x) in v.iter().enumerate() {
        total = total + c.gradient[i] * x;
        for (j, &y) in v.iter().enumerate().skip(i) {
            total = total
                + c.curvature[next]
                    * if i == j {
                        x.square()
                    } else {
                        I::point(2.) * x * y
                    };
            next += 1;
        }
    }
    total
}

const NONLINEAR: &str = r#"
name = quadratic
kind = ode
params = dose, loss, shape, vol, amplitude, decay, offset, scale
states = amount
outputs = cp
init(amount) = dose
dx(amount) = -loss * amount * amount
out(cp) = pow(amount / vol, shape) + amplitude * exp(-decay * time) + offset + scale * amount
"#;
const SITE: [f64; 8] = [2., 0.25, 1.3, 1.5, 0.5, 0.3, 0.25, 0.1];
const TIMES: [f64; 4] = [0., 0.25, 1., 2.];
fn observations() -> Subject {
    let mut p = Subject::builder("p");
    for t in TIMES {
        p = p.observation(t, 1., "cp");
    }
    p.build()
}
fn truth(p: [f64; 8], t: f64) -> (f64, [f64; 8]) {
    let [dose, loss, shape, vol, amp, decay, offset, scale] = p;
    let x = dose / (1. + dose * loss * t);
    let h = (x / vol).powf(shape);
    let d = shape * h / x + scale;
    let e = (-decay * t).exp();
    (
        1. - (h + amp * e + offset + scale * x),
        [
            -d * (x / dose).powi(2),
            d * t * x * x,
            -h * (x / vol).ln(),
            shape * h / vol,
            -e,
            t * amp * e,
            -1.,
            -x,
        ],
    )
}

#[test]
fn eight_parameters_all_256_corners_and_nonlinear_derivatives() {
    let m = model(NONLINEAR, vec![observations()], Default::default());
    let bounds = SITE.map(|x| (x - 0.02, x + 0.03));
    let p = m.ode_contracted_patch(&bounds, &SITE).unwrap();
    assert_eq!(p.bounds(), bounds);
    assert_eq!(p.anchor(), SITE);
    assert!(p.attempts() > 0);
    narrow(p.normalizer(), 0.5 * TAU.ln());
    assert_eq!(p.rows()[0].len(), TIMES.len());
    let mut ll = 0.;
    for (r, t) in p.rows()[0].iter().zip(TIMES) {
        let (z, g) = truth(SITE, t);
        narrow(r.value, z);
        assert!(r.remainder.contains(0.));
        assert_eq!(r.gradient.len(), 8);
        for (&x, y) in r.gradient.iter().zip(g) {
            narrow(x, y);
        }
        ll -= 0.5 * (TAU.ln() + z * z);
    }
    narrow(p.anchor_logs().unwrap()[0], ll);
    let whole = p.scores(&bounds).unwrap();
    for code in 0..256 {
        let point = std::array::from_fn(|i| {
            if (code >> i) & 1 == 0 {
                bounds[i].0
            } else {
                bounds[i].1
            }
        });
        let sub = point.map(|x| (x, x));
        let v = p.displacement(&sub).unwrap();
        let mut ll = 0.;
        for (r, t) in p.rows()[0].iter().zip(TIMES) {
            let (z, _) = truth(point, t);
            encloses(enclose(r, &v), z);
            ll -= 0.5 * (TAU.ln() + z * z);
        }
        encloses(p.logs(&sub).unwrap()[0], ll);
        for s in [&whole[0], &p.scores(&sub).unwrap()[0]] {
            encloses(s.bound, ll);
            encloses(polynomial(s, &v), ll);
        }
    }
    assert!(p.logs(&[(0., 1.); 8]).is_err());
    assert!(p.logs(&bounds[..7]).is_err());
    assert!(m.ode_contracted_patch(&bounds, &[0.; 8]).is_err());
}

#[test]
fn tilted_chart_preserves_the_physical_derivatives_and_noncentral_images() {
    let m = model(NONLINEAR, vec![observations()], Default::default());
    let mut matrix = vec![vec![0.; 8]; 8];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = 0.1;
        row[(i + 1) % 8] = -0.05;
    }
    matrix[7].fill(0.); // A singular chart still has a well-defined image.
    let image = |z: [f64; 8]| {
        std::array::from_fn(|i| {
            matrix[i]
                .iter()
                .zip(z)
                .fold(SITE[i], |s, (&a, x)| s + a * x)
        })
    };
    let anchor = [0.031; 8];
    let cell = [(-0.2, 0.1); 8];
    let p = m
        .ode_contracted_chart_patch(&cell, &anchor, &SITE, &matrix)
        .unwrap();
    let corner = [-0.2; 8];
    let exact = TIMES
        .iter()
        .map(|&t| -0.5 * (TAU.ln() + truth(image(corner), t).0.powi(2)))
        .sum::<f64>();
    let v = p.displacement(&corner.map(|x| (x, x))).unwrap();
    let whole = p.scores(&cell).unwrap();
    encloses(polynomial(&whole[0], &v), exact);
    encloses(whole[0].bound, exact);
    for (r, t) in p.rows()[0].iter().zip(TIMES) {
        let (z, g) = truth(image(anchor), t);
        narrow(r.value, z);
        for (i, &c) in r.gradient.iter().enumerate() {
            narrow(c, g.iter().zip(&matrix).map(|(&v, row)| v * row[i]).sum());
        }
        for point in [
            [-0.2; 8],
            [0.1; 8],
            [-0.2, 0.1, -0.1, 0., 0.025, -0.12, 0.02, 0.09],
        ] {
            let v = p.displacement(&point.map(|x| (x, x))).unwrap();
            encloses(enclose(r, &v), truth(image(point), t).0);
        }
    }
    assert!(m
        .ode_contracted_chart_patch(&cell, &anchor, &SITE, &matrix[..7])
        .is_err());
    matrix[1][1] = f64::NAN;
    assert!(m
        .ode_contracted_chart_patch(&cell, &anchor, &SITE, &matrix)
        .is_err());
}

const WASH: &str = r#"
name = washout
kind = ode
params = initial
states = amount
outputs = cp
init(amount) = initial * initial
dx(amount) = -amount
out(cp) = amount * exp(25.0)
"#;

#[test]
fn signed_transition_retains_stable_value_gradient_and_remainder() {
    let p = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(25., 0., "cp")
        .build();
    let m = model(
        WASH,
        vec![p],
        Integration {
            order: 15,
            remainder_target: 1e-20,
            ..Default::default()
        },
    );
    let patch = m.ode_contracted_patch(&[(0.5, 1.5)], &[1.]).unwrap();
    let r = &patch.rows()[0][0];
    narrow(r.value, -1.);
    narrow(r.gradient[0], -2.);
    assert!(r.remainder.magnitude() < 0.251, "{:?}", r.remainder);
    for site in [0.5_f64, 0.7, 1., 1.25, 1.5] {
        let v = patch.displacement(&[(site, site)]).unwrap();
        encloses(enclose(r, &v), -site * site);
    }
}

const COUPLED: &str = r#"
name = nonlinear_transfer
kind = ode
params = a, b, transfer, back, vol, shape, fraction, initial
covariates = mass
states = x, y
outputs = cp
init(y) = initial
dx(x) = fraction * bolus(load) + infusion(drip) - a*x - transfer*x*y + back*y
dx(y) = transfer*x*y - back*y - b*y / (1.0 + x / vol)
out(cp) = pow(y, shape) + x / (vol * mass)
"#;
const COUPLED_POINT: [f64; 8] = [0.4, 0.2, 0.1, 0.3, 2., 1.2, 0.8, 0.7];
fn coupled(id: &str, amount: f64) -> Subject {
    Subject::builder(id)
        .bolus(0., amount, "load")
        .covariate("mass", 0., 1.)
        .covariate("mass", 2., 1.1)
        .infusion(0.25, 0.5, "drip", 0.5)
        .observation(0.5, 1., "cp")
        .censored_observation(0.75, 1.4, "cp", Censor::BLOQ)
        .observation_with_error(1., 1.25, "cp", ErrorPoly::new(2., 0., 0., 0.), Censor::None)
        .censored_observation(2., 0.5, "cp", Censor::ALOQ)
        .build()
}
#[test]
fn coupled_flow_and_censor_tails_agree_with_independent_scalar_replay() {
    let m = model(
        COUPLED,
        vec![coupled("a", 2.), coupled("b", 3.)],
        Default::default(),
    );
    let bounds = COUPLED_POINT.map(|x| (x - 0.005, x + 0.005));
    let p = m.ode_contracted_patch(&bounds, &COUPLED_POINT).unwrap();
    let whole = p.scores(&bounds).unwrap();
    assert_eq!(p.rows().len(), 2);
    assert!(p.rows()[0][1].log_sd.is_none() && p.rows()[0][3].log_sd.is_none());
    narrow(p.rows()[0][2].log_sd.unwrap(), 2_f64.ln());
    for k in [0, 1, 7, 85, 125, 170, 255] {
        let point = std::array::from_fn::<_, 8, _>(|i| {
            if (k >> i) & 1 == 0 {
                bounds[i].0
            } else {
                bounds[i].1
            }
        });
        let child = point.map(|x| (x, x));
        let logs = p.logs(&child).unwrap();
        let scores = p.scores(&child).unwrap();
        let v = p.displacement(&child).unwrap();
        let direct = m.ode_values(&point).unwrap().0;
        for (j, (x, y)) in logs.into_iter().zip(direct).enumerate() {
            assert!(
                x.lower() <= y.lower() && y.upper() <= x.upper(),
                "{x:?} and {y:?}"
            );
            for s in [&scores[j], &whole[j]] {
                for bound in [s.bound, polynomial(s, &v)] {
                    assert!(
                        bound.lower() <= y.lower() && y.upper() <= bound.upper(),
                        "{bound:?} and {y:?}"
                    );
                }
            }
        }
    }
    let full = m.ode_patch(&bounds, &COUPLED_POINT).unwrap();
    for (x, y) in p
        .anchor_logs()
        .unwrap()
        .into_iter()
        .zip(full.anchor_logs().unwrap())
    {
        assert!((x - y).contains(0.));
    }
}

#[test]
fn variable_exponent_in_the_field_and_a_rational_denominator_preserve_slopes() {
    let source = r#"
name = power_loss
kind = ode
params = amount0, speed, degree
states = x
outputs = cp
init(x) = amount0
dx(x) = -speed * pow(x, degree)
out(cp) = x
"#;
    let rational = source.replace("-speed * pow(x, degree)", "speed / (1.0 + degree * x)");
    for (field, power) in [(source, true), (rational.as_str(), false)] {
        let exact = |[x0, k, h]: [f64; 3], t: f64| {
            if power {
                // x^(1-h) = x0^(1-h) + (h-1)kt. Retain the derivative
                // of both the base and exponent of this explicit solution.
                let r = 1. - h;
                let p = x0.powf(r);
                let s = p - r * k * t;
                let x = s.powf(1. / r);
                (
                    x,
                    [
                        x * p / (x0 * s),
                        -x * t / s,
                        x * (s.ln() / (r * r) + (k * t - p * x0.ln()) / (r * s)),
                    ],
                )
            } else {
                // x+h*x²/2 = x0+h*x0²/2 + kt.
                let s = ((1. + h * x0).powi(2) + 2. * h * k * t).sqrt();
                let x = (s - 1.) / h;
                (x, [(1. + h * x0) / s, t / s, 0.5 * (x0 * x0 - x * x) / s])
            }
        };
        let m = model(field, vec![observations()], Default::default());
        let anchor = [1.6, 0.2, 1.25];
        let bounds = [(1.58, 1.63), (0.19, 0.22), (1.2, 1.3)];
        let patch = m.ode_contracted_patch(&bounds, &anchor).unwrap();
        let score = patch.scores(&bounds).unwrap();
        for (row, t) in patch.rows()[0].iter().zip(TIMES) {
            let (x, g) = exact(anchor, t);
            narrow(row.value, 1. - x);
            for (&u, v) in row.gradient.iter().zip(g) {
                narrow(u, -v);
            }
        }
        for code in 0..27 {
            let point = std::array::from_fn(|i| {
                let (l, h) = bounds[i];
                [l, anchor[i], h][code / 3usize.pow(i as u32) % 3]
            });
            let v = patch.displacement(&point.map(|x| (x, x))).unwrap();
            let mut ll = 0.;
            for (row, t) in patch.rows()[0].iter().zip(TIMES) {
                let z = 1. - exact(point, t).0;
                encloses(enclose(row, &v), z);
                ll -= 0.5 * (TAU.ln() + z * z);
            }
            encloses(score[0].bound, ll);
            encloses(polynomial(&score[0], &v), ll);
        }
    }
}

#[test]
fn event_ties_repeated_occasions_and_extreme_censor_tails() {
    let source = r#"
name = events
kind = ode
params = k, fraction
states = x
outputs = cp
dx(x) = fraction * bolus(load) - k*x
out(cp) = x
"#;
    let s = Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(0., 1., "cp")
        .censored_observation(1., -120., "cp", Censor::BLOQ)
        .reset()
        .bolus(0., 3., "load")
        .observation(0., 1., "cp")
        .censored_observation(1., 120., "cp", Censor::ALOQ)
        .build();
    let m = model(source, vec![s], Default::default());
    let bounds = [(0.3, 0.35), (0.8, 0.9)];
    let point = [0.325, 0.85];
    let p = m.ode_contracted_patch(&bounds, &point).unwrap();
    let rows = &p.rows()[0];
    assert_eq!(rows.len(), 4);
    // Both same-time samples precede the dose. The second occasion
    // starts from zero and contributes to the same patient's score.
    for j in [0, 2] {
        narrow(rows[j].value, 1.);
    }
    let decay = (-point[0]).exp();
    narrow(rows[1].value, -120. - 2. * point[1] * decay);
    narrow(rows[3].value, -120. + 3. * point[1] * decay);
    let whole = p.scores(&bounds).unwrap();
    for site in [point, [0.3, 0.9], [0.35, 0.8]] {
        let cell = site.map(|x| (x, x));
        let v = p.displacement(&cell).unwrap();
        let direct = m.ode_values(&site).unwrap().0[0];
        for bound in [
            whole[0].bound,
            polynomial(&whole[0], &v),
            p.logs(&cell).unwrap()[0],
        ] {
            assert!((bound - direct).contains(0.), "{bound:?} vs {direct:?}");
        }
    }
}

#[test]
fn singular_starts_moving_clocks_poles_and_budgets_are_unresolved() {
    let p = || {
        Subject::builder("p")
            .observation(0., 1., "cp")
            .observation(1., 1., "cp")
            .build()
    };
    let singular = WASH
        .replace("initial * initial", "0.0")
        .replace("= -amount", "= initial * sqrt(amount)");
    let pole = WASH.replace("initial * initial", "1.0 / (initial - 1.0)");
    for src in [singular, pole] {
        let m = model(&src, vec![p()], Default::default());
        assert!(m.ode_contracted_patch(&[(0.9, 1.1)], &[1.]).is_err());
    }
    let src = WASH.replace(
        "dx(amount) = -amount",
        "lag(load) = initial\ndx(amount) = bolus(load) - amount",
    );
    let s = Subject::builder("m")
        .bolus(0., 1., "load")
        .observation(2., 1., "cp")
        .build();
    let moving = model(&src, vec![s], Default::default());
    assert!(moving.ode_contracted_patch(&[(0.9, 1.1)], &[1.]).is_err());
    let budget = model(
        WASH,
        vec![p()],
        Integration {
            max_attempts: 1,
            ..Default::default()
        },
    );
    assert!(budget.ode_contracted_patch(&[(1., 1.)], &[1.]).is_err());
}

#[test]
#[ignore = "local synthetic timing check"]
fn timing_contracted_and_matrix_solver() {
    let m = model(
        COUPLED,
        vec![coupled("a", 2.), coupled("b", 3.)],
        Default::default(),
    );
    let bounds = COUPLED_POINT.map(|x| (x - 0.005, x + 0.005));
    for _ in 0..3 {
        let start = Instant::now();
        let a = m.ode_contracted_patch(&bounds, &COUPLED_POINT).unwrap();
        let elapsed = start.elapsed();
        let start = Instant::now();
        let b = m.ode_patch(&bounds, &COUPLED_POINT).unwrap();
        eprintln!(
            "8D contracted {} trials {elapsed:?}, full {} trials {:?}",
            a.attempts(),
            b.attempts(),
            start.elapsed()
        );
        eprintln!(
            "Whole box LL ranges contracted {:?}, contracted scores {:?}, full {:?}",
            a.logs(&bounds).unwrap(),
            a.scores(&bounds)
                .unwrap()
                .iter()
                .map(|s| s.bound)
                .collect::<Vec<_>>(),
            b.scores(&bounds)
                .unwrap()
                .iter()
                .map(|s| s.bound)
                .collect::<Vec<_>>()
        );
    }
}
