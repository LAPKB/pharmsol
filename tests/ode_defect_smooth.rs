//! All the checks use the public model compiler and the same two-state
//! equations across elementary functions. The equilibrium controls are
//! derived without a numerical ODE integration.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

fn model(field: &str, time: f64) -> RegionalModel {
    let source = format!(
        r#"
name = fast_smooth
kind = ode
params = p, k
states = amount, monitor
outputs = cp
dx(amount) = {field}
dx(monitor) = amount - monitor
out(cp) = amount
"#
    );
    // The first event anchors the ODE clock, even without a dose.
    let patient = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(time, 1., "cp")
        .build();
    let assay = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        &source,
        &Data::new(vec![patient]),
        &assay,
        Integration {
            order: 8,
            remainder_target: 1e-10,
            max_attempts: 512,
        },
    )
    .unwrap()
}

fn likelihood(x: I) -> I {
    -I::point(0.5) * ((I::point(2.) * I::pi()).ln() + (I::ONE - x).square())
}
fn agrees(x: I, y: I, tol: f64) {
    assert!(
        x.is_valid()
            && y.is_valid()
            && x.lower() <= y.upper()
            && y.lower() <= x.upper()
            && x.upper() - x.lower() <= tol,
        "{x:?}, {y:?}, limit {tol}"
    );
}

#[test]
fn stiff_equilibria_and_sensitivities_over_a_box() {
    // x'=k(f(p)-f(x)), x(0)=0. Here 0<=x<=p<0.3. All these f satisfy
    // f'>=1/4, f'<=4, |f''|<=8 on this interval. Thus
    // r=p-x<=p exp(-kt/4) and |1-x_p|<=(1+8kpt)exp(-kt/4).
    // Since x depends on kt only, |x_k|<=4tp exp(-kt/4).
    let functions = [
        "(1.0 + @) * (1.0 + @)",
        "exp(@)",
        "ln(1.0 + @)",
        "sqrt(1.0 + @)",
        "sin(@)",
        "(1.0 - cos(0.5 + @))",
        "pow(1.0 + @,1.25)",
        "exp(@ / (1.0 + @))",
    ];
    let k = 65536.;
    let eps = I::symmetric(1e-120);
    for f in functions {
        let text = format!(
            "k * ({} - {})",
            f.replace('@', "p"),
            f.replace('@', "amount")
        );
        let m = model(&text, 1.);
        let cell = [(0.234375, 0.265625), (0.9375 * k, 1.0625 * k)];
        let patch = m
            .ode_patch(&cell, &[0.25, k])
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        let b = patch.scores(&cell).unwrap();
        agrees(b[0].log.value, likelihood(I::point(0.25)) + eps, 1e-8);
        agrees(b[0].log.gradient[0], I::point(0.75) + eps, 1e-7);
        agrees(b[0].log.gradient[1], eps, 1e-8);
        assert!(patch.attempts() < 256);
        for j in -2..=2 {
            let p = 0.25 + (j as f64) / 128.;
            let expected = likelihood(I::point(p)) + eps;
            for r in [0.9375 * k, k, 1.0625 * k] {
                let obs = patch.scores(&[(p, p), (r, r)]).unwrap()[0].bound;
                agrees(obs, expected, 0.04);
                let (point, work) = m.ode_values(&[p, r]).unwrap();
                agrees(point[0], expected, 1e-8);
                assert!(work < 256);
            }
        }
    }
}

#[test]
fn early_nonstationary_exponential_has_the_right_sign_and_transient() {
    // x'=k(exp(p)-exp(x)). Solve the linear equation for exp(-x).
    let t = 1. / 128.;
    let m = model("k * (exp(p) - exp(amount))", t);
    let domain = [(0.234375, 0.265625), (1984., 2112.)];
    let region = m.ode_patch(&domain, &[0.25, 2048.]).unwrap();
    let solution = |p: I, k: I| {
        let z = p.exp();
        let r = (-k * z * I::point(t)).exp();
        let d = I::ONE + (z - I::ONE) * r;
        let x = p - d.ln();
        let g = I::ONE - r * z * (I::ONE - (z - I::ONE) * k * I::point(t)) / d;
        let h = (z - I::ONE) * r * z * I::point(t) / d;
        (likelihood(x), (I::ONE - x) * g, (I::ONE - x) * h)
    };
    let (a, g, h) = solution(I::point(0.25), I::point(2048.));
    let anchor = region.scores(&domain).unwrap();
    agrees(anchor[0].log.value, a, 1e-8);
    agrees(anchor[0].log.gradient[0], g, 1e-7);
    agrees(anchor[0].log.gradient[1], h, 1e-10);
    for i in -4..=4 {
        for j in -3..=3 {
            let p = 0.25 + i as f64 / 256.;
            let k = 2048. + j as f64 * 20.;
            let (ll, _, _) = solution(I::point(p), I::point(k));
            let x = region.scores(&[(p, p), (k, k)]).unwrap()[0].bound;
            agrees(x, ll, 0.04);
        }
    }
}

#[test]
fn an_unproved_domain_is_not_a_zero_cost_trajectory() {
    for field in [
        "k * (p - ln(amount))",
        "k * (sqrt(amount - p) - amount)",
        "k * (exp(1.0 / amount) - amount)",
    ] {
        let m = model(field, 1.);
        assert!(m.ode_values(&[0.25, 65536.]).is_err());
        assert!(m
            .ode_patch(&[(0.20, 0.30), (65536., 65536.)], &[0.25, 65536.])
            .is_err());
    }
}
