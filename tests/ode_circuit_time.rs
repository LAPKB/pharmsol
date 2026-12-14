#![cfg(feature = "regions")]
//! Temporal variation in an ordered transfer integral must survive both
//! parameter differentiation and the time-discretization enclosure.
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const OPPOSING: &str = r#"
name = time_weight
kind = ode
params = p, q
states = a,b
outputs = y
dx(a) = bolus(iv) + p*a
dx(b) = q*time*a - p*b
out(y) = b
"#;

fn model(source: &str, s: Subject) -> RegionalModel {
    let e = AssayErrorModels::new()
        .add(
            "y",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &Data::new(vec![s]), &e, Default::default()).unwrap()
}
fn one() -> Subject {
    Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build()
}
fn contains(x: I, y: f64) {
    assert!(x.is_valid() && x.contains(y), "{x:?} excludes {y:.17}");
}

#[test]
fn opposing_derivatives_of_a_signed_weighted_moment() {
    // b(1) = q ∫_0^1 w(t) exp(p(2t−1)) dt. At p=0 the derivative
    // of the unweighted moment vanishes. The weighted one need not.
    for (w, mean, first, second) in [
        ("time", 0.5, 1. / 6., 1. / 6.),
        ("(1.0-time)", 0.5, -1. / 6., 1. / 6.),
        ("(time-0.5)", 0., 1. / 6., 0.),
    ] {
        let c = model(&OPPOSING.replace("time*a", &format!("{w}*a")), one())
            .ode_circuit()
            .unwrap()
            .unwrap();
        for q in [1., 0., -2.] {
            let cell = [(0., 0.), (q, q)];
            let patch = c.patch(&cell, &[0., q]).unwrap();
            let rows = patch.measured().unwrap();
            // The residual is minus the prediction. The curvature
            // stores one half of the Hessian, including mixed terms.
            let z = &rows[0].readings[0].1;
            contains(z.value, -q * mean);
            contains(z.gradient[0], -q * first);
            contains(z.gradient[1], -mean);
            contains(z.curvature[0], -q * second / 2.);
            contains(z.curvature[1], -first / 2.);
            contains(z.curvature[2], 0.);
        }
    }
}

#[test]
fn zero_weight_can_have_nonconstant_gain_derivatives() {
    let c = model(OPPOSING, one()).ode_circuit().unwrap().unwrap();
    let patch = c.patch(&[(0., 0.); 2], &[0., 0.]).unwrap();
    let rows = patch.measured().unwrap();
    contains(rows[0].readings[0].1.curvature[1], -1. / 12.);
}

#[test]
fn signed_moment_propagates_curvature_of_opposing_rates() {
    // p² replaces p, so only the second derivative of the rates enters.
    let src = OPPOSING.replace("p*a", "p*p*a").replace("p*b", "p*p*b");
    let c = model(&src, one()).ode_circuit().unwrap().unwrap();
    let patch = c.patch(&[(0., 0.), (1., 1.)], &[0., 1.]).unwrap();
    let rows = patch.measured().unwrap();
    contains(rows[0].readings[0].1.curvature[0], -1. / 6.);
}

#[test]
fn opposing_rates_and_reversed_drift() {
    let src = OPPOSING
        .replace("outputs = y", "outputs = y\ncovariates = wt")
        .replace("q*time", "q*wt");
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .covariate("wt", 0., 1.)
        .covariate("wt", 1., 0.)
        .observation(1., 0., "y")
        .build();
    let c = model(&src, s).ode_circuit().unwrap().unwrap();
    let patch = c.patch(&[(0., 0.), (1., 1.)], &[0., 1.]).unwrap();
    let rows = patch.measured().unwrap();
    contains(rows[0].readings[0].1.gradient[0], 1. / 6.);
}

fn sharp(x: I, y: f64) {
    contains(x, y);
    assert!(x.upper() - x.lower() < 5e-11, "{x:?}");
}

#[test]
fn first_moment_integrates_a_line_even_at_coincident_rates() {
    for (w, mean, first, second) in [
        ("time", 0.5, 1. / 6., 1. / 6.),
        ("(1.0-time)", 0.5, -1. / 6., 1. / 6.),
        ("(time-0.5)", 0., 1. / 6., 0.),
    ] {
        let c = model(&OPPOSING.replace("time*a", &format!("{w}*a")), one())
            .ode_circuit_panels(1)
            .unwrap()
            .unwrap();
        for q in [1., 0., -2.] {
            let cell = [(0., 0.), (q, q)];
            let patch = c.patch(&cell, &[0., q]).unwrap();
            let rows = patch.measured().unwrap();
            let z = &rows[0].readings[0].1;
            sharp(z.value, -q * mean);
            sharp(z.gradient[0], -q * first);
            sharp(z.gradient[1], -mean);
            sharp(z.curvature[0], -q * second / 2.);
            sharp(z.curvature[1], -first / 2.);
            sharp(z.curvature[2], 0.);
        }
    }
}

#[test]
fn scalar_linear_and_reversed_covariate_drifts_have_exact_means() {
    let source = r#"
name = time_mean
kind = ode
params = p
covariates = wt
states = a
outputs = y
dx(a) = bolus(iv) - p*(wt+time)*a
out(y) = a
"#;
    let s = Subject::builder("p")
        .bolus(0., 2., "iv")
        .covariate("wt", 0., 3.)
        .covariate("wt", 1., 1.)
        .observation(1., 0., "y")
        .build();
    let m = model(source, s);
    let coarse = m.ode_circuit().unwrap().unwrap();
    let c = m.ode_circuit_panels(1).unwrap().unwrap();
    let p = 0.25;
    let base = coarse.bands(&[(p, p)]).unwrap().gaussians().unwrap()[0].readings[0].1;
    assert!(base.upper() - base.lower() > 0.1);
    let y = 2. * (-2.5 * p).exp();
    let v = c.bands(&[(p, p)]).unwrap().gaussians().unwrap()[0].readings[0].1;
    sharp(v, y);
    let patch = c.patch(&[(p, p)], &[p]).unwrap();
    let rows = patch.measured().unwrap();
    let z = &rows[0].readings[0].1;
    sharp(z.gradient[0], 2.5 * y);
    sharp(z.curvature[0], -3.125 * y);
}

// Integral of t^j exp(p t²/2) for |p|<=2. The 40th and subsequent
// terms have total magnitude at most 2/40! < 3e-48 for all j >= 0.
fn moment(p: f64, j: usize) -> f64 {
    let mut term = 1.;
    let mut sum = 0.;
    for k in 0..40 {
        sum += term / (2 * k + j + 1) as f64;
        term *= 0.5 * p / (k + 1) as f64;
    }
    sum
}

const DRIFT: &str = r#"
name = time_curvature
kind = ode
params = p, q
states = a,b
outputs = y
dx(a) = bolus(iv) + p*time*a
dx(b) = (time-0.5+q)*a
out(y) = b
"#;

#[test]
fn signed_gain_and_drifting_diagonal_cover_the_same_residence_fraction() {
    let m = model(DRIFT, one());
    let mut previous = f64::INFINITY;
    for panels in [1, 2, 4, 8] {
        let c = m.ode_circuit_panels(panels).unwrap().unwrap();
        let region = [(-2., 2.), (-1., 1.)];
        let patch = c.patch(&region, &[0., 0.]).unwrap();
        let (_, t) = c.trace(&region).unwrap();
        let rows = t.affine().unwrap();
        let f = &rows[0][0];
        let mut widest = 0f64;
        for p in [-2., -0.5, 0., 0.75, 2.] {
            for q in [-1., 0., 0.5, 1.] {
                let u = |j| (q - 0.5) * moment(p, j) + moment(p, j + 1);
                let cell = [(p, p), (q, q)];
                let v = c.bands(&cell).unwrap().gaussians().unwrap()[0].readings[0].1;
                // The independent rounded control may miss exact zero
                // through cancellation of two series.
                let check = |x: I, y: f64| contains(x + I::new(-2e-14, 2e-14), y);
                check(v, u(0));
                widest = widest.max(v.upper() - v.lower());
                check(
                    f.offset + f.direction[0] * I::point(p) + f.direction[1] * I::point(q),
                    u(0),
                );
                let at = c.patch(&cell, &[p, q]).unwrap();
                let rows = at.measured().unwrap();
                let z = &rows[0].readings[0].1;
                check(z.value, -u(0));
                check(z.gradient[0], -u(2) / 2.);
                check(z.gradient[1], -moment(p, 0));
                check(z.curvature[0], -u(4) / 8.);
                check(z.curvature[1], -moment(p, 2) / 4.);
                check(z.curvature[2], 0.);
                let ll = -0.5 * (std::f64::consts::TAU.ln() + u(0).powi(2));
                check(patch.scores(&cell).unwrap()[0].bound, ll);
            }
        }
        assert!(widest < previous, "{widest} vs {previous}");
        previous = widest;
    }
}

fn mixed_case() -> RegionalModel {
    let src = r#"
name = coupled_drifts
kind = ode
params = k, f, ratio, a, b
states = x,z
outputs = y, other
k_eff = k*exp(time*(a-b))*(1.0-f)+f
dx(x) = bolus(iv) - k_eff*x
dx(z) = f*x - k_eff*z
out(y) = z/ratio
out(other) = x
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "other")
        .observation(1., 0., "y")
        .build();
    let e = AssayErrorModels::new()
        .add(
            "other",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap()
        .add(
            "y",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(src, &Data::new(vec![s]), &e, Default::default()).unwrap()
}

#[test]
fn correction_keeps_transfer_normalization_and_mixed_rate_identity() {
    let m = mixed_case();
    for panels in [1, 3, 8] {
        let c = m.ode_circuit_panels(panels).unwrap().unwrap();
        let mask = c.reciprocal_group(2).unwrap();
        let (g, w) = c.separate_transfer(1).unwrap();
        assert_eq!(g, mask);
        let reduced = w.mixed_rate(0, 1).unwrap().contrast(3, 4).unwrap();
        for k in [0.125_f64, 1., 2.] {
            for f in [0., 0.5, 1.] {
                for delta in [-0.5_f64, 0., 0.5] {
                    let avg = if delta == 0. {
                        1.
                    } else {
                        delta.exp_m1() / delta
                    };
                    let x = (-f - (1. - f) * k * avg).exp();
                    let cell = [k, f, 0.5, 1. + delta, 1.].map(|p| (p, p));
                    let chart = [f + (1. - f) * k, f, 1., delta, 1.].map(|p| (p, p));
                    let full = c.bands(&cell).unwrap().gaussians().unwrap();
                    let at = reduced.bands(&chart).unwrap().gaussians().unwrap();
                    for (j, &gain) in mask[0].iter().enumerate() {
                        contains(full[0].readings[j].1, if gain { 2. * f * x } else { x });
                        contains(at[0].readings[j].1, x);
                    }
                }
            }
        }
    }
}

#[test]
fn stricter_domain_declines_or_rejects_and_static_panels_do_not_expand() {
    let static_source = OPPOSING.replace("q*time", "q");
    let m = model(&static_source, one());
    let basic = m.ode_circuit().unwrap().unwrap();
    assert!(m.ode_circuit_panels(0).is_err());
    assert!(m.ode_circuit_panels(4097).is_err());
    let c = m.ode_circuit_panels(4000).unwrap().unwrap();
    assert_eq!(basic.len(), c.len());
    let cycle = model(&OPPOSING.replace("p*a", "p*a + b"), one());
    assert!(cycle.ode_circuit_panels(2).unwrap().is_none());
    let root = model(&OPPOSING.replace("q*time", "q*sqrt(time)"), one());
    let x = [(0.5, 0.5); 2];
    assert!(root.ode_circuit().unwrap().unwrap().bands(&x).is_ok());
    if let Some(c) = root.ode_circuit_panels(2).unwrap() {
        assert!(c.bands(&x).is_err());
    }
}

#[test]
fn transformed_shrinking_cells_bound_affine_offsets_and_residual_jets() {
    let m = mixed_case();
    let mut at_point = [0.; 2];
    let mut time_share = [0.; 2];
    for (index, c) in [m.ode_circuit(), m.ode_circuit_panels(4)]
        .into_iter()
        .enumerate()
    {
        let c = c.unwrap().unwrap();
        assert!(c.has_time_variation());
        let (_, z) = c.separate_transfer(1).unwrap();
        let cr = z.mixed_rate(0, 1).unwrap().contrast(3, 4).unwrap();
        assert!(cr.has_time_variation());
        let (rho, f) = (0.625_f64, 0.25_f64);
        let x = (-rho).exp();
        for r in [0_f64, 1e-8, 1e-5, 0.01, 0.125] {
            let cell = [
                (rho - r, rho + r),
                (f - r, f + r),
                (1., 1.),
                (-r, r),
                (1. - r, 1. + r),
            ];
            let (bands, trace) = cr.mixed_trace(&cell, I::new(0.125, 2.)).unwrap();
            let (priority, share) = trace.priorities_with_time(|_, _| 1.);
            assert_eq!(trace.priorities(|_, _| 1.), priority);
            assert!((0.0..=1.0).contains(&share));
            let direct = bands.gaussians().unwrap();
            let forms = trace.affine().unwrap();
            let center = [rho, f, 1., 0., 1.];
            let patch = cr.patch(&cell, &center).unwrap();
            let jets = patch.measured().unwrap();
            for (j, &(_, res)) in jets[0].readings.iter().enumerate() {
                contains(res.value, -x);
                contains(res.gradient[0], x);
                contains(res.gradient[1], 0.);
                contains(res.gradient[3], 0.5 * (rho - f) * x);
                contains(res.gradient[4], 0.);
                // At delta = 0, A(delta) = ∫ exp(delta t) dt has
                // A=1, A'=1/2. The residual is -exp(-f-(rho-f)A).
                contains(res.curvature[3], 0.25 * (1. - rho + f) * x);
                contains(res.curvature[7], -0.25 * x);
                for k in [-1., 0., 1.] {
                    for l in [-1., 0., 1.] {
                        for w in [-1., 0., 1.] {
                            let (u, g, d) = (rho + k * r, f + l * r, w * r);
                            let site = [u, g, 1., d, 1. + w * r];
                            let avg = if d == 0. { 1. } else { d.exp_m1() / d };
                            let truth = (-g - (u - g) * avg).exp();
                            let form = &forms[0][j];
                            let cover = site.iter().zip(cell).zip(&form.direction).fold(
                                form.offset,
                                |z, ((&a, (lo, hi)), &b)| {
                                    z + b * (I::point(a) - I::point(lo.midpoint(hi)))
                                },
                            );
                            let eps = I::new(-1e-14, 1e-14);
                            contains(cover + eps, truth);
                            contains(direct[0].readings[j].1 + eps, truth);
                            let scores = patch.scores(&site.map(|a| (a, a))).unwrap();
                            let ll = -std::f64::consts::TAU.ln() - truth * truth;
                            contains(scores[0].bound + eps, ll);
                        }
                    }
                }
            }
        }
        let site = [rho, f, 1., 0.4, 1.].map(|p| (p, p));
        let (bands, trace) = cr.mixed_trace(&site, I::new(0.125, 2.)).unwrap();
        time_share[index] = trace.priorities_with_time(|_, _| 1.).1;
        let x = bands.gaussians().unwrap()[0].readings[0].1;
        at_point[index] = x.upper() - x.lower();
    }
    assert!(at_point[1] < at_point[0] / 100., "{at_point:?}");
    assert!(time_share[0] > 0.999);
}

#[test]
fn actual_primitive_of_a_rational_and_fractional_field() {
    let src = r#"
name = time_functions
kind = ode
params = p
states = a
outputs = y
u = 1.0 + time
g = log(u)+sqrt(u)+u*u+1.0/u
dx(a) = bolus(iv) - p*g*a
out(y) = a
"#;
    let m = model(src, one());
    let integral = 3. * 2_f64.ln() - 1. + (2. * 2_f64.sqrt() - 1.) * 2. / 3. + 7. / 3.;
    let mut old = f64::INFINITY;
    for n in [1, 2, 4, 8] {
        let c = m.ode_circuit_panels(n).unwrap().unwrap();
        let p = 0.7;
        let q = c.patch(&[(p, p)], &[p]).unwrap();
        let rows = q.measured().unwrap();
        let a = &rows[0].readings[0].1;
        let x = (-p * integral).exp();
        contains(a.value, -x);
        contains(a.gradient[0], integral * x);
        contains(a.curvature[0], -integral * integral * x / 2.);
        let width = a.value.upper() - a.value.lower();
        assert!(width < old);
        old = width;
    }
}

#[test]
fn two_varying_gains_and_repeated_diagonal_have_the_correct_order() {
    let src = r#"
name = opposing_drifts
kind = ode
params = p, q
states = a,b,c
outputs = y
dx(a) = bolus(iv) + p*time*a
dx(b) = q*time*a + p*time*b
dx(c) = (1.0-time)*b + p*time*c
out(y) = c
"#;
    let m = model(src, one());
    for panels in [1, 3, 10] {
        let c = m.ode_circuit_panels(panels).unwrap().unwrap();
        for p in [-2_f64, 0., 0.25] {
            for q in [-1., 0., 2.] {
                let base = (0.5 * p).exp() / 24.;
                let at = [(p, p), (q, q)];
                let x = c.patch(&at, &[p, q]).unwrap();
                let rows = x.measured().unwrap();
                let u = &rows[0].readings[0].1;
                contains(u.value, -q * base);
                contains(u.gradient[0], -0.5 * q * base);
                contains(u.gradient[1], -base);
                contains(u.curvature[0], -0.125 * q * base);
                contains(u.curvature[1], -0.25 * base);
                contains(u.curvature[2], 0.);
            }
        }
    }
}

#[test]
fn long_temporal_path_keeps_the_unexpanded_integral() {
    let src = r#"
name = long_clock
kind = ode
params = p
states = a,b,c,d,z,g
outputs = y
loss_eff = p*time
dx(a) = bolus(iv) + loss_eff*a
dx(b) = a + loss_eff*b
dx(c) = b + loss_eff*c
dx(d) = c + loss_eff*d
dx(z) = d + loss_eff*z
dx(g) = z + loss_eff*g
out(y) = g
"#;
    let c = model(src, one()).ode_circuit_panels(1).unwrap().unwrap();
    let p = 0.25;
    let m = c.patch(&[(p, p)], &[p]).unwrap();
    let rows = m.measured().unwrap();
    let x = &rows[0].readings[0].1;
    let expected = (p / 2.).exp() / 120.;
    contains(x.value, -expected);
    contains(x.gradient[0], -0.5 * expected);
    contains(x.curvature[0], -0.125 * expected);
}

#[test]
fn no_temporal_pressure_in_a_static_field() {
    let m = model(&OPPOSING.replace("q*time", "q"), one());
    let c = m.ode_circuit().unwrap().unwrap();
    assert!(!c.has_time_variation());
    let (_, t) = c.trace(&[(-2., 1.), (0., 2.)]).unwrap();
    assert_eq!(t.priorities_with_time(|_, _| 1.).1, 0.);
}

// V_j(p) = ∫ t^j exp(p t³/3) dt. Both orientations of the
// time-varying diagonal exercise the sign of the triangular correction.
fn cubic(p: f64, j: usize) -> f64 {
    let mut term = 1.;
    let mut v = 0.;
    for m in 0..40 {
        v += term / (3 * m + j + 1) as f64;
        term *= p / (3. * (m + 1) as f64);
    }
    v
}
#[test]
fn curvature_of_the_clock_on_either_side_of_a_transfer() {
    let src = r#"
name = time_quadratic
kind = ode
params = p,q
states = a,b
outputs = y
dx(a) = bolus(iv) + p*time*time*a
dx(b) = q*a
out(y) = b
"#;
    let swapped = src
        .replace(" + p*time*time*a", "")
        .replace("q*a", "q*a+p*time*time*b");
    for (rev, src) in [(false, src), (true, &swapped)] {
        let m = model(src, one());
        for panels in [1, 2, 5] {
            let c = m.ode_circuit_panels(panels).unwrap().unwrap();
            let cell = [(-3., 3.), (-1., 1.)];
            let (_, t) = c.trace(&cell).unwrap();
            let forms = t.affine().unwrap();
            let form = &forms[0][0];
            for p in [-3., -0.1, 0., 0.25, 3.] {
                let [v, w, h] = if rev {
                    let z = (p / 3_f64).exp();
                    let f = |i| z * cubic(-p, i);
                    [f(0), (f(0) - f(3)) / 3., (f(0) - 2. * f(3) + f(6)) / 18.]
                } else {
                    [cubic(p, 0), cubic(p, 3) / 3., cubic(p, 6) / 18.]
                };
                for q in [-1., 0., 1.] {
                    let point = [(p, p), (q, q)];
                    let patch = c.patch(&point, &[p, q]).unwrap();
                    let rows = patch.measured().unwrap();
                    let s = &rows[0].readings[0].1;
                    let check = |x: I, y: f64| contains(x + I::new(-1e-14, 1e-14), y);
                    check(s.value, -q * v);
                    check(s.gradient[0], -q * w);
                    check(s.gradient[1], -v);
                    check(s.curvature[0], -q * h);
                    check(s.curvature[1], -w / 2.);
                    check(s.curvature[2], 0.);
                    check(
                        form.offset
                            + form.direction[0] * I::point(p)
                            + form.direction[1] * I::point(q),
                        q * v,
                    );
                    if p == 0. && panels == 1 {
                        sharp(s.gradient[0], -q * w);
                    }
                }
            }
        }
    }
}

#[test]
fn signed_second_transfer_preserves_factoring() {
    // At h=1 all poles equal one. X=e^-t, Y=f t e^-t, and
    // Z=f(t^3/3-t^2/4)e^-t. The signed integration correction
    // contains 0 - f and must retain the same transfer degree.
    let source = r#"
name = signed_gain
kind = ode
params = h, f, ratio
states = x,y,z
outputs = lead, distal
dx(x) = bolus(iv) - ((1.0-f)*h + f)*x
dx(y) = f*x-y
dx(z) = (time-0.5)*y-z
out(lead) = x
out(distal) = z/ratio
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "lead")
        .observation(1., 0., "distal")
        .build();
    let mut err = AssayErrorModels::new();
    for label in ["lead", "distal"] {
        err = err
            .add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    let data = Data::new(vec![s]);
    let model = RegionalModel::new(source, &data, &err, Default::default()).unwrap();
    for panels in [1, 4] {
        let c = model.ode_circuit_panels(panels).unwrap().unwrap();
        let mask = c.reciprocal_group(2).unwrap();
        let (g, w) = c
            .separate_transfer(1)
            .expect("a signed slope inherits the degree");
        assert_eq!(mask, g);
        assert_eq!(mask[0], [false, true]);
        let graph = w.mixed_rate(0, 1).unwrap();
        let truth = (-1_f64).exp() / 12.;
        for f in [0., 0.25, 1.] {
            let at = [1., f, 1.].map(|x| (x, x));
            let original = c.bands(&at).unwrap().gaussians().unwrap();
            let lifted = graph.bands(&at).unwrap().gaussians().unwrap();
            assert!(original[0].readings[1].1.contains(f * truth));
            assert!(lifted[0].readings[1].1.contains(truth));
        }
    }
    // A gain-dependent denominator is still forbidden even when a
    // cancellation could be valid for f>0.
    let invalid = source.replace("z/ratio", "z/(ratio*y)");
    let m = RegionalModel::new(&invalid, &data, &err, Default::default()).unwrap();
    assert!(m
        .ode_circuit_panels(1)
        .unwrap()
        .unwrap()
        .separate_transfer(1)
        .is_none());
}
