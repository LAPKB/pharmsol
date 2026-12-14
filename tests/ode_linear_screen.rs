#![cfg(feature = "regions")]
//! Independent, closed-form controls for direct constant-coefficient bands.
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};
use std::f64::consts::TAU;

const FIELD: &str = r#"
name = cascade
kind = ode
params = u, v, d, scale
states = left, right
outputs = y
lag(po) = d
dx(left) = bolus(po) - u * left
dx(right) = u * left - v * right
out(y) = right / scale
"#;

fn model(source: &str, s: Vec<Subject>) -> RegionalModel {
    let e = AssayErrorModels::new()
        .add(
            "y",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(source, &Data::new(s), &e, Default::default()).unwrap()
}

fn covers(a: I, y: f64) {
    assert!(a.contains(y), "{a:?} excludes {y:.17}");
}
fn sharp(a: I, y: f64) {
    covers(a, y);
    assert!(a.upper() - a.lower() < 1e-9, "{a:?}");
}
fn ll(y: f64) -> f64 {
    -0.5 * (TAU.ln() + y * y)
}
fn kernel(u: f64, v: f64, h: f64) -> f64 {
    if h <= 0. {
        return 0.;
    }
    let gap = (u - v).abs();
    let z = if gap == 0. {
        h
    } else {
        -(-gap * h).exp_m1() / gap
    };
    u * (-u.min(v) * h).exp() * z
}

#[test]
fn common_scale_crossings_repeated_inputs_and_coincident_rates() {
    let times = [0.5, 1., 1.5, 2., 3., 5.];
    let mut s = Subject::builder("p")
        .bolus(0., 2., "po")
        .bolus(2., 1., "po");
    for t in times {
        s = s.observation(t, 0., "y");
    }
    let m = model(FIELD, vec![s.build()]);
    let wide = [(0.25, 1.5), (0.5, 1.25), (0., 2.), (1., 1.)];
    let box_band = m.ode_bands(&wide).unwrap().unwrap();
    for scale in [0.125, 1., 2.] {
        let all = box_band.logs(I::point(scale)).unwrap()[0];
        for u in [0.25, 0.5, 1., 1.5] {
            for v in [0.5, 1., 1_f64.next_up(), 1.25] {
                for d in [0., 0.5, 1., 1.25, 1.5, 2.] {
                    let truth = times
                        .iter()
                        .map(|&t| ll(scale * (2. * kernel(u, v, t - d) + kernel(u, v, t - 2. - d))))
                        .sum();
                    covers(all, truth);
                    let site = [(u, u), (v, v), (d, d), (1., 1.)];
                    let r = m
                        .ode_bands(&site)
                        .unwrap()
                        .unwrap()
                        .logs(I::point(scale))
                        .unwrap();
                    sharp(r[0], truth);
                }
            }
        }
    }
}

#[test]
fn sample_can_see_a_jump_and_real_clock_must_resolve_a_rounded_tie() {
    let src = FIELD.replace("right / scale", "left / scale");
    let s = Subject::builder("x")
        .bolus(120., 2., "po")
        .observation(121., 0., "y")
        .build();
    let m = model(&src, vec![s]);
    let score = |a, b| {
        m.ode_screen(&[(0.5, 0.5), (0.1, 0.1), (a, b), (1., 1.)])
            .unwrap()
            .unwrap()[0]
    };
    let (a, b) = (1_f64.next_down(), 1_f64.next_up());
    sharp(score(a, a), ll(2.));
    sharp(score(1., 1.), ll(0.));
    sharp(score(1., b), ll(0.));
    sharp(score(b, b), ll(0.));
    let joint = score(a, b);
    covers(joint, ll(0.));
    covers(joint, ll(2.));
}

#[test]
fn shared_transfer_preserves_mass_on_wide_boxes_and_disordered_rates() {
    let m = model(
        FIELD,
        vec![Subject::builder("p")
            .bolus(0., 1., "po")
            .observation(1., 0., "y")
            .build()],
    );
    let bounds = [(0.1, 5.), (0.01, 2.), (0., 1.), (1., 1.)];
    let s = m.ode_screen(&bounds).unwrap().unwrap()[0];
    // The total amount is at most one. Treating the transfer rate and
    // its contribution to the source loss independently violates this.
    assert!(s.lower() >= ll(1.) - 1e-12, "{s:?}");
    for k in 0..=32 {
        let u = 0.1 + 4.9 * (k as f64 / 32.);
        for v in [0.01, 0.2, 0.7, 1., 2.] {
            for h in [0., 1e-12, 0.01, 0.2, 0.6, 1.] {
                covers(s, ll(kernel(u, v, h)));
            }
        }
    }
}

#[test]
fn shared_rate_peak_can_be_at_either_endpoint_or_interior() {
    let m = model(
        FIELD,
        vec![Subject::builder("p")
            .bolus(0., 1., "po")
            .observation(1., 0., "y")
            .build()],
    );
    for (lo, hi, y, interior) in [
        (0.25, 1.5, 0.25, false),
        (8., 12., 0.5, false),
        (0.25, 8., 0.5, true),
        (1., 4., 2., true),
    ] {
        let s = m
            .ode_screen(&[(lo, hi), (y, y), (0., 0.), (1., 1.)])
            .unwrap()
            .unwrap()[0];
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for i in 0..=4096 {
            let x = lo + (hi - lo) * (i as f64 / 4096.);
            let r = ll(kernel(x, y, 1.));
            covers(s, r);
            min = min.min(r);
            max = max.max(r);
        }
        assert!(s.upper() - max < 1e-10, "{s:?} vs {max}");
        let tol = if interior { 2e-4 } else { 1e-10 };
        assert!(min - s.lower() < tol, "{s:?} vs {min}");
    }
}

#[test]
fn wide_and_narrow_boxes_enclose_independent_transfer_realizations() {
    let m = model(
        FIELD,
        vec![Subject::builder("p")
            .bolus(0., 1., "po")
            .observation(1., 0., "y")
            .build()],
    );
    let mut seed = 0x9a21u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as f64) / 4294967296.
    };
    for i in 0..96 {
        let width = if i % 3 == 0 { 1e-5 } else { 1. };
        let x = 9. * random() + 0.01;
        let y = if i % 2 == 0 { x } else { 9. * random() + 0.01 };
        let d = random();
        let ranges = [
            (x, x + 5. * random() * width),
            (y, y + 4. * random() * width),
            (d, d + random() * width),
            (1., 1.),
        ];
        let s = m.ode_screen(&ranges).unwrap().unwrap()[0];
        for a in 0..=4 {
            for b in 0..=4 {
                for c in 0..=4 {
                    let at = |i: usize, j| {
                        let (l, h) = ranges[i];
                        l + (h - l) * (j as f64 / 4.)
                    };
                    covers(s, ll(kernel(at(0, a), at(1, b), 1. - at(2, c))));
                }
            }
        }
    }
}

#[test]
fn time_dependent_initialization_and_route_effect_at_moving_clock() {
    let source = r#"
name = initialized
kind = ode
params = k, d
covariates = wt
states = x
outputs = y
lag(po) = d
init(x) = time
dx(x) = bolus(po) * (wt + time) - k * x
out(y) = x
"#;
    let s = Subject::builder("a")
        .covariate("wt", 0., 3.)
        .bolus(1., 2., "po")
        .observation(2., 0., "y")
        .observation(4., 0., "y")
        .build();
    let m = model(source, vec![s]);
    let all = m.ode_screen(&[(0.25, 1.), (0., 2.)]).unwrap().unwrap()[0];
    for k in [0.25, 0.5, 1.] {
        for d in [0., 0.5, 1., 1.5, 2.] {
            let dose_time = 1_f64 + d;
            let t0 = dose_time.min(2.);
            let x = |t: f64| {
                let base = t0 * (-k * (t - t0)).exp();
                if dose_time < t {
                    base + 2. * (3. + dose_time) * (-k * (t - dose_time)).exp()
                } else {
                    base
                }
            };
            let truth = ll(x(2.)) + ll(x(4.));
            covers(all, truth);
            sharp(m.ode_screen(&[(k, k), (d, d)]).unwrap().unwrap()[0], truth);
        }
    }
}

#[test]
fn shared_histories_remain_consistent_under_patient_reordering() {
    let subjects = (0..20)
        .map(|id| {
            let mut s = Subject::builder(format!("p{id}"));
            for day in 0..6 {
                let t = (day as f64) * 24.;
                s = s.bolus(t, 1. + id as f64 / 20., "po");
                for dt in [1., 3., 5., 12.] {
                    s = s.observation_with_error(
                        t + dt,
                        1.,
                        "y",
                        ErrorPoly::new(0.25, 0., 0., 0.),
                        pharmsol::Censor::None,
                    );
                }
            }
            s.build()
        })
        .collect::<Vec<_>>();
    let m = model(FIELD, subjects.clone());
    let mut reversed = subjects;
    reversed.reverse();
    let other = model(FIELD, reversed);
    let b = [(0.2, 0.5), (0.02, 0.03), (0.5, 1.5), (1., 1.)];
    let q = m.ode_screen(&b).unwrap().unwrap();
    let now = std::time::Instant::now();
    for _ in 0..8 {
        let mut r = other.ode_screen(&b).unwrap().unwrap();
        r.reverse();
        assert_eq!(q, r);
    }
    eprintln!(
        "synthetic 8 repeated 20-subject screens with 480 readings per box {:?}",
        now.elapsed()
    );
}

#[test]
fn variable_route_order_two_readouts_and_unobserved_live_domains() {
    let src = r#"
name = routes
kind = ode
params = p, q
states = x, z
outputs = y, other
lag(po) = p
lag(iv) = q
dx(x) = bolus(po) - 0.125 * x
dx(z) = bolus(iv) + 0.125 * x - 0.125 * z
out(y) = z - x
out(other) = x + z
"#;
    let patient = Subject::builder("p")
        .bolus(0., 2., "po")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .observation(3., 0., "y")
        .build();
    let m = model(src, vec![patient.clone()]);
    let wide = m.ode_screen(&[(0., 2.), (0., 2.)]).unwrap().unwrap()[0];
    for p in [0., 0.5, 1., 2.] {
        for q in [0., 0.5, 1., 2.] {
            let value = |t: f64| {
                let decay = |h: f64| if h <= 0. { 0. } else { (-0.125 * h).exp() };
                let x = 2. * decay(t - p);
                let z = decay(t - q) + 0.125 * (t - p) * x;
                ll(z - x)
            };
            let truth = value(1.) + value(3.);
            covers(wide, truth);
            sharp(m.ode_screen(&[(p, p), (q, q)]).unwrap().unwrap()[0], truth);
        }
    }
    // The full output map is live, even when only y is observed.
    let bad = src.replace("out(other) = x + z", "out(other) = 0.0 / (p - q)");
    let m = model(&bad, vec![patient]);
    assert!(m.ode_bands(&[(0., 1.), (0., 1.)]).unwrap().is_none());
}

#[test]
fn long_repeated_histories_avoid_quadratic_storage() {
    let mut p = Subject::builder("p");
    let mut truth = 0.;
    for i in 0..65 {
        let t = 4. * i as f64;
        p = p.bolus(t, 1., "po").observation(t + 1., 0., "y");
        let v = (0..=i)
            .map(|j| kernel(0.5, 0.125, 4. * j as f64 + 0.5))
            .sum();
        truth += ll(v);
    }
    let m = model(FIELD, vec![p.build()]);
    let score = m
        .ode_screen(&[(0.5, 0.5), (0.125, 0.125), (0.5, 0.5), (1., 1.)])
        .unwrap()
        .unwrap()[0];
    sharp(score, truth);
}

#[test]
fn parameter_box_is_not_a_proof_of_identical_rates() {
    // Both u and d range from 1 to 5. They do not represent the same
    // parameter. Multiplying the kernel by d can deliver more than one.
    let src = FIELD
        .replace("lag(po) = d", "")
        .replace("u * left - v * right", "d * left - v * right");
    let m = model(
        &src,
        vec![Subject::builder("a")
            .bolus(0., 1., "po")
            .observation(1., 0., "y")
            .build()],
    );
    let score = m
        .ode_screen(&[(1., 5.), (0.2, 0.2), (1., 5.), (1., 1.)])
        .unwrap()
        .unwrap()[0];
    covers(score, ll(5. * kernel(1., 0.2, 1.)));
    covers(score, ll(0.2 * kernel(5., 0.2, 1.)));
}

#[test]
fn fixed_infusions_resets_and_static_covariates_are_piece_specific() {
    let source = r#"
name = forced
kind = ode
params = k
covariates = wt
states = x, spectator
outputs = y
dx(x) = infusion(iv) - k * wt * x
dx(spectator) = -k * spectator
out(y) = x
"#;
    let weights = [0.5, 1., 0.5];
    let s = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            Subject::builder(i.to_string())
                .covariate("wt", 0., w)
                .infusion(0., 4., "iv", 2.)
                .observation(2., 0., "y")
                .observation(3., 0., "y")
                .reset()
                .covariate("wt", 0., w)
                .observation(0., 0., "y")
                .build()
        })
        .collect();
    let m = model(source, s);
    for k in [0.25, 0.5, 0.25] {
        let scores = m.ode_screen(&[(k, k)]).unwrap().unwrap();
        for (y, w) in scores.into_iter().zip(weights) {
            let r = k * w;
            let x = -2. * (-2. * r).exp_m1() / r;
            sharp(y, ll(x) + ll(x * (-r).exp()) + ll(0.));
        }
    }
}

#[test]
fn rejects_nonlinearity_feedback_unresolved_domains_and_longer_paths() {
    let s = Subject::builder("a")
        .bolus(0., 1., "po")
        .observation(2., 0., "y")
        .build();
    for src in [
        FIELD.replace("u * left - v * right", "u * left * left - v * right"),
        FIELD.replace("bolus(po) - u * left", "bolus(po) - u * left + right"),
        FIELD.replace("u * left - v", "u * left / (u - 0.5) - v"),
        FIELD.replace("right / scale", "right / (u - 0.5)"),
        FIELD
            .replace("left, right", "left, right, more")
            .replace("out(y)", "dx(more) = right\nout(y)"),
        FIELD.replace("bolus(po) - u * left", "bolus(po) - u * left + 1.0"),
        FIELD.replace("bolus(po) - u * left", "bolus(po) - u * left * time"),
    ] {
        let m = model(&src, vec![s.clone()]);
        assert!(
            m.ode_bands(&[(0.25, 1.), (0.5, 1.), (0., 1.), (1., 1.)])
                .unwrap()
                .is_none(),
            "{src}"
        );
    }
}

#[test]
fn signed_long_paths_repeated_rates_and_time_varying_washout() {
    // At a common time-varying diagonal -(k+u(t)), a length-m path
    // of constant gains has transfer exp(-∫(k+u)) t^m / m!.
    // Negative edges and a permuted graph must also be covered.
    let src = r#"
name = signed_path
kind = ode
params = k, ratio
covariates = u
states = c, b, d, a
outputs = y
decay = k + u
dx(a) = bolus(iv) - decay*a
dx(b) = -2.0*a - decay*b
dx(c) = ratio*b - decay*c
dx(d) = 0.5*c - decay*d
out(y) = d
"#;
    let s = Subject::builder("p")
        .bolus(0., 2., "iv")
        .covariate("u", 0., 0.1)
        .covariate("u", 2., 0.3)
        .observation(2., 0.75, "y")
        .build();
    let m = model(src, vec![s.clone()]);
    let bounds = [(0.1, 2.), (-1., 2.)];
    let price = m.ode_bands(&bounds).unwrap().unwrap().logs(I::ONE).unwrap()[0];
    let c = m.ode_circuit().unwrap().unwrap();
    let fast = c.bands(&bounds).unwrap().logs(I::ONE).unwrap()[0];
    assert!(c.bands(&bounds[..1]).is_err());
    for k in [0.1_f64, 0.2, 0.8, 2.] {
        for b in [-1., 0., 0.1, 1.5, 2.] {
            let z = 0.75 + 2. * b * 8. / 6. * (-2. * k - 0.4).exp();
            covers(price, ll(z));
            covers(fast, ll(z));
            covers(
                c.bands(&[(k, k), (b, b)]).unwrap().logs(I::ONE).unwrap()[0],
                ll(z),
            );
            let exact = m.ode_values(&[k, b]).unwrap().0[0];
            covers(exact, ll(z));
        }
    }
    for bad in [
        src.replace("ratio*b", "ratio*b+d"),
        src.replace("ratio*b", "ratio*b/(ratio-1.0)"),
    ] {
        let r = model(&bad, vec![s.clone()]);
        assert!(r.ode_bands(&bounds).unwrap().is_none());
        if let Some(c) = r.ode_circuit().unwrap() {
            assert!(c.bands(&bounds).is_err());
        }
    }
}

#[test]
fn stiff_paths_include_infusion_source_and_merged_poles() {
    let source = r#"
name = chain_input
kind = ode
params = k, v
states = a,b,c
outputs = y
dx(a) = infusion(iv) - k*a
dx(b) = 0.5*k*a - k*b
dx(c) = 0.5*k*b - k*c
out(y) = c/v
"#;
    let p = Subject::builder("p")
        .infusion(0., 3., "iv", 1.)
        .observation(1., 0.1, "y")
        .build();
    let m = model(source, vec![p]);
    for k in [0.5_f64, 1., 2., 50., 500., 1e12] {
        let u = 3. * 0.25 / k * (1. - (-k).exp() * (1. + k + 0.5 * k * k));
        let out = m
            .ode_bands(&[(k, k), (1., 1.)])
            .unwrap()
            .unwrap()
            .logs(I::ONE)
            .unwrap()[0];
        sharp(out, ll(0.1 - u));
        let code = m.ode_circuit().unwrap().unwrap();
        sharp(
            code.bands(&[(k, k), (1., 1.)])
                .unwrap()
                .logs(I::ONE)
                .unwrap()[0],
            ll(0.1 - u),
        );
    }
}

#[test]
fn stiff_time_varying_field_can_be_enclosed_without_time_stepping() {
    let src = r#"
name = fast_decay
kind = ode
params = k
states = x
outputs = y
dx(x) = bolus(iv) - (k + time)*x
out(y) = x
"#;
    let p = Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(100., 0.3, "y")
        .build();
    let m = model(src, vec![p]);
    let (value, steps) = m.ode_values(&[1e12]).unwrap();
    assert_eq!(steps, 1);
    sharp(value[0], ll(0.3));
    let c = m.ode_circuit().unwrap().unwrap();
    sharp(
        c.bands(&[(1e8, 1e12)]).unwrap().logs(I::ONE).unwrap()[0],
        ll(0.3),
    );
}

#[test]
fn circuit_rejects_moving_events_feedback_negative_log_and_nonlinearity() {
    let s = Subject::builder("p")
        .bolus(0., 2., "po")
        .observation(1., 0., "y")
        .build();
    let fixed = FIELD.replace("lag(po) = d", "dummy = d");
    for src in [
        FIELD.to_owned(),
        fixed.replace("u * left", "u * left + right"),
        fixed.replace("u * left", "u * left * left"),
    ] {
        assert!(model(&src, vec![s.clone()])
            .ode_circuit()
            .unwrap()
            .is_none());
    }
    let pole = fixed.replace("right / scale", "right / (scale - 1.0)");
    let c = model(&pole, vec![s]).ode_circuit().unwrap().unwrap();
    assert!(c
        .bands(&[(0.2, 0.3), (0.5, 0.8), (0., 1.), (0.99, 1.01)])
        .is_err());
}
#[test]
fn time_dependent_signed_source_and_mixed_drifts() {
    let src = r#"
name = variable
kind = ode
params = k, r
states = a,b
outputs = y
dx(a) = bolus(iv) - k*time*a
dx(b) = (r - time)*a - k*time*b
out(y) = b
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0.3, "y")
        .observation(2., -0.8, "y")
        .build();
    let c = model(src, vec![s]).ode_circuit().unwrap().unwrap();
    for k in [0_f64, 0.2, 1.2, 10., 123.] {
        for r in [-1_f64, 0.1, 0.7, 1., 2., 3.] {
            let z = |t: f64| (r * t - t * t / 2.) * (-k * t * t / 2.).exp();
            let truth = ll(0.3 - z(1.)) + ll(-0.8 - z(2.));
            covers(
                c.bands(&[(k, k), (r, r)]).unwrap().logs(I::ONE).unwrap()[0],
                truth,
            );
        }
    }
}

#[test]
fn circuit_jets_enclose_nonconstant_diagonal_mixed_derivatives() {
    // x=e^(-k*t²/2), z=r*t*x. The second derivative w.r.t. k needs
    // both variations of the same residence time and their cross term.
    let src = r#"
name = time_hessian
kind = ode
params = k, r
states = a,b
outputs = y
dx(a) = bolus(iv) - k*time*a
dx(b) = r*a - k*time*b
out(y) = b
"#;
    let m = model(
        src,
        vec![Subject::builder("p")
            .bolus(0., 1., "iv")
            .observation(2., 0., "y")
            .build()],
    );
    let c = m.ode_circuit().unwrap().unwrap();
    let region = [(0.125, 2.), (-1., 1.)];
    let broad = c.patch(&region, &[0.4, 0.]).unwrap();
    for k in [0.125_f64, 0.25, 0.75, 2.] {
        for r in [-1_f64, -0.5, 0., 0.3, 1.] {
            let cell = [(k, k), (r, r)];
            let z = (-4. * k).exp();
            let price = ll(2. * r * (-2. * k).exp());
            covers(broad.scores(&cell).unwrap()[0].bound, price);
            let one = c.patch(&cell, &[k, r]).unwrap();
            let y = &one.scores(&cell).unwrap()[0].log;
            covers(y.value, price);
            covers(y.gradient[0], 8. * r * r * z);
            covers(y.gradient[1], -4. * r * z);
            covers(y.curvature[0], -16. * r * r * z);
            covers(y.curvature[1], 8. * r * z);
            covers(y.curvature[2], -2. * z);
        }
    }
}

#[test]
fn circuit_second_derivatives_match_independent_repeated_rate_moments() {
    let src = r#"
name = equal_nodes
kind = ode
params = k, r
states = a,b
outputs = y
dx(a) = bolus(iv) - k*a
dx(b) = a - r*b
out(y) = b
"#;
    let m = model(
        src,
        vec![Subject::builder("p")
            .bolus(0., 1., "iv")
            .observation(1., 0., "y")
            .build()],
    );
    let c = m.ode_circuit().unwrap().unwrap();
    for k in [-0.5_f64, 0., 0.2, 0.5, 1., 2., 32.] {
        let at = [(k, k); 2];
        let patch = c.patch(&at, &[k, k]).unwrap();
        let s = &patch.scores(&at).unwrap()[0].log;
        let z = (-2. * k).exp();
        for &g in &s.gradient {
            sharp(g, 0.5 * z);
        }
        // x=e^-k, x_i=-x/2, x_ii=x/3, x_ij=x/6.
        sharp(s.curvature[0], -7. / 24. * z);
        sharp(s.curvature[1], -5. / 24. * z);
        sharp(s.curvature[2], -7. / 24. * z);
    }
}

#[test]
fn transfer_role_separates_even_at_zero_without_changing_loss() {
    let src = r#"
name = double_use
kind = ode
params = f, k, ratio
states = a, b
outputs = y
dx(a) = bolus(iv) - (1.0-f)*k*a - f*a
dx(b) = f*a - b
out(y) = b/ratio
"#;
    let src = src.replace("outputs = y", "outputs = y, other") + "\nout(other) = a\n";
    let p = Subject::builder("s")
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
    let m = RegionalModel::new(&src, &Data::new(vec![p]), &e, Default::default()).unwrap();
    let c = m.ode_circuit().unwrap().unwrap();
    let (mask, normalized) = c.separate_transfer(0).unwrap();
    assert_eq!(mask, c.reciprocal_group(2).unwrap());
    assert!(c.reciprocal_group(0).is_none());
    assert!(c.separate_transfer(1).is_none());
    for f in [0_f64, 0.05, 0.25, 0.6, 1.] {
        for k in [0.1_f64, 0.5, 1., 2., 3.] {
            let shape = [(f, f), (k, k), (1., 1.)];
            let z = normalized.bands(&shape).unwrap().gaussians().unwrap();
            let rate = (1. - f) * k + f;
            let x = (-rate).exp();
            let y = if rate == 1. {
                x
            } else {
                (-1f64).exp() * (-(rate - 1.)).exp_m1() / (1. - rate)
            };
            for (&flag, &(_, u)) in mask[0].iter().zip(&z[0].readings) {
                sharp(u, if flag { y } else { x });
            }
            let full = [(f, f), (k, k), (0.25, 0.25)];
            let truth = ll(x) + ll(y * f * 4.);
            let (bands, pressure) = c.guided_bands(&full).unwrap();
            sharp(bands.logs(I::ONE).unwrap()[0], truth);
            assert!(pressure.iter().all(|u| u.is_finite()));
            let ad = c.patch(&full, &[f, k, 0.25]).unwrap();
            sharp(ad.anchor_logs().unwrap()[0], truth);
        }
    }
}

#[test]
fn cancel_only_the_same_time_expression_before_enclosing() {
    let source = r#"
name = time_ratio
kind = ode
params = alpha, beta
states = x
outputs = y
numerator = exp((time-0.5)*alpha)
denominator = exp((time-0.5)*beta)
dx(x) = bolus(iv) - (numerator/denominator)*x
out(y) = x
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build();
    let m = model(source, vec![s.clone()]);
    let c = m.ode_circuit().unwrap().unwrap();
    let cell = [(5., 5.); 2];
    let x = c.bands(&cell).unwrap().gaussians().unwrap()[0].readings[0].1;
    sharp(x, (-1f64).exp());
    // Opposite clocks have identical scalar ranges. Folding before
    // comparing the factors could incorrectly prove a constant rate.
    let m = model(
        &source.replace("(time-0.5)*beta", "(0.5-time)*beta"),
        vec![s],
    );
    let c = m.ode_circuit().unwrap().unwrap();
    let x = c.bands(&cell).unwrap().gaussians().unwrap()[0].readings[0].1;
    covers(x, (-(5f64).sinh() / 5.).exp());
    // Also challenge cancellation of a power with an actual domain guard.
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build();
    let m = model(
        &source
            .replace("exp((time-0.5)*alpha)", "pow(time+beta,alpha)")
            .replace("exp((time-0.5)*beta)", "time+beta"),
        vec![s],
    );
    let c = m.ode_circuit().unwrap().unwrap();
    let x = c
        .bands(&[(0.75, 0.75), (2., 2.)])
        .unwrap()
        .gaussians()
        .unwrap()[0]
        .readings[0]
        .1;
    covers(x, (-(3f64.powf(0.75) - 2f64.powf(0.75)) / 0.75).exp());
    assert!(c.bands(&[(0.75, 0.75), (-0.3, -0.3)]).is_err());
}

#[test]
fn nominal_rate_preserves_signed_derivatives_and_unidentified_boundary() {
    let src = r#"
name = latent_rate
kind = ode
params = h, f, u
states = x
outputs = y
dx(x) = bolus(iv) - h*u*(1.0-f)*x - f*x
out(y) = x
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build();
    let m = model(src, vec![s.clone()]);
    let c = m.ode_circuit().unwrap().unwrap().mixed_rate(0, 1).unwrap();
    // In the new coordinates, a = r*u + (1-u)*f, LL = c - exp(-2a)/2.
    for h in [0.125_f64, 1., 2., 3.] {
        for f in [0., 0.25, 0.75, 1.] {
            for u in [-0.5_f64, 0., 0.5, 1., 2.] {
                let r = h * (1. - f) + f;
                let anchor = [r, f, u];
                let cell = anchor.map(|a| (a, a));
                let a = (1. - f) * h * u + f;
                let z = (-2. * a).exp();
                let patch = c.patch(&cell, &anchor).unwrap();
                let score = &patch.scores(&cell).unwrap()[0].log;
                covers(score.value, ll((-a).exp()));
                let g = [u, 1. - u, r - f];
                for (&v, &d) in score.gradient.iter().zip(&g) {
                    covers(v, d * z);
                }
                let curvature = [
                    -u * u,
                    -u * (1. - u),
                    0.5 - u * (r - f),
                    -(1. - u).powi(2),
                    -0.5 - (1. - u) * (r - f),
                    -(r - f).powi(2),
                ];
                for (&v, &d) in score.curvature.iter().zip(&curvature) {
                    covers(v, d * z);
                }
            }
        }
    }
    for rep in ["x+h", "x/h", "exp(h)+x"] {
        let term = src.replace("out(y) = x", &format!("out(y) = {rep}"));
        let m = model(&term, vec![s.clone()]);
        assert!(m.ode_circuit().unwrap().unwrap().mixed_rate(0, 1).is_none());
    }
}

fn prediction(r: &pharmsol::regions::AffineReadout, cell: &[(f64, f64)], site: &[f64]) -> I {
    assert_eq!(r.direction.len(), cell.len());
    r.direction
        .iter()
        .zip(cell)
        .zip(site)
        .fold(r.offset, |sum, ((&g, &(a, b)), &x)| {
            sum + g * (I::point(x) - I::point(a.midpoint(b)))
        })
}

#[test]
fn signed_varying_gain_and_time_coupled_transfer_are_enclosed() {
    let source = r#"
name = time_mix
kind = ode
params = k, r, a, b
states = x,z
outputs = y
dx(x) = bolus(iv) - (k+r*time)*x
dx(z) = (a + b*time)*x - (k+r*time)*z
out(y) = z
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build();
    let m = model(source, vec![s]);
    let c = m.ode_circuit().unwrap().unwrap();
    // In particular, transfer a+b t changes sign inside the panel.
    for &(k0, width) in &[(0.2, 0.2), (1., 0.05), (32., 0.01), (1000., 0.05)] {
        let cell = [
            (k0 - width, k0 + width),
            (-0.2, 0.125),
            (-0.5, 0.25),
            (-0.125, 1.),
        ];
        let (_, v) = c.trace(&cell).unwrap();
        let rows = v.affine().unwrap();
        for k in [k0 - width, k0, k0 + width] {
            for r in [-0.2, 0., 0.125] {
                for a in [-0.5, 0., 0.25] {
                    for b in [-0.125, 0., 0.25, 1.] {
                        let x = prediction(&rows[0][0], &cell, &[k, r, a, b]);
                        covers(x, (a + 0.5 * b) * (-k - r * 0.5).exp());
                    }
                }
            }
        }
    }
}

#[test]
fn affine_bounds_cover_all_signed_residence_fractions_and_common_rates() {
    // Exercise all symbols of the affine tape against a unit impulse.
    let src = r#"
name = log_rate
kind = ode
params = k, r, h, f
states = x, z
outputs = y
gain = exp((k-r)*2.0)
d = h*gain*(1.0-f)+f
dx(x) = bolus(iv) - d*x
dx(z) = x - d*z
out(y) = z*sqrt(1.0+k*k)/(1.0+exp(r))
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "y")
        .build();
    let m = model(src, vec![s]);
    let c = m.ode_circuit().unwrap().unwrap().mixed_rate(2, 3).unwrap();
    assert_eq!(c.contrast_pair(&[0, 1]), Some((0, 1)));
    let c = c.contrast(0, 1).unwrap();
    let mut checked = 0;
    for width in [0.002, 0.04, 0.25, 0.5] {
        let cell = [
            (-width, width),
            (0.5 - width, 0.5 + width),
            (1. - width, 1. + width),
            (0., 1.),
        ];
        let (_, trace) = c.mixed_trace(&cell, I::new(0.5, 1.5)).unwrap();
        let p = trace.affine().unwrap();
        for j in -2..=2 {
            for l in -2..=2 {
                for t in -2..=2 {
                    for f in [0., 0.25, 0.5, 1.] {
                        let delta = 0.5 * (j as f64) * width;
                        let r = 0.5 + 0.5 * (l as f64) * width;
                        let h = 1. + 0.5 * (t as f64) * width;
                        let k = delta + r;
                        let rho = f + (1. - f) * h;
                        if !(cell[2].0..=cell[2].1).contains(&rho) {
                            continue;
                        }
                        let truth = (-f - (1. - f) * h * (2. * delta).exp()).exp()
                            * (1. + k * k).sqrt()
                            / (1. + r.exp());
                        let limit = prediction(&p[0][0], &cell, &[delta, r, rho, f]);
                        covers(limit, truth);
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked >= 1500);
}
