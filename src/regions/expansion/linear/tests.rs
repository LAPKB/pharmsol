use super::super::super::affine::A;
use super::*;

// A synthetic staggered cohort exercises reuse across subjects, variable
// doses, moving clocks, predicted outputs and per-reading fixed assays.
fn cohort(count: usize, phases: usize) -> crate::regions::RegionalModel {
    use crate::{AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt};
    let src = r#"
name = repeated
kind = ode
params = u, v, d, scale
states = left, right
outputs = y
lag(po) = d
dx(left) = bolus(po) - u * left
dx(right) = u * left - v * right
out(y) = right / scale
"#;
    let subjects = (0..count)
        .map(|i| {
            let mut s = Subject::builder(format!("p{i}"));
            for k in 0..6 {
                s = s.bolus(24. * k as f64, (2 + i % 2) as f64, "po");
            }
            for (j, t) in [0., 1., 2., 3., 4., 7., 13.].into_iter().enumerate() {
                let offset = ((37 * i + 13 * j + i * j) % phases) as f64 / 64.;
                s = s.observation(120. + t + offset, (i + j + 1) as f64 / 8., "y");
            }
            s.build()
        })
        .collect();
    let e = AssayErrorModels::new()
        .add(
            "y",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.7, 0.11, 0., 0.), 0.),
        )
        .unwrap();
    crate::regions::RegionalModel::new(src, &Data::new(subjects), &e, Default::default()).unwrap()
}

fn one_worker<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(f)
}

#[test]
fn directed_fast_patch_agrees_with_mpfr_on_scores_and_gradients() {
    one_worker(|| {
        let m = cohort(4, 17);
        let intersects = |x: I, y: I| x.lower() <= y.upper() && y.lower() <= x.upper();
        let mut worst = 0_f64;
        for (u, v) in [(0.8, 0.1), (0.25, 0.25), (0.05, 2.), (1.01, 1.)] {
            let x = [u, v, 0.5, 1.];
            for width in [0.001, 0.1, 0.35] {
                let bounds = x.map(|p| (p * (1. - width), p * (1. + width)));
                edge::MPFR_ONLY.set(true);
                let reference = m.ode_patch(&bounds, &x).unwrap().scores(&bounds).unwrap();
                let sites = m.ode_values(&x).unwrap();
                edge::MPFR_ONLY.set(false);
                let fast = m.ode_patch(&bounds, &x).unwrap().scores(&bounds).unwrap();
                assert_eq!(sites, m.ode_values(&x).unwrap());
                for ((a, b), y) in reference.iter().zip(&fast).zip(&sites.0) {
                    assert!(intersects(a.log.value, b.log.value));
                    assert!(intersects(*y, b.log.value));
                    for (&p, &q) in a.log.gradient.iter().zip(&b.log.gradient) {
                        assert!(intersects(p, q), "{p:?} vs {q:?}");
                    }
                    let change = (a.bound.upper() - b.bound.upper())
                        .abs()
                        .max((a.bound.lower() - b.bound.lower()).abs())
                        / a.bound.magnitude().max(1.);
                    worst = worst.max(change);
                    assert!(change < 1e-8, "{:?} vs {:?}", a.bound, b.bound);
                }
            }
        }
        eprintln!("max normalized bound endpoint change {worst:.3e}");
    });
}

#[test]
fn omitted_scale_before_direct_lag_restores_full_derivative_order() {
    use crate::regions::{OdeScale, RegionalModel};
    use crate::{AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt};
    let src = r#"
name = reordered
kind = ode
params = scale, u, v, d
states = left, right
outputs = y
lag(po) = d
dx(left) = bolus(po) - u * left
dx(right) = u * left - v * right
out(y) = right / scale
"#;
    let data = Data::new(vec![Subject::builder("p")
        .bolus(120., 5., "po")
        .observation(120.5, 0.1, "y")
        .observation(122., 0.2, "y")
        .build()]);
    let errors = AssayErrorModels::new()
        .add(
            "y",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1.2, 0., 0., 0.), 0.),
        )
        .unwrap();
    let model = RegionalModel::new(src, &data, &errors, Default::default()).unwrap();
    let b = [(0.25, 0.75), (0.8, 1.2), (0.05, 0.1), (0.3, 0.5)];
    let scale = OdeScale {
        pivot: 0,
        paired: None,
        ratio: false,
    };
    for lag in [0.4, 0.5] {
        let x = [0.5, 1., 0.08, lag];
        let mut norm = b;
        norm[0] = (1., 1.);
        let mut origin = x;
        origin[0] = 1.;
        let mut full = model.build_patch(&norm, &origin, true, None).unwrap();
        full.pivot = Some(0);
        full.bounds = b.to_vec();
        full.center = x.to_vec();
        let full = full.scores(&b).unwrap().remove(0);
        let compact = model
            .ode_scaled_patch(scale, &b, &x)
            .unwrap()
            .scores(&b)
            .unwrap()
            .remove(0);
        assert_eq!(compact.log.curvature.len(), 10);
        assert_eq!(compact.log.gradient.len(), 4);
        assert!(!compact.log.gradient[3].contains(0.));
        for (&a, &b) in compact.log.gradient.iter().zip(&full.log.gradient) {
            assert!(
                a.lower() <= b.upper() && b.lower() <= a.upper(),
                "{a:?} vs {b:?}"
            );
        }
        for s in [0.25, 0.5, 0.75] {
            for d in [0.3, 0.4, 0.5] {
                let truth = model.ode_values(&[1. / s, 1., 0.08, d]).unwrap().0[0];
                let span =
                    compact
                        .log
                        .range(&[I::point(s - 0.5), I::ZERO, I::ZERO, I::point(d - lag)]);
                assert!(span.lower() <= truth.upper() && truth.lower() <= span.upper());
            }
        }
    }
}

#[test]
#[ignore = "informational one-worker synthetic timing"]
fn repeated_dose_cost() {
    one_worker(|| {
        use std::{hint::black_box, time::Instant};
        for phases in [7, 17] {
            let m = cohort(20, phases);
            let x = [0.84, 0.068, 0.5, 1.];
            let b = x.map(|p| (0.9 * p, 1.1 * p));
            let run = |reference, scaled| {
                edge::MPFR_ONLY.set(reference);
                let build = || {
                    if scaled {
                        let scale = crate::regions::OdeScale {
                            pivot: 3,
                            paired: None,
                            ratio: false,
                        };
                        m.ode_scaled_patch(scale, black_box(&b), &x).unwrap()
                    } else {
                        m.ode_patch(black_box(&b), &x).unwrap()
                    }
                };
                let patch = build();
                let mut dt = Vec::new();
                let mut scoring = Vec::new();
                for _ in 0..21 {
                    let now = Instant::now();
                    let p = black_box(build());
                    dt.push(now.elapsed());
                    let now = Instant::now();
                    black_box(p.scores(&b).unwrap());
                    scoring.push(now.elapsed());
                }
                dt.sort();
                scoring.sort();
                eprintln!("{} advances, {phases} phases, MPFR only {reference}, scaled {scaled}, median patch {:?}, scores {:?}",
                patch.attempts(), dt[10], scoring[10]);
            };
            run(true, false);
            run(false, false);
            run(false, true);
        }
    });
}

fn settings() -> Settings {
    Settings {
        time: A::zero(),
        scalar_duration: None,
        rates: vec![I::ONE],
        covariates: vec![(I::ONE, I::ZERO)],
    }
}
fn c(x: f64) -> J {
    J::constant(I::point(x))
}
fn aligned(actual: I, expected: f64) {
    assert!(actual.contains(expected), "{actual:?} missed {expected}");
    assert!(
        actual.upper() - actual.lower() < 1e-10 * expected.abs().max(1.),
        "{actual:?}"
    );
}
fn covers(y: &J, d: &[f64], expected: f64) {
    let out = y.range(&d.iter().copied().map(I::point).collect::<Vec<_>>());
    assert!(
        out.contains(expected),
        "{out:?} missed {expected} for {d:?}"
    );
}
fn lag() -> Program {
    // u'=-ka*u, w'=ka*u-ke*w.
    Program {
        ops: vec![
            Op::Constant(0.),
            Op::Parameter(0),
            Op::Parameter(1),
            Op::State(0),
            Op::State(1),
            Op::Mul(1, 3),
            Op::Mul(2, 4),
            Op::Sub(0, 5),
            Op::Sub(5, 6),
        ],
        results: vec![7, 8],
    }
}
#[test]
fn repeated_diagonal_rates_preserve_mixed_curvature() {
    let (k, h) = (0.125_f64, 96_f64);
    let params = [J::parameter(k, 0, 2), J::parameter(k, 1, 2)];
    let run = |radius| {
        advance(
            &lag(),
            &settings(),
            &params,
            &[I::symmetric(radius); 2],
            &c(h),
            &[c(1.), c(0.)],
        )
        .unwrap()
    };
    let t = run(0.);
    let e = (-h * k).exp();
    aligned(t[0].value, e);
    aligned(t[1].value, h * k * e);
    aligned(t[1].gradient[0], h * e * (1. - k * h / 2.));
    aligned(t[1].gradient[1], -k * h * h * e / 2.);
    aligned(t[1].curvature[0], e * h * h * (-0.5 + k * h / 6.));
    aligned(t[1].curvature[1], e * h * h * (-0.25 + k * h / 12.));
    aligned(t[1].curvature[2], e * h * h * k * h / 6.);
    let y = run(0.0625);
    for i in -4..=4 {
        for j in -4..=4 {
            let d = [i as f64 / 64., j as f64 / 64.];
            let (a, b) = (k + d[0], k + d[1]);
            let central = if a == b {
                a * h * (-a * h).exp()
            } else {
                a * ((-b * h).exp() - (-a * h).exp()) / (a - b)
            };
            covers(&y[0], &d, (-a * h).exp());
            covers(&y[1], &d, central);
        }
    }
}

#[test]
fn zero_clearance_with_moving_duration_and_forcing() {
    let rhs = Program {
        ops: vec![
            Op::Rate(0),
            Op::State(0),
            Op::Parameter(0),
            Op::Mul(1, 2),
            Op::Sub(0, 3),
        ],
        results: vec![4],
    };
    let run = |r| {
        advance(
            &rhs,
            &settings(),
            &[J::parameter(0., 0, 2)],
            &[I::symmetric(r); 2],
            &J::parameter(2., 1, 2),
            &[c(2.)],
        )
        .unwrap()
        .remove(0)
    };
    let y = run(0.);
    aligned(y.value, 4.);
    aligned(y.gradient[0], -6.);
    aligned(y.gradient[1], 1.);
    aligned(y.curvature[0], 16. / 3.);
    aligned(y.curvature[1], -2.);
    aligned(y.curvature[2], 0.);
    let y = run(0.25);
    for i in -4..=4 {
        for j in -4..=4 {
            let d = [i as f64 / 16., j as f64 / 16.];
            let (k, t) = (d[0], 2. + d[1]);
            let truth = if k == 0. {
                2. + t
            } else {
                2. * (-k * t).exp() - (-k * t).exp_m1() / k
            };
            covers(&y, &d, truth);
        }
    }
}

#[test]
fn cache_distinguishes_duration_derivatives_and_exogenous_inputs_at_a_tie() {
    // x' = k*x + r*c, x(0) = 1. The elapsed time h(t) = s*t + q*t²
    // vanishes at the anchor for every call, but the derivatives differ.
    let rhs = Program {
        ops: vec![
            Op::State(0),
            Op::Parameter(0),
            Op::Mul(0, 1),
            Op::Rate(0),
            Op::Covariate(0),
            Op::Mul(3, 4),
            Op::Add(2, 5),
        ],
        results: vec![6],
    };
    let params = [J::parameter(2., 0, 2)];
    let maps = Transitions::new(&rhs, &params, &[I::ZERO; 2]);
    let check = |s, q, rate, cov| {
        let mut h = J::zero(2);
        h.gradient[1] = I::point(s);
        h.curvature[2] = I::point(q);
        let mut at = settings();
        at.rates[0] = I::point(rate);
        at.covariates[0].0 = I::point(cov);
        let y = maps.advance(&at, &h, &[c(1.)]).unwrap().remove(0);
        let speed = 2. + rate * cov;
        aligned(y.value, 1.);
        aligned(y.gradient[0], 0.);
        aligned(y.gradient[1], speed * s);
        aligned(y.curvature[0], 0.);
        aligned(y.curvature[1], 0.5 * s);
        aligned(y.curvature[2], speed * (q + s * s));
    };
    check(1., 0., 1., 1.);
    check(2., 0., 1., 1.);
    check(2., 0.5, 1., 1.);
    check(2., 0.5, 3., 1.);
    check(2., 0.5, 3., 2.);
    check(1., 0., 1., 1.);
}

#[test]
fn feedback_and_forcing_use_the_full_transition() {
    // u'=p(w-u)+r, w'=p(u-w), u(0)=1, w(0)=0.
    let rhs = Program {
        ops: vec![
            Op::State(0),
            Op::State(1),
            Op::Parameter(0),
            Op::Rate(0),
            Op::Sub(1, 0),
            Op::Sub(0, 1),
            Op::Mul(2, 4),
            Op::Mul(2, 5),
            Op::Add(6, 3),
        ],
        results: vec![8, 7],
    };
    let run = |r, radius| {
        let mut at = settings();
        at.rates[0] = I::point(r);
        advance(
            &rhs,
            &at,
            &[J::parameter(1., 0, 1)],
            &[I::symmetric(radius)],
            &c(3.),
            &[c(1.), c(0.)],
        )
        .unwrap()
    };
    let y = run(0., 0.);
    let e = (-6_f64).exp();
    aligned(y[0].value, 0.5 * (1. + e));
    aligned(y[0].gradient[0], -3. * e);
    aligned(y[0].curvature[0], 9. * e);
    for r in [0., 1.] {
        let y = run(r, 0.125);
        for i in -8..=8 {
            let d = i as f64 / 64.;
            let p = 1. + d;
            let diff = (-6. * p).exp() - r * (-6. * p).exp_m1() / (2. * p);
            covers(&y[0], &[d], 0.5 * (1. + 3. * r + diff));
            covers(&y[1], &[d], 0.5 * (1. + 3. * r - diff));
        }
    }
}

#[test]
fn three_stage_cascade_requires_more_than_a_single_edge() {
    let rhs = Program {
        ops: vec![
            Op::Constant(0.),
            Op::State(0),
            Op::State(1),
            Op::State(2),
            Op::Sub(0, 1),
            Op::Sub(1, 2),
            Op::Sub(2, 3),
        ],
        results: vec![4, 5, 6],
    };
    let y = advance(&rhs, &settings(), &[], &[], &c(8.), &[c(1.), c(0.), c(0.)]).unwrap();
    let e = (-8_f64).exp();
    aligned(y[0].value, e);
    aligned(y[1].value, 8. * e);
    aligned(y[2].value, 32. * e);
}

#[test]
fn no_rate_difference_division_at_coincidence() {
    for h in [0.125, 24., 120.] {
        for k in [0., 0.125_f64, 1.] {
            for b in [k, k.next_up(), k + 0.125] {
                let t = advance(
                    &lag(),
                    &settings(),
                    &[c(k), c(b)],
                    &[],
                    &c(h),
                    &[c(1.), c(0.)],
                )
                .unwrap();
                let diff = (b - k) * h;
                let truth = k
                    * h
                    * (-h * k).exp()
                    * if diff == 0. {
                        1.
                    } else {
                        -(-diff).exp_m1() / diff
                    };
                aligned(t[1].value, truth);
            }
        }
    }
}

#[test]
fn reject_false_affinity_and_input_drift() {
    let run = |rhs: &Program, at: &Settings| advance(rhs, at, &[], &[], &c(1.), &[c(0.5)]);
    // x(x-1) is zero at both 0 and 1. Point probes would pass.
    let mut rhs = Program {
        ops: vec![Op::State(0), Op::Constant(1.), Op::Sub(0, 1), Op::Mul(0, 2)],
        results: vec![3],
    };
    assert!(run(&rhs, &settings()).is_none());
    rhs.ops[3] = Op::Div(0, 2);
    assert!(run(&rhs, &settings()).is_none());
    rhs.ops[3] = Op::Time;
    assert!(run(&rhs, &settings()).is_none());
    rhs.ops[3] = Op::Covariate(0);
    let mut at = settings();
    aligned(run(&rhs, &at).unwrap()[0].value, 1.5);
    at.covariates[0].1 = I::ONE;
    assert!(run(&rhs, &at).is_none());
}

#[test]
fn broad_disposition() {
    let v = [I::symmetric(0.4), I::symmetric(0.0495), I::symmetric(0.125)];
    let params = [J::parameter(0.5, 0, 3), J::parameter(0.0505, 1, 3)];
    let step = |x: &[J], t: &J| advance(&lag(), &settings(), &params, &v, t, x).unwrap();
    let mut x = vec![c(1.), c(0.)];
    for index in 0..=1 {
        for h in [0.25, 1., 3., 8., 12., 24., 48., 96., 120.] {
            let y = step(&x, &J::parameter(h, 2, 3));
            let range = y[1].range(&v);
            // Previously wider than 230 and 412, respectively, at 120 h.
            let ceiling = if index == 0 { 2.6 } else { 14. };
            assert!(range.upper() - range.lower() < ceiling, "{h} h, {range:?}");
            for k in [0.1_f64, 0.3, 0.5, 0.9] {
                for e in [0.001_f64, 0.05, 0.1] {
                    for dh in [-0.125, 0., 0.125] {
                        let time = h + dh;
                        let mut truth = 0.;
                        for z in 0..=5 * index {
                            let t = time + 24. * z as f64;
                            truth += if k == e {
                                k * t * (-k * t).exp()
                            } else {
                                k * ((-e * t).exp() - (-k * t).exp()) / (k - e)
                            };
                        }
                        covers(&y[1], &[k - 0.5, e - 0.0505, dh], truth);
                    }
                }
            }
        }
        if index == 0 {
            for _ in 0..5 {
                x = step(&x, &c(24.));
                x[0].value = x[0].value + I::ONE;
            }
        }
    }
}
