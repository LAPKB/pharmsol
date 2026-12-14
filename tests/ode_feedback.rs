#![cfg(feature = "regions")]
//! Closed-form adversarial controls for the probabilistic transfer screen.
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const STAR: &str = r#"
name = symmetric_return
kind = ode
params = loss, p, q, r
states = a,b,c
outputs = cp
dx(a) = bolus(iv)+infusion(load) - (loss+p+q)*a + r*b + r*c
dx(b) = p*a - (loss+r)*b
dx(c) = q*a - (loss+r)*c
out(cp) = a
"#;
const TIMES: [f64; 5] = [0.25, 0.5, 2., 3., 12.];

fn make(src: &str, patient: Subject) -> RegionalModel {
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(src, &Data::new(vec![patient]), &errors, Default::default()).unwrap()
}
fn data() -> Subject {
    let mut patient = Subject::builder("p")
        .bolus(0., 2., "iv")
        .infusion(0., 1., "load", 0.5)
        .bolus(3., 1., "iv");
    for t in TIMES {
        patient = patient.observation(t, 0., "cp");
    }
    patient.build()
}
fn predictions(model: &RegionalModel, cell: &[(f64, f64)]) -> Vec<I> {
    model
        .ode_bands(cell)
        .unwrap()
        .expect("feedback screen")
        .gaussians()
        .unwrap()[0]
        .readings
        .iter()
        .map(|z| z.1)
        .collect()
}

// The total mass has common loss k, and the deviation of state a
// from r/(p+q+r) times that mass has loss k+p+q+r.
fn oracle([k, p, q, r]: [f64; 4], t: f64) -> [f64; 3] {
    let f = |lam: f64| {
        let len = t.min(0.5);
        let half = if lam == 0. {
            len
        } else {
            -(-lam * len).exp_m1() / lam
        };
        2. * ((-lam * t).exp() + (-lam * (t - len)).exp() * half)
            + if t > 3. { (-lam * (t - 3.)).exp() } else { 0. }
    };
    let mass = f(k);
    let rate = p + q + r;
    if rate == 0. {
        return [mass, 0., 0.];
    }
    let fast = f(k + rate);
    let extent = (mass - fast) / rate;
    [r * extent + fast, p * extent, q * extent]
}

#[test]
fn short_and_long_recurring_inputs_at_twelve_orders_of_stiffness() {
    for (j, read) in ["a", "b", "c"].iter().enumerate() {
        let model = make(
            &STAR.replace("out(cp) = a", &format!("out(cp) = {read}")),
            data(),
        );
        for rate in [0., 1. / 64., 1., 16., 256., 1e4, 1e8, 1e12] {
            let at = [0.125, 0.5 * rate, 0.25 * rate, rate];
            let h = predictions(&model, &at.map(|x| (x, x)));
            for (&b, t) in h.iter().zip(TIMES) {
                let expected = oracle(at, t)[j];
                assert!(
                    b.lower() <= expected + 1e-14 && b.upper() >= expected - 1e-14,
                    "row {j}, t={t}, rate {rate}: {b:?} vs {expected}"
                );
                assert!(
                    b.upper() - b.lower() < 1e-8,
                    "row {j}, t={t}, rate {rate}: {b:?}"
                );
            }
        }
        let h = predictions(&model, &[(0., 0.5), (0., 5.), (0., 3.), (0., 8.)]);
        for p in [0., 0.5, 5.] {
            for q in [0., 1., 3.] {
                for r in [0., 2., 8.] {
                    for k in [0., 0.25, 0.5] {
                        for (&b, t) in h.iter().zip(TIMES) {
                            let x = oracle([k, p, q, r], t)[j];
                            assert!(
                                b.lower() <= x + 1e-14 && x <= b.upper() + 1e-14,
                                "{b:?} vs {x}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn reject_ambiguous_leak_negative_transfer_and_cancelled_domain() {
    // Identical numerical ranges on independent parameters are not
    // sufficient to cancel them from a column.
    for source in [
        STAR.replace("loss+p+q", "loss+p+p"),
        STAR.replace("dx(c) = q*a", "dx(c) = -q*a"),
        STAR.replace("q*a - (loss+r)", "q*a + (0.0/(p-1.0))*b - (loss+r)"),
        STAR.replace("dx(b) = p*a", "dx(b) = p*a + b*c"),
    ] {
        let m = make(&source, data());
        assert!(
            m.ode_bands(&[(0., 0.125), (0., 2.), (0., 2.), (0., 2.)])
                .unwrap()
                .is_none(),
            "{source}"
        );
    }
}

#[test]
fn conservation_both_censor_tails_and_rate_boxes() {
    let source = STAR.replace("out(cp) = a", "out(cp) = a+b+c");
    let p = Subject::builder("s")
        .bolus(0., 2., "iv")
        .infusion(0., 1., "load", 0.5)
        .censored_observation(0.5, 3., "cp", Censor::BLOQ)
        .censored_observation(12., 3., "cp", Censor::ALOQ)
        .build();
    let m = make(&source, p);
    let truth = -2. * std::f64::consts::LN_2;
    for rates in [
        [(0., 0.), (0.1, 10.), (0., 3.), (2., 3.)],
        [(0., 0.), (1e9, 1e9), (0.5, 0.5), (1e8, 1e8)],
    ] {
        let score = m.ode_screen(&rates).unwrap().unwrap()[0];
        assert!(score.contains(truth), "{score:?}");
    }
}

#[test]
fn signed_incoming_state_sink_and_very_fast_scalar_replay() {
    let src = STAR.replace("dx(a) =", "init(a) = -4.0\ndx(a) = -0.25 +");
    let m = make(&src, data());
    for r in [1., 1e12] {
        let at = [0.125, 0.5 * r, 0.25 * r, r];
        let h = predictions(&m, &at.map(|x| (x, x)));
        let mut ll = -0.5 * TIMES.len() as f64 * (2. * std::f64::consts::PI).ln();
        for (u, t) in h.iter().zip(TIMES) {
            let response = |k: f64| 4. * (-k * t).exp() - 0.25 * (-k * t).exp_m1() / k;
            let x =
                oracle(at, t)[0] - (4. * response(at[0]) + 3. * response(at[0] + 1.75 * r)) / 7.;
            ll -= x * x * 0.5;
            assert!(
                u.lower() <= x + 1e-14 && x <= u.upper() + 1e-14,
                "{u:?} vs {x}"
            );
            assert!(u.upper() - u.lower() < 1e-9);
        }
        let score = m.ode_values(&at).unwrap().0[0];
        assert!(score.lower() <= ll + 1e-13 && ll <= score.upper() + 1e-13);
        assert!(score.upper() - score.lower() < 1e-9, "{score:?}");
    }
}

#[test]
fn repeated_quotients_and_covariate_drift_with_distinct_subjects() {
    let src = r#"
name = recycling
kind = ode
params = p,r,vol
covariates = u
states = a,b
outputs = cp
dx(a) = bolus(iv) - (p/vol)*u*a + r*u*b
dx(b) = (p/vol)*u*a - r*u*b
out(cp) = a
"#;
    let subjects = [
        (1., 0.5, 1.5),
        (10., 0.5, 1.5),
        (0.5, 3., 3.),
        (2., 0.5, 1.5),
    ];
    let s = subjects
        .iter()
        .enumerate()
        .map(|(i, &(dose, u, v))| {
            Subject::builder(format!("p{i}"))
                .bolus(0., dose, "iv")
                .covariate("u", 0., u)
                .covariate("u", 2., v)
                .observation(1., 0., "cp")
                .observation(2., 0., "cp")
                .build()
        })
        .collect();
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let m = RegionalModel::new(src, &Data::new(s), &errors, Default::default()).unwrap();
    let bounds = [(2., 3.), (0.5, 0.75), (1., 2.)];
    let h = m.ode_bands(&bounds).unwrap().unwrap().gaussians().unwrap();
    for (row, (dose, u, v)) in h.iter().zip(subjects) {
        for ((_, b), t) in row.readings.iter().zip([1., 2.]) {
            let z = u * t + (v - u) * t * t * 0.25;
            for k in [1., 1.5, 3.] {
                for r in [0.5, 0.625, 0.75] {
                    let x = dose * (r + k * (-(k + r) * z).exp()) / (k + r);
                    assert!(
                        b.lower() <= x + 1e-14 && x <= b.upper() + 1e-14,
                        "{b:?} vs {x}"
                    );
                }
            }
        }
    }
    assert!(m
        .ode_bands(&[(2., 3.), (0.5, 0.75), (0., 2.)])
        .unwrap()
        .is_none());
}

#[test]
fn tiny_rates_and_squaring_limit() {
    let m = make(STAR, data());
    let d = f64::from_bits(3);
    let at = [(0., 0.), (d, d), (0., 0.), (d, d)];
    for (b, t) in predictions(&m, &at).iter().zip(TIMES) {
        let near = 2. + 2. * t.min(0.5) + if t > 3. { 1. } else { 0. };
        assert!(b.contains(near), "{b:?} vs {near}");
    }
    let too_large = [(0., 0.), (1e40, 1e40), (0., 0.), (1e40, 1e40)];
    assert!(m.ode_bands(&too_large).unwrap().is_none());
}

#[test]
fn repeated_readings_do_not_recreate_mass() {
    let mut s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .infusion(0., 1., "load", 0.5)
        .bolus(1.5, 2., "iv");
    for i in 1..=64 {
        s = s.observation(i as f64 * 0.25, 0., "cp");
    }
    let m = make(STAR, s.build());
    let b = predictions(&m, &[(0., 0.3), (0., 1e9), (0., 1e9), (0., 1e9)]);
    for (i, u) in b.iter().enumerate() {
        let cap = if i == 0 {
            1.5
        } else if i < 6 {
            2.
        } else {
            4.
        };
        assert!(
            u.lower() >= -1e-14 && u.upper() <= cap + 1e-10,
            "{i}: {u:?}"
        );
    }
}

#[test]
fn ring_at_eight_state_limit() {
    let source = r#"
name = ring
kind = ode
params = k
states = a,b,c,d,e,f,g,h
outputs = cp
dx(a) = bolus(iv) + k*h - k*a
dx(b) = k*a - k*b
dx(c) = k*b - k*c
dx(d) = k*c - k*d
dx(e) = k*d - k*e
dx(f) = k*e - k*f
dx(g) = k*f - k*g
dx(h) = k*g - k*h
out(cp) = a
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "cp")
        .build();
    let m = make(source, s);
    // At k=1, use the probability of 0,8,16,… jumps. At k=1e12,
    // Fourier modes other than 0 have magnitude below exp(-2e11).
    let exact = (-1_f64).exp() * (1. + 1. / 40320. + 1. / 20922789888000.);
    for (rate, want) in [(1., exact), (1e12, 0.125)] {
        let b = predictions(&m, &[(rate, rate)])[0];
        assert!(b.contains(want), "{b:?} vs {want}");
        assert!(b.upper() - b.lower() < 1e-10, "{b:?}");
    }
}

#[test]
fn convex_covariate_sweep_recovers_a_positive_denominator_but_refuses_a_true_pole() {
    let src = r#"
name = swept_rate
kind = ode
params = v,w
covariates = z@linear
states = a,b
outputs = cp
turnover = 1.0 / (v*(1.0-z)+w*z)
dx(a) = bolus(iv) - turnover*a + turnover*b
dx(b) = turnover*a - turnover*b
out(cp) = a
"#;
    let mut s = Subject::builder("p")
        .covariate("z", 0., 0.)
        .covariate("z", 1., 1.)
        .bolus(0., 2., "iv")
        .observation(1., 0., "cp")
        .build();
    s.occasions_mut()[0]
        .covariates_mut()
        .get_covariate_mut("z")
        .unwrap()
        .set_fixed(false);
    let h = predictions(&make(src, s.clone()), &[(1., 2.), (2., 3.)])[0];
    for v in [1_f64, 1.5, 2.] {
        for w in [2., 2.5, 3.] {
            let area = if w == v {
                1. / v
            } else {
                (w / v).ln() / (w - v)
            };
            assert!(
                h.contains(1. + (-2. * area).exp()),
                "volume {v},{w} bounds {h:?}"
            );
        }
    }
    let bad = make(&src.replace("v*(1.0-z)+w*z", "v*(1.0-z)-w*z"), s);
    assert!(bad.ode_bands(&[(1., 1.), (1., 1.)]).unwrap().is_none());
}

#[test]
fn scaled_zero_transfer_face_and_underflowing_negative_transfer() {
    let source = r#"
name = scaled_rate
kind = ode
params = p,q
states = a,b
outputs = cp
k = 2.0*(p+q)
dx(a) = bolus(iv) - k*a + 0.25*b
dx(b) = k*a - 0.25*b
out(cp) = a
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "cp")
        .build();
    let m = make(source, s.clone());
    let a = predictions(&m, &[(0., 1.), (0., 1.)])[0];
    for k in [0_f64, 0.25, 1., 2., 4.] {
        let v = (0.25 + k * (-(k + 0.25)).exp()) / (k + 0.25);
        assert!(a.contains(v), "{a:?} {k} {v}");
    }
    let bad = make(&source.replace("2.0*(p+q)", "-0.25*p+q"), s);
    let tiny = f64::from_bits(1);
    // The true negative transfer has magnitude below f64::MIN_SUBNORMAL.
    assert!(bad.ode_bands(&[(tiny, tiny), (0., 0.)]).unwrap().is_none());
}

#[test]
fn explicit_time_is_not_a_stationary_field() {
    let source = r#"
name = time_rate
kind = ode
params = p,q
states = a,b
outputs = cp
u = 1.0+time
dx(a) = bolus(iv) - p*u*a + q*u*b
dx(b) = p*u*a - q*u*b
out(cp) = a
"#;
    let s = Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(0.5, 0., "cp")
        .observation(1., 0., "cp")
        .observation(1.5, 0., "cp")
        .build();
    for q in [0_f64, 0.5] {
        let v = predictions(&make(source, s.clone()), &[(1., 1.), (q, q)]);
        for (&b, t) in v.iter().zip([0.5, 1., 1.5]) {
            let exact = (q + (-(1. + q) * (t + 0.5 * t * t)).exp()) / (1. + q);
            assert!(b.contains(exact), "q={q}, t={t}: {b:?} vs {exact}");
        }
    }
    let pole = make(&source.replace("1.0+time", "1.0/(0.625-time)"), s.clone());
    assert!(pole.ode_bands(&[(1., 1.), (0.5, 0.5)]).unwrap().is_none());
    let lagged = make(&source.replace("dx(a)", "lag(iv) = p\ndx(a)"), s);
    assert!(lagged.ode_bands(&[(0., 0.5), (0.5, 1.)]).unwrap().is_none());
}

#[test]
fn explicit_time_interval_can_be_subdivided_before_certifying_the_field() {
    let source = r#"
name = supplied_time
kind = ode
params = v,w
states = a,b
outputs = cp
k = 1.0/(v*(1.0-time)+w*time)
dx(a) = bolus(iv) - k*a + k*b
dx(b) = k*a - k*b
out(cp) = a
"#;
    let s = Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(1., 0., "cp")
        .build();
    let bounds = [(1., 1.), (1., 1.)];
    let h = predictions(&make(source, s.clone()), &bounds)[0];
    assert!(h.contains(1. + (-2_f64).exp()));
    let singular = make(&source.replace("+w*time", "-w*time"), s);
    assert!(singular.ode_bands(&bounds).unwrap().is_none());
}

#[test]
fn keep_a_final_path_attempt_for_a_triangular_kink() {
    // At t=1, b=exp(-1) integral_0^1 max(t,1/2) dt = 5/(8e).
    let src = r#"
name = limited_triangular
kind = ode
params = kin,cut
states = a,b
outputs = cp
dx(a) = bolus(iv) - kin*a
dx(b) = max(time,cut)*a - kin*b
out(cp) = b
"#;
    let assay = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 1., "iv")
        .observation(1., 0., "cp")
        .build()]);
    let truth = -0.5 * (std::f64::consts::TAU.ln() + (0.625 * (-1_f64).exp()).powi(2));
    for n in [1, 2, 4, 8, 16] {
        let cfg = pharmsol::regions::Integration {
            max_attempts: n,
            ..Default::default()
        };
        let m = RegionalModel::new(src, &data, &assay, cfg).unwrap();
        let (ll, attempts) = m.ode_values(&[1., 0.5]).unwrap();
        assert!(attempts <= n && ll[0].contains(truth));
    }
}
