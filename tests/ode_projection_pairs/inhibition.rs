use super::{model, Subject, SubjectBuilderExt, BOX, INDIRECT, SIMPLE};

const FIXED: [(f64, f64); 3] = [(0.1, 2.), (0.1, 1.), (10., 10.)];

fn point(id: &str, dose: f64, start: f64, y: f64) -> Subject {
    Subject::builder(id)
        .bolus(start, dose, "load")
        .observation(1., y, "measure")
        .build()
}

#[test]
fn curved_constraint_detects_an_error_permitted_by_the_simple_ratio() {
    // At dose ratio two, X_a >= X_b/(2-X_b/10). Construct observations
    // half a unit along the outward normal at (10/3,5) with slope 8/9.
    // The old ratio X_a>=X_b/2 has zero cost on these observations.
    let a = point("a", 2., 0., 17. / 6.);
    let b = point("b", 1., 0., 49. / 9.);
    let m = model(SIMPLE, vec![a.clone(), b.clone()]);
    let bound = m.ode_pair_costs(&[0], &FIXED).unwrap()[0][1];
    let exact = 0.5 * (0.25 + 16. / 81.);
    assert!(bound <= exact && bound > exact - 1e-8, "{bound} vs {exact}");
    let reverse = model(SIMPLE, vec![b, a.clone()]);
    assert_eq!(reverse.ode_pair_costs(&[0], &FIXED).unwrap()[0][1], bound);
    let shifted = point("b", 1., f64::EPSILON / 8., 49. / 9.);
    assert_eq!(
        model(SIMPLE, vec![a, shifted])
            .ode_pair_costs(&[0], &FIXED)
            .unwrap()[0][1],
        0.
    );
}

#[test]
fn repeated_readings_share_a_single_unknown_noisy_baseline() {
    let patient = |id: &str, dose, y, anchored| {
        let mut s = Subject::builder(id).bolus(0., dose, "load");
        if anchored {
            s = s.observation(0., 10. - 1. / 18., "measure");
        }
        s.observation(1., y, "measure")
            .observation(2., y, "measure")
            .build()
    };
    let gain = |anchored| {
        let a = patient("a", 2., 17. / 6., anchored);
        let b = patient("b", 1., 49. / 9., anchored);
        model(SIMPLE, vec![a, b])
            .ode_pair_costs(&[0], &[(0.1, 2.), (0.1, 1.), (5., 20.)])
            .unwrap()[0][1]
    };
    // B=10 and two copies of (10/3,5) solve the relaxation. Counting
    // the anchor twice or fixing it at its measured value would overstate
    // the cost. The unanchored bound may instead use B=20.
    let exact = (0.25 + 16. / 81.) + 1. / 324.;
    let anchored = gain(true);
    assert!(
        anchored <= exact && anchored > exact - 1e-3,
        "{anchored} vs {exact}"
    );
    assert!(gain(false) < 0.1);
}

#[test]
fn differing_response_rates_do_not_use_the_common_kernel_bound() {
    let src = SIMPLE
        .replace("states =", "covariates = speed\nstates =")
        .replace("k * (start", "k * speed * (start");
    let patient = |id: &str, dose, y, speed| {
        Subject::builder(id)
            .bolus(0., dose, "load")
            .covariate("speed", 0., speed)
            .observation(1., y, "measure")
            .build()
    };
    let a = patient("a", 2., 17. / 6., 1.);
    let b = patient("b", 1., 49. / 9., 2.);
    assert_eq!(
        model(&src, vec![a, b])
            .ode_pair_costs(&[0], &FIXED)
            .unwrap()[0][1],
        0.
    );
}

fn two_poles() -> String {
    SIMPLE
        .replace(
            "states = source",
            "covariates = loss\nstates = depot, source",
        )
        .replace(
            "dx(source) = bolus(load) - a * source",
            "dx(depot) = bolus(load) - a * depot\ndx(source) = a * depot - loss * source",
        )
}

#[test]
fn a_cell_specific_pole_share_limits_relative_exposure() {
    let src = two_poles();
    let patient = |id: &str, loss, y| {
        Subject::builder(id)
            .bolus(0., 2., "load")
            .covariate("loss", 0., loss)
            .observation(1., y, "measure")
            .build()
    };
    let m = model(&src, vec![patient("a", 0.25, 1.6), patient("b", 1.25, 3.)]);
    // Treating the second pole as active for the whole interval gives
    // R=exp(1), too loose to reject 1.6. For a<=0.25 the shared slower
    // pole takes at least half the age in expectation. R<=exp(0.5)
    // forces X_a>=3/(0.7 exp(0.5)+0.3)>2 at X_b=3.
    let narrow = m
        .ode_pair_costs(&[0], &[(0.1, 0.25), (0.1, 1.), (10., 10.)])
        .unwrap()[0][1];
    let wide = m
        .ode_pair_costs(&[0], &[(0.1, 100.), (0.1, 1.), (10., 10.)])
        .unwrap()[0][1];
    assert!(narrow > 0.04, "{narrow}");
    assert_eq!(wide, 0.);
}

#[test]
fn feasible_unequal_poles_and_positive_scaled_readouts_cost_zero() {
    let source = two_poles()
        .replace("covariates = loss", "covariates = loss, scale")
        .replace("1.0 + source", "1.0 + pow(source, 2.0)")
        .replace("out(measure) = response", "out(measure) = scale * response");
    // Independent check using the exact two-pole input (including the
    // repeated pole limit) and Simpson integration of the response.
    let a = 0.25_f64;
    let k = 0.3_f64;
    let mut patients = vec![];
    for (loss, dose, scale) in [
        (0.01_f64, 1., 1.),
        (0.25, 2., 2.),
        (0.26, 2., 1.),
        (1.25, 5., 0.7),
        (4., 20., 2.2),
    ] {
        let mut s = Subject::builder(format!("p{}", patients.len()))
            .bolus(0., dose, "load")
            .covariate("loss", 0., loss)
            .covariate("scale", 0., scale)
            .observation(0., 10. * scale, "measure");
        for time in [0.05, 2., 8., 20.] {
            let n = 4096;
            let step = time / n as f64;
            let mut sum = 0.;
            for i in 0..=n {
                let t = step * i as f64;
                let input = dose
                    * a
                    * if a == loss {
                        t * (-a * t).exp()
                    } else {
                        ((-a * t).exp() - (-loss * t).exp()) / (loss - a)
                    };
                let weight = if i == 0 || i == n {
                    1.
                } else if i % 2 == 0 {
                    2.
                } else {
                    4.
                };
                sum += weight * k * (-k * (time - t)).exp() / (1. + input * input);
            }
            let y = 10. * scale * ((-k * time).exp() + sum * step / 3.);
            s = s.observation(time, y, "measure");
        }
        patients.push(s.build());
    }
    let m = model(&source, patients);
    let cost = m
        .ode_pair_costs(&[0], &[(a, a), (k, k), (5., 20.)])
        .unwrap();
    assert!(cost.iter().flatten().all(|&x| x < 1e-12), "{cost:?}");
}

#[test]
fn repeated_three_pole_witnesses_bound_every_pair_after_noise() {
    // The two outer rates are a=1/4. The middle rate l varies with mass.
    // Convolving twice gives exp(-at)*(exp(z)-1-z)/(a-l)^2, z=(a-l)t,
    // with limit t² exp(-at)/2 when l=a. Integrate the normalized Hill
    // response independently after s=t*u² to smooth the endpoint.
    let response = |mass: f64, dose: f64, h: f64, t: f64| {
        let a = 0.25_f64;
        let k = 0.3_f64;
        let scale = mass / 10.;
        let diff = a - a * scale.powf(-0.25);
        let count = 4096;
        let mut sum = 0.;
        for i in 0..=count {
            let u = i as f64 / count as f64;
            let s = t * u * u;
            let z = diff * s;
            let shape = if diff == 0. {
                0.5 * s * s
            } else {
                (z.exp_m1() - z) / (diff * diff)
            };
            let input = dose * a * a / (2. * scale) * (-a * s).exp() * shape;
            let weight = if i == 0 || i == count {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            };
            sum += weight * 2. * t * u * k * (-k * (t - s)).exp() / (1. + (input / 1.2).powf(h));
        }
        scale * 12. * ((-k * t).exp() + sum / (3. * count as f64))
    };
    let src = INDIRECT.replace("out(measure) = index", "out(measure) = index * mass / 10.0");
    for h in [0.6, 1., 2.4] {
        let domain = [0.25, 0.5, 2., 0.25, 1.2, h, 0.3, 12.].map(|x| (x, x));
        for noise in [0., 0.25] {
            let mut subjects = vec![];
            let mut truth = vec![];
            for (mass, dose) in [
                (0.625, 0.125),
                (10., 2.),
                (160., 32.),
                (10., 0.2),
                (160., 320.),
                (50.625, 5.),
            ] {
                let i = subjects.len();
                let mut s = Subject::builder(format!("p{i}"))
                    .bolus(0., dose, "load")
                    .covariate("mass", 0., mass);
                let mut cost = 0.;
                for (j, time) in [0., 0.125, 2., 8., 24., 48.].into_iter().enumerate() {
                    let error = noise * (((3 * i + 2 * j) % 5) as f64 - 2.);
                    cost += error * error * 0.5;
                    s = s.observation(time, response(mass, dose, h, time) + error, "measure");
                }
                subjects.push(s.build());
                truth.push(cost);
            }
            let m = model(&src, subjects);
            let requests = (0..truth.len())
                .flat_map(|i| (0..i).map(move |j| (i, j, 15)))
                .collect::<Vec<_>>();
            let shifted = m.ode_shifted_pair_costs(&[0], &domain, &requests).unwrap();
            let linked_shifted = m
                .ode_linked_shifted_pair_costs(&[0], &domain, &requests)
                .unwrap();
            let eps = if noise == 0. { 1e-12 } else { 1e-7 };
            let domains = vec![domain.to_vec(); truth.len()];
            let budgets = vec![15; truth.len()];
            let (singles, linked) = m
                .ode_linked_convolution_costs(&[0], &domains, &budgets)
                .unwrap();
            let (individual, totals, profiles) = m
                .ode_linked_convolution_profiles(&[0], &domains, &budgets)
                .unwrap();
            assert_eq!(singles, individual);
            assert_eq!(linked, totals);
            assert!(!profiles.is_empty());
            for (i, rows) in profiles {
                assert!(
                    rows.iter().any(|row| row.len() == truth.len()
                        && row
                            .iter()
                            .zip(&truth)
                            .all(|(&g, &t)| g >= 0. && g <= t + eps)),
                    "no common loss profile for anchor {i} at degree {h}"
                );
            }
            for gains in [
                singles,
                m.ode_convolution_costs(&[0], &domain, &budgets).unwrap(),
            ] {
                for (g, &c) in gains.into_iter().zip(&truth) {
                    assert!(g >= 0. && g <= c + eps, "{h} {noise} {g} {c}");
                }
            }
            assert!(!linked.is_empty());
            for (i, j, g) in linked {
                for (gain, (a, b)) in g.into_iter().zip([(1., 1.), (3., 1.), (1., 3.)]) {
                    assert!(
                        gain >= 0. && gain <= a * truth[i] + b * truth[j] + eps,
                        "linked {i} {j} {a} {b} {gain} {:?}",
                        truth
                    );
                }
            }
            for (&(i, j, _), g) in requests
                .iter()
                .zip(shifted)
                .chain(requests.iter().zip(linked_shifted))
            {
                for (gain, (a, b)) in g.into_iter().zip([(1., 1.), (3., 1.), (1., 3.)]) {
                    assert!(
                        gain >= 0. && gain <= a * truth[i] + b * truth[j] + eps,
                        "{i} {j} {a} {b} {gain} {:?}",
                        truth
                    );
                }
            }
            super::group::check_group(&m, &domain, &truth, if noise == 0. { 1e-12 } else { 1e-7 });
            let order = m.ode_ordered_projection(&[0], &domain).unwrap();
            for (i, &observed) in truth.iter().enumerate() {
                assert!(
                    order.order_gain[i] <= observed + if noise == 0. { 1e-12 } else { 1e-7 },
                    "{h}, {noise}, {i}: {} > {}",
                    order.order_gain[i],
                    observed
                );
            }
            // Every direction has its own cost: weight multiplies the row,
            // not the column. Check all ordered pairs at each multiplier.
            for weight in [0.125, 1., 3., 8., 15.] {
                let bounds = m.ode_weighted_pair_costs(&[0], &domain, weight).unwrap();
                if noise > 0. {
                    assert!(bounds.iter().flatten().any(|&v| v > 0.01));
                }
                for i in 0..truth.len() {
                    assert_eq!(bounds[i][i], 0.);
                    for j in 0..truth.len() {
                        if i == j {
                            continue;
                        }
                        let limit =
                            weight * truth[i] + truth[j] + if noise == 0. { 1e-12 } else { 1e-7 };
                        assert!(
                            bounds[i][j] <= limit,
                            "h={h}, noise={noise}, weight={weight}, ({i},{j}): {} > {limit}",
                            bounds[i][j]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn shifted_pairs_pay_for_a_shared_trajectory_after_projecting_onto_equal_values() {
    let subject = |id: &str, level: f64| {
        Subject::builder(id)
            .bolus(0., 128., "load")
            .observation(0., 10., "measure")
            .observation(1., level, "measure")
            .observation(2., level, "measure")
            .observation(3., level, "measure")
            .build()
    };
    let m = model(SIMPLE, vec![subject("p", 9.), subject("q", 11.)]);
    let domain = [(0.125, 0.5), (0.5, 1.), (10., 10.)];
    let old = m.ode_pair_costs(&[0], &domain).unwrap()[0][1];
    let v = m
        .ode_shifted_pair_costs(&[0], &domain, &[(0, 1, 63), (1, 0, 63), (0, 1, 0)])
        .unwrap();
    // At each matched age projecting 9 and 11 onto equality costs one.
    // The projected observations are all 10, impossible after this dose.
    assert!(
        (old - 3.).abs() < 1e-8 && v[0][0] > old + 20.,
        "{old} {v:?}"
    );
    assert_eq!(v[2], [0.; 3]);
    let p = m.ode_projection(&[0]).unwrap();
    for x in [[0.125, 0.5, 10.], [0.25, 0.75, 10.], [0.5, 1., 10.]] {
        let score = m.ode_values(&x).unwrap().0;
        let a = p.omitted[0] - score[0];
        let b = p.omitted[1] - score[1];
        for (u, z) in [(0, 1), (1, 0)] {
            let (left, right) = if u == 0 { (a, b) } else { (b, a) };
            for (&g, (w, h)) in v[u].iter().zip([(1., 1.), (3., 1.), (1., 3.)]) {
                let upper = pharmsol::regions::Interval::point(w) * left
                    + pharmsol::regions::Interval::point(h) * right;
                assert!(g <= upper.lower(), "{u} {z} {g} {upper:?}");
            }
        }
    }
    for bad in [(0, 0, 3), (0, 2, 3), (0, 1, 65_536)] {
        assert!(m.ode_shifted_pair_costs(&[0], &domain, &[bad]).is_err());
    }
}

#[test]
fn shifted_pair_weights_and_exact_elapsed_ages_are_respected() {
    let m = model(
        SIMPLE,
        vec![
            point("a", 2., 0., 4.),
            point("b", 2., 0., 8.),
            point("c", 2., f64::EPSILON / 8., 8.),
        ],
    );
    let domain = [(0.1, 2.), (0.1, 1.), (1., 12.)];
    let gains = m
        .ode_shifted_pair_costs(&[0], &domain, &[(0, 1, 1), (0, 2, 1)])
        .unwrap();
    assert_eq!(gains[1], [0.; 3]);
    let (_, linked) = m
        .ode_linked_convolution_costs(&[0], &vec![domain.to_vec(); 3], &[15; 3])
        .unwrap();
    assert_eq!(linked.len(), 1);
    assert_eq!((linked[0].0, linked[0].1), (1, 0));
    // The projection onto equal means alone costs 4 or 6. The
    // unlocalized common-baseline box contains those minimizing means.
    for (g, expected) in gains[0].into_iter().zip([4., 6., 6.]) {
        assert!((g - expected).abs() < 1e-8, "{g} {expected}");
    }
}

#[test]
fn linked_cells_enforce_one_rate_on_overlapping_domains_and_reject_distinct_clocks() {
    // At high exposure, X(t) differs from 10 exp(-k t) by less than
    // 2e-7 for these ages and a=0.1. The two individual rates fit
    // nearly exactly. No single common rate can fit both trajectories.
    let patient = |id: &str, k: f64, shift: f64, speed: Option<f64>| {
        let mut s = Subject::builder(id).bolus(shift, 1e8, "load");
        if let Some(v) = speed {
            s = s.covariate("speed", shift, v);
        }
        for t in [1., 2.] {
            s = s.observation(shift + t, 10. * (-k * t).exp(), "measure");
        }
        s.build()
    };
    let m = model(
        SIMPLE,
        vec![patient("p", 0.05, 0., None), patient("q", 1.75, 2., None)],
    );
    let domains = vec![
        vec![(0.1, 0.1), (0.025, 1.), (10., 10.)],
        vec![(0.1, 0.1), (0.1, 2.), (10., 10.)],
    ];
    let (singles, linked) = m
        .ode_linked_convolution_costs(&[0], &domains, &[127; 2])
        .unwrap();
    let (_, _, profiles) = m
        .ode_linked_convolution_profiles(&[0], &domains, &[127; 2])
        .unwrap();
    assert_eq!(profiles.len(), 2);
    assert!(singles.iter().all(|&x| x < 1e-9), "{singles:?}");
    assert_eq!(linked.len(), 1);
    let (i, j, bound) = linked[0];
    assert_eq!((i, j), (1, 0));
    // The subdivision queue stops refining a remote rate box as soon
    // as it cannot attain the individual minimum. Even that coarse
    // cover must show a material penalty beyond both zero minima.
    assert!(bound.iter().all(|&g| g > 5.), "{bound:?}");
    for r in 0..=32 {
        let k = 0.1 + 0.9 * r as f64 / 32.;
        let cost = |a: f64| {
            [1., 2.]
                .into_iter()
                .map(|t| {
                    let d = 10. * ((-k * t).exp() - (-a * t).exp());
                    0.5 * (d.abs() + 2e-7).powi(2)
                })
                .sum::<f64>()
        };
        for (g, (u, v)) in bound.into_iter().zip([(1., 1.), (3., 1.), (1., 3.)]) {
            assert!(g <= u * cost(1.75) + v * cost(0.05), "{g} {k} {u} {v}");
        }
        for (_, rows) in &profiles {
            assert!(
                rows.iter()
                    .any(|z| z[0] <= cost(0.05) && z[1] <= cost(1.75)),
                "{k} {rows:?}"
            );
        }
    }
    for requests in [&[0, 15][..], &[15, 0][..]] {
        assert!(m
            .ode_linked_convolution_costs(&[0], &domains, requests)
            .unwrap()
            .1
            .is_empty());
    }
    assert!(m
        .ode_linked_convolution_costs(&[0], &domains[..1], &[31; 2])
        .is_err());
    assert!(m
        .ode_linked_convolution_costs(&[0], &domains, &[31])
        .is_err());
    assert!(m
        .ode_linked_convolution_costs(&[0, 0], &domains, &[31; 2])
        .is_err());
    assert!(m
        .ode_linked_convolution_costs(&[0], &domains, &[65536, 1])
        .is_err());
    let changed = SIMPLE
        .replace("states =", "covariates = speed\nstates =")
        .replace("k * (start", "k * speed * (start");
    let different = model(
        &changed,
        vec![
            patient("p", 0.05, 0., Some(1.)),
            patient("q", 1.75, 0., Some(1.5)),
        ],
    );
    let (_, links) = different
        .ode_linked_convolution_costs(&[0], &domains, &[31; 2])
        .unwrap();
    assert!(links.is_empty());
    let (_, _, profiles) = different
        .ode_linked_convolution_profiles(&[0], &domains, &[31; 2])
        .unwrap();
    assert!(profiles.is_empty());
}

#[test]
fn identical_baseline_ranges_do_not_imply_a_common_baseline_expression() {
    let source = SIMPLE
        .replace(
            "params = a, k, start",
            "params = a, k, start, alternate\ncovariates = select",
        )
        .replace(
            "init(response) = start",
            "init(response) = (1.0-select)*start + select*alternate",
        )
        .replace(
            "k * (start /",
            "k * (((1.0-select)*start + select*alternate) /",
        );
    let subject = |id: &str, select: f64, level: f64| {
        let mut patient = Subject::builder(id)
            .bolus(0., 1., "load")
            .covariate("select", 0., select);
        for t in [0_f64, 1.5, 4.5, 8.] {
            let x = 0.5 * t;
            let d = (-x).exp() * ((1. + x.exp()).ln() - 2f64.ln());
            patient = patient.observation(t, level * (1. - d), "measure");
        }
        patient.build()
    };
    let m = model(
        &source,
        vec![subject("p", 0., 8.25), subject("q", 1., 11.75)],
    );
    let domain = vec![(0.5, 0.5), (0.5, 0.5), (8., 12.), (8., 12.)];
    let (individual, pairs, profiles) = m
        .ode_linked_convolution_profiles(&[0], &[domain.clone(), domain], &[63, 63])
        .unwrap();
    assert!(individual.iter().all(|&x| x < 1e-12));
    assert_eq!(pairs.len(), 1);
    assert!(pairs[0].2.iter().all(|&x| x < 1e-12));
    assert_eq!(profiles.len(), 2);
    for (_, rows) in profiles {
        assert!(rows.iter().any(|r| r.iter().all(|&x| x < 1e-12)));
    }
}

#[test]
fn feasible_common_rate_solutions_over_large_dose_ratios_cost_zero() {
    // Independent closed form for a=k, before and after the peak.
    for k in [0.1_f64, 0.7, 1.] {
        let patients = [1e-5, 0.1, 1., 2., 15., 1e3]
            .into_iter()
            .enumerate()
            .map(|(i, dose)| {
                let mut s = Subject::builder(format!("p{i}"))
                    .bolus(0., dose, "load")
                    .observation(0., 10., "measure");
                for t in [0.01, 0.5, 2., 5., 12.] {
                    let z = (k * t).exp();
                    let y = 10. * (1. - dose / z * ((z + dose) / (1. + dose)).ln());
                    s = s.observation(t, y, "measure");
                }
                s.build()
            })
            .collect();
        let cost = model(SIMPLE, patients)
            .ode_pair_costs(&[0], &[(k, k), (k, k), (5., 20.)])
            .unwrap();
        assert!(cost.iter().flatten().all(|&x| x < 1e-12), "{cost:?}");
    }
}

#[test]
#[ignore = "local synthetic timing check"]
fn timing_for_subcell_pairs() {
    let patients = (0..32)
        .map(|i| {
            let mass = 8. + i as f64 / 8.;
            let mut s = Subject::builder(format!("p{i}"))
                .bolus(0., mass / 5., "load")
                .covariate("mass", 0., mass);
            for (j, y) in [12., 10., 8., 4., 7., 8., 10., 9.].into_iter().enumerate() {
                s = s.observation(j as f64 * 8., y + (i % 3) as f64, "measure");
            }
            s.build()
        })
        .collect();
    let m = model(INDIRECT, patients);
    let begin = std::time::Instant::now();
    for j in 0..4 {
        let mut domain = BOX;
        domain[1] = (0.1, 0.12 + j as f64 / 50.);
        domain[2] = (4., 6.);
        std::hint::black_box(m.ode_pair_costs(&[0], &domain).unwrap());
    }
    eprintln!("4 pair matrices of 32 x 8 in {:?}", begin.elapsed());
    for shifted in [false, true] {
        let begin = std::time::Instant::now();
        for j in 0..4 {
            let mut domain = BOX;
            domain[1] = (0.1, 0.12 + j as f64 / 50.);
            domain[2] = (4., 6.);
            std::hint::black_box(m.ode_group_distances(&[0], &domain, shifted).unwrap());
        }
        eprintln!(
            "4 group matrices of 32 x 8 (shift={shifted}) in {:?}",
            begin.elapsed()
        );
    }
}
