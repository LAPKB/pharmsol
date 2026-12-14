use super::{model, Subject, SubjectBuilderExt, SIMPLE};
const T: [f64; 6] = [0., 0.5, 1., 1., 2., 4.];
const Y: [[f64; 6]; 2] = [[8., 14., 7., 4., 9., 7.], [13., 7., 11., 9., 6., 11.]];
const DOSE: [f64; 2] = [0.75, 2.];
const W: [(f64, f64); 5] = [(1., 1.), (3., 1.), (1., 3.), (15., 1.), (1., 15.)];

fn patient(i: usize, speed: f64, units: f64) -> Subject {
    let start = 2. * i as f64;
    let mut p = Subject::builder(if i == 0 { "p" } else { "q" })
        .bolus(start, DOSE[i], "load")
        .covariate("speed", start, speed)
        .covariate("units", start, units);
    for (age, y) in T.into_iter().zip(Y[i]) {
        p = p.observation(start + age, y, "measure");
    }
    p.build()
}

fn source() -> String {
    SIMPLE
        .replace("states =", "covariates = speed, units\nstates =")
        .replace("k * (start", "k * speed * (start")
        .replace("out(measure) = response", "out(measure) = units * response")
}

// Exact integral for source=d exp(-a t), using z=exp(a t) in the
// terminal convolution and turnover a or 2a. Scores have unit SD.
fn loss(i: usize, a: f64, speed: f64, base: f64) -> f64 {
    let d = DOSE[i];
    T.iter()
        .zip(Y[i])
        .map(|(&age, y)| {
            let z = (age * a).exp();
            let l = ((z + d) / (1. + d)).ln();
            let x = if speed == 1. {
                1. - d * l / z
            } else {
                1. - 2. * d * (z - 1. - d * l) / (z * z)
            };
            0.5 * (y - base * x).powi(2)
        })
        .sum()
}

#[test]
fn translated_leaves_cover_tied_scores_both_clocks_and_all_five_weights() {
    let domains = [
        vec![(0.125, 1.), (0.25, 1.), (7., 13.)],
        vec![(0.25, 2.), (0.125, 1.5), (8., 14.)],
    ];
    let cells = (0..5)
        .map(|r| vec![(0.25, 1.), (0.25, 1.), (8. + r as f64, 9. + r as f64)])
        .collect::<Vec<_>>();
    for rate in [1., 2.] {
        let m = model(&source(), vec![patient(0, 1., 1.), patient(1, rate, 1.)]);
        let old = m
            .ode_linked_convolution_profiles(&[0], &domains, &[127, 95])
            .unwrap();
        let (g, pairs, marks, labels) = m
            .ode_conditioned_convolution_profiles(&[0], &domains, &[127, 95], &cells)
            .unwrap();
        assert_eq!((g.clone(), pairs, marks), old);
        assert_eq!(labels.len(), cells.len());
        assert!(labels.iter().any(|(v, _)| v[0] > g[0] || v[1] > g[1]));
        for (cell, (single, bounds)) in cells.iter().zip(labels) {
            assert_eq!(bounds.len(), 1);
            let (i, j, cost) = bounds[0];
            assert!(cost.iter().all(|&x| x > 0.));
            for p in 0..=48 {
                for q in 0..=16 {
                    let a = 0.25 + p as f64 / 64.;
                    let base = cell[2].0 + q as f64 / 16.;
                    let real = [loss(0, a, 1., base), loss(1, a, rate, base)];
                    for (&x, y) in single.iter().zip(real) {
                        assert!(x <= y + 1e-12, "{x} {y} {a} {base} {rate}");
                    }
                    for (x, (u, v)) in cost.into_iter().zip(W) {
                        let y = u * real[i] + v * real[j];
                        assert!(x <= y + 1e-11, "{x} {y} {a} {base} {rate} {u} {v}");
                    }
                }
            }
        }
    }
}

#[test]
fn overlapping_baselines_do_not_prove_a_common_scale() {
    let domains = vec![vec![(0.1, 1.), (0.1, 1.), (5., 20.)]; 2];
    let m = model(&source(), vec![patient(0, 1., 1.), patient(1, 1., 1.25)]);
    let run = |cells: &[Vec<(f64, f64)>]| {
        m.ode_conditioned_convolution_profiles(&[0], &domains, &[63, 63], cells)
    };
    let (_, _, _, labels) = run(&domains[..1]).unwrap();
    assert!(labels[0].0.iter().all(|&v| v > 0.));
    assert!(labels[0].1.is_empty());
    assert!(run(&[vec![(0., 1.)]]).is_err());
    assert!(run(&vec![domains[0].clone(); 65]).is_err());
}

#[test]
fn shared_response_is_normalized_and_rejects_different_clocks() {
    let domains = vec![vec![(0.125, 1.), (0.125, 1.), (10., 10.)]];
    let run = |speed: f64, units: f64, y: f64| {
        let subject = |id: &str, origin: f64, k: f64, u: f64, z: f64| {
            Subject::builder(id)
                .bolus(origin, 1., "load")
                .covariate("speed", origin, k)
                .covariate("units", origin, u)
                .observation(origin, 10. * u, "measure")
                .observation(origin + 1., z, "measure")
                .build()
        };
        let m = model(
            &source(),
            vec![
                subject("first", 0., 1., 1., 2.),
                subject("second", 2., speed, units, y),
            ],
        );
        let mut table = m.ode_shared_response_costs(&[0], &domains).unwrap();
        assert_eq!(table.len(), 1);
        table.pop().unwrap()
    };
    let conflict = run(1., 1., 8.);
    let best = |rows: &[Vec<f64>]| {
        rows.iter()
            .map(|r| r.iter().sum::<f64>())
            .fold(f64::INFINITY, f64::min)
    };
    assert!(!conflict.is_empty());
    assert!(best(&conflict) > 8.);
    // The same normalized prediction has different output scales.
    assert!(best(&run(1., 2., 4.)) < 1e-12);
    // Overlapping rate ranges alone cannot justify a shared filter.
    assert!(run(2., 1., 8.).is_empty());
}

#[test]
fn every_profile_contains_a_common_row_for_an_independent_analytic_trajectory() {
    let m = model(&source(), vec![patient(0, 1., 1.), patient(1, 1., 1.25)]);
    let cells = (0..4)
        .map(|p| vec![(0.25, 1.), (0.25, 1.), (8. + p as f64, 9. + p as f64)])
        .collect::<Vec<_>>();
    let tables = m.ode_shared_response_costs(&[0], &cells).unwrap();
    for (cell, table) in cells.iter().zip(tables) {
        assert!(!table.is_empty());
        for i in 0..=48 {
            for j in 0..=16 {
                let a = 0.25 + i as f64 / 64.;
                let base = cell[2].0 + j as f64 / 16.;
                let true_loss = [1., 1.25].map(|u| {
                    let s = usize::from(u > 1.);
                    let d = DOSE[s];
                    let z = (a * T[5]).exp();
                    let signal = 1. - d * ((z + d) / (1. + d)).ln() / z;
                    0.5 * ((Y[s][0] - base * u).powi(2) + (Y[s][5] - base * u * signal).powi(2))
                });
                assert!(
                    table
                        .iter()
                        .any(|r| r.iter().zip(true_loss).all(|(&x, y)| x <= y + 1e-12)),
                    "{a} {base}"
                );
            }
        }
    }
    assert!(m.ode_shared_response_costs(&[0, 0], &cells).is_err());
    assert!(m
        .ode_shared_response_costs(&[0], &[vec![(0., 1.)]])
        .is_err());
    assert!(m
        .ode_shared_response_costs(&[0], &vec![cells[0].clone(); 65])
        .is_err());
}

#[test]
fn rounded_equal_elapsed_times_are_insufficient_for_a_common_response() {
    let domains = vec![vec![(0.125, 1.), (0.125, 1.), (10., 10.)]];
    let run = |id: &str, origin: f64| {
        Subject::builder(id)
            .bolus(origin, 1., "load")
            .covariate("speed", origin, 1.)
            .covariate("units", origin, 1.)
            .observation(origin, 10., "measure")
            .observation(1., 8., "measure")
            .build()
    };
    let near = 2_f64.powi(-54);
    assert_eq!(1. - near, 1.);
    let m = model(&source(), vec![run("p", 0.), run("q", near)]);
    let rows = m.ode_shared_response_costs(&[0], &domains).unwrap();
    assert!(rows[0].is_empty());
}

#[test]
fn response_label_preserves_absolute_equality_over_a_wide_baseline() {
    let subject = |id: &str, units: f64, y: f64| {
        Subject::builder(id)
            .bolus(0., 1., "load")
            .covariate("speed", 0., 1.)
            .covariate("units", 0., units)
            .observation(0., 15. * units, "measure")
            .observation(1., y, "measure")
            .build()
    };
    let m = model(
        &source(),
        vec![subject("first", 1., 5.), subject("second", 1., 10.)],
    );
    let cells = vec![vec![(0.125, 1.), (0.125, 1.), (10., 20.)]];
    let tables = m.ode_shared_response_costs(&[0], &cells).unwrap();
    // A common normalized value 1/2 permits both readings separately
    // when the unknown baseline is allowed to vary independently.
    // The true absolute predictions are equal for this whole box.
    assert!(!tables[0].is_empty());
    assert!(tables[0].iter().all(|row| row[0] + row[1] > 5.75));
}
