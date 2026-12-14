//! External feasibility check. Neither the regional integrator nor the
//! convolution code supplies any of the reference predictions in this file.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::RegionalModel, AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const SOURCE: &str = r#"
name = cascade
kind = ode
params = enter, fast, slow, exit, degree, turnover, baseline
covariates = scale
states = depot, first, second, drive, index
outputs = drug, response
inhibit = 2.0 * pow(max(drive, 0.0) / 3.0, degree)
init(index) = baseline
dx(depot) = bolus(load) - enter * depot
dx(first) = 0.5 * (depot - 2.0 * fast * first)
dx(second) = 2.0 * first - slow * second
dx(drive) = 0.25 * second - exit * drive
dx(index) = turnover * (baseline / (1.0 + inhibit) - index)
out(drug) = depot
out(response) = scale * index
"#;

fn make(source: &str, subjects: Vec<Subject>) -> RegionalModel {
    let mut errors = AssayErrorModels::new();
    for label in ["drug", "response"] {
        errors = errors
            .add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    RegionalModel::new(source, &Data::new(subjects), &errors, Default::default()).unwrap()
}

// For arbitrary permutations of a,a+g,a+2g,a+3g, the product of the
// Laplace transforms inverts to exp(-a s) * [(1-exp(-g s))/g]^3 / 6.
// This also gives the confluent limit as g -> 0.  An independent
// quadrature of the final turnover uses s=t u² at the fractional power.
fn reference(a: f64, g: f64, h: f64, dose: f64, t: f64, n: usize) -> f64 {
    let k = 0.375;
    let mut sum = 0.;
    for i in 0..=n {
        let u = i as f64 / n as f64;
        let s = t * u * u;
        let f = if g == 0. { s } else { -(-g * s).exp_m1() / g };
        let drive = dose * 0.25 * (-a * s).exp() * f.powi(3) / 6.;
        let q = 1. / (1. + 2. * (drive / 3.).powf(h));
        let w = if i == 0 || i == n {
            1.
        } else if i % 2 == 0 {
            2.
        } else {
            4.
        };
        sum += w * 2. * t * u * k * (-k * (t - s)).exp() * q;
    }
    7. * ((-k * t).exp() + sum / (3. * n as f64))
}

#[test]
fn signed_convolution_bounds_cover_permuted_confluent_and_crossing_poles() {
    // Every pair of local boxes shares the generating point, on a face
    // of each. The two subjects share *ages* but not observation times,
    // error polynomials, readout multipliers, or amounts.
    for (g, h) in [(0., 0.5), (2_f64.powi(-36), 1.25), (0.125, 2.5)] {
        let a = 0.25;
        let x = [a + 2. * g, a + 3. * g, a, a + g, h, 0.375, 7.];
        let global = x.map(|v| (v * 0.5, v * 1.5));
        let local = [
            x.map(|v| (v * 0.5, v)).to_vec(),
            x.map(|v| (v, v * 1.5)).to_vec(),
        ];
        for noise in [0., 1.] {
            let mut subjects = vec![];
            let mut truth = [0.; 2];
            for (i, (start, dose, scale)) in
                [(2., 12., 0.75), (8., 18., 2.)].into_iter().enumerate()
            {
                let mut s = Subject::builder(format!("p{i}"))
                    .bolus(start, dose, "load")
                    .covariate("scale", 0., scale)
                    .missing_observation(start + 0.125, "response")
                    .censored_observation(start + 1., 100., "response", Censor::BLOQ);
                for (j, age) in [-1_f64, 0., 0.25, 1., 2., 2., 6., 12., 24.]
                    .into_iter()
                    .enumerate()
                {
                    let y = |n| scale * reference(a, g, h, dose, age.max(0.), n);
                    let mu = y(2048);
                    assert!((mu - y(1024)).abs() < 2e-8);
                    let sd = [0.25_f64, 1., 2.][(j + i) % 3];
                    let error =
                        noise * [1.5, 0.125][i] * sd * (if (j + i) % 2 == 0 { 1. } else { -1. });
                    truth[i] += 0.5 * (error / sd).powi(2);
                    s = s.observation_with_error(
                        start + age,
                        mu + error,
                        "response",
                        ErrorPoly::new(sd, 0., 0., 0.),
                        Censor::None,
                    );
                }
                subjects.push(s.build());
            }
            let m = make(SOURCE, subjects);
            let eps = if noise == 0. { 1e-12 } else { 1e-6 };
            let (singles, linked) = m
                .ode_linked_convolution_costs(&[0], &local, &[31; 2])
                .unwrap();
            assert_eq!(linked.len(), 1);
            for (j, bound) in singles.iter().enumerate() {
                assert!(
                    *bound >= 0. && *bound <= truth[j] + eps,
                    "{x:?} {bound} {truth:?}"
                );
            }
            // PMcore combines shifted distances and their own shifts.
            // That composition must fit the same independent witness too.
            for use_shift in [false, true] {
                let (shift, dist) = m.ode_group_distances(&[0], &global, use_shift).unwrap();
                for (i, j) in [(0, 1), (1, 0)] {
                    for weight in [1., 3.] {
                        let bound =
                            weight * shift[i] + shift[j] + weight / (weight + 1.) * dist[i][j];
                        assert!(
                            bound >= 0. && bound <= weight * truth[i] + truth[j] + eps,
                            "group {x:?} {bound} {truth:?}"
                        );
                    }
                }
            }
            let req = [(0, 1, 31), (1, 0, 31)];
            let shifted = m.ode_shifted_pair_costs(&[0], &global, &req).unwrap();
            if noise > 0. {
                // Very different individual costs also check the orientation of 3:1 weights.
                assert!(singles[0] > singles[1]);
                assert!(shifted.iter().all(|v| v[0] > 0.));
            }
            let linked_shifted = m
                .ode_linked_shifted_pair_costs(&[0], &global, &req)
                .unwrap();
            let pair_bounds = [shifted, linked_shifted]
                .into_iter()
                .flat_map(|costs| req.into_iter().zip(costs).map(|((i, j, _), b)| (i, j, b)));
            for (i, j, bounds) in linked.into_iter().chain(pair_bounds) {
                for (bound, (l, r)) in bounds.into_iter().zip([(1., 1.), (3., 1.), (1., 3.)]) {
                    assert!(
                        bound >= 0. && bound <= l * truth[i] + r * truth[j] + eps,
                        "{x:?} ({i},{j}) {l} {r} {bound} {truth:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn overlapping_bounds_are_not_a_proof_of_common_rate_or_exponent() {
    let d = vec![(0.25, 1.); 7];
    for (old, new) in [
        ("turnover * (", "turnover * scale * ("),
        (", degree)", ", degree * scale)"),
    ] {
        let src = SOURCE.replace(old, new);
        assert_ne!(src, SOURCE);
        let subjects = [1., 1.25]
            .into_iter()
            .enumerate()
            .map(|(i, f)| {
                Subject::builder(format!("s{i}"))
                    .bolus(0., 2., "load")
                    .covariate("scale", 0., f)
                    .observation(0., 4., "response")
                    .observation(1., 3., "response")
                    .observation(2., 2., "response")
                    .build()
            })
            .collect();
        let m = make(&src, subjects);
        let (costs, linked) = m
            .ode_linked_convolution_costs(&[0], &[d.clone(), d.clone()], &[3; 2])
            .unwrap();
        assert!(costs.iter().all(|&v| v > 0.));
        assert!(linked.is_empty(), "{old} {linked:?}");
    }
}
