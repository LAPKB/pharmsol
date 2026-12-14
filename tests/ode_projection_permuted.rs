//! Exact witnesses for the order and pair inequalities. The input has
//! three poles in different orders, unequal feed gains and a square-root
//! Hill exponent. Neither a numerical ODE nor quadrature supplies the truth.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Censor, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const SOURCE: &str = r#"
name = permutation
kind = ode
params = speed, power, baseline
covariates = first, second, third, feed, transmit, scale
states = source, pool, drive, index
outputs = keep, measure
effect = pow(drive, power)
init(index) = baseline
dx(source) = bolus(load) - speed * first * source
dx(pool) = speed * (feed * source - second * pool)
dx(drive) = speed * (transmit * pool - third * drive)
dx(index) = speed * (baseline / (1.0 + effect) - index)
out(keep) = source
out(measure) = scale * index
"#;

// At speed one, for any permutation of poles 2,3,4 the convolution is
// exp(-2t)(1-exp(-t))²/2. With A=sqrt(dose*feed*transmit/2) the Hill
// input is A exp(-t)(1-exp(-t)). Variation of constants and u=exp(t)
// give D/B = A/u * integral_1^u (s-1)/(s²+A s-A) ds for D=B-X.
// Integrate the two partial fractions using directed intervals.
fn exact(age: f64, dose: f64, feed: f64, transmit: f64, scale: f64) -> I {
    let b = I::point(8.) * I::point(scale);
    if age == 0. || dose == 0. {
        return b;
    }
    let a = (I::point(dose) * I::point(feed) * I::point(transmit) * I::point(0.5)).sqrt();
    let d = (a.square() + I::point(4.) * a).sqrt();
    let p = (d - a) * I::point(0.5);
    let q = -(d + a) * I::point(0.5);
    let u = I::point(age).exp();
    let primitive = |r: I| (r - I::ONE) * ((u - r) / (I::ONE - r)).ln();
    let prediction = b * (I::ONE - a * (primitive(p) - primitive(q)) / (d * u));
    assert!(
        prediction.is_valid()
            && prediction.lower() > 0.
            && prediction.upper() - prediction.lower() < 1e-10
    );
    prediction
}

#[test]
fn permuted_poles_cover_exact_trajectories_with_unequal_losses() {
    let rows = [
        ([2., 3., 4.], 2., 0.5, 2., 1.),
        ([3., 4., 2.], 4., 2., 0.25, 2.),
        ([4., 2., 3.], 0.125, 0.5, 1., 0.5),
        ([2., 4., 3.], 8., 2., 4., 1.),
        ([3., 2., 4.], 1., 0.125, 4., 4.),
        ([4., 3., 2.], 0., 1., 1., 1.),
    ];
    let mut errors = Errors::new();
    for label in ["keep", "measure"] {
        errors = errors
            .add(
                label,
                Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    for noise in [0., 0.375] {
        let mut subjects = vec![];
        let mut costs = vec![];
        for (i, &([a, b, c], dose, feed, transmit, scale)) in rows.iter().enumerate() {
            let origin = 0.25 * i as f64;
            let mut s = Subject::builder(format!("p{i}")).bolus(origin, dose, "load");
            for (key, value) in [
                ("first", a),
                ("second", b),
                ("third", c),
                ("feed", feed),
                ("transmit", transmit),
                ("scale", scale),
            ] {
                s = s.covariate(key, 0., value);
            }
            let mut cost = I::ZERO;
            for (j, age) in [
                0., 0.015625, 0.125, 0.25, 0.5, 0.5, 0.75, 1., 1.5, 2., 4., 8., 12., 16., 24.,
            ]
            .into_iter()
            .enumerate()
            {
                if j == 0 && i % 2 == 1 {
                    continue;
                }
                let prediction = exact(age, dose, feed, transmit, scale);
                let sd = [0.25, 1., 2.][(2 * i + j) % 3];
                let y = prediction.midpoint() + noise * (((2 * i + 3 * j) % 7) as f64 - 3.);
                cost = cost + I::point(0.5) * ((I::point(y) - prediction) / I::point(sd)).square();
                s = s.observation_with_error(
                    origin + age,
                    y,
                    "measure",
                    ErrorPoly::new(sd, 0., 0., 0.),
                    Censor::None,
                );
            }
            subjects.push(s.build());
            costs.push(cost);
        }
        let m =
            RegionalModel::new(SOURCE, &Data::new(subjects), &errors, Default::default()).unwrap();
        for domain in [
            [(1., 1.), (0.5, 0.5), (8., 8.)],
            [(0.75, 1.25), (0.25, 1.5), (6., 12.)],
        ] {
            let order = m.ode_ordered_projection(&[0], &domain).unwrap();
            for (i, &cost) in costs.iter().enumerate() {
                assert!(
                    order.order_gain[i] <= cost.upper(),
                    "order {i}: {} vs {cost:?}",
                    order.order_gain[i]
                );
            }
            if noise > 0. {
                assert!(order.order_gain.iter().any(|&v| v > 0.));
            }
            for w in [0.125, 1., 3., 7.] {
                let pairs = m.ode_weighted_pair_costs(&[0], &domain, w).unwrap();
                for (i, row) in pairs.iter().enumerate() {
                    for (j, &bound) in row.iter().enumerate() {
                        let truth = I::point(w) * costs[i] + costs[j];
                        assert!(
                            bound <= truth.upper(),
                            "pair {i}/{j} w={w}: {bound} vs {truth:?}"
                        );
                    }
                }
                if noise > 0. {
                    assert!(pairs.iter().flatten().any(|&v| v > 0.));
                }
            }
        }
    }
}
