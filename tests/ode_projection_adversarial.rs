//! Scope of projected inequalities. The parameter box and the distinction
//! between a single support point and a whole mixing law both matter.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Interval as I, RegionalModel},
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const SOURCE: &str = r#"
name = power_transfer
kind = ode
params = loss, degree, gain
states = source, response
outputs = keep, measure
decay = 0.0 - loss
dx(source) = bolus(load) - decay * source
dx(response) = decay * (pow(source, degree) - response)
out(keep) = source
out(measure) = gain * response
"#;

fn model_for(source: &str, patients: Vec<Subject>) -> RegionalModel {
    let mut errors = Errors::new();
    for label in ["keep", "measure"] {
        errors = errors
            .add(
                label,
                Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    RegionalModel::new(source, &Data::new(patients), &errors, Default::default()).unwrap()
}

fn model(patients: Vec<Subject>) -> RegionalModel {
    model_for(SOURCE, patients)
}

// Exact variation of constants, including the coinciding-rate limit.
fn response(dose: f64, time: f64, rate: f64, power: f64, gain: f64) -> f64 {
    let u = rate * time;
    let kernel = if power == 1. {
        u
    } else {
        -(-(power - 1.) * u).exp_m1() / (power - 1.)
    };
    gain * dose.powf(power) * (-u).exp() * kernel
}

#[test]
fn a_pair_cost_applies_at_one_point_but_can_fail_after_mixing() {
    let patient = |id: &str, y| {
        Subject::builder(id)
            .bolus(0., std::f64::consts::E, "load")
            .observation(1., y, "measure")
            .build()
    };
    let m = model(vec![patient("a", 1.), patient("b", 9.)]);
    let domain = [(-2., -0.5), (0.25, 2.), (1., 9.)];
    let p = m.ode_ordered_projection(&[0], &domain).unwrap();
    let penalty = m.ode_pair_costs(&[0], &domain).unwrap()[0][1];
    // At every common site the prediction is identical. The minimum
    // cost is attained at prediction 5 and equals (9-1)^2/4.
    assert!(penalty <= 16. && penalty > 15.999999);
    let at = |gain| m.ode_values(&[-1., 1., gain]).unwrap().0;
    let a = at(1.);
    let b = at(9.);
    let mut mixture = I::ZERO;
    for i in 0..2 {
        mixture = mixture + (I::point(0.5) * (a[i].exp() + b[i].exp())).ln();
    }
    // A half-and-half law loses only about 2 log(2). Subtracting the
    // single-site cost after mixing would exclude this feasible law.
    let upper = p.lift_on(&domain, &domain[..1], 0.).unwrap();
    assert!(mixture.upper() <= upper);
    assert!(mixture.lower() > upper - 1.4);
    assert!(mixture.lower() > upper - penalty);
}

#[test]
fn a_valid_order_gain_need_not_survive_domain_enlargement() {
    let subject = Subject::builder("p")
        .bolus(0., 20., "load")
        .observation(1., response(20., 1., 2., 1., 1.), "measure")
        .observation(2., response(20., 2., 2., 1., 1.), "measure")
        .build();
    let m = model(vec![subject]);
    let narrow = [(-0.1, -0.01), (0.25, 2.), (0.5, 2.)];
    let wide = [(-2., -0.01), narrow[1], narrow[2]];
    let slow = m.ode_ordered_projection(&[], &narrow).unwrap();
    let any = m.ode_ordered_projection(&[], &wide).unwrap();
    // The slow box cannot decay fast enough. The larger one contains
    // the exact generating site. Both reduced models have zero parameters.
    assert!(slow.parameters.is_empty() && any.parameters.is_empty());
    assert!(slow.order_gain[0] > 1. && any.order_gain[0] < 1e-10);
    let actual = m.ode_values(&[-2., 1., 1.]).unwrap().0[0];
    assert!(actual.lower() > slow.lift_on(&narrow, &[], 0.).unwrap());
    assert!(slow.lift_on(&wide, &[], 0.).is_err());
    assert!(actual.lower() <= any.lift_on(&wide, &[], 0.).unwrap());
}

#[test]
fn signed_rate_fractional_power_and_ties_match_closed_form_costs() {
    let time = [0.25, 1., 1., 2., 4.];
    let cases = [
        (4., [1., 2., -1., 3., 4.]),
        (1., [4., 8., 7., 9., 10.]),
        (2., [5., 3., 1., 6., 8.]),
    ];
    let patients = cases
        .iter()
        .enumerate()
        .map(|(i, &(dose, y))| {
            let mut s = Subject::builder(format!("p{i}")).bolus(0., dose, "load");
            for (t, value) in time.into_iter().zip(y) {
                s = s.observation(t, value, "measure");
            }
            s.build()
        })
        .collect();
    let m = model(patients);
    let mut domain = [(-1.25, -0.0625), (0.25, 2.), (0.5, 2.)];
    let p = m.ode_ordered_projection(&[0], &domain).unwrap();
    let pair = m.ode_pair_costs(&[0], &domain).unwrap();
    assert!(p.order_gain.iter().all(|&x| x > 0.) && pair[0][1] > 1.);
    for k in [0.0625, 0.125, 0.5, 1., 1.25] {
        for degree in [0.25, 0.5, 1., 1.5, 2.] {
            for gain in [0.5, 1., 2.] {
                let costs = cases.map(|(dose, y)| {
                    time.into_iter()
                        .zip(y)
                        .map(|(t, obs)| 0.5 * (obs - response(dose, t, k, degree, gain)).powi(2))
                        .sum::<f64>()
                });
                for i in 0..costs.len() {
                    assert!(p.order_gain[i] <= costs[i] + 1e-12);
                    for j in 0..i {
                        assert!(pair[i][j] <= costs[i] + costs[j] + 1e-12);
                    }
                }
            }
        }
    }
    // The new box permits a negative effective rate.
    domain[0].1 = 0.01;
    assert_eq!(
        m.ode_ordered_projection(&[0], &domain).unwrap().order_gain,
        [0.; 3]
    );
    assert_eq!(
        m.ode_pair_costs(&[0], &domain).unwrap(),
        vec![vec![0.; 3]; 3]
    );
}

#[test]
fn inhibition_jumps_at_the_pulse_but_the_filtered_response_is_continuous() {
    let source = r#"
name = one_pole
kind = ode
params = decay, degree, turnover, baseline
states = source, response
outputs = keep, measure
init(response) = baseline
dx(source) = bolus(load) - decay * source
dx(response) = turnover * (baseline / (1.0 + pow(source, degree)) - response)
out(keep) = source
out(measure) = 2.0 * response
"#;
    // At rate = decay * degree, convolution of the inhibited input has
    // an elementary integral, even though its value jumps at the pulse.
    for (decay, degree) in [(0.25, 0.5), (1., 1.), (0.5, 2.)] {
        let rate = decay * degree;
        let mut patients = vec![];
        for (i, dose) in [0.125_f64, 4., 16.].into_iter().enumerate() {
            let c = dose.powf(degree);
            let mut s = Subject::builder(format!("p{i}")).bolus(1., dose, "load");
            if i != 1 {
                s = s
                    .observation(0., 10., "measure")
                    .observation(1., 10., "measure");
            }
            for t in [0.015625_f64, 0.125, 0.5, 1., 2., 4., 8., 16.] {
                let u: f64 = rate * t;
                let deficit = c * (-u).exp() * (u.exp_m1() / (1. + c)).ln_1p();
                s = s.observation(t + 1., 10. * (1. - deficit), "measure");
            }
            patients.push(s.build());
        }
        let m = model_for(source, patients);
        let domain = [(decay, decay), (degree, degree), (rate, rate), (5., 5.)];
        let p = m.ode_ordered_projection(&[0], &domain).unwrap();
        assert!(
            p.order_gain.iter().all(|&x| x < 1e-10),
            "{:?}",
            p.order_gain
        );
    }

    // A very fast recovery fits one trough and the turnover rate alone.
    // The slow source precludes it. This ensures the stronger rule fired.
    let impossible = Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(0., 10., "measure")
        .observation(1., 3.8, "measure")
        .observation(1.125, 8., "measure")
        .build();
    let m = model_for(source, vec![impossible]);
    let b = [(0.05, 0.1), (0.5, 1.), (50., 60.), (5., 5.)];
    assert!(m.ode_ordered_projection(&[0], &b).unwrap().order_gain[0] > 1.);
}

#[test]
fn fractional_inhibition_after_three_equal_poles_respects_quadrature_witness() {
    let source = r#"
name = cascade
kind = ode
params = degree, baseline
states = depot, pool, drive, response
outputs = keep, measure
init(response) = baseline
dx(depot) = bolus(load) - depot
dx(pool) = depot - pool
dx(drive) = pool - drive
dx(response) = 0.5 * (baseline / (1.0 + pow(drive, degree)) - response)
out(keep) = depot
out(measure) = response
"#;
    // At dose 8, drive = 4 t^2 exp(-t). Its square root is 2 t exp(-t/2).
    // The response deficit is 5 exp(-t/2) integral_0^t f(s) ds. Since
    // f'(s)=(2+2 s^2 exp(-s/2))/(1+2 s exp(-s/2))^2 > 0, the integral
    // lies between the left and right rectangle sums. The trapezoid
    // midpoint loses at most half their difference, up to rounding.
    let f = |s: f64| 2. * s / (1. + 2. * s * (-0.5 * s).exp());
    let mut patient = Subject::builder("p").bolus(1., 8., "load");
    let mut cost = 0.;
    for t in [0.015625_f64, 0.125, 0.5, 1., 2., 4., 8., 16.] {
        let step = t / 4096.;
        let scale = 5. * (-0.5 * t).exp() * step;
        let sum = (1..4096).map(|j| f(j as f64 * step)).sum::<f64>();
        let y = 10. - scale * (sum + 0.5 * f(t));
        cost += 0.5 * (0.5 * scale * f(t) + 1e-10).powi(2);
        patient = patient.observation(t + 1., y, "measure");
    }
    let m = model_for(source, vec![patient.build()]);
    let p = m
        .ode_ordered_projection(&[0], &[(0.5, 0.5), (10., 10.)])
        .unwrap();
    assert!(p.order_gain[0] <= cost, "{} versus {cost}", p.order_gain[0]);
}
