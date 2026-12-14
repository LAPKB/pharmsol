//! A scaling of a retained subsystem need not preserve its complement.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{OdeScale, OdeScaling, RegionalModel},
    AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const SOURCE: &str = r#"
name = paired
kind = ode
params = threshold, flux, turn, size
states = central, effect
outputs = activity, concentration
dx(central) = bolus(load) - flux * central / size
dx(effect) = turn * (central / size - effect)
out(activity) = effect / threshold
out(concentration) = central / size
"#;

const DOMAIN: [(f64, f64); 4] = [(0.125, 3.), (0.25, 2.), (0.125, 1.), (1., 4.)];
const MAP: OdeScale = OdeScale {
    pivot: 1,
    paired: Some(0),
    ratio: true,
};

fn model(source: &str) -> RegionalModel {
    let subject = Subject::builder("p")
        .bolus(0., 2., "load")
        .observation(0.5, 1., "concentration")
        .observation(1., 0.5, "activity")
        .build();
    let mut errors = AssayErrorModels::new();
    for label in ["activity", "concentration"] {
        errors = errors
            .add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    RegionalModel::new(
        source,
        &Data::new(vec![subject]),
        &errors,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn omitted_degree_zero_requires_a_hidden_state_and_a_compensating_parameter() {
    for ratio in [true, false] {
        let source = if ratio {
            SOURCE.to_owned()
        } else {
            SOURCE.replace("flux * central / size", "flux * central * size")
        };
        let m = model(&source);
        let map = OdeScale { ratio, ..MAP };
        let p = m.ode_projection(&[1]).unwrap();
        assert_eq!(p.parameters, [1, 3]);
        let full = m
            .ode_projection_scaling(&[1], &DOMAIN, map)
            .unwrap()
            .unwrap();
        assert_eq!(
            full,
            OdeScaling {
                pivot: 3,
                partners: vec![(0, false), (1, ratio)]
            }
        );
        let complement = m.ode_projection(&[0]).unwrap();
        assert_eq!(complement.parameters, [0, 1, 2, 3]);
        for site in [
            [0.125, 0.25, 0.5, 4.],
            [1., 0.5, 0.25, 2.],
            [3., 1., 1., 1.],
        ] {
            let mut normalized = full.forward(&site).unwrap();
            normalized[full.pivot] = 1.;
            let score = |x: &[f64]| complement.model.ode_values(x).unwrap().0[0];
            assert!((score(&site) - score(&normalized)).contains(0.));
        }
        let changed = OdeScale {
            ratio: !ratio,
            ..map
        };
        assert!(m
            .ode_projection_scaling(&[1], &DOMAIN, changed)
            .unwrap()
            .is_none());
    }
}

#[test]
fn clocks_jumps_initial_conditions_and_incompatible_outputs_reject_the_map() {
    for source in [
        SOURCE.replace("dx(central)", "lag(load) = size\ndx(central)"),
        SOURCE.replace("bolus(load)", "size * bolus(load)"),
        SOURCE.replace("turn * (central", "bolus(aux) + turn * (central"),
        SOURCE.replace("dx(central)", "init(effect) = 1.0\ndx(central)"),
        SOURCE.replace("turn * (central", "turn * (1.0 + central"),
        SOURCE.replace("effect / threshold", "effect / (1.0 + threshold)"),
        SOURCE.replace("effect / threshold", "effect / threshold + size"),
        SOURCE.replace(
            "effect / threshold",
            "ifelse(effect > 1.0, effect / threshold, 0.0)",
        ),
    ] {
        let m = model(&source);
        assert!(
            m.ode_projection_scaling(&[1], &DOMAIN, MAP)
                .unwrap()
                .is_none(),
            "{source}"
        );
    }
    let m = model(SOURCE);
    let mut nonpositive = DOMAIN;
    nonpositive[0].0 = 0.;
    assert!(m
        .ode_projection_scaling(&[1], &nonpositive, MAP)
        .unwrap()
        .is_none());
    assert!(m.ode_projection_scaling(&[1], &DOMAIN[..3], MAP).is_err());
    assert!(m.ode_projection_scaling(&[1, 1], &DOMAIN, MAP).is_err());
    assert!(m
        .ode_projection_scaling(&[1], &DOMAIN, OdeScale { pivot: 3, ..MAP })
        .is_err());
}

const TWO_POLES: &str = r#"
name = inhibition
kind = ode
params = first, second, turnover, baseline
states = source, effect, response
outputs = activity, concentration
init(response) = baseline
dx(source) = bolus(load) - first * source
dx(effect) = source - second * effect
dx(response) = turnover * (baseline / (1.0 + effect) - response)
out(activity) = response
out(concentration) = source
"#;

fn inhibition(data: &[(f64, f64)], dose: f64) -> RegionalModel {
    inhibition_with(TWO_POLES, data, dose)
}

fn inhibition_with(source: &str, data: &[(f64, f64)], dose: f64) -> RegionalModel {
    let mut subject = Subject::builder("p").bolus(0., dose, "load");
    for &(t, y) in data {
        subject = subject.observation(t, y, "activity");
    }
    let mut errors = AssayErrorModels::new();
    for label in ["activity", "concentration"] {
        errors = errors
            .add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
    }
    RegionalModel::new(
        source,
        &Data::new(vec![subject.build()]),
        &errors,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn fractional_drive_with_an_interior_peak_permits_exact_samples() {
    // Independent check at coincident and separated poles. The second
    // state is a divided difference of exponentials. Integrate the final
    // filter by Simpson's rule after v=t*u^4 at the fractional endpoint.
    let source = TWO_POLES
        .replace("turnover, baseline", "turnover, baseline, degree")
        .replace("1.0 + effect", "1.0 + pow(effect, degree)");
    let times = [0., 0.0625, 0.5, 0.75, 2., 2.125, 4., 8., 12.];
    for (a, b) in [(0.125_f64, 0.125_f64), (0.5, 1.5), (1., 1. + 1e-10)] {
        for (k, h) in [(0.001_f64, 0.7_f64), (0.125, 1.5), (0.7, 2.4)] {
            let samples = times.map(|t: f64| {
                let f = |u: f64| {
                    let v = t * u.powi(4);
                    let phi = if a == b {
                        v
                    } else {
                        -(-(b - a) * v).exp_m1() / (b - a)
                    };
                    let effect = 8. * (-a * v).exp() * phi;
                    4. * t * u.powi(3) * k * (-k * (t - v)).exp() / (1. + effect.powf(h))
                };
                let integral = |n: usize| {
                    let terms = (1..n)
                        .map(|j| {
                            let scale = if j % 2 == 1 { 4. } else { 2. };
                            scale * f(j as f64 / n as f64)
                        })
                        .sum::<f64>();
                    (f(0.) + terms + f(1.)) / (3. * n as f64)
                };
                let value = integral(4096);
                assert!((value - integral(2048)).abs() < 1e-9);
                (t, 10. * ((-k * t).exp() + value))
            });
            let m = inhibition_with(&source, &samples, 8.);
            for width in [0., 0.2] {
                let domain = [a, b, k, 10., h].map(|v| (v * (1. - width), v * (1. + width)));
                let g = m.ode_shape_filter_costs(&[1], &domain, 7).unwrap()[0];
                assert!(g < 1e-10, "{a}, {b}, {k}, {h}, {width}, {g}");
                let g = m.ode_convolution_costs(&[1], &domain, &[15]).unwrap()[0];
                assert!(g < 1e-10, "{a}, {b}, {k}, {h}, {width}, {g}");
            }
        }
    }
}

#[test]
fn log_concave_pole_comparison_excludes_late_input_growth() {
    let m = inhibition(&[(0., 100.), (5., 90.), (10., 75.), (15., 65.)], 2.);
    let k = std::f64::consts::LN_2 / 5.;
    let domain = [(1., 2.), (1., 3.), (k, k), (80., 120.)];
    // At repeated unit poles the exposure is a multiple of t exp(-t),
    // decreasing after t=1. Faster poles can only reduce its time ratio.
    // The last two averages must thus be nondecreasing. Their observed
    // values would be 60 and 55, with normal (-1,3,-2) of square norm 14.
    let coarse = m.ode_filter_costs(&[1], &domain, 1).unwrap()[0];
    let sharp = m.ode_shape_filter_costs(&[1], &domain, 1).unwrap()[0];
    assert!(coarse < 1e-8 && sharp > 0.89, "{coarse} {sharp}");
}

#[test]
fn irregular_means_and_rate_cancellation_cover_direct_trajectories() {
    for dose in [0., 1.5, 8.] {
        let m = inhibition(
            &[
                (0., 9.),
                (0.5, -1.),
                (1.25, 8.),
                (4., 4.),
                (5., 10.),
                (10., 2.),
            ],
            dose,
        );
        let p = m.ode_projection(&[1]).unwrap();
        let domain = [(0.25, 1.5), (0.5, 1.5), (0.1, 1.), (5., 12.)];
        for slabs in [1, 8, 24] {
            let g = m.ode_shape_filter_costs(&[1], &domain, slabs).unwrap()[0];
            let h = m.ode_convolution_costs(&[1], &domain, &[slabs]).unwrap()[0];
            assert!(h >= 0. && (dose != 0. || h == 0.));
            assert!(g >= 0.);
            if dose > 0. && slabs == 24 {
                assert!(g > 0., "unresolved fine cover at dose {dose}");
            }
            for x in [
                [0.25, 0.5, 0.1, 5.],
                [0.5, 0.5, 0.3, 9.],
                [1.5, 1.5, 1., 12.],
                [1., 0.75, 0.75, 10.],
            ] {
                let score = m.ode_values(&x).unwrap().0[0];
                let physical = p.omitted[0] - score;
                assert!(
                    physical.is_valid() && g.max(h) <= physical.lower(),
                    "{x:?}, {g}, {h}, {physical:?}"
                );
            }
        }
    }
}

#[test]
fn absolute_exposure_excludes_a_flat_post_pulse_response() {
    let m = inhibition(
        &[(0., 10.), (1., 10.), (2., 10.), (2., 10.), (4., 10.)],
        128.,
    );
    let domain = [(0.125, 0.5), (0.125, 1.), (0.5, 1.), (10., 10.)];
    assert_eq!(
        m.ode_ordered_projection(&[1], &domain).unwrap().order_gain,
        [0.]
    );
    let mut last = 0.;
    for work in [0, 1, 7, 31, 127, 511] {
        let g = m.ode_convolution_costs(&[1], &domain, &[work]).unwrap()[0];
        assert!(g >= last, "{last} -> {g}");
        last = g;
    }
    assert!(last > 20., "{last}");
    for x in [
        [0.125, 1., 1., 10.],
        [0.5, 1., 0.5, 10.],
        [0.125, 0.125, 0.5, 10.],
    ] {
        let physical = m.ode_projection(&[1]).unwrap().omitted[0] - m.ode_values(&x).unwrap().0[0];
        assert!(last <= physical.lower(), "{last}, {physical:?}");
    }
    for bad in [vec![], vec![3, 4], vec![65_536]] {
        assert!(m.ode_convolution_costs(&[1], &domain, &bad).is_err());
    }
}

#[test]
fn scaled_jump_and_nested_power_feed_give_the_same_physical_curve() {
    // The jump is quartered and the incoming gain is doubled. Squaring
    // the doubled state recovers the original dose. This catches losing
    // either a jump multiplier, an outer rate, or an inner power scale.
    let original = TWO_POLES.replace("1.0 + effect", "1.0 + pow(effect, 2.0)");
    let equivalent = TWO_POLES
        .replace("bolus(load)", "0.25 * bolus(load)")
        .replace(
            "source - second * effect",
            "2.0 * (source - 0.5 * second * effect)",
        )
        .replace("1.0 + effect", "1.0 + pow(2.0 * max(effect, 0.0), 2.0)");
    let data = [(0., 10.), (0.5, 9.), (1., 8.), (2., 9.), (4., 10.)];
    let x = [0.25, 0.5, 1., 10.];
    let domain = x.map(|t| (t, t));
    let mut gains = vec![];
    for source in [original, equivalent] {
        let m = inhibition_with(&source, &data, 4.);
        let g = m.ode_convolution_costs(&[1], &domain, &[31]).unwrap()[0];
        let physical = m.ode_projection(&[1]).unwrap().omitted[0] - m.ode_values(&x).unwrap().0[0];
        assert!(g > 1. && g <= physical.lower(), "{g}, {physical:?}");
        gains.push(g);
    }
    assert!((gains[0] - gains[1]).abs() < 1e-8, "{gains:?}");
}

#[test]
fn a_shifted_or_non_power_input_does_not_get_a_convolution_bound() {
    for source in [
        TWO_POLES.replace("1.0 + effect", "1.0 + max(effect, 0.25)"),
        TWO_POLES.replace("1.0 + effect", "1.0 + min(effect, 0.25)"),
        TWO_POLES.replace("source - second", "source + source - second"),
    ] {
        let m = inhibition_with(&source, &[(0., 10.), (1., 10.), (2., 10.)], 4.);
        let domain = [(0.25, 0.5), (0.25, 1.), (0.5, 1.), (10., 10.)];
        assert_eq!(m.ode_convolution_costs(&[1], &domain, &[31]).unwrap(), [0.]);
    }
}
