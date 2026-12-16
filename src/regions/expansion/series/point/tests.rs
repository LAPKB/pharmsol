use super::*;
use crate::regions::affine::A;

fn settings() -> Settings {
    Settings {
        scalar_duration: None,
        time: A::zero(),
        rates: vec![],
        covariates: vec![],
    }
}

#[test]
fn log_bounds_contain_directed_mpfr_near_one_and_at_the_exponent_limits() {
    assert!(!broad_log(I::new(-1., 1.)).is_valid());
    assert_eq!(broad_log(I::ONE), I::ZERO);
    for t in [f64::from_bits(1), f64::MIN_POSITIVE, 0.5, 1., 2., f64::MAX]
        .into_iter()
        .chain((-700..=700).step_by(5).map(|k| (k as f64).exp()))
    {
        for x in [
            I::point(t),
            I::new(
                t.next_down().max(f64::from_bits(1)),
                t.next_up().min(f64::MAX),
            ),
        ] {
            let y = x.ln();
            let bound = broad_log(x);
            assert!(
                y.is_valid() && bound.lower() <= y.lower() && bound.upper() >= y.upper(),
                "{x:?} {bound:?} {y:?}"
            );
        }
    }
}

#[test]
fn divided_differences_keep_the_same_incoming_errors_across_operations() {
    type S = Signed<4>;
    let a = S {
        delta: [I::symmetric(0.125), I::symmetric(0.25), I::ZERO, I::ZERO],
    };
    let variable = |b, i: usize| {
        let mut x = S::constant(I::point(b));
        x.active = 1 << i;
        x.row[i] = I::ONE;
        a.finish(x).unwrap()
    };
    let x = variable(1., 0);
    let y = variable(2., 1);
    let mut product = S::constant(I::ZERO);
    S::product(&mut product, I::ONE, &x, &y);
    let ratio = a.finish(a.quotient(product, &y).unwrap()).unwrap();
    let exponential = a.finish(a.unary(Unary::Exp, &ratio).unwrap()).unwrap();
    for i in -4..=4 {
        for j in -4..=4 {
            let dx = i as f64 / 32.;
            let dy = j as f64 / 16.;
            for (z, expected) in [(ratio, 1. + dx), (exponential, (1. + dx).exp())] {
                let site = z.base + z.row[0] * I::point(dx) + z.row[1] * I::point(dy);
                assert!(site.contains(expected), "{site:?} {expected}");
            }
        }
    }
    let zero = variable(0.125, 1);
    assert!(a.quotient(x, &zero).is_none());
    assert!(a.unary(Unary::Log, &zero).is_none());
    assert!(a.unary(Unary::Sqrt, &zero).is_none());
    assert!(!scalar(&J::parameter(1., 0, 1)).is_valid());
}

#[test]
fn noninteger_power_series_respects_shared_intermediates_and_moving_exponents() {
    use Op::*;
    let at = settings();
    let mut input = Inputs {
        at: &at,
        params: &[],
        time: &J::constant(I::ZERO),
        h: &J::constant(I::ONE),
        nonnegative: &[],
    };
    // x=1+t. Read the log temporary independently in a third equation.
    // The second equation must always give the binomial coefficients.
    for p in [-1.25, 0., 0.5, 1., 1.25, 2.] {
        for shared in [false, true] {
            let prog = Program {
                ops: vec![
                    State(0),
                    Constant(p),
                    PowLog(0, 1),
                    Mul(2, 1),
                    Exp(3),
                    Constant(1.),
                    Constant(0.),
                ],
                results: vec![5, 4, if shared { 2 } else { 6 }],
            };
            let x = [J::constant(I::ONE), J::zero(0), J::zero(0)];
            let rows = input.plain(&prog, &x, 12).unwrap();
            let mut coefficient = 1.;
            for k in 0..12 {
                assert!(rows[1][k + 1].contains(coefficient / (k + 1) as f64));
                if shared && k > 0 {
                    let sign = if k % 2 == 1 { 1. } else { -1. };
                    assert!(rows[2][k + 1].contains(sign / (k * (k + 1)) as f64));
                }
                coefficient *= (p - k as f64) / (k + 1) as f64;
            }
        }
    }
    let varying = Program {
        ops: vec![Constant(2.), Time, PowLog(0, 1), Mul(2, 1), Exp(3)],
        results: vec![4],
    };
    let rows = input.plain(&varying, &[J::zero(0)], 8).unwrap();
    let mut coefficient = 1.;
    for (k, term) in rows[0][..=8].iter().enumerate().skip(1) {
        assert!(term.contains(coefficient));
        coefficient *= std::f64::consts::LN_2 / (k + 1) as f64;
    }
    // A removable endpoint is a static value only. A flow beginning
    // here still requires an independent regularity proof.
    let power = Program {
        ops: vec![State(0), Constant(0.5), PowLog(0, 1), Mul(2, 1), Exp(3)],
        results: vec![4],
    };
    assert!(input.plain(&power, &[J::zero(0)], 4).is_none());
    let zero = J::constant(I::ZERO);
    input.h = &zero;
    assert_eq!(
        input.fixed_eval(&power, &[J::zero(0)]).unwrap()[0].value,
        I::ZERO
    );
    let raw = Program {
        ops: vec![State(0), Ln(0), Exp(1)],
        results: vec![2],
    };
    assert!(input.fixed_eval(&raw, &[J::zero(0)]).is_none());
}

#[test]
fn only_constant_expressions_on_this_segment_can_be_folded() {
    use Op::*;
    let p = Program {
        ops: vec![Covariate(0), Parameter(0), Mul(0, 1), Exp(2)],
        results: vec![3],
    };
    let mut at = settings();
    for (a, b) in [(0.5, 1.), (1., -1.), (2., 0.)] {
        at.covariates = vec![(I::point(a), I::ZERO)];
        let f = Folded::new(&p, &[J::constant(I::point(b))], &at).unwrap();
        assert!(f.params.last().unwrap().value.contains((a * b).exp()));
        at.covariates[0].1 = I::point(f64::from_bits(1));
        assert!(Folded::new(&p, &[J::constant(I::point(b))], &at).is_none());
    }
}

#[test]
fn incoming_last_channel_survives_each_packing_boundary() {
    let input = Inputs {
        params: &[],
        at: &settings(),
        time: &J::constant(I::ZERO),
        h: &J::constant(I::ONE),
        nonnegative: &[],
    };
    for n in [4, 5, 8, 9, 16, 17] {
        let mut prog = Program {
            ops: vec![Op::State(n - 1), Op::Constant(0.)],
            results: vec![1; n],
        };
        prog.results[0] = 0;
        let mut x = vec![J::zero(0); n];
        x[n - 1].value = I::new(1., 2.);
        let result = input.fixed_end(&prog, &x, 3, &vec![J::zero(0); n]);
        if n > 16 {
            assert!(result.is_none());
        } else {
            let y = result.unwrap()[0].value;
            assert!(y.contains(1.) && y.contains(2.));
        }
    }
}

#[test]
fn delayed_bolus_and_nonlinear_inhibition_match_the_exact_trajectory_likelihood() {
    use crate::{
        regions::RegionalModel, AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject,
        SubjectBuilderExt,
    };
    let source = r#"
name = inhibited
kind = ode
params = degree, turnover
states = depot, response
outputs = marker
init(response) = 10.0
dx(depot) = bolus(load) - 0.5 * depot
dx(response) = turnover * (10.0 / (1.0 + pow(max(depot, 0.0), degree)) - response)
out(marker) = response
"#;
    let errors = AssayErrorModels::new()
        .add(
            "marker",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    let times = [0., 0.125, 0.25, 0.5, 1., 2., 4., 8.];
    let mut patient = Subject::builder("p").bolus(0.125, 4., "load");
    for t in times {
        patient = patient.observation(t, 0., "marker");
    }
    let model = RegionalModel::new(
        source,
        &Data::new(vec![patient.build()]),
        &errors,
        Default::default(),
    )
    .unwrap();
    for p in [0.5, 1., 1.5] {
        // With k=p/2, depot^p=C exp(-kt). The response deficit has
        // an elementary integral, including the stationary pre-dose part.
        let c = 4_f64.powf(p);
        let k = p / 2.;
        let expected = times
            .into_iter()
            .map(|t| {
                let s = k * (t - 0.125).max(0.);
                let y = 10. * (1. - c * (-s).exp() * (s.exp_m1() / (1. + c)).ln_1p());
                -0.5 * (y * y + std::f64::consts::TAU.ln())
            })
            .sum::<f64>();
        let ll = model.ode_values(&[p, k]).unwrap().0[0];
        assert!(
            ll.contains(expected) && ll.upper() - ll.lower() < 1e-6,
            "{p}: {ll:?} {expected}"
        );
    }
}
