use super::{super::op, *};
use crate::{
    regions::RegionalModel, AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

#[test]
fn nested_mixture_preserves_joint_corners() {
    // Three time scales, a shared reciprocal scale, and two nested fractions.
    let [a, b, c] = ["base", "(base+step1)", "(base+step1+step2)"]
        .map(|k| format!("((1-exp(-{k}*min(time,duration)))*exp(-{k}*max(time-duration,0))/{k})"));
    let src = format!(
        r#"
name = nested_decay
kind = ode
params = size, base, step1, step2, u, v
covariates = duration
states = dummy
outputs = logratio
dx(dummy) = 0
out(logratio) = ln((u*{c} + (1-u)*(v*{b} + (1-v)*{a}))/size)
"#
    );
    let assay = AssayErrorModels::new()
        .add(
            "logratio",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.35, 0., 0., 0.), 0.),
        )
        .unwrap();
    let data = Data::new(vec![Subject::builder("p")
        .covariate("duration", 0., 10.)
        .observation(2., 1., "logratio")
        .observation(16., 0.3, "logratio")
        .build()]);
    let response = RegionalModel::new(&src, &data, &assay, Default::default())
        .unwrap()
        .responses()
        .unwrap();
    let bounds = [
        (1., 30.),
        (0.001, 0.06),
        (0.015, 0.35),
        (0.2, 4.),
        (0.05, 0.95),
        (0.03, 0.98),
    ];
    assert_eq!(response.component_count(), 3);
    let vertices = response.component_vertices(&bounds).unwrap();
    assert_eq!(vertices.len(), 64);
    for (i, row) in vertices.iter().enumerate() {
        let [v, s, d, e, f, p] = std::array::from_fn(|j| {
            if i & (1 << j) == 0 {
                bounds[j].0
            } else {
                bounds[j].1
            }
        });
        for (&(c, k), (w, r)) in row.iter().zip([
            (f / v, s + d + e),
            ((1. - f) * p / v, s + d),
            ((1. - f) * (1. - p) / v, s),
        ]) {
            assert!(c.contains(w) && k.contains(r), "{c:?} {k:?} vs {w} {r}");
        }
    }

    // At small rates, repeated direct division can lose all significant
    // digits in the eighth derivative.
    for (j, (t, d)) in [(2_f64, 0_f64), (10., 6.)].into_iter().enumerate() {
        let rate = 0.001;
        let jet = response.basis_taylor(j, I::point(rate)).unwrap();
        let band = response.basis_taylor(j, I::new(rate, 4.41)).unwrap();
        let mut factorial = 1.;
        for (n, x) in jet.into_iter().enumerate() {
            let r = n as i32 + 1;
            factorial *= r as f64;
            let zero = ((t + d).powi(r) - d.powi(r)) / factorial;
            let a = if n % 2 == 0 { x } else { -x };
            assert!(a.lower() > 0.98 * zero && a.upper() <= zero);
            assert!(a.upper() - a.lower() < 1e-11 * zero, "{n} {a:?}");
            assert!(band[n].contains(x.midpoint()));
        }
    }
}

fn example(components: Vec<(Expr, Expr)>, dimension: usize, designs: Vec<Expr>) -> Responses {
    Responses {
        components,
        dimension,
        designs,
        log: false,
        rows: vec![],
    }
}

fn reciprocal(x: Expr) -> Expr {
    op(Div, Fixed(I::ONE), x)
}

#[test]
fn multi_affinity_and_reciprocals_must_hold_simultaneously() {
    let x = Param(0);
    let y = Param(1);
    let one = Fixed(I::ONE);
    let good = [(1., 2.), (2., 4.)];
    let test = |parts| example(parts, 2, vec![]).component_vertices(&good);
    // x/y and x+1/y are both multi-affine in the same x and 1/y.
    let q = op(Div, x.clone(), y.clone());
    let s = op(Add, x.clone(), reciprocal(y.clone()));
    assert!(test(vec![(q.clone(), s.clone())]).is_some());
    for bad in [
        op(Mul, x.clone(), x.clone()),
        op(Div, x.clone(), x.clone()),
        op(Div, q.clone(), y.clone()),
        reciprocal(op(Add, x.clone(), y.clone())),
        op(Add, y.clone(), reciprocal(y.clone())),
        Exp(Box::new(x.clone())),
    ] {
        assert!(test(vec![(one.clone(), bad)]).is_none());
    }
    // The conflict is between components, even though each is valid alone.
    assert!(test(vec![(q.clone(), s.clone()), (one.clone(), y.clone())]).is_none());
    let implicit_pole = reciprocal(reciprocal(op(Sub, x.clone(), Fixed(I::point(1.5)))));
    assert!(test(vec![(one, implicit_pole)]).is_none());
    let r = example(vec![(q, s)], 2, vec![]);
    for bad in [
        [(1., 2.), (-1., 1.)],
        [(2., 1.), (1., 3.)],
        [(-1., 1.), (1., 3.)],
        [(0., f64::INFINITY), (1., 3.)],
        [(f64::NAN, 1.), (1., 3.)],
    ] {
        assert!(r.component_vertices(&bad).is_none());
    }
    assert!(r.component_vertices(&good[..1]).is_none());
    assert!(r.component_vertices(&[(1., 2.), (-2., -1.)]).is_none());
}

#[test]
fn reciprocal_corners_interpolate_all_components_with_one_set_of_weights() {
    // Visit y before x in the expression. Corner bits still follow parameter order.
    for (lo, hi, sign, numerator) in [(1., 4., 1., 2.), (-4., -1., -1., 1.)] {
        let x = Param(0);
        let z = op(Div, Fixed(I::point(sign)), Param(1));
        let first = (op(Mul, z.clone(), x.clone()), op(Add, x.clone(), z.clone()));
        let second = (
            op(Mul, z.clone(), op(Sub, Fixed(I::ONE), x.clone())),
            op(Mul, z, op(Sub, Fixed(I::point(2.)), x)),
        );
        let r = example(vec![first, second], 2, vec![]);
        let corners = r.component_vertices(&[(0.25, 0.75), (lo, hi)]).unwrap();
        assert_eq!(corners.len(), 4);
        // x=3/8, y=±2, z=sign/y=1/2. The upper physical y endpoint
        // receives weight 2/3 for positive y and 1/3 for negative y.
        let high_y = I::point(numerator) / I::point(3.);
        let mut interpolated = [(I::ZERO, I::ZERO); 2];
        for (i, row) in corners.iter().enumerate() {
            let wx = I::point(if i & 1 == 0 { 0.75 } else { 0.25 });
            let wy = if i & 2 == 0 { I::ONE - high_y } else { high_y };
            for ((c, k), &(mass, rate)) in interpolated.iter_mut().zip(row) {
                *c = *c + wx * wy * mass;
                *k = *k + wx * wy * rate;
            }
        }
        for ((c, k), (mass, rate)) in interpolated
            .into_iter()
            .zip([(0.1875, 0.875), (0.3125, 0.8125)])
        {
            assert!(c.contains(mass) && k.contains(rate), "{c:?} {k:?}");
            assert!(c.upper() - c.lower() < 1e-13 && k.upper() - k.lower() < 1e-13);
        }
    }
}

#[test]
fn active_corner_limit_ignores_fixed_and_unused_entries() {
    let total = (1..9).fold(Param(0), |a, j| op(Add, a, Param(j)));
    let r = example(vec![(Fixed(I::ONE), total)], 10, vec![]);
    let mut bounds = [(1., 2.); 10];
    assert!(r.component_vertices(&bounds).is_none());
    bounds[3] = (1., 1.);
    assert_eq!(r.component_vertices(&bounds).unwrap().len(), 256);
    assert_eq!(r.component_vertices(&[(1., 1.); 10]).unwrap().len(), 1);
}

#[test]
fn ordinary_taylor_jet_encloses_whole_intervals_and_rejects_poles() {
    let rational = reciprocal(op(Add, Fixed(I::ONE), Axis));
    let exponential = Exp(Box::new(op(Mul, Axis, Design(I::point(-2.), None))));
    let r = example(vec![], 0, vec![rational, exponential]);
    let k = I::new(-0.5, 1.);
    for (n, x) in r.basis_taylor(0, k).unwrap().into_iter().enumerate() {
        for u in [-0.5_f64, 0., 0.125, 1.] {
            assert!(x.contains((-1_f64).powi(n as i32) / (1. + u).powi(n as i32 + 1)));
        }
    }
    let mut coefficient = 1.;
    for (n, x) in r.basis_taylor(1, k).unwrap().into_iter().enumerate() {
        for u in [-0.5_f64, 0., 0.125, 1.] {
            assert!(x.contains(coefficient * (-2. * u).exp()));
        }
        coefficient *= -2. / ((n + 1) as f64);
    }
    assert!(r.basis_taylor(0, I::new(-1., 1.)).is_none());
    assert!(r.basis_taylor(0, I::new(1., 0.)).is_none());
    assert!(r.basis_taylor(1, I::point(-1000.)).is_none());
    assert!(r.basis_taylor(2, k).is_none());
}

#[test]
fn divided_exponential_tiny_arguments_match_independent_rational_limits() {
    let a = -3.25_f64;
    let e = Exp(Box::new(op(Mul, Fixed(I::point(a)), Axis)));
    let one = Fixed(I::ONE);
    let r = example(
        vec![],
        0,
        vec![
            op(Div, op(Sub, e.clone(), one.clone()), Axis),
            op(Div, op(Sub, one, e), Axis),
        ],
    );
    let tiny = 2_f64.powi(-100);
    for k in [-tiny, tiny] {
        for j in 0..2 {
            let jet = r.basis_taylor(j, I::point(k)).unwrap();
            let (mut power, mut factorial) = (1., 1.);
            for (n, term) in jet.into_iter().enumerate() {
                // At zero the magnitude is exactly (13/4)^(n+1)/(n+1)!.
                // Both operands are exact binary64. The fused residual
                // gives the side of the nearest float containing this ratio.
                power *= -a;
                factorial *= (n + 1) as f64;
                let center: f64 = power / factorial;
                let residual = (-center).mul_add(factorial, power);
                // The integral's exp(akt) factor changes the magnitude by
                // < 2^-97 relatively, toward larger values iff k < 0.
                // A nonzero distance to a neighboring float is at least
                // one local ulp divided by 9!. Only an exactly representable
                // ratio needs the sign of k to select the second endpoint.
                let above = residual > 0. || (residual == 0. && k < 0.);
                let neighbor = if above {
                    center.next_up()
                } else {
                    center.next_down()
                };
                let x = if n % 2 == j { -term } else { term };
                assert!(
                    x.contains(center) && x.contains(neighbor),
                    "{j} {n} {k} {x:?}"
                );
                assert!(x.upper() - x.lower() < 1e-12 * center);
            }
        }
    }
}

#[test]
fn divided_exponential_is_stable_across_the_recurrence_switch() {
    let e = Exp(Box::new(Axis));
    let numerator = op(Sub, e.clone(), Fixed(I::ONE));
    let r = example(
        vec![],
        0,
        vec![
            op(Div, numerator.clone(), Axis),
            op(Div, op(Mul, e, numerator), Axis),
        ],
    );
    assert!(r.basis_taylor(0, I::new(-1., 1.)).is_none());
    for j in 0..=1 {
        for (lo, hi) in [(-40., -3.), (-3., -0.01), (0.01, 3.), (3., 10.)] {
            let range = r.basis_taylor(j, I::new(lo, hi)).unwrap();
            for x in [lo, lo + (hi - lo) * 0.45, hi] {
                let point = I::point(x);
                let jet = r.basis_taylor(j, point).unwrap();
                let [a, b] = [j, j + 1].map(|i| I::point(i as f64));
                let (mut left, mut right) = ((a * point).exp(), (b * point).exp());
                let mut previous = I::ZERO;
                for (n, term) in jet.into_iter().enumerate() {
                    // ∫_j^(j+1) t^n exp(x t)/n! dt has positive derivatives.
                    assert!(term.lower() > 0.);
                    assert!(term.upper() - term.lower() < 1e-10 * term.upper());
                    assert!(range[n].contains(term.midpoint()));
                    // Check each coefficient independently against
                    // x*f(x) = exp((j+1)*x) - exp(j*x).
                    assert!((right - left - point * term - previous).contains(0.));
                    previous = term;
                    left = left * a / I::point((n + 1) as f64);
                    right = right * b / I::point((n + 1) as f64);
                }
            }
        }
    }
}
