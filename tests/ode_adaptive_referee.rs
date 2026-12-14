//! Exact finite-age controls for adaptive Taylor integration in oblique cells.
#![cfg(feature = "regions")]
use pharmsol::{
    regions::{Integration, Interval as I, OdeExpansion, OdePatchControl, RegionalModel},
    AssayErrorModel, AssayErrorModels, Censor, Data, ErrorPoly, Subject, SubjectBuilderExt,
};

const ODE: &str = r#"
name = time_quadratic
kind = ode
params = k, a, b, d, u, v, r, g
states = amount, side
outputs = cp
hazard = k * (1.0+a*time+b*time*time) * amount
init(side) = u
dx(amount) = bolus(iv) - hazard * amount
dx(side) = -d * hazard * side
out(cp) = (amount+r*side)/v + g*amount*side
"#;
const OBS: [(f64, f64); 5] = [
    (0.0625, 1.3),
    (0.5, 0.875),
    (0.625, 0.75),
    (0.6328125, 1.125),
    (1.5, 0.625),
];
const SD: f64 = 0.25;
const P: [f64; 8] = [0.5, 0.125, -0.0625, 1.25, 0.5, 1.125, 0.25, -0.0625];

fn model(order: usize) -> RegionalModel {
    let mut patient = Subject::builder("p")
        .bolus(0., 1.25, "iv")
        .bolus(0.625, 0.375, "iv");
    for (j, (t, y)) in OBS.iter().copied().enumerate() {
        patient = match j {
            0 => patient.censored_observation(t, y, "cp", Censor::ALOQ),
            4 => patient.censored_observation(t, y, "cp", Censor::BLOQ),
            _ => patient.observation(t, y, "cp"),
        };
    }
    let errors = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(
        ODE,
        &Data::new(vec![patient.build()]),
        &errors,
        Integration {
            order: 10,
            remainder_target: 1e-12,
            ..Default::default()
        },
    )
    .unwrap()
    .with_ode_patch_control(OdePatchControl {
        order,
        rate: 0.05,
        ceiling: 1e-3,
    })
    .unwrap()
}

// d(1/x)/dt = k(1+a*t+b*t²), d log(side) = d * d log(x).
// Integrate each interval exactly, including the read just *before* dose two.
fn exact([k, a, b, d, u, v, r, g]: [I; 8]) -> I {
    let primitive = |t: I| k * t * (I::ONE + t * (a / I::point(2.) + t * b / I::point(3.)));
    let (mut x, mut s, mut last, mut ll) = (I::point(1.25), u, I::ZERO, I::ZERO);
    let norm = (I::point(2.) * I::pi()).ln() / I::point(2.) + I::point(SD).ln();
    for (j, (time, y)) in OBS.iter().copied().enumerate() {
        let t = I::point(time);
        let change = I::ONE + x * (primitive(t) - primitive(last));
        x = x / change;
        s = s * (-d * change.ln()).exp();
        let z = (I::point(y) - ((x + r * s) / v + g * x * s)) / I::point(SD);
        ll = ll
            + match j {
                0 => (-z).log_phi(),
                4 => z.log_phi(),
                _ => -norm - I::point(0.5) * z.square(),
            };
        if j == 2 {
            x = x + I::point(0.375);
        }
        last = t;
    }
    ll
}

fn evaluate(p: &OdeExpansion, x: &[I; 8]) -> I {
    let mut ans = p.value;
    let mut k = 0;
    for i in 0..8 {
        ans = ans + p.gradient[i] * x[i];
        for j in i..8 {
            ans = ans + p.curvature[k] * x[i] * x[j] * I::point(if i == j { 1. } else { 2. });
            k += 1;
        }
    }
    ans
}

#[test]
fn nonlinear_trajectory_covers_signed_chart_corners_and_recentered_prices() {
    // Full dyadic tilts have exact images even on common parameter faces.
    let map: [Vec<f64>; 8] = std::array::from_fn(|i| {
        (0..8)
            .map(|j| {
                if j == i {
                    1.
                } else if j < i {
                    0.
                } else if (i + j) % 2 == 1 {
                    -0.25
                } else {
                    0.125
                }
            })
            .collect()
    });
    let root = [(-0.03125, 0.03125); 8];
    let center = [0.; 8];
    for order in [2, 5, 8] {
        let patch = model(order)
            .ode_chart_patch(&root, &center, &P, &map)
            .unwrap();
        assert!(patch.attempts() > OBS.len());
        let parent = patch.scores(&root).unwrap().remove(0);
        let tangent = patch.log_tangents(&center).unwrap().remove(0);
        for mask in 0..256 {
            let z: [I; 8] = std::array::from_fn(|j| {
                I::point(if mask & (1 << j) == 0 {
                    root[j].0
                } else {
                    root[j].1
                })
            });
            let site = std::array::from_fn(|j| {
                map[j]
                    .iter()
                    .zip(z)
                    .fold(I::point(P[j]), |q, (&a, x)| q + I::point(a) * x)
            });
            let exact = exact(site);
            assert!(exact.is_valid());
            let cell = z.map(|a| (a.lower().min(0.), a.upper().max(0.)));
            let shift = patch.displacement(&cell).unwrap();
            let translated = std::array::from_fn(|j| z[j] - I::point(shift[j].midpoint()));
            let child = patch.centered_scores(&cell).unwrap().0.remove(0);
            for range in [
                parent.bound,
                evaluate(&parent.log, &z),
                child.bound,
                evaluate(&child.log, &translated),
            ] {
                assert!(
                    range.is_valid()
                        && range.lower() <= exact.upper()
                        && exact.lower() <= range.upper(),
                    "order {order}, mask {mask}, score {range:?}, expected {exact:?}"
                );
            }
            assert!(evaluate(&tangent, &z).upper() >= exact.lower());
        }
    }
}

// An independent integer oracle for signed interval multiplication, including
// products below the smallest positive subnormal (106 bits suffice).
#[test]
fn outward_multiplication_covers_exact_dyadic_endpoints() {
    fn dyadic(x: f64) -> (i128, i32) {
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 2047) as i32;
        let sig = ((bits & ((1 << 52) - 1)) | if exp > 0 { 1 << 52 } else { 0 }) as i128;
        (
            if x.is_sign_negative() { -sig } else { sig },
            exp.max(1) - 1075,
        )
    }
    fn normalized((a, p): (i128, i32)) -> (i128, i32, i128) {
        if a == 0 {
            return (0, 0, 0);
        }
        let shift = a.unsigned_abs().leading_zeros() as i32 - 1;
        (a.signum(), (p - shift) * a.signum() as i32, a << shift)
    }
    let tiny = f64::from_bits(1);
    let ends = [
        -f64::MAX,
        -1.,
        -f64::MIN_POSITIVE,
        -tiny,
        -0.,
        0.,
        tiny,
        f64::MIN_POSITIVE,
        1.,
        f64::MAX,
    ];
    let mut random = 0xfedcb123456789ab;
    let mut draw = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let x = f64::from_bits(random);
        if !x.is_finite() || random % 4 == 0 {
            ends[(random >> 5) as usize % ends.len()]
        } else {
            x
        }
    };
    let max = normalized(dyadic(f64::MAX));
    let min = normalized(dyadic(-f64::MAX));
    let mut valid = 0;
    for _ in 0..50_000 {
        let [a, b, c, d] = std::array::from_fn(|_| draw());
        let x = I::new(a.min(b), a.max(b));
        let y = I::new(c.min(d), c.max(d));
        let product = x * y;
        let exact = [(a, c), (a, d), (b, c), (b, d)].map(|(i, j)| {
            let (m, p) = dyadic(i);
            let (n, q) = dyadic(j);
            normalized((m * n, p + q))
        });
        if product.is_valid() {
            valid += 1;
            assert!(
                exact
                    .iter()
                    .all(|e| normalized(dyadic(product.lower())) <= *e
                        && *e <= normalized(dyadic(product.upper()))),
                "{x:?} * {y:?} -> {product:?}"
            );
        } else {
            // A rounded value of MAX can also overflow on outward padding.
            let rounded_max = [a * c, a * d, b * c, b * d]
                .iter()
                .any(|z| z.abs() == f64::MAX);
            assert!(rounded_max || exact.iter().any(|e| *e < min || *e > max));
        }
    }
    assert!(valid > 20_000);
    let bad = I::point(f64::NAN);
    assert!(!(bad * I::ZERO).is_valid() && !(I::ZERO * bad).is_valid());
}
