//! Validated propagation for pharmsol's built-in linear structures.
//! A small augmented matrix exponential covers both bolus-only and
//! constant-rate segments, including repeated eigenvalues.
use super::{affine::A, Interval as I, RegionError::Unresolved, Result};
use pharmsol_dsl::AnalyticalKernel as Kernel;

type Matrix = Vec<Vec<A>>;

struct Rates {
    ka: Option<A>,
    ke: A,
    transfers: Vec<(A, A)>,
}

// The slice order comes from AnalyticalKernel::required_parameter_names.
// In particular the microconstant two-compartment absorption model uses
// ke, ka, kcp, kpc in that order.
fn rates(k: Kernel, p: &[A]) -> Option<Rates> {
    use Kernel::*;
    let (a, e, t) = match (k, p) {
        (OneCompartment, [ke]) => (None, ke.clone(), vec![]),
        (OneCompartmentCl, [cl, v]) => (None, cl.div(v), vec![]),
        (OneCompartmentWithAbsorption, [ka, ke]) => (Some(ka.clone()), ke.clone(), vec![]),
        (OneCompartmentClWithAbsorption, [ka, cl, v]) => (Some(ka.clone()), cl.div(v), vec![]),
        (TwoCompartments, [ke, f, b]) => (None, ke.clone(), vec![(f.clone(), b.clone())]),
        (TwoCompartmentsWithAbsorption, [ke, ka, f, b]) => {
            (Some(ka.clone()), ke.clone(), vec![(f.clone(), b.clone())])
        }
        (TwoCompartmentsCl, [cl, q, v, vp]) => (None, cl.div(v), vec![(q.div(v), q.div(vp))]),
        (TwoCompartmentsClWithAbsorption, [ka, cl, q, v, vp]) => {
            (Some(ka.clone()), cl.div(v), vec![(q.div(v), q.div(vp))])
        }
        (ThreeCompartments, [ke, f, g, b, c]) => (
            None,
            ke.clone(),
            vec![(f.clone(), b.clone()), (g.clone(), c.clone())],
        ),
        (ThreeCompartmentsWithAbsorption, [ka, ke, f, g, b, c]) => (
            Some(ka.clone()),
            ke.clone(),
            vec![(f.clone(), b.clone()), (g.clone(), c.clone())],
        ),
        (ThreeCompartmentsCl, [cl, q2, q3, v, v2, v3]) => (
            None,
            cl.div(v),
            vec![(q2.div(v), q2.div(v2)), (q3.div(v), q3.div(v3))],
        ),
        (ThreeCompartmentsClWithAbsorption, [ka, cl, q2, q3, v, v2, v3]) => (
            Some(ka.clone()),
            cl.div(v),
            vec![(q2.div(v), q2.div(v2)), (q3.div(v), q3.div(v3))],
        ),
        _ => return None,
    };
    Some(Rates {
        ka: a,
        ke: e,
        transfers: t,
    })
}

fn generator(r: Rates, n: usize) -> Matrix {
    let c = usize::from(r.ka.is_some());
    let mut m = vec![vec![A::zero(); n + 1]; n + 1];
    if let Some(ka) = r.ka {
        m[0][0] = ka.scale(-I::ONE);
        m[c][0] = ka;
    }
    m[c][c] = r.ke.scale(-I::ONE);
    // The last coordinate stores a constant infusion rate. Its derivative
    // is zero and its coefficient in the central equation is one.
    m[c][n] = A::value(1.);
    for (i, (forward, back)) in r.transfers.into_iter().enumerate() {
        let j = c + 1 + i;
        m[c][c] = m[c][c].sub(&forward);
        m[j][c] = forward;
        m[c][j] = back.clone();
        m[j][j] = back.scale(-I::ONE);
    }
    m
}

fn dot<'a>(x: &[A], y: impl Iterator<Item = &'a A>) -> A {
    x.iter()
        .zip(y)
        .fold(A::zero(), |s, (a, b)| s.add(&a.mul(b)))
}
fn multiply(x: &Matrix, y: &Matrix) -> Matrix {
    x.iter()
        .map(|row| {
            (0..x.len())
                .map(|j| dot(row, y.iter().map(|r| &r[j])))
                .collect()
        })
        .collect()
}
fn scale(m: &mut Matrix, v: I) {
    for x in m.iter_mut().flatten() {
        *x = x.scale(v);
    }
}
fn expm(mut m: Matrix, h: &A) -> Option<Matrix> {
    const ORDER: usize = 16;
    for entry in m.iter_mut().flatten() {
        *entry = entry.mul(h);
    }
    let mut norm = 0_f64;
    for row in &m {
        let r = row
            .iter()
            .fold(I::ZERO, |s, v| s + I::point(v.range().magnitude()));
        if !r.is_valid() {
            return None;
        }
        norm = norm.max(r.upper());
    }
    let mut scaling = 0;
    let mut a = I::point(norm);
    while a.upper() > 0.5 {
        if scaling >= 60 {
            return None;
        }
        a = a * I::point(0.5);
        scale(&mut m, I::point(0.5));
        scaling += 1;
    }
    let n = m.len();
    let mut out = vec![vec![A::zero(); n]; n];
    for (j, row) in out.iter_mut().enumerate() {
        row[j] = A::value(1.);
    }
    let mut term = out.clone();
    let mut bound = I::ONE;
    for j in 1..=ORDER {
        let factor = I::point(j as f64).reciprocal();
        term = multiply(&term, &m);
        scale(&mut term, factor);
        for (sum, t) in out.iter_mut().flatten().zip(term.iter().flatten()) {
            *sum = sum.add(t);
        }
        bound = bound * a * factor;
    }
    // Infinity-norm geometric bound for the omitted tail. The last row
    // of the exponential is exactly the last row of the identity.
    let first = bound * a / I::point((ORDER + 1) as f64);
    let tail = first / (I::ONE - a / I::point((ORDER + 2) as f64));
    if !tail.is_valid() {
        return None;
    }
    for entry in out[..n - 1].iter_mut().flatten() {
        entry.a = entry.a + I::symmetric(tail.upper());
    }
    for _ in 0..scaling {
        out = multiply(&out, &out);
    }
    Some(out)
}

pub(super) fn advance(
    k: Kernel,
    structural: &[A],
    x: &mut Vec<A>,
    rate: I,
    from: &A,
    to: &A,
) -> Result<()> {
    let r = rates(k, structural).ok_or_else(|| Unresolved("analytical parameter order".into()))?;
    let duration = to.sub(from);
    if !duration.range().is_valid() || duration.range().lower() < 1e-12 {
        return Err(Unresolved("analytical event order or spacing".into()));
    }
    // Scalar homogeneous decay needs just one exponential. Retain the
    // matrix calculation for absorption, transfers and active infusions,
    // where it also covers zero and repeated rates continuously.
    if r.ka.is_none() && r.transfers.is_empty() && rate == I::ZERO {
        let decay = r.ke.mul(&duration).scale(-I::ONE).exp();
        let value = x[0].mul(&decay);
        if value.range().is_valid() {
            x[0] = value;
            return Ok(());
        }
    }
    let flow = expm(generator(r, x.len()), &duration)
        .ok_or_else(|| Unresolved("matrix exponential scaling or domain failure".into()))?;
    let input = A::constant(rate);
    let next = flow[..x.len()]
        .iter()
        .map(|row| dot(row, x.iter().chain(std::iter::once(&input))))
        .collect::<Vec<_>>();
    if next.iter().any(|a| !a.range().is_valid()) {
        return Err(Unresolved("analytical flow overflow".into()));
    }
    *x = next;
    Ok(())
}
