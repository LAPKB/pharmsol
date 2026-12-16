//! Signed derivatives of the endpoint map Y(a,b,c,x,h).
//!
//! A nonnegative trajectory of dX/dt = (a+bX)/(c+X) with X(0)=x
//! satisfies X'=a+bX and t'=c+X in its own clock z. At t=h,
//! Y=X(z) and T(z)=t(z)-h=0. We bound z directly from monotonicity,
//! then differentiate the endpoint at fixed physical time. No linear
//! predictor of z or interval division by b is required.
use super::{intersect, kernel::moment, pairs, Coefficients, I, J};
const A: usize = 0;
const B: usize = 1;
const C: usize = 2;
const X: usize = 3;
const H: usize = 4;
const N: usize = 5;
type Row = [I; N];
type Matrix = [Row; N];
const ZERO: Row = [I::ZERO; N];

fn nonnegative(r: I) -> Option<I> {
    if !r.is_valid() || r.upper() < 0. {
        return None;
    }
    Some(I::new(r.lower().max(0.), r.upper()))
}

fn physical([a, b, c, x, h]: Row) -> bool {
    [a, b, c, x, h].iter().all(|i| i.is_valid())
        && a.lower() >= 0.
        && c.lower() > 0.
        && x.lower() >= 0.
        && h.lower() >= 0.
}

// A rigorous time correction about an untrusted, nonnegative guess.
// Since T'(z)=c+X(z)>=c>0, 0<=z<=h/c and the secant inverse slope
// from the guess to the exact root belongs to [0,1/c].
fn clock([a, b, c, x, h]: Row) -> Option<I> {
    if h == I::ZERO {
        return Some(I::ZERO);
    }
    let seed = I::point(Coefficients { a, b, c, x, h }.guess());
    if !seed.is_valid() || seed.lower() < 0. {
        return None;
    }
    let u = b * seed;
    if !u.is_valid() {
        return None;
    }
    let (p, q) = if u.magnitude() <= 0.5 {
        let q = moment(u, 0);
        (I::ONE + u * q, q)
    } else {
        let p = (u.fast_exp() - I::ONE) / u;
        (p, (p - I::ONE) / u)
    };
    let residual = h - seed * (c + x * p + a * seed * q);
    let inverse = I::new(0., c.reciprocal().upper());
    let bound = intersect(seed + residual * inverse, I::new(0., (h / c).upper()));
    bound.is_valid().then_some(bound)
}

fn clock_range(bounds: Row) -> Option<I> {
    // At fixed z>=0, T=c z+x z phi_1(bz)+a z² phi_2(bz)-h.
    // The phi functions are positive and increasing for every real
    // argument. The root therefore decreases in a,b,c,x and increases
    // in h. The two endpoint evaluations work on either side of b=0.
    let mut low = bounds.map(|i| I::point(i.upper()));
    let mut high = bounds.map(|i| I::point(i.lower()));
    std::mem::swap(&mut low[H], &mut high[H]);
    let z = I::new(clock(low)?.lower(), clock(high)?.upper());
    z.is_valid().then_some(z)
}

// exp, phi_1, phi_2 and the first two derivatives of each phi.
// All seven are increasing (positive-weight exponential moments).
fn moments(u: I) -> Option<[I; 7]> {
    fn endpoint(t: f64) -> [I; 7] {
        let s = I::point(t);
        if t.abs() <= 0.5 {
            let q = moment(s, 0);
            let d = moment(s, 1);
            let dd = moment(s, 2);
            let p = I::ONE + s * q;
            [
                I::ONE + s * p,
                p,
                q,
                q + s * d,
                d,
                I::point(2.) * d + s * dd,
                dd,
            ]
        } else {
            let e = s.fast_exp();
            let p = (e - I::ONE) / s;
            let q = (p - I::ONE) / s;
            let dp = (e - p) / s;
            let dq = (dp - q) / s;
            let ddp = (e - I::point(2.) * dp) / s;
            [e, p, q, dp, dq, ddp, (ddp - I::point(2.) * dq) / s]
        }
    }
    if !u.is_valid() {
        return None;
    }
    let l = endpoint(u.lower());
    let r = if u.lower() == u.upper() {
        l
    } else {
        endpoint(u.upper())
    };
    let mut out = [I::ZERO; 7];
    for i in 0..7 {
        out[i] = nonnegative(I::new(l[i].lower(), r[i].upper()))?;
    }
    Some(out)
}

struct Flow {
    g: Row,
    second: Matrix,
}

impl Flow {
    fn set(&mut self, i: usize, j: usize, value: I) {
        self.second[i][j] = value;
        self.second[j][i] = value;
    }

    fn new(w: Row, z: I, y0: Option<I>, washout: bool) -> Option<Self> {
        let [a, b, c, x, h] = w;
        let u = b * z;
        let (e, mom) = if washout {
            (intersect(u.fast_exp(), I::new(0., 1.)), None)
        } else {
            let m = moments(u)?;
            (m[0], Some(m))
        };
        let mut y = x * e;
        let damping = a - b * c;
        if let Some([_, p, ..]) = mom {
            y = y + a * z * p;
            // Integrate dX=b dt+(a-bc) dz. The two forms are
            // complementary when the dose rate is large.
            let alt = x + b * h + damping * z;
            if alt.is_valid() {
                y = intersect(y, alt);
            }
        }
        if let Some(endpoint) = y0 {
            y = intersect(y, endpoint);
        }
        let y = nonnegative(y)?;
        let inv = (c + y).reciprocal();
        // P=Y_x=exp(bz)(c+x)/(c+Y), 1-P=(a-bc)z phi_1(bz)/(c+Y).
        let deficit = if let Some([_, p, ..]) = mom {
            damping * z * p * inv
        } else {
            c * (I::ONE - e) * inv
        };
        let mut p = nonnegative(intersect(e * (c + x) * inv, I::ONE - deficit))?;
        if washout || (damping.is_valid() && damping.lower() >= 0.) {
            p = intersect(p, I::new(0., 1.));
        }
        let mut deficit = intersect(deficit, I::ONE - p);
        let mut out = Self {
            g: ZERO,
            second: [ZERO; N],
        };
        out.g[X] = p;
        if let Some([_, f1, f2, d1, d2, dd1, dd2]) = mom {
            // Fixed-clock partials X_i and T_i, followed by implicit
            // time correction z_i=-T_i/(c+Y), Y_i=X_i-F(Y)T_i.
            let z2 = z.square();
            let z3 = z * z2;
            let xi = [z * f1, x * z * e + a * z2 * d1, I::ZERO, e, I::ZERO];
            let ti = [z2 * f2, x * z2 * d1 + a * z3 * d2, z, z * f1, -I::ONE];
            let zi = ti.map(|t| -t * inv);
            let mut f = intersect((a + b * y) * inv, e * (a + b * x) * inv);
            f = intersect(f, b + damping * inv);
            let delta = intersect(b - f, -damping * inv);
            out.g[H] = f;
            out.g[C] = -f * z;
            out.g[A] = nonnegative(intersect(xi[A] - f * ti[A], z + damping * zi[A]))?;
            out.g[B] = nonnegative(intersect(xi[B] - f * ti[B], h - c * z + damping * zi[B]))?;
            if damping.lower() >= 0. {
                // In the variational equation P<=1, F_a=1/(c+X)
                // and 0<=F_b=X/(c+X)<=1.
                out.g[A] = intersect(out.g[A], I::new(0., (h / c).upper()));
                out.g[B] = intersect(out.g[B], I::new(0., h.upper()));
            }

            // Y_h=F(Y), Y_c=-z F(Y). Differentiate these identities
            // directly, and differentiate P for the remaining x terms.
            let partial = [I::ONE, y, -f, I::ZERO, I::ZERO];
            for i in 0..N {
                let fi = (partial[i] + delta * out.g[i]) * inv;
                out.set(H, i, fi);
                out.set(C, i, -z * fi - f * zi[i]);
            }
            out.set(X, A, p * (b * zi[A] - out.g[A] * inv));
            out.set(X, B, p * (z + b * zi[B] - out.g[B] * inv));

            // For i,j in {a,b}:
            // Y_ij=X_ij-F T_ij+(partial_i+delta Y_i) z_j
            //                    +(partial_j+delta X_j) z_i.
            // Here X_ij,T_ij are fixed-clock derivatives. Either order
            // gives the same real expression, so intersect both versions.
            for (i, j, xx, tt) in [
                (A, A, I::ZERO, I::ZERO),
                (A, B, z2 * d1, z3 * d2),
                (
                    B,
                    B,
                    x * z2 * e + a * z3 * dd1,
                    x * z3 * dd1 + a * z2.square() * dd2,
                ),
            ] {
                let cross = |i: usize, j: usize| {
                    (partial[i] + delta * out.g[i]) * zi[j] + (partial[j] + delta * xi[j]) * zi[i]
                };
                out.set(i, j, xx - f * tt + intersect(cross(i, j), cross(j, i)));
            }
        } else {
            // Identically zero source and b<=0 only. From
            // x(exp u-1)+cu=bh, (c+Y)du=(1-exp u)dx+h db-u dc+b dh.
            // There is no log(x), so these formulas extend to x=0.
            // R=Y/(c+Y) increases with Y and decreases with c. Avoid
            // treating a large Y twice as independent in this ratio.
            let fraction = |y: f64, c: f64| I::point(y) / (I::point(c) + I::point(y));
            let r = intersect(
                I::new(0., 1.),
                I::new(
                    fraction(y.lower(), c.upper()).lower(),
                    fraction(y.upper(), c.lower()).upper(),
                ),
            );
            let l = nonnegative(intersect(c * inv, I::ONE - r))?;
            deficit = intersect(deficit, l * (I::ONE - e));
            p = intersect(p, I::ONE - deficit);
            out.g[X] = p;
            out.g[B] = h * r;
            out.g[C] = -u * r;
            out.g[H] = b * r;
            let rl = intersect(r * l, I::point(0.25) - (r - I::point(0.5)).square());
            let s = rl * inv;
            out.set(X, B, h * l * p * inv);
            out.set(X, H, b * l * p * inv);
            out.set(X, C, -(r * (I::ONE - e) + u * l * p) * inv);
            out.set(B, B, h.square() * s);
            out.set(B, H, r + h * b * s);
            out.set(H, H, b.square() * s);
            out.set(B, C, -h * r * (I::ONE + u * l) * inv);
            out.set(H, C, -b * r * (I::ONE + u * l) * inv);
            out.set(C, C, u * r * (I::point(2.) + u * l) * inv);
        }
        // Exact second derivative, also at the zero-state boundary.
        out.set(X, X, (p + e) * deficit * inv);
        (out.g
            .iter()
            .chain(out.second.iter().flatten())
            .all(|z| z.is_valid()))
        .then_some(out)
    }
}

fn dot(a: Row, b: Row) -> I {
    a.into_iter().zip(b).fold(I::ZERO, |s, (u, v)| s + u * v)
}

fn coefficient(values: &[I], i: usize) -> I {
    values.get(i).copied().unwrap_or(I::ZERO)
}

/// Compose the exact local endpoint map with anchored input jets
/// U=U0+Gv+C[v,v]. The caller has independently established x>=0
/// on the box (including after a dose). An enclosure of x from the
/// incoming Taylor coefficients alone can cross zero after washout.
pub(super) fn advance(v: &[I], inputs: [&J; N], center_z: I, center_y: I) -> Option<J> {
    let center = inputs.map(|input| input.value);
    let mut full = inputs.map(|input| input.range(v));
    full[X] = nonnegative(full[X])?;
    if !physical(center) || !physical(full) {
        return None;
    }

    // Split at L=U0+Gv if that point stays in the physical domain.
    // Taylor on U0 -> L and a mean slope on L -> U give the remainder
    //     mean(DF) C[v,v] + (Gv)' W (Gv),
    // where W is a weighted average of D²F with total weight 1/2.
    // In particular incoming state curvature is transported by a
    // contraction when a>=bc. It is never squared at every dose.
    let linear = inputs.map(|i| {
        i.gradient
            .iter()
            .zip(v)
            .fold(i.value, |s, (&g, &t)| s + g * t)
    });
    let split = physical(linear);
    let cover = std::array::from_fn(|i| {
        let w = full[i].hull(center[i]);
        if split {
            w.hull(linear[i])
        } else {
            w
        }
    });
    let source = inputs[A];
    let washout = source.value == I::ZERO
        && source
            .gradient
            .iter()
            .chain(&source.curvature)
            .all(|s| *s == I::ZERO)
        && cover[A] == I::ZERO
        && cover[B].upper() <= 0.;
    let fixed = Flow::new(center, center_z, Some(center_y), washout)?;
    let mut broad = Flow::new(cover, clock_range(cover)?, None, washout)?;
    // The first half of the chord carries 3/4 of the Hessian weight.
    // On a washout this extra enclosure is cheap and avoids assigning
    // far-end curvature to an entire sharp drop. The mean derivative
    // of L -> U cannot use this refinement, since L may be far from U0.
    if washout {
        let half = I::point(0.5);
        let inner = std::array::from_fn(|i| {
            let path = center[i].hull(if split { linear[i] } else { full[i] });
            intersect(path, half * center[i] + half * path)
        });
        if let Some(inner) = clock_range(inner).and_then(|z| Flow::new(inner, z, None, true)) {
            if !split {
                for (g, i) in broad.g.iter_mut().zip(inner.g) {
                    *g = intersect(*g, half * i + half * (*g));
                }
            }
            for (g, i) in broad
                .second
                .iter_mut()
                .flatten()
                .zip(inner.second.into_iter().flatten())
            {
                *g = intersect(*g, I::point(0.75) * i + I::point(0.25) * (*g));
            }
        }
    }

    // If L is not physical, use the actual chord U0 -> U. Write
    // U-U0=Dv, D=G+Cv. Apply the integral mean slope to C[v,v]
    // and expand only the slope multiplying Gv. The second term is
    // now (Gv)' W (Dv), so the linear predictor need not be physical.
    let n = v.len();
    let mut out = J::zero(n);
    out.value = center_y;
    let slopes = (!split).then(|| inputs.map(|i| i.slopes(v)));
    let mut columns = Vec::with_capacity(n);
    for i in 0..n {
        let g = inputs.map(|p| coefficient(&p.gradient, i));
        out.gradient[i] = dot(fixed.g, g);
        let d = if let Some(s) = &slopes {
            std::array::from_fn(|k| coefficient(&s[k], i))
        } else {
            g
        };
        let hd = broad.second.map(|row| dot(row, d));
        columns.push((g, hd));
    }
    let half = I::point(0.5);
    for (k, (i, j)) in pairs(n).enumerate() {
        let inherited = dot(broad.g, inputs.map(|p| coefficient(&p.curvature, k)));
        let forward = dot(columns[i].0, columns[j].1);
        let mixed = if i == j {
            forward
        } else {
            let reverse = dot(columns[j].0, columns[i].1);
            if split {
                intersect(forward, reverse)
            } else {
                half * (forward + reverse)
            }
        };
        out.curvature[k] = inherited + half * mixed;
    }
    (out.valid() && out.range(v).is_valid()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::super::{Op, Program, ScalarMap, Settings};
    use super::*;
    use crate::regions::affine::A as Affine;

    fn point([a, b, c, x, h]: Row) -> Coefficients {
        Coefficients { a, b, c, x, h }
    }

    fn covers(y: I, expected: f64) {
        assert!(
            y.is_valid() && y.lower() <= expected + 1e-13 && y.upper() >= expected - 1e-13,
            "{y:?} misses {expected}"
        );
    }

    #[test]
    fn fixed_time_gradient_and_hessian_agree_with_separated_time() {
        // Independent 90-digit Newton solve for
        // h=(y-x)/b+(c-a/b)/b ln((a+b y)/(a+b x)).
        // Central differences at 1e-20 in each variable, including h.
        let check = |w: [f64; N], g: &[f64], h: &[f64]| {
            let w = w.map(I::point);
            let washout = g.len() == 4;
            let (z, y) = point(w).solve().unwrap();
            let f = Flow::new(w, z, Some(y), washout).unwrap();
            let start = usize::from(washout);
            let mut k = 0;
            for i in start..N {
                covers(f.g[i], g[i - start]);
                for j in i..N {
                    let s = f.second[i][j];
                    covers(s, h[k]);
                    assert!(s.upper() - s.lower() < 1e-9);
                    k += 1;
                }
            }
        };
        check(
            [2.25, 1.75, 1.5, 0.75, 2.],
            &[
                0.5644275813339731,
                1.1970005364979477,
                -0.9252073209535536,
                1.0625409463808992,
                1.6823564984364239,
            ],
            &[
                -0.08111771833883245,
                -0.004213373651347537,
                -0.0380255287109561,
                -0.17998153580391288,
                0.18726965559087091,
                0.17173854951583245,
                -0.3108324059132129,
                0.24622177153090197,
                0.7440314537175612,
                0.3399911537691355,
                0.27344647852496234,
                -0.3147570749738869,
                -0.04152120913188523,
                0.012964822310137217,
                0.02052763532438393,
            ],
        );
        check(
            [0., -2., 1.5, 2., 1.25],
            &[
                0.4439518988900094,
                0.31400159183604764,
                0.6215326584460131,
                -0.7103230382240151,
            ],
            &[
                0.15383549887788214,
                -0.08204559940153713,
                0.215369698429035,
                0.10902472090739612,
                -0.19301669306051855,
                0.06271692039385177,
                0.13127295904245942,
                0.16833200813364615,
                -0.344591517486456,
                0.3938188771273783,
            ],
        );
    }

    #[test]
    fn source_that_only_vanishes_at_the_anchor_retains_its_curvature() {
        // a=p². The center state and gradient are zero. The p²
        // coefficient is 1-exp(-1/2), not zero.
        let mut a = J::zero(1);
        a.curvature[0] = I::ONE;
        let inputs = [
            a,
            J::constant(-I::ONE),
            J::constant(I::point(2.)),
            J::constant(I::ZERO),
            J::constant(I::ONE),
        ];
        let f = advance(
            &[I::symmetric(0.02)],
            inputs.each_ref(),
            I::point(0.5),
            I::ZERO,
        )
        .unwrap();
        assert!(f.curvature[0].lower() > 0.38);
        covers(f.curvature[0], 1. - (-0.5_f64).exp());
        for v in [-0.02, 0.01, 0.02] {
            let y = point([v * v, -1., 2., 0., 1.].map(I::point))
                .solve()
                .unwrap()
                .1;
            covers(f.range(&[I::point(v)]), y.midpoint());
        }
    }

    #[test]
    fn signed_rate_and_nonphysical_linear_predictor_keep_the_actual_chord() {
        // x=(1/64+p)^2 is nonnegative, whereas its linear predictor
        // crosses zero. A second axis changes b across zero so the
        // contractive washout shortcut is unavailable in one case.
        let mut x = J::zero(2);
        x.value = I::point(1. / 4096.);
        x.gradient[0] = I::point(1. / 32.);
        x.curvature[0] = I::ONE;
        let v = [I::symmetric(1. / 32.), I::symmetric(0.125)];
        assert!(x.range(&v).lower() < 0.);
        for b in [-1., 0., 1.] {
            let inputs = [
                J::constant(I::ZERO),
                J::parameter(b, 1, 2),
                J::constant(I::ONE),
                x.clone(),
                J::constant(I::ONE),
            ];
            let base = inputs.each_ref().map(|p| p.value);
            let (z, y) = point(base).solve().unwrap();
            let step = advance(&v, inputs.each_ref(), z, y).unwrap();
            for i in -2..=2 {
                for j in -2..=2 {
                    let p = i as f64 / 64.;
                    let q = j as f64 / 16.;
                    let actual = point([0., b + q, 1., (p + 1. / 64.).powi(2), 1.].map(I::point))
                        .solve()
                        .unwrap()
                        .1;
                    covers(step.range(&[I::point(p), I::point(q)]), actual.midpoint());
                }
            }
        }
    }

    #[test]
    fn sign_and_denominator_guards_reject_invalid_regions() {
        let base = [0., -1., 1., 0., 1.].map(I::point);
        let (z, y) = point(base).solve().unwrap();
        for j in [A, C, H] {
            let mut inputs = base.map(J::constant);
            inputs[j] = J::parameter(base[j].lower(), 0, 1);
            assert!(advance(&[I::symmetric(2.)], inputs.each_ref(), z, y).is_none());
        }
    }

    fn map() -> ScalarMap {
        use Op::*;
        // F=q*rate - m*(x/q)/(k+x/q). q appears in the input,
        // slope and denominator. No coefficient is declared separately.
        let rhs = Program {
            ops: vec![
                State(0),
                Constant(0.),
                Max(0, 1),
                Parameter(2),
                Div(2, 3),
                Parameter(0),
                Mul(5, 4),
                Parameter(1),
                Add(7, 4),
                Div(6, 8),
                Rate(0),
                Mul(10, 3),
                Sub(11, 9),
            ],
            results: vec![12],
        };
        ScalarMap::compile(&rhs).unwrap()
    }

    fn at(d: f64) -> Settings {
        Settings {
            scalar_duration: None,
            time: Affine::zero(),
            rates: vec![I::point(d)],
            covariates: vec![],
        }
    }

    fn repeated(center: [f64; 3], d: f64, n: usize) {
        let f = map();
        let delta = center.map(|x| x * 0.02);
        let v = delta.map(I::symmetric);
        let inputs = std::array::from_fn::<_, 3, _>(|i| J::parameter(center[i], i, 3));
        let mut x = J::zero(3);
        let mut samples = vec![];
        for i in 0..27 {
            let u =
                std::array::from_fn::<_, 3, _>(|k| delta[k] * ((i / [1, 3, 9][k]) % 3 - 1) as f64);
            let p = std::array::from_fn::<_, 3, _>(|k| center[k] + u[k]);
            samples.push((u.map(I::point), p, I::ZERO));
        }
        let mut plan = super::super::Plan::new(&f, &inputs, &v);
        for step in 0..2 * n {
            let (rate, h) = if step % 2 == 0 { (d, 1.) } else { (0., 11.) };
            let t = I::point(h);
            let fresh = f
                .advance(&at(rate), &inputs, &v, &J::constant(t), &x)
                .unwrap_or_else(|| panic!("rejected segment {step}, center={center:?}"));
            let cached = plan.advance(&at(rate), &J::constant(t), &x).unwrap();
            assert_eq!(cached, fresh, "reused scalar plan at segment {step}");
            x = cached;
            let mut reference = I::INVALID;
            for (shift, params, prev) in &mut samples {
                let [m, k, q] = *params;
                let c = k * q;
                let w = [rate * q * c, rate * q - m, c, 0., h].map(I::point);
                let r = Coefficients {
                    x: *prev,
                    ..point(w)
                }
                .solve()
                .unwrap()
                .1;
                *prev = r;
                let out = x.range(shift);
                assert!(
                    out.lower() <= r.upper() + 1e-9 && out.upper() >= r.lower() - 1e-9,
                    "center={center:?}, step={step}, params={params:?}, {out:?} vs {r:?}"
                );
                reference = if reference.is_valid() {
                    reference.hull(r)
                } else {
                    r
                };
            }
            if step >= 2 * n - 2 {
                let yr = x.range(&v);
                let width = |r: I| r.upper() - r.lower();
                assert!(
                    yr.is_valid() && width(yr) < 2.1 * width(reference) + 1e-9,
                    "{center:?} step {step}: {yr:?} vs {reference:?}"
                );
            }
        }
    }

    #[test]
    fn cache_tracks_changes_and_rejects_nonstationary_covariates() {
        use Op::*;
        let f = ScalarMap::compile(&Program {
            ops: vec![
                State(0),
                Covariate(0),
                Mul(0, 1),
                Parameter(0),
                Add(0, 3),
                Div(2, 4),
                Rate(0),
                Sub(6, 5),
            ],
            results: vec![7],
        })
        .unwrap();
        let v = [I::symmetric(0.01)];
        let inputs = [J::parameter(1., 0, 1)];
        let mut plan = super::super::Plan::new(&f, &inputs, &v);
        let x = J::constant(I::ONE);
        let dt = J::constant(I::point(0.5));
        let mut previous = None;
        for i in (0..12).chain([0, 8, 7, 3, 6, 9, 10, 5]) {
            let mut cfg = at((i % 2) as f64);
            cfg.covariates
                .push((I::point(0.5 + 0.125 * ((i / 2) as f64)), I::ZERO));
            let out = plan.advance(&cfg, &dt, &x).unwrap();
            assert_eq!(out, f.advance(&cfg, &inputs, &v, &dt, &x).unwrap());
            assert_ne!(previous, Some(out.value));
            previous = Some(out.value);
            cfg.covariates[0].1 = I::point(0.1);
            assert!(plan.advance(&cfg, &dt, &x).is_none());
        }
        assert_eq!(plan.fields.len(), 8);
    }

    #[test]
    fn normalized_repeated_trajectory_covers_physical_likelihoods() {
        use crate::regions::{Integration, OdeScale, RegionalModel};
        use crate::{
            AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
            SubjectBuilderExt,
        };
        let source = r#"
name = repeated
kind = ode
params = m,k,q
states = a
outputs = cp
dx(a) = infusion(iv) - m * (a/q) / (k + a/q)
out(cp) = a/q
"#;
        let errors = Errors::new()
            .add(
                "cp",
                Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )
            .unwrap();
        let mut patient = Subject::builder("s");
        for i in 0..12 {
            patient = patient.infusion(12. * (i as f64), 300., "iv", 1.);
        }
        let patient = patient.observation(144., 1., "cp").build();
        let model = RegionalModel::new(
            source,
            &Data::new(vec![patient]),
            &errors,
            Integration {
                max_attempts: 24,
                ..Default::default()
            },
        )
        .unwrap();
        let bounds = [(39.2, 40.8), (39.2, 40.8), (0.784, 0.816)];
        let scale = OdeScale {
            pivot: 2,
            paired: Some(1),
            ratio: false,
        };
        let patch = model
            .ode_scaled_patch(scale, &bounds, &[40., 40., 0.8])
            .unwrap();
        assert_eq!(patch.attempts(), 24);
        for m in [39.2, 40., 40.8] {
            for h in [39.2, 40., 40.8] {
                for s in [0.784, 0.8, 0.816] {
                    let v = patch.price_scores(&[(m, m), (h, h), (s, s)]).unwrap().0[0].bound;
                    let actual = model.ode_values(&[m, h * s, 1. / s]).unwrap().0[0];
                    assert!(
                        v.lower() <= actual.upper() + 1e-10 && v.upper() >= actual.lower() - 1e-10,
                        "parameters {m},{h},{s}: {v:?} vs {actual:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn shared_parameters_and_repeated_stiff_segments_stay_on_scalar_path() {
        repeated([45., 32., 1.25], 300., 16);
        repeated([150., 0.5, 1.25], 300., 16);
        repeated([32., 300., 1.25], 300., 16);
        repeated([40., 40., 1.25], 32., 16);
    }
}
