//! Direct, dependency-preserving scalar comparison, independent of the
//! chosen Taylor anchor. On the nonnegative axis write
//!
//! `F(x) = (r c + b x)/(c + x)` with `r = F(0)`, `c > 0` and `r >= 0`.
//!
//! The flow is increasing in initial value, r and b. After fixing those
//! three coordinates, the sign of F_c = x(r-b)/(c+x)^2 selects c. The
//! sign of F(x_initial) then selects time, since a scalar autonomous
//! trajectory cannot cross an equilibrium. None of these comparisons
//! requires F to be increasing in x itself.
use super::{intersect, logarithm, Coefficients, Op, Program, ScalarMap, Settings, I};

// Reusing the image of the same interval under one deterministic unary
// function is exact. This does not infer a dependency between two inputs.
// The cache lives for one box, including both field representations.
#[derive(Default)]
struct Images {
    slots: [Option<(I, I)>; 4],
    hand: usize,
}

impl Images {
    fn image(&mut self, x: I, op: fn(I) -> I) -> I {
        for &(arg, value) in self.slots.iter().flatten() {
            if arg == x {
                return value;
            }
        }
        let value = op(x);
        self.slots[self.hand] = Some((x, value));
        self.hand = (self.hand + 1) % self.slots.len();
        value
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    log: Images,
    exp: Images,
    values: Vec<I>,
    ratios: Vec<I>,
    quick: bool,
}

impl Scratch {
    // Keep the original directed functions at singleton cells.
    pub(super) fn for_box(params: &[I]) -> Self {
        Self {
            quick: params.iter().any(|p| p.lower() != p.upper()),
            ..Self::default()
        }
    }

    pub(super) fn value(
        &mut self,
        p: &Program,
        at: &Settings,
        params: &[I],
        state: I,
        index: usize,
    ) -> Option<I> {
        evaluate(p, at, params, Some(state), self)?;
        self.values.get(*p.results.get(index)?).copied()
    }
}

// Check every live operation before simplifying any ratio. Static
// expressions may additionally read the event time and current state.
fn evaluate(
    p: &Program,
    at: &Settings,
    params: &[I],
    state: Option<I>,
    scratch: &mut Scratch,
) -> Option<()> {
    let values = &mut scratch.values;
    values.clear();
    values.reserve(p.ops.len());
    for &op in &p.ops {
        let v = match op {
            Op::State(0) => state?,
            Op::Time if state.is_some() => at.time.range(),
            Op::Constant(x) => I::point(x),
            Op::Parameter(i) => *params.get(i)?,
            Op::Rate(i) => *at.rates.get(i)?,
            Op::Covariate(i) => {
                let &(a, b) = at.covariates.get(i)?;
                if b == I::ZERO {
                    a
                } else {
                    a + b * at.time.range()
                }
            }
            Op::Add(i, j) => values[i] + values[j],
            Op::Sub(i, j) => values[i] - values[j],
            Op::Mul(i, j) => values[i] * values[j],
            Op::Div(i, j) => values[i] / values[j],
            Op::Square(i) => values[i].square(),
            Op::Min(i, j) => I::new(
                values[i].lower().min(values[j].lower()),
                values[i].upper().min(values[j].upper()),
            ),
            Op::Max(i, j) => I::new(
                values[i].lower().max(values[j].lower()),
                values[i].upper().max(values[j].upper()),
            ),
            Op::Ln(i) | Op::PowLog(i, _) => scratch.log.image(
                values[i],
                if scratch.quick {
                    logarithm::enclose
                } else {
                    I::ln
                },
            ),
            Op::Exp(i) => scratch
                .exp
                .image(values[i], if scratch.quick { I::fast_exp } else { I::exp }),
            Op::Sin(i, _) => values[i].sin(),
            Op::Cos(i, _) => values[i].cos(),
            Op::Sqrt(i) => values[i].sqrt(),
            _ => return None,
        };
        if !v.is_valid() {
            return None;
        }
        values.push(v);
    }
    Some(())
}

// The compiler can emit x/V twice instead of sharing the expression.
// Equality here is structural, down to constant values and input IDs.
// Stop on deep or heavily shared subtrees, losing only a refinement.
fn same_node(p: &Program, i: usize, j: usize, fuel: &mut usize) -> bool {
    use Op::*;
    if i == j {
        return true;
    }
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    match (p.ops[i], p.ops[j]) {
        (Constant(a), Constant(b)) => a == b,
        (Parameter(a), Parameter(b)) | (Rate(a), Rate(b)) | (Covariate(a), Covariate(b)) => a == b,
        (Add(a, b), Add(c, d))
        | (Sub(a, b), Sub(c, d))
        | (Mul(a, b), Mul(c, d))
        | (Div(a, b), Div(c, d))
        | (Min(a, b), Min(c, d))
        | (Max(a, b), Max(c, d))
        | (PowLog(a, b), PowLog(c, d)) => same_node(p, a, c, fuel) && same_node(p, b, d, fuel),
        (Square(a), Square(b))
        | (Exp(a), Exp(b))
        | (Ln(a), Ln(b))
        | (Sqrt(a), Sqrt(b))
        | (Sin(a, _), Sin(b, _))
        | (Cos(a, _), Cos(b, _)) => same_node(p, a, b, fuel),
        _ => false,
    }
}

// A shared scale often occurs in both slopes of the linear fraction.
// Propagate numerator/D with the *same* D, e.g. (a D - m D)/D = a-m.
// Numeric interval equality only serves as a cheap prefilter.
fn relative(p: &Program, values: &[I], numerator: usize, d: usize, q: &mut Vec<I>) -> Option<I> {
    if values[d].lower() == values[d].upper() {
        return None;
    }
    let reciprocal = values[d].reciprocal();
    if !reciprocal.is_valid() {
        return None;
    }
    q.clear();
    q.reserve(numerator + 1);
    let mut fuel = 128;
    for (j, &op) in p.ops[..=numerator].iter().enumerate() {
        let mut r = values[j] * reciprocal;
        if values[j] == values[d] && same_node(p, j, d, &mut fuel) {
            r = I::ONE;
        } else {
            let mut refine = |t: I| {
                if r.is_valid() && t.is_valid() {
                    r = intersect(r, t);
                }
            };
            match op {
                Op::Add(a, b) => refine(q[a] + q[b]),
                Op::Sub(a, b) => refine(q[a] - q[b]),
                Op::Mul(a, b) => {
                    refine(q[a] * values[b]);
                    refine(values[a] * q[b]);
                }
                Op::Div(a, b) => refine(q[a] / values[b]),
                _ => {}
            }
        }
        // A failed ancillary refinement cannot restrict another node.
        // The normalized coefficients themselves are checked separately.
        q.push(r);
    }
    q[numerator].is_valid().then_some(q[numerator])
}

#[derive(Clone, Copy)]
pub(super) struct Field {
    r: I,
    b: I,
    c: I,
    quick: bool,
}

#[derive(Clone, Copy)]
struct Range {
    initial: I,
    r: I,
    b: I,
    c: I,
    duration: I,
    quick: bool,
}

impl ScalarMap {
    #[cfg(test)]
    pub(in crate::regions) fn compare(
        &self,
        rhs: &Program,
        at: &Settings,
        params: &[I],
        duration: I,
        initial: I,
    ) -> Option<I> {
        self.field(rhs, at, params, &mut Scratch::for_box(params))?
            .advance(duration, initial)
    }

    pub(super) fn field(
        &self,
        rhs: &Program,
        at: &Settings,
        params: &[I],
        scratch: &mut Scratch,
    ) -> Option<Field> {
        if at.covariates.iter().any(|&(_, s)| s != I::ZERO) {
            return None;
        }
        let mut r = scratch.value(rhs, at, params, I::ZERO, 0)?;
        let p = &self.program;
        evaluate(p, at, params, None, scratch)?;
        let values = &scratch.values;
        let &[a_id, b_id, c_id, d] = p.results.as_slice() else {
            return None;
        };
        let (a, mut b, c) = (values[a_id], values[b_id], values[c_id]);
        if values[d].lower() <= 0. || c.lower() <= 0. {
            return None;
        }
        let ratio = a / c;
        if ratio.is_valid() {
            r = intersect(r, ratio);
        }
        // A/D divided by C/D is A/C. Shared factors in A and C
        // survive in the raw expression at the origin as well.
        if let (Op::Div(j, k), Op::Div(l, m)) = (p.ops[a_id], p.ops[c_id]) {
            if k == d && m == d && r.lower() != r.upper() {
                if let Some(tight) = relative(p, values, j, l, &mut scratch.ratios) {
                    r = intersect(r, tight);
                }
            }
        }
        if !r.is_valid() || r.lower() < 0. {
            return None;
        }
        if let Op::Div(j, k) = p.ops[b_id] {
            if k == d {
                if let Some(tight) = relative(p, values, j, d, &mut scratch.ratios) {
                    b = intersect(b, tight);
                }
            }
        }
        if !b.is_valid() {
            return None;
        }
        Some(Field {
            r,
            b,
            c,
            quick: scratch.quick,
        })
    }
}

impl Field {
    pub(super) fn advance(self, duration: I, initial: I) -> Option<I> {
        if !duration.is_valid()
            || duration.lower() < 0.
            || !initial.is_valid()
            || initial.lower() < 0.
        {
            return None;
        }
        let Self { r, b, c, quick } = self;
        let enclosure = Range {
            initial,
            r,
            b,
            c,
            duration,
            quick,
        };
        let lower = enclosure.endpoint(false)?.lower();
        let upper = enclosure.endpoint(true)?.upper();
        let out = I::new(lower, upper);
        out.is_valid().then_some(out)
    }
}

impl Range {
    fn endpoint(self, upper: bool) -> Option<I> {
        let select = if upper { I::upper } else { I::lower };
        let (x, r, b) = (select(self.initial), select(self.r), select(self.b));
        let c = if upper == (r >= b) {
            self.c.upper()
        } else {
            self.c.lower()
        };
        let at = |h| corner(x, r, b, c, h, self.quick);
        let (t0, t1) = (self.duration.lower(), self.duration.upper());
        if t0 == t1 {
            return at(t0);
        }
        if b >= 0. || r == 0. {
            return at(if upper == (b >= 0.) { t1 } else { t0 });
        }
        let direction = I::point(r) * I::point(c) + I::point(b) * I::point(x);
        if !direction.is_valid() {
            return None;
        }
        if direction.lower() >= 0. {
            at(if upper { t1 } else { t0 })
        } else if direction.upper() <= 0. {
            at(if upper { t0 } else { t1 })
        } else {
            Some(at(t0)?.hull(at(t1)?))
        }
    }
}

fn corner(x: f64, r: f64, b: f64, c: f64, h: f64, quick: bool) -> Option<I> {
    if h == 0. || (x == 0. && r == 0.) {
        return Some(I::point(x));
    }
    if quick && r == 0. && b < 0. {
        if let Some(y) = washout(x, b, c, h) {
            return Some(y);
        }
    }
    if quick && b > 0. && r != b && r <= 8. * b {
        if let Some(y) = rising(x, r, b, c, h) {
            return Some(y);
        }
    }
    let speed = I::new(r.min(b), r.max(b));
    let (x, r, b, c, h) = (
        I::point(x),
        I::point(r),
        I::point(b),
        I::point(c),
        I::point(h),
    );
    let a = r * c;
    if !a.is_valid() {
        return None;
    }
    let a = I::new(a.lower().max(0.), a.upper());
    let f = Coefficients { a, b, c, x, h };
    if !f.valid() {
        return None;
    }
    let mut physical = x + h * speed;
    if !physical.is_valid() {
        return None;
    }
    physical = I::new(physical.lower().max(0.), physical.upper());
    if b.upper() < 0. {
        let eq = a / (-b);
        if eq.is_valid() {
            physical = intersect(physical, x.hull(eq));
        }
    }
    if !physical.is_valid() {
        return None;
    }
    if r == b {
        return Some(physical);
    }
    // In the artificial clock z, dx/dz = a+b x and dt/dz = c+x.
    // The guess is untrusted. Integrate exactly to that z, then use
    // x(h)=x(z)+(h-t(z)) F(x*) for some intermediate nonnegative x*.
    // The signed speed bound is valid for both directions of correction.
    let z = I::point(f.guess());
    if !z.is_valid() || z.lower() < 0. {
        return Some(physical);
    }
    let u = b * z;
    let (e, first, second) = if u.is_valid() && u.magnitude() <= 0.5 {
        // phi_1 = 1+u phi_2 and exp(u) = 1+u phi_1 are stable here.
        // One validated Taylor sum supplies all three quantities.
        let second = if quick {
            small_phi2(u)
        } else {
            super::phi(u, 2, 0)
        };
        let first = I::ONE + u * second;
        (I::ONE + u * first, first, second)
    } else {
        let e = u.fast_exp();
        let first = (e - I::ONE) / u;
        (e, first, (first - I::ONE) / u)
    };
    let y = x * e + a * z * first;
    let time = z * (c + x * first + a * z * second);
    let corrected = y + (h - time) * speed;
    if corrected.is_valid() {
        physical = intersect(physical, corrected);
    }
    physical.is_valid().then_some(physical)
}

// b>0. With q=r/b and u=b z define
//   Y=x+(x+qc) expm1(u),    W=x+bh+(q-1)cu.
// Then W-Y=b(h-t(z)). The mean value theorem gives
//   x(h)=W+(W-Y)(q-1)c/(c+xi)
// for some nonnegative xi between the states. In particular it is
// between W and Y if q<=1. For q>1 using just their hull is wrong.
// Large q amplifies roundoff and is handled by the regular clock.
fn rising(x: f64, r: f64, b: f64, c: f64, h: f64) -> Option<I> {
    let q = r / b;
    let scale = x + q * c;
    let target = b * h;
    // d(Y-W)/du=Y+c. Use the maximum speed to seed Newton.
    // The trial itself is never trusted.
    let mut trial = (r.max(b) * h / scale).ln_1p();
    for _ in 0..8 {
        let delta = scale * trial.exp_m1();
        let residual = (delta - (q - 1.) * c * trial) - target;
        if residual.abs() <= 4. * f64::EPSILON * target {
            break;
        }
        let next = trial - residual / (x + c + delta);
        if next == trial {
            break;
        }
        trial = next;
    }
    if !(0.0..=700.0).contains(&trial) {
        return None;
    }
    let (u, x, c) = (I::point(trial), I::point(x), I::point(c));
    let ratio = I::point(r) / I::point(b);
    let em1 = if trial <= 0.5 {
        u * (I::ONE + u * small_phi2(u))
    } else {
        u.fast_exp() - I::ONE
    };
    let y = x + (x + ratio * c) * em1;
    let w = x + I::point(b) * I::point(h) + (ratio - I::ONE) * c * u;
    let result = if r <= b {
        w.hull(y)
    } else {
        w + (w - y) * (ratio - I::ONE).hull(I::ZERO)
    };
    let physical = x + I::new(r.min(b), r.max(b)) * I::point(h);
    if !physical.is_valid() {
        return None;
    }
    let out = intersect(
        I::new(physical.lower().max(x.lower()), physical.upper()),
        result,
    );
    (out.is_valid() && out.upper() - out.lower() <= 1e-13 * out.upper()).then_some(out)
}

// If r=0 and b<0 the endpoint is the unique intersection of
//   Y=x exp(u)  and  Y=x+b h-c u,   u=b z<=0.
// The first curve increases and the second decreases, so their two
// ordinate values at ANY trial bracket Y. This bypasses both phi
// functions and their time residual. Newton supplies only a trial.
fn washout(x: f64, b: f64, c: f64, h: f64) -> Option<I> {
    let s = I::point(x) + I::point(b) * I::point(h);
    if !s.is_valid() {
        return None;
    }
    if s.upper() < -32. * c {
        // Y>=0 implies u<=s/c. Clip that UPPER bound from below for
        // the fast directed exponential, also covering division overflow.
        let cap = (s.upper() / c).next_up().max(-700.);
        let upper = I::point(x) * I::point(cap).fast_exp();
        return upper.is_valid().then(|| I::new(0., upper.upper()));
    }
    let target = s.midpoint();
    let mut u = (target / c).min((b * h) / (x + c));
    for _ in 0..10 {
        let y = x * u.exp();
        let residual = (y + c * u) - target;
        if residual.abs() <= 4. * f64::EPSILON * x {
            break;
        }
        let next = u - residual / (y + c);
        if next == u {
            break;
        }
        u = next;
    }
    if !u.is_finite() || u > 0. {
        return None;
    }
    let u = I::point(u);
    let y_exp = I::point(x) * u.fast_exp();
    let y_line = s - I::point(c) * u;
    let out = intersect(I::new(s.lower().max(0.), x), y_exp.hull(y_line));
    // Reject a poor trial and fall back to the full clock inversion.
    (out.is_valid() && out.upper() - out.lower() <= 1e-13 * x).then_some(out)
}

fn small_phi2(u: I) -> I {
    super::kernel::moment(u, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::affine::A;

    #[test]
    fn small_phi2_covers_taylor_reference() {
        let check = |t: f64| {
            let v = I::point(t);
            let fast = small_phi2(v);
            let reference = super::super::phi(v, 2, 0);
            assert!(
                fast.lower() <= reference.upper() && reference.lower() <= fast.upper(),
                "t={t:?} fast={fast:?} reference={reference:?}"
            );
            assert!(fast.upper() - fast.lower() <= 2.1e-15);
        };
        for k in -2048..=2048 {
            check(k as f64 / 4096.);
        }
        for t in [
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            0.5_f64.next_down(),
            f64::EPSILON,
        ] {
            check(t);
            check(-t);
        }
        assert_eq!(small_phi2(I::ZERO), I::point(0.5));
    }

    #[test]
    fn washout_brackets_the_full_clock_even_in_stiff_and_near_critical_cases() {
        for x in [1e-9, 1., 40., 1e12] {
            for c in [1e-6, 1., 1e6] {
                for ratio in [1e-10, 0.5, 0.999999, 1., 1.000001, 2., 35., 1000.] {
                    let b = -ratio * x;
                    let reference = corner(x, 0., b, c, 1., false).unwrap();
                    let y = corner(x, 0., b, c, 1., true).unwrap();
                    assert!(
                        intersect(reference, y).is_valid(),
                        "x={x:?} c={c:?} b={b:?} reference={reference:?} fast={y:?}"
                    );
                    assert!(y.lower() >= 0. && y.upper() <= x);
                }
            }
        }
        // Even when the ratio overflows, the clipped exponential is
        // still an upper bound on the positive (not exactly zero) state.
        let y = washout(1., -1e300, 1e-200, 1.).unwrap();
        assert!(y.lower() == 0. && y.upper() > 0. && y.upper() < 1e-300);
    }

    #[test]
    fn rising_clock_corrects_for_both_sides_of_unit_ratio() {
        let mut shortcuts = 0;
        for x in [0., 1e-6, 1., 1e7] {
            for b in [1e-6, 10., 1e6] {
                for q in [0., 0.125, 0.99999, 1.00001, 2., 8.] {
                    if x == 0. && q == 0. {
                        continue;
                    }
                    for c in [0.1, 1., 1e5] {
                        let r = q * b;
                        let reference = corner(x, r, b, c, 1., false).unwrap();
                        let Some(y) = rising(x, r, b, c, 1.) else {
                            continue;
                        };
                        shortcuts += 1;
                        assert!(
                            intersect(reference, y).is_valid(),
                            "x={x:?} c={c:?} b={b:?} r={r:?} reference={reference:?} fast={y:?}"
                        );
                        assert!(y.lower() >= x);
                    }
                }
            }
        }
        assert!(shortcuts > 175, "only {shortcuts} shortcut cases");
    }

    fn at(rate: f64) -> Settings {
        Settings {
            scalar_duration: None,
            time: A::zero(),
            rates: vec![I::point(rate)],
            covariates: vec![],
        }
    }

    fn scaled() -> Program {
        // q - m * y / (K + y), y = max(x,0)/V.
        use Op::*;
        Program {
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
                Sub(10, 9),
            ],
            results: vec![11],
        }
    }

    fn normalized() -> Program {
        // (r c + b x)/(c + x).
        use Op::*;
        Program {
            ops: vec![
                State(0),
                Parameter(0),
                Parameter(1),
                Parameter(2),
                Mul(1, 3),
                Mul(2, 0),
                Add(4, 5),
                Add(3, 0),
                Div(6, 7),
            ],
            results: vec![8],
        }
    }

    fn close(y: I, lo: f64, hi: f64) {
        assert!(y.contains(lo) && y.contains(hi), "{y:?} misses [{lo},{hi}]");
        assert!(
            lo - y.lower() <= 1e-10 && y.upper() - hi <= 1e-10,
            "{y:?} wider than [{lo},{hi}]"
        );
    }

    #[test]
    fn common_scale_cancels_even_at_zero_net_slope() {
        let rhs = scaled();
        let map = ScalarMap::compile(&rhs).unwrap();
        // When q=m=2, x(t) = sqrt((x0+c)^2+4 c t)-c, c=K V.
        // Comparison gives the exact range even though V spans two decades.
        let exact = |x: f64, c: f64, h: f64| {
            let d = 4. * c * h;
            x + d / (((x + c).powi(2) + d).sqrt() + x + c)
        };
        let duration = I::new(0.25, 2.);
        let initial = I::new(0., 3.);
        for slope in [I::point(2.), I::new(2_f64.next_down(), 2_f64.next_up())] {
            let params = [slope, I::ONE, I::new(1., 100.)];
            let y = map
                .compare(&rhs, &at(2.), &params, duration, initial)
                .unwrap();
            close(y, exact(0., 1., 0.25), exact(3., 100., 2.));
        }
    }

    #[test]
    fn repeated_divisions_share_the_scale_without_a_shared_node() {
        // As in scaled(), but y=max(x,0)/V is written twice in the field.
        use Op::*;
        let rhs = Program {
            ops: vec![
                State(0),
                Constant(0.),
                Max(0, 1),
                Parameter(2),
                Div(2, 3),
                Parameter(0),
                Mul(5, 4),
                Parameter(2),
                Div(2, 7),
                Parameter(1),
                Add(9, 8),
                Div(6, 10),
                Rate(0),
                Sub(12, 11),
            ],
            results: vec![13],
        };
        let map = ScalarMap::compile(&rhs).unwrap();
        let y = map
            .compare(
                &rhs,
                &at(2.),
                &[I::point(2.), I::ONE, I::new(1., 1000.)],
                I::ONE,
                I::ONE,
            )
            .unwrap();
        let exact = |c: f64| 1. + 4. * c / (((1. + c).powi(2) + 4. * c).sqrt() + 1. + c);
        close(y, exact(1.), exact(1000.));
    }

    #[test]
    fn monotonicity_in_c_and_duration_can_each_reverse() {
        // Independent 65-digit bisection of the separated integral
        // h=(y-x)/b+(c-a/b)/b ln((a+b y)/(a+b x)), a=r c.
        let rhs = normalized();
        let map = ScalarMap::compile(&rhs).unwrap();
        let h = I::new(0.25, 2.);
        // b>r throughout, so the low trajectory uses the largest c.
        let p = [I::new(0.25, 0.5), I::new(0.75, 2.), I::new(0.5, 4.)];
        let y = map.compare(&rhs, &at(0.), &p, h, I::new(0.25, 1.)).unwrap();
        close(y, 0.3208179914221069, 4.472131446939208);
        // Both extreme trajectories decrease. The low one uses the longest h.
        let p = [I::ONE, I::new(-5., -3.), I::new(0.5, 2.)];
        let y = map.compare(&rhs, &at(0.), &p, h, I::new(3., 4.)).unwrap();
        close(y, 0.10002104899635644, 3.5952294158374727);
    }

    #[test]
    fn equal_numeric_ranges_do_not_imply_equal_factors() {
        let mut rhs = normalized();
        // Replace r*c by r*s, s and c independent over the same interval.
        rhs.ops.insert(4, Op::Parameter(3));
        rhs.ops[5] = Op::Mul(1, 4);
        rhs.ops[7] = Op::Add(5, 6);
        rhs.ops[9] = Op::Div(7, 8);
        rhs.results[0] = 9;
        let map = ScalarMap::compile(&rhs).unwrap();
        let c = I::new(1., 2.);
        // With r=1, b=2, s=2 and c=1 the flow is exactly x(t)=x0+2t.
        let y = map
            .compare(&rhs, &at(0.), &[I::ONE, I::point(2.), c, c], I::ONE, I::ONE)
            .unwrap();
        assert!(y.contains(3.), "{y:?}");
    }

    #[test]
    fn stiff_washout_equilibrium_and_repeated_additions() {
        let rhs = normalized();
        let map = ScalarMap::compile(&rhs).unwrap();
        let p = [I::ZERO, I::new(-200., -180.), I::new(1., 1.5)];
        let h = I::new(50., 100.);
        assert_eq!(map.compare(&rhs, &at(0.), &p, h, I::ZERO), Some(I::ZERO));
        let mut y = I::ZERO;
        for _ in 0..50 {
            y = map.compare(&rhs, &at(0.), &p, h, y + I::point(2.)).unwrap();
            assert!(y.lower() >= 0. && y.upper() < 1e-8, "{y:?}");
        }
        let p = [I::ONE, I::point(-2.), I::point(4.)];
        close(
            map.compare(&rhs, &at(0.), &p, h, I::point(2.)).unwrap(),
            2.,
            2.,
        );
        let initial = I::new(1., 3.);
        assert_eq!(
            map.compare(&rhs, &at(0.), &p, I::ZERO, initial),
            Some(initial)
        );
    }

    #[test]
    fn rejects_singular_original_denominators_and_unproved_domains() {
        let rhs = scaled();
        let map = ScalarMap::compile(&rhs).unwrap();
        let p = [I::ONE; 3];
        let bad = I::new(-1., 1.);
        for params in [
            [I::ONE, I::ONE, bad],
            [I::ONE, bad, I::ONE],
            [I::ONE, I::ZERO, I::ONE],
        ] {
            assert!(map
                .compare(&rhs, &at(0.), &params, I::ONE, I::ONE)
                .is_none());
        }
        assert!(map.compare(&rhs, &at(-1.), &p, I::ONE, I::ONE).is_none());
        assert!(map.compare(&rhs, &at(0.), &p, I::ONE, bad).is_none());
        assert!(map.compare(&rhs, &at(0.), &p, bad, I::ONE).is_none());
        let mut varying = at(0.);
        varying.covariates.push((I::ONE, I::ONE));
        assert!(map.compare(&rhs, &varying, &p, I::ONE, I::ONE).is_none());
    }
}
