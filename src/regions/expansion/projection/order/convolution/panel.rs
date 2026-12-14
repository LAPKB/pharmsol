//! Panelwise enclosures of the normalized deficiency D=1-X/B.
//! D_v=c D_u+(1-c)Q, c=exp(-k Δ). Q is the inhibition averaged
//! against the normalized exponential kernel on the panel. This one
//! random-time average enters every later visit with the same value.
use super::{
    grid::{Knot, Profile},
    I,
};

pub(super) struct Panel {
    pub decay: I,
    pub dk: I,
    pub intercept: I,
    pub slope: I,
    pub mean_time: I,
    pub bend: I,
    pub end: I,
    pointwise: I,
    forcing: I,
    difference: I,
    // These approximate centers and derivatives only choose a witness.
    pub guide: [f64; 4],
}

fn unit(v: I) -> Option<I> {
    if !v.is_valid() {
        return None;
    }
    let v = I::new(v.lower().max(0.), v.upper().min(1.));
    v.is_valid().then_some(v)
}

fn logistic(x: f64) -> Option<I> {
    let e = I::point(-x.abs()).fast_exp();
    let den = I::ONE + e;
    unit(if x < 0. { e / den } else { den.reciprocal() })
}

// Integral mean of fractional time s=(t-u)/Δ with density proportional
// to exp(x s), x=kΔ. Its derivative is the variance, so use endpoints.
fn mean(x: I) -> I {
    let eval = |v: f64| {
        let e = I::point(-v).fast_exp();
        I::ONE - I::point(v).reciprocal() + e / (I::ONE - e)
    };
    let a = eval(x.lower());
    let b = eval(x.upper());
    if a.is_valid() && b.is_valid() && a.lower() <= b.upper() {
        let v = I::new(a.lower().max(0.5), b.upper().min(1.));
        if v.is_valid() {
            return v;
        }
    }
    I::new(0.5, 1.)
}

struct Forcing {
    range: I,
    pointwise: I,
    slope: I,
    intercept: I,
    center: f64,
    log_flow: f64,
}
pub(super) fn average(left: I, right: I, dt: I, bend: I, rate: I) -> Option<I> {
    let theta = mean(rate * dt);
    Some(Forcing::enclose(left, right, theta, bend, I::ZERO, I::ONE)?.range)
}
impl Forcing {
    fn first() -> Self {
        let range = I::new(0., 1.);
        Self {
            range,
            pointwise: range,
            slope: I::ZERO,
            intercept: range,
            center: 0.5,
            log_flow: 0.,
        }
    }
    fn enclose(left: I, right: I, theta: I, bend: I, z: I, h: I) -> Option<Self> {
        let range = z + h * (left.hull(right) + bend);
        let chord = |v: f64| (I::ONE - I::point(v)) * left + I::point(v) * right;
        let avg = chord(theta.lower()).hull(chord(theta.upper())) + bend;
        let y = z + h * avg;
        if !range.is_valid() || !y.is_valid() {
            return None;
        }
        let lo = logistic(range.lower())?;
        let hi = logistic(range.upper())?;
        let m = y.midpoint().clamp(range.lower(), range.upper());
        let q = logistic(m)?;
        let slope = q * (I::ONE - q);
        // For a=σ'(m) the stationary points of σ(y)-a y are exactly
        // ±m. Extremize on the full pointwise range before averaging.
        let mut intercept =
            (lo - slope * I::point(range.lower())).hull(hi - slope * I::point(range.upper()));
        for (x, r) in [(m, q), (-m, I::ONE - q)] {
            if range.contains(x) {
                intercept = intercept.hull(r - slope * I::point(x));
            }
        }
        let affine = intercept + slope * y;
        let both = I::new(
            lo.lower().max(affine.lower()),
            hi.upper().min(affine.upper()),
        );
        if !affine.is_valid() || !both.is_valid() {
            return None;
        }
        Some(Self {
            range: both,
            pointwise: lo.hull(hi),
            slope,
            intercept,
            center: q.midpoint(),
            log_flow: avg.midpoint(),
        })
    }
}

impl Panel {
    pub fn new(
        knot: &Knot,
        profile: &Profile,
        i: usize,
        range: [I; 3],
        previous: Option<&Self>,
    ) -> Option<Self> {
        let [z, h, k] = range;
        let x = k * knot.dt;
        let c = unit((-x).fast_exp())?;
        let c0 = unit((-I::point(k.midpoint()) * knot.dt).fast_exp())?;
        let theta = mean(x);
        let q = if i == 0 {
            Forcing::first()
        } else {
            Forcing::enclose(
                profile.value[i],
                profile.value[i + 1],
                theta,
                knot.bend,
                z,
                h,
            )?
        };
        let prev = previous.map_or(I::ZERO, |p| p.end);
        let guide = previous.map_or([0.; 4], |p| p.guide);
        // D_i-Q_{i+1}=(D_i-Q_i)+(Q_i-Q_{i+1}). Bound the
        // difference of adjacent means before introducing uncertain
        // levels. For any two panel times the common logit cancels.
        // The derivative factor lies in the same interval for every
        // time pair. On integrating, nonnegative chord weights become
        // their exact kernel means even when correlated with that factor.
        let mut diff = prev - q.range;
        if let Some(p) = previous {
            let mut dq = p.forcing - q.range;
            if i >= 2 {
                let values = p.pointwise.hull(q.pointwise);
                let derivative = I::point(0.25) - (values - I::point(0.5)).square();
                let a = -(I::ONE - p.mean_time) * profile.change[i];
                let b = -theta * profile.change[i + 1];
                let d = h * (derivative * a + derivative * b + derivative * (p.bend - knot.bend));
                dq = intersection(dq, d)?;
            }
            diff = intersection(diff, p.difference + dq)?;
        }
        let combine = |v: f64| I::point(v) * prev + (I::ONE - I::point(v)) * q.range;
        let difference = c * diff;
        let end = intersection(
            unit(combine(c.lower()).hull(combine(c.upper())))?,
            q.range + difference,
        )?;
        // c-c0=(k-k0) γ, γ in -Δ c by the mean value theorem.
        // Keep the common k-k0 outside the signed sum over all panels.
        let dk = -knot.dt * difference;
        let d = c0.midpoint();
        let g = (1. - d) * q.slope.midpoint();
        let next = [
            d * guide[0] + (1. - d) * q.center,
            d * guide[1] + g,
            d * guide[2] + g * q.log_flow,
            d * guide[3] - knot.dt.midpoint() * d * (guide[0] - q.center),
        ];
        Some(Self {
            decay: c0,
            dk,
            intercept: q.intercept,
            slope: q.slope,
            mean_time: theta,
            bend: knot.bend,
            end,
            pointwise: q.pointwise,
            forcing: q.range,
            difference,
            guide: next,
        })
    }
}
fn intersection(a: I, b: I) -> Option<I> {
    if !a.is_valid() || !b.is_valid() {
        return None;
    }
    let c = I::new(a.lower().max(b.lower()), a.upper().min(b.upper()));
    c.is_valid().then_some(c)
}
