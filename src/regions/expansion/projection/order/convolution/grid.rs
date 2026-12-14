//! A pulse with m linear transfers gives E(t)=G t^m J_m(-t λ).
//! The log of its unit-gain flow is concave (convolution of log-concave
//! functions) and has second derivative >= -m/t²: the second derivative
//! of log J is a variance. On a positive-age panel the log flow is
//! between the endpoint chord and that chord plus m Δ²/(8 t_left²).
use super::{Sample, I};
use crate::regions::expansion::linear::moment;
use std::{collections::BTreeMap, rc::Rc};
mod shares;

pub(super) struct Knot {
    pub dt: I,
    pub bend: I,
    age: I,
    log_power: I,
}

pub(super) struct Grid {
    pub knots: Vec<Knot>,
    pub ends: Vec<usize>,
    pub reference: usize,
    pub all_poles: bool,
    pub translate: bool,
    cache: BTreeMap<Vec<u64>, Rc<Vec<I>>>,
    profiles: BTreeMap<Vec<u64>, Rc<Profile>>,
}

pub(super) struct Profile {
    pub origin: I,
    pub value: Vec<I>,
    pub change: Vec<I>,
    // Δf_j + sum_i α_ij * (λ_i - center_i).
    pub translated: Vec<I>,
    pub offsets: Vec<Offset>,
}

pub(super) struct Offset {
    pub delta: I,
    pub coeff: Vec<I>,
}

impl Grid {
    pub fn new(samples: &[Sample], start: f64, poles: usize) -> Option<Self> {
        if !(1..=9).contains(&poles) {
            return None;
        }
        let m = I::point((poles - 1) as f64);
        let mut knots = vec![];
        let mut ends = vec![];
        let mut last_time = start;
        let mut last = I::ZERO;
        let mut reference = 0;
        let mut trough = f64::INFINITY;
        for s in samples {
            if s.time > last_time {
                let t = I::point(s.time) - I::point(start);
                let mut a = last;
                let mut push = |b: I| -> Option<()> {
                    let dt = b - a;
                    if !dt.is_valid() || dt.lower() <= 0. {
                        return None;
                    }
                    let bend = if a == I::ZERO {
                        I::ZERO
                    } else {
                        I::new(0., 0.125) * m * (dt / a).square()
                    };
                    let log_power = m * b.ln();
                    if !bend.is_valid() || !log_power.is_valid() {
                        return None;
                    }
                    knots.push(Knot {
                        dt,
                        bend,
                        age: b,
                        log_power,
                    });
                    a = b;
                    Some(())
                };
                if last == I::ZERO {
                    // The initial panel needs no log at age zero. Geometric
                    // spacing keeps the curvature penalty bounded after it.
                    for j in [1., 2., 4., 6., 8., 12., 16., 24., 32., 40., 48., 56.] {
                        push(t * I::point(j / 64.))?;
                    }
                } else {
                    for j in 1..4 {
                        push(last + (t - last) * I::point(j as f64 / 4.))?;
                    }
                }
                push(t)?;
                last = t;
                last_time = s.time;
            } else if s.time < last_time && last_time > start {
                return None;
            }
            ends.push(knots.len());
            if !knots.is_empty() && s.y < trough {
                trough = s.y;
                reference = knots.len();
            }
        }
        (reference > 0).then_some(Self {
            knots,
            ends,
            reference,
            all_poles: false,
            translate: false,
            cache: BTreeMap::new(),
            profiles: BTreeMap::new(),
        })
    }
    fn curve(&mut self, poles: &[I], fast: bool) -> Option<Rc<Vec<I>>> {
        let endpoint = |r: &I| if fast { r.upper() } else { r.lower() };
        let key = poles
            .iter()
            .map(|r| endpoint(r).to_bits())
            .collect::<Vec<_>>();
        if let Some(curve) = self.cache.get(&key) {
            return Some(curve.clone());
        }
        let mut v = Vec::with_capacity(self.knots.len() + 1);
        v.push(I::ZERO); // unused, no logarithm at zero
        let mut nodes = [I::ZERO; 9];
        for knot in &self.knots {
            for (x, r) in nodes.iter_mut().zip(poles) {
                *x = -knot.age * I::point(endpoint(r));
            }
            let y = moment(&nodes[..poles.len()])?.ln() + knot.log_power;
            if !y.is_valid() {
                return None;
            }
            v.push(y);
        }
        let v = Rc::new(v);
        if self.cache.len() < 1024 {
            self.cache.insert(key, v.clone());
        }
        Some(v)
    }

    // Retain a common part of the terminal log slope. Sort the L
    // poles and write U_i=S_i/t for the dwell fractions on the
    // exponentially tilted simplex. Given U_i=u, the conditional
    // mean of S_j does not increase with u: it is the corresponding
    // mean on the remaining simplex at age t(1-u), nondecreasing in
    // that age by the same pole-ratio argument. Thus Cov(U_i,U_j)<=0
    // for i!=j. The slowest fraction p(t)=E[U_1] is nondecreasing in
    // each rate gap λ_j-λ_1, and in t, by differentiating the tilt.
    // In particular p(t)>=1/L. Duplicating the zero gap gives the
    // unnormalized first moment by integrating over its two copies.
    //
    // For u<v, -∂_{λ_1}Δf=v p(v)-u p(u)>=(v-u)p(u). Choose any
    // lower α from the minimum possible gaps. Then Δf+αλ_1 is
    // nonincreasing in every ordered pole. Interpolate from either
    // ordered corner to an admissible tuple along a segment, staying
    // in the ordered domain, to justify both endpoints, ties included.
    pub fn profile(&mut self, poles: &[I]) -> Option<Rc<Profile>> {
        let key = poles
            .iter()
            .flat_map(|x| [x.lower().to_bits(), x.upper().to_bits()])
            .collect::<Vec<_>>();
        if let Some(y) = self.profiles.get(&key) {
            return Some(y.clone());
        }
        let fast = self.curve(poles, true)?;
        let slow = self.curve(poles, false)?;
        let reference = self.reference;
        // E(t2)/E(t1) decreases in each pole for t2>t1>0, including
        // repeated poles (proof in dual/inverse/slopes). Apply this to
        // both the reference ratios and the consecutive increments.
        let mut value = vec![I::ZERO; fast.len()];
        let mut change = value.clone();
        let mut translated = value.clone();
        let n = poles.len();
        let mut floors = poles.iter().map(|r| r.lower()).collect::<Vec<_>>();
        let mut ceilings = poles.iter().map(|r| r.upper()).collect::<Vec<_>>();
        floors.sort_by(f64::total_cmp);
        ceilings.sort_by(f64::total_cmp);
        let mut offsets = floors
            .iter()
            .zip(&ceilings)
            .take(if self.all_poles { n } else { 1 })
            .map(|(&l, &h)| Offset {
                delta: I::new(l, h) - I::point(l.midpoint(h)),
                coeff: value.clone(),
            })
            .collect::<Vec<_>>();
        let high = ceilings[0];
        let gaps = floors
            .iter()
            .map(|&r| (I::point(r) - I::point(high)).lower().max(0.))
            .collect::<Vec<_>>();
        let equal_share = (I::ONE / I::point(n as f64)).lower();
        let mut previous_share = equal_share;
        let mut previous_mass: Option<I> = None;
        for j in 1..fast.len() {
            let knot = &self.knots[j - 1];
            let mut share = equal_share;
            let mut mass = None;
            if self.all_poles || (n < 9 && j + 1 < fast.len()) {
                let mut nodes = [I::ZERO; 9];
                for (node, &gap) in nodes.iter_mut().zip(&gaps) {
                    *node = -knot.age * I::point(gap);
                }
                if let Some(y) = moment(&nodes[..n]) {
                    if n < 9 {
                        if let Some(x) = moment(&nodes[..n + 1]) {
                            let p = x / y;
                            if p.is_valid() {
                                share = share.max(p.lower());
                            }
                        }
                    }
                    if self.all_poles {
                        let f = (1..n).fold(y, |s, _| s * knot.age);
                        if f.is_valid() {
                            mass = Some(f);
                        }
                    }
                }
            }
            if j != reference {
                value[j] = (fast[j] - fast[reference]).hull(slow[j] - slow[reference]);
            }
            if j > 1 {
                let a = fast[j] - fast[j - 1];
                let b = slow[j] - slow[j - 1];
                change[j] = a.hull(b);
                let mut first = (knot.dt * I::point(previous_share)).lower().max(0.);
                if let Some((before, after)) = previous_mass.zip(mass) {
                    // Shift λ_1 to zero. The other dwells have total
                    // Z with unnormalized mass F(t)=t^(n-1)J on Z<=t.
                    // Raising the age from u to v changes E[Z] by at
                    // most (v-E_u[Z]) P(Z>u | Z<=v). The ratio F(v)/F(u)
                    // decreases in each gap by the dwell argument
                    // above. Minimum gaps thus give the largest tail.
                    // For a lower bound on E_u[S_i], set all the
                    // other gaps to zero by Cov<=0. The marginal of
                    // s=S_i then has density proportional to
                    // (u-s)^(n-2) exp(-δ s). Integrate the derivative
                    // of s(u-s)^(n-1) exp(-δ s) to obtain
                    // (n+u δ) E[s] = u+δ E[s²] >= u.
                    let u = self.knots[j - 2].age;
                    let mut z = I::ZERO;
                    for &high in &ceilings[1..] {
                        let gap = I::point(high) - I::point(floors[0]);
                        z = z + u / (I::point(n as f64) + u * gap);
                    }
                    let bound = knot.dt - (knot.age - z) * (I::ONE - before / after);
                    if bound.is_valid() {
                        first = first.max(bound.lower());
                    }
                }
                let (mut x, mut y) = (a, b);
                for (i, offset) in offsets.iter_mut().enumerate() {
                    let alpha = if i == 0 {
                        I::point(first)
                    } else {
                        shares::increase(knot.age, knot.dt, &floors, i, ceilings[i])
                    };
                    offset.coeff[j] = alpha;
                    let center = I::point(floors[i].midpoint(ceilings[i]));
                    x = x + alpha * (I::point(ceilings[i]) - center);
                    y = y + alpha * (I::point(floors[i]) - center);
                }
                translated[j] = x.hull(y);
            }
            previous_mass = mass;
            previous_share = share;
        }
        let origin = fast[reference].hull(slow[reference]);
        let y = Rc::new(Profile {
            origin,
            value,
            change,
            translated,
            offsets,
        });
        if self.profiles.len() < 1024 {
            self.profiles.insert(key, y.clone());
        }
        Some(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_slow_slope_contains_unordered_poles_and_ties() {
        let samples = [0., 0.125, 0.5, 1.5, 6., 30.].map(|time| Sample {
            time,
            y: 1.,
            variance: I::ONE,
        });
        for poles in [
            vec![I::new(0.125, 1.)],
            vec![I::new(0.5, 1.), I::new(0.0625, 0.125), I::new(0.125, 1.)],
            vec![I::new(0.25, 1.); 3],
            vec![I::new(0.125, 0.25); 9],
        ] {
            let mut grid = Grid::new(&samples, 0., poles.len()).unwrap();
            grid.all_poles = true;
            let profile = grid.profile(&poles).unwrap();
            let mut floors = poles.iter().map(|v| v.lower()).collect::<Vec<_>>();
            let mut ceilings = poles.iter().map(|v| v.upper()).collect::<Vec<_>>();
            floors.sort_by(f64::total_cmp);
            ceilings.sort_by(f64::total_cmp);
            for t in 0..17 {
                let point = poles
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let a = ((t * (i + 1)) % 17) as f64 / 16.;
                        I::point((1. - a) * p.lower() + a * p.upper())
                    })
                    .collect::<Vec<_>>();
                let actual = grid.curve(&point, false).unwrap();
                let mut ordered = point.iter().map(|v| v.lower()).collect::<Vec<_>>();
                ordered.sort_by(f64::total_cmp);
                for j in 2..actual.len() {
                    let mut z = actual[j] - actual[j - 1];
                    for (i, offset) in profile.offsets.iter().enumerate() {
                        let coord =
                            I::point(ordered[i]) - I::point(floors[i].midpoint(ceilings[i]));
                        z = z + offset.coeff[j] * coord;
                    }
                    let w = profile.translated[j];
                    assert!(
                        profile.offsets[0].coeff[j].lower() > 0.
                            && w.lower() <= z.upper()
                            && w.upper() >= z.lower(),
                        "j={j}, poles={poles:?}, z={z:?}, w={w:?}"
                    );
                }
            }
        }
    }
}
