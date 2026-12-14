//! Simultaneous residual separation in one common Euclidean space.
//! Coordinates are (output, exact age, occurrence at this age), in the
//! subject's existing row order. Unmatched coordinates are zero padded.
//! The choice of coordinates and all shifts are fixed BEFORE selecting
//! any pair. Pair-dependent matchings would not define one embedding.
use super::{
    hill, order, positive, Action, Age, Equations, Invalid, Pair, Plan, RegionalModel, Result,
    Subject, I,
};

struct Coordinate {
    age: Age,
    occurrence: usize,
    inv: I,
    center: I,
}

struct Slot {
    rows: Vec<Coordinate>,
    upper: Option<I>,
}

struct Group<'a> {
    subject: Subject<'a>,
    slots: Vec<Slot>,
    gain: f64,
}
impl<'a> Group<'a> {
    fn new(
        eq: &'a Equations,
        plans: &[Plan],
        omit: &[bool],
        params: &[I],
        shifted: bool,
    ) -> Option<Self> {
        let subject = Subject::new(eq, plans, omit, params)?;
        let [Plan::Fixed(t)] = plans else {
            return None;
        };
        let (root, start) = order::pulse(t, eq, params)?;
        let mut slots = Vec::with_capacity(omit.len());
        let mut total = I::ZERO;
        for (slot, samples) in subject.samples.iter().enumerate() {
            let mut rows = vec![];
            let mut data = vec![];
            if !samples.is_empty() {
                for action in &t.actions {
                    if let Action::Score {
                        output,
                        y,
                        inv_sd,
                        log_sd: Some(_),
                        at,
                        ..
                    } = action
                    {
                        if *output != slot {
                            continue;
                        }
                        let time = order::time(at)?;
                        let sample = samples.get(rows.len())?;
                        if sample.age != Age::at(time, start)? || sample.y != I::point(*y) {
                            return None;
                        }
                        let occurrence = samples[..rows.len()]
                            .iter()
                            .filter(|s| s.age == sample.age)
                            .count();
                        data.push((time, *y, sample.variance));
                        rows.push(Coordinate {
                            age: sample.age,
                            occurrence,
                            inv: positive(*inv_sd)?,
                            center: sample.y,
                        });
                    }
                }
            }
            if data.len() != samples.len() {
                return None;
            }
            let mut upper = None;
            if let Some(output) = subject.outputs.output(slot) {
                if let Some(f) = order::chain(&subject.rows, output.0, root) {
                    if f.trough {
                        upper = positive(f.baseline * output.1);
                    }
                    if shifted {
                        if let Some((g, centers)) = order::group_shift(
                            &subject.rhs,
                            &subject.rows,
                            root,
                            output,
                            start,
                            &data,
                        ) {
                            let next = total + I::point(g);
                            if next.is_valid() && centers.len() == rows.len() {
                                for (r, c) in rows.iter_mut().zip(centers) {
                                    r.center = c;
                                }
                                total = next;
                            }
                        }
                    }
                }
            }
            for row in &mut rows {
                row.center = row.center * row.inv;
                if !row.center.is_valid() {
                    return None;
                }
            }
            slots.push(Slot { rows, upper });
        }
        Some(Self {
            subject,
            slots,
            gain: total.lower().max(0.),
        })
    }
}

// For 0<=z<=1 and scaled baseline ratio s, the gap is bounded by
// z - s p z/(1-(1-p)z). For c=1-p>0 the identity
// c gap = 1+s p - u - s p/u, u=1-cz, gives the AM-GM bound
// (1-sqrt(s p))²/c. The linear bound uses u<=1 and works at p=1.
fn nonlinear_slack(proof: hill::Proof, units: I, inv_b: I) -> Option<f64> {
    let (p, scale, base) = proof.group_shape();
    let sp = positive(scale * units * p)?;
    if sp.lower() >= 1. {
        return Some(0.);
    }
    let mut slack = (I::ONE - sp).upper();
    if p.upper() < 1. {
        let sharp = (I::ONE - sp.sqrt()).square() / (I::ONE - p);
        if sharp.is_valid() {
            slack = slack.min(sharp.upper());
        }
    }
    let gap = I::point(slack) * base * inv_b;
    gap.is_valid().then_some(gap.upper())
}

// Direction chosen by the standardized center difference, not by an
// inferred patient ordering. A missing proof contributes zero distance.
fn signed(
    pair: &Pair<'_>,
    slot: usize,
    a: &Coordinate,
    b: &Coordinate,
    upper_b: Option<I>,
) -> Option<I> {
    let diff = b.center - a.center;
    if !diff.is_valid() {
        return None;
    }
    let (ratio, shape) = pair.ratio(slot, a.age)?;
    let units = positive(a.inv / b.inv)?;
    let rel = positive(ratio * units)?;
    let mut slack = if rel.lower() >= 1. {
        0.
    } else {
        let gap = (I::ONE - I::point(rel.lower())) * upper_b? * b.inv;
        if !gap.is_valid() {
            return None;
        }
        gap.upper()
    };
    if let Some(q) = shape.and_then(|h| nonlinear_slack(h, units, b.inv)) {
        slack = slack.min(q);
    }
    let d = diff - I::point(slack);
    d.is_valid().then_some(d)
}

// Signed lower bound on r_b-r_a, including negative values. A later
// translation can make any such bound an active distance inequality.
pub(super) fn residual_difference(
    pair: &Pair<'_>,
    slot: usize,
    a: &super::Sample,
    b: &super::Sample,
    upper_b: I,
) -> Option<f64> {
    let coordinate = |s: &super::Sample| -> Option<Coordinate> {
        let inv = positive(s.variance.sqrt().reciprocal())?;
        Some(Coordinate {
            age: s.age,
            occurrence: 0,
            inv,
            center: s.y * inv,
        })
    };
    Some(signed(pair, slot, &coordinate(a)?, &coordinate(b)?, Some(upper_b))?.lower())
}

fn one(
    pair: &Pair<'_>,
    slot: usize,
    a: &Coordinate,
    b: &Coordinate,
    upper_b: Option<I>,
) -> Option<I> {
    if (b.center - a.center).lower() <= 0. {
        return None;
    }
    let d = signed(pair, slot, a, b, upper_b)?;
    if d.lower() <= 0. {
        return None;
    }
    let loss = I::point(0.5) * d.square();
    loss.is_valid().then_some(loss)
}

fn distance(eq: &Equations, a: &Group<'_>, b: &Group<'_>) -> f64 {
    let forward = Pair::new(eq, &a.subject, &b.subject);
    let reverse = Pair::new(eq, &b.subject, &a.subject);
    let mut sum = I::ZERO;
    for (slot, (left, right)) in a.slots.iter().zip(&b.slots).enumerate() {
        for x in &left.rows {
            let Some(y) = right
                .rows
                .iter()
                .find(|r| r.age == x.age && r.occurrence == x.occurrence)
            else {
                continue;
            };
            let gain = one(&forward, slot, x, y, right.upper)
                .or_else(|| one(&reverse, slot, y, x, left.upper));
            if let Some(g) = gain {
                let next = sum + g;
                if next.is_valid() {
                    sum = next;
                }
            }
        }
    }
    sum.lower().max(0.)
}

impl RegionalModel {
    /// Return (g,D) in patient order. At every one common parameter value
    /// in this domain there exist simultaneous residual vectors r_i with
    /// C_i >= g_i + ||r_i||²/2 and D_ij <= ||r_i-r_j||²/2. C counts the
    /// omitted measured half squared errors. No raw readings are returned.
    ///
    /// Setting shifted=true uses a common, turn-independent dual witness
    /// per patient. Combine g only with D from the same call. Do not also
    /// subtract an order or pair cost. Unsupported coordinates contribute
    /// zero distance, and an unproved shift gives zero gain.
    pub fn ode_group_distances(
        &self,
        keep: &[usize],
        domain: &[(f64, f64)],
        shifted: bool,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        super::super::super::validate(domain, self.parameters().len())?;
        let mut omit = vec![true; self.equations.info.output_len];
        for &idx in keep {
            if idx >= omit.len() || !std::mem::replace(&mut omit[idx], false) {
                return Err(Invalid("invalid or duplicate ODE output index".into()));
            }
        }
        let n = self.subjects.len();
        let mut gains = vec![0.; n];
        let mut matrix = vec![vec![0.; n]; n];
        if !omit.contains(&true) || self.equations.info.analytical.is_some() {
            return Ok((gains, matrix));
        }
        let params = domain
            .iter()
            .map(|&(l, h)| I::new(l, h))
            .collect::<Vec<_>>();
        let subjects = self
            .subjects
            .iter()
            .map(|(_, plans)| Group::new(&self.equations, plans, &omit, &params, shifted))
            .collect::<Vec<_>>();
        for (i, s) in subjects.iter().enumerate() {
            let Some(a) = s else {
                continue;
            };
            gains[i] = a.gain;
            for (j, other) in subjects[..i].iter().enumerate() {
                let Some(b) = other else {
                    continue;
                };
                let d = distance(&self.equations, a, b);
                matrix[i][j] = d;
                matrix[j][i] = d;
            }
        }
        Ok((gains, matrix))
    }
}
