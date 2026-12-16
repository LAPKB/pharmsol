//! Differentiate the *integral*, not a numerical step. A derivative
//! w.r.t. a diagonal node inserts its residence fraction in the
//! integrand. A repeated node represents that fraction exactly.
//! For time-dependent coefficients, keep their derivative ranges on
//! the whole panel. Do not equate values at distinct transfer times.
use super::super::super::{algebra::pairs, Invalid, OdePatch, Reading, J};
use super::{paths, validate, Inst::*, OdeCircuit, Result, Unresolved, I};
use crate::Censor;

fn first(out: &mut J, y: &J, a: I) {
    if y.gradient.is_empty() {
        return;
    }
    for (p, &b) in out
        .gradient
        .iter_mut()
        .zip(&y.gradient)
        .chain(out.curvature.iter_mut().zip(&y.curvature))
    {
        if b != I::ZERO {
            *p = *p + a * b;
        }
    }
}
// half * f_xx dx dx' if diagonal; f_xy sym(dx dy') otherwise.
fn second(out: &mut J, x: &J, y: &J, f: I, same: bool) {
    if out.curvature.is_empty() || x.gradient.is_empty() || y.gradient.is_empty() {
        return;
    }
    let c = I::point(0.5) * f;
    for ((i, j), r) in pairs(out.gradient.len()).zip(&mut out.curvature) {
        let t = if same {
            if i == j {
                x.gradient[i].square()
            } else {
                x.gradient[i] * x.gradient[j]
            }
        } else if i == j {
            I::point(2.) * x.gradient[i] * y.gradient[i]
        } else {
            x.gradient[i] * y.gradient[j] + x.gradient[j] * y.gradient[i]
        };
        if t != I::ZERO {
            *r = *r + c * t;
        }
    }
}
// For I = ∫ F(u) exp(z·u) du, let J, Jᵢ and Jᵢⱼ denote
// positive integrals with weights 1, uᵢ and uᵢuⱼ. Then
//   Iₚ   ∈ J[Fₚ] + Σ Jᵢ[F zᵢ,ₚ]
//   Iₚᵩ ∈ J[Fₚᵩ] + Σ Jᵢ[F zᵢ,ₚᵩ + Fₚ zᵢ,ᵩ + Fᵩ zᵢ,ₚ]
//                 + Σ Jᵢⱼ[F zᵢ,ₚ zⱼ,ᵩ].
// Brackets enclose all integrand values over the whole simplex.
// Never sum opposing derivatives before multiplying by [F].
// With F=t and z=(p,-p) the unweighted derivative at p=0 is
// zero but the weighted one is 1/6. A zero value of F at the
// anchor does not imply a zero mixed derivative.
fn integral(out: &mut J, jets: &[J], ids: &[usize], integral: I, weight: Option<&J>) -> Option<()> {
    if let Some(q) = weight {
        first(out, q, integral);
    }
    let f = weight.map_or(I::ONE, |q| q.value);
    let mut z = [I::ZERO; super::DIM + 3];
    let n = ids.len();
    for (t, &i) in ids.iter().enumerate() {
        z[t] = jets[i].value;
    }
    for (a, &i) in ids.iter().enumerate() {
        if jets[i].gradient.is_empty() {
            continue;
        }
        z[n] = z[a];
        let g = paths::moment(&z[..=n])?;
        first(out, &jets[i], f * g);
        if out.curvature.is_empty() {
            continue;
        }
        if let Some(q) = weight {
            second(out, q, &jets[i], g, false);
        }
        for (b, &j) in ids.iter().enumerate().skip(a) {
            if jets[j].gradient.is_empty() {
                continue;
            }
            z[n + 1] = z[b];
            let h = paths::moment(&z[..=n + 1])?;
            let value = if a == b { I::point(2.) * h } else { h };
            second(out, &jets[i], &jets[j], f * value, a == b);
        }
    }
    Some(())
}
impl OdeCircuit {
    fn jets(&self, bounds: &[(f64, f64)], curved: bool) -> Option<Vec<J>> {
        let d = self.d;
        let v = self.values(bounds)?;
        let mut jets = Vec::<J>::with_capacity(self.len());
        for (k, &op) in self.ops.iter().enumerate() {
            if matches!(op, Literal(..)) {
                jets.push(J::constant(v[k]));
                continue;
            }
            let mut out = J {
                value: v[k],
                gradient: vec![I::ZERO; d],
                curvature: if curved {
                    vec![I::ZERO; d * (d + 1) / 2]
                } else {
                    vec![]
                },
            };
            match op {
                P(i) | Gain(i) => out.gradient[i] = I::ONE,
                Add(i, j) | Sub(i, j) => {
                    first(&mut out, &jets[i], I::ONE);
                    first(
                        &mut out,
                        &jets[j],
                        if matches!(op, Add(..)) {
                            I::ONE
                        } else {
                            -I::ONE
                        },
                    );
                }
                Mul(i, j) => {
                    if let (Moment(ids, n), true) = (self.ops[j], self.varying_gains) {
                        integral(&mut out, &jets, &ids[..n], v[j], Some(&jets[i]))?;
                    } else {
                        first(&mut out, &jets[i], v[j]);
                        first(&mut out, &jets[j], v[i]);
                        second(&mut out, &jets[i], &jets[j], I::ONE, false);
                    }
                }
                Div(i, j) => {
                    let r = v[j].reciprocal();
                    first(&mut out, &jets[i], r);
                    first(&mut out, &jets[j], -v[k] * r);
                    if curved {
                        second(&mut out, &jets[i], &jets[j], -r.square(), false);
                        second(
                            &mut out,
                            &jets[j],
                            &jets[j],
                            I::point(2.) * v[k] * r.square(),
                            true,
                        );
                    }
                }
                Blend(t, i, j) => {
                    first(&mut out, &jets[t], v[j] - v[i]);
                    first(&mut out, &jets[i], I::ONE - v[t]);
                    first(&mut out, &jets[j], v[t]);
                    second(&mut out, &jets[t], &jets[i], -I::ONE, false);
                    second(&mut out, &jets[t], &jets[j], I::ONE, false);
                }
                Mixed(f, x, j) => {
                    let rho = J::parameter(0., j, d);
                    let r = I::new(bounds[j].0, bounds[j].1);
                    first(&mut out, &rho, v[x]);
                    first(&mut out, &jets[f], I::ONE - v[x]);
                    first(&mut out, &jets[x], r - v[f]);
                    second(&mut out, &rho, &jets[x], I::ONE, false);
                    second(&mut out, &jets[f], &jets[x], -I::ONE, false);
                }
                Exp(i) | Ln(i) | Sqrt(i) | Square(i) => {
                    let (a, b) = match op {
                        Exp(_) => (v[k], v[k]),
                        Ln(_) => (v[i].reciprocal(), -v[i].reciprocal().square()),
                        Sqrt(_) => {
                            if v[k].lower() <= 0. {
                                return None;
                            }
                            (I::point(0.5) / v[k], I::point(-0.25) / (v[i] * v[k]))
                        }
                        Square(_) => (I::point(2.) * v[i], I::point(2.)),
                        _ => unreachable!(),
                    };
                    if !a.is_valid() || curved && !b.is_valid() {
                        return None;
                    }
                    first(&mut out, &jets[i], a);
                    second(&mut out, &jets[i], &jets[i], b, true);
                }
                Moment(ids, n) => integral(&mut out, &jets, &ids[..n], v[k], None)?,
                Literal(..) => unreachable!(),
            }
            if !out.valid() {
                return None;
            }
            jets.push(out);
        }
        Some(jets)
    }

    /// Enclose physical-parameter readout jets for one fixed clock and
    /// outward likelihoods on the supplied box. Here the second-order
    /// entries enclose the actual half Hessian of the response. The
    /// subsequent score expansion only needs a finite remainder.
    pub fn patch(&self, bounds: &[(f64, f64)], anchor: &[f64]) -> Result<OdePatch> {
        validate(bounds, self.d)?;
        if self.d > 24
            || self.len() > (1 << 23) / (1 + self.d + self.d * (self.d + 1) / 2)
            || anchor.len() != self.d
            || !bounds
                .iter()
                .zip(anchor)
                .all(|(&(l, h), &m)| l <= m && m <= h)
        {
            return Err(Invalid(
                "circuit anchor outside cell or too many parameters".into(),
            ));
        }
        let site = anchor.iter().map(|&m| (m, m)).collect::<Vec<_>>();
        let err = || Unresolved("transfer moment derivative overflow or domain".into());
        let region = self.jets(bounds, true).ok_or_else(err)?;
        let center = if site == bounds {
            None
        } else {
            Some(self.jets(&site, false).ok_or_else(err)?)
        };
        let at = center.as_ref().unwrap_or(&region);
        let mut patients = vec![];
        for pat in &self.rows {
            let mut readings = vec![];
            for &(id, b) in pat {
                let inv = if b.censor == Censor::ALOQ {
                    -b.inv_sd
                } else {
                    b.inv_sd
                };
                let mut src = J {
                    value: at[id].value,
                    gradient: at[id].gradient.clone(),
                    curvature: region[id].curvature.clone(),
                };
                src.dense(self.d);
                let mut z = src.scale(-inv);
                let observed = I::point(b.y) * inv;
                z.value = z.value + observed;
                if !z.valid() {
                    return Err(err());
                }
                readings.push(Reading {
                    z,
                    observed,
                    log_sd: b.log_sd,
                });
            }
            patients.push(readings);
        }
        Ok(OdePatch {
            bounds: bounds.to_vec(),
            center: anchor.to_vec(),
            patients,
            normalizer: I::point(0.5) * (I::point(2.) * I::pi()).ln(),
            pivot: None,
            attempts: 0,
            retries: 0,
        })
    }
}
