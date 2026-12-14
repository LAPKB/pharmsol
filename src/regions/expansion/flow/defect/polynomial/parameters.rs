//! Directional Chebyshev coefficients for a rational system. The
//! accepted nominal path already contains all numerator and denominator
//! coefficients, including the original outward rounding and degree
//! checks. Share these within the same slab and differentiate only the
//! chosen polynomial, never the numerical step controller.
use super::super::parameters::Column;
use super::{state, Equation, Fraction, Input, Path, Residual, Series, I};

fn product(u: &Series, du: &Series, v: &Series, dv: &Series) -> Option<Series> {
    Some(du.times(v)?.add(&u.times(dv)?, false))
}

struct Direction {
    num: Series,
    den: Series,
}

impl Direction {
    fn new(num: Series) -> Self {
        Self {
            num,
            den: Series::new(I::ZERO),
        }
    }

    fn add(&self, x: &Fraction, other: &Self, y: &Fraction, subtract: bool) -> Option<Self> {
        let left = product(&x.num, &self.num, &y.den, &other.den)?;
        let right = product(&y.num, &other.num, &x.den, &self.den)?;
        Some(Self {
            num: left.add(&right, subtract),
            den: product(&x.den, &self.den, &y.den, &other.den)?,
        })
    }

    fn multiply(&self, x: &Fraction, other: &Self, y: &Fraction, divide: bool) -> Option<Self> {
        let (num, dnum, den, dden) = if divide {
            (&y.den, &other.den, &y.num, &other.num)
        } else {
            (&y.num, &other.num, &y.den, &other.den)
        };
        Some(Self {
            num: product(&x.num, &self.num, num, dnum)?,
            den: product(&x.den, &self.den, den, dden)?,
        })
    }
}

// Borrow one specific nominal calculation. Only smooth nodes need
// additional data. Their sparse vector follows program order, avoiding
// a full extra table for purely rational systems.
pub(in super::super) struct Linearization<'a> {
    equation: &'a Equation<'a>,
    nominal: &'a Residual,
    h: I,
    smooth: Vec<super::analytic::Chain>,
}

impl Equation<'_> {
    pub(in super::super) fn linearization<'a>(
        &'a self,
        nominal: &'a Residual,
        h: I,
    ) -> Option<Linearization<'a>> {
        let base = &nominal.fractions;
        if base.len() != self.tape.len() || nominal.derivative.len() != self.outputs.len() {
            return None;
        }
        let mut smooth = Vec::new();
        for (l, &op) in self.tape.iter().enumerate() {
            if let Input::Smooth(f, i) = op {
                smooth.push(base[i].linearize(f, &base[l])?);
            }
        }
        Some(Linearization {
            equation: self,
            nominal,
            h,
            smooth,
        })
    }
}

impl Linearization<'_> {
    pub(in super::super) fn sensitivity(&self, col: &Column, direction: &Path) -> Option<Residual> {
        use Input::*;
        let n = self.equation.outputs.len();
        let h = self.h;
        let nominal = self.nominal;
        let base = &nominal.fractions;
        let mut smooth = self.smooth.iter();
        let mut result = Residual::empty();
        let mut states = Vec::with_capacity(n);
        let mut derivatives = Vec::with_capacity(n);
        for (i, p) in direction.iter().enumerate().take(n) {
            let (d, dd, end, shift) = state(col.initial[i].midpoint(), p);
            result.range[i] = d.range()?;
            result.input[i] = shift;
            result.end[i] = end;
            states.push(d);
            derivatives.push(dd);
        }
        let half = I::point(0.5) * h;
        let mut v = Vec::<Direction>::with_capacity(self.equation.tape.len());
        for (l, &op) in self.equation.tape.iter().enumerate() {
            let term = match op {
                Fixed(_) => Direction::new(Series::new(col.fixed[l])),
                Clock(..) => Direction::new(Series::new(I::ZERO)),
                X(i) => Direction::new(states[i].clone()),
                Add(i, j) => v[i].add(&base[i], &v[j], &base[j], false)?,
                Sub(i, j) => v[i].add(&base[i], &v[j], &base[j], true)?,
                Mul(i, j) => v[i].multiply(&base[i], &v[j], &base[j], false)?,
                Div(i, j) => v[i].multiply(&base[i], &v[j], &base[j], true)?,
                Smooth(_, i) => Direction::new(smooth.next()?.apply(&v[i].num, &v[i].den)?),
            };
            v.push(term);
        }
        for (i, &j) in self.equation.outputs.iter().enumerate() {
            let f = &v[j];
            // If R=2 P' - h N/D, then
            // D dR = d(2 P' D - h N) - R dD.
            let diff = product(
                &nominal.derivative[i],
                &derivatives[i],
                &base[j].den,
                &f.den,
            )?
            .add(&f.num.scaled(half), true);
            let r = I::symmetric(nominal.error[i].upper());
            let g = (I::point(2.) * diff.range()? - r * f.den.range()?) / base[j].den.range()?;
            if !g.is_valid() || !result.end[i].is_valid() {
                return None;
            }
            result.error[i] = I::point(g.magnitude());
        }
        Some(result)
    }
}
