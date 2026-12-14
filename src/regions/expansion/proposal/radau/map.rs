//! Drop only provably unused parameter directions from a Radau piece.
//!
//! The collocation system is linear in all sensitivity right hand sides.
//! A parameter absent from A and b on the entire piece cannot acquire a
//! derivative if its incoming first derivative and all touching second
//! derivatives vanish. Such channels contribute zero to the step error.
//! This is an exact reduction of the requested orders, not an approximation
//! based on how small a contribution happens to be.
use super::super::{Op, Program};
use super::{Amplitudes, Layout, Radau, Result, Settings, Tape};

#[derive(Clone, Copy, Default)]
struct Row {
    axes: u64,
    fixed: Option<f64>,
}

impl Row {
    fn fixed(x: f64) -> Self {
        Self {
            axes: 0,
            fixed: x.is_finite().then_some(x),
        }
    }
    fn depends(axes: u64) -> Self {
        Self { axes, fixed: None }
    }
}

#[derive(Clone)]
struct Scan<'a> {
    program: &'a Program,
    rows: Vec<Row>,
}

impl<'a> Scan<'a> {
    fn new(p: &'a Program, d: usize) -> Option<Self> {
        // Keep the full tape on nonsmooth functions. At a tie, an
        // otherwise discarded derivative can still trigger a domain test.
        if !(4..=32).contains(&d)
            || p.ops.iter().any(|op| {
                matches!(
                    op,
                    Op::State(_)
                        | Op::Min(..)
                        | Op::Max(..)
                        | Op::HillRatio(..)
                        | Op::HillFraction(..)
                        | Op::Integral(..)
                        | Op::Select(..)
                        | Op::Compare(..)
                )
            })
        {
            return None;
        }
        Some(Self {
            program: p,
            rows: vec![Row::default(); p.ops.len()],
        })
    }

    fn active(&mut self, at: &Settings, x: &[f64], layout: Layout) -> u64 {
        // Fixed means independent of both time and parameters. In
        // particular a zero *trial parameter* is never a fixed zero.
        let z = &mut self.rows;
        for (k, &op) in self.program.ops.iter().enumerate() {
            z[k] = match op {
                Op::Constant(c) => Row::fixed(c),
                Op::Parameter(p) => Row::depends(1u64 << p),
                Op::Time => Row::depends(0),
                Op::Rate(j) => Row::fixed(at.rates[j].midpoint()),
                Op::Covariate(j) => {
                    let (a, b) = at.covariates[j];
                    if b.midpoint() == 0. {
                        Row::fixed(a.midpoint())
                    } else {
                        Row::depends(0)
                    }
                }
                Op::Add(i, j) | Op::Sub(i, j) | Op::Mul(i, j) | Op::Div(i, j) => {
                    let (a, b) = (z[i], z[j]);
                    if let (Some(u), Some(v)) = (a.fixed, b.fixed) {
                        Row::fixed(match op {
                            Op::Add(..) => u + v,
                            Op::Sub(..) => u - v,
                            Op::Mul(..) => u * v,
                            _ => u / v,
                        })
                    } else if matches!(op, Op::Mul(..))
                        && (a.fixed == Some(0.) || b.fixed == Some(0.))
                    {
                        Row::fixed(0.)
                    } else {
                        Row::depends(a.axes | b.axes)
                    }
                }
                Op::PowLog(i, j) => Row::depends(z[i].axes | z[j].axes),
                Op::Exp(i)
                | Op::Ln(i)
                | Op::Sqrt(i)
                | Op::Square(i)
                | Op::Sin(i, _)
                | Op::Cos(i, _) => Row::depends(z[i].axes),
                _ => return u64::MAX,
            };
        }
        let mut used = self
            .program
            .results
            .iter()
            .fold(0, |bits, &i| bits | z[i].axes);
        for row in x.chunks_exact(layout.size) {
            for (p, &y) in row[1..=layout.d].iter().enumerate() {
                if y != 0. {
                    used |= 1u64 << p;
                }
            }
            layout.second(|k, i, j| {
                if row[k] != 0. {
                    used |= (1u64 << (i - 1)) | (1u64 << (j - 1));
                }
            });
        }
        used
    }
}

#[derive(Clone)]
struct Piece<'a> {
    axes: u64,
    channels: Vec<usize>,
    compact: Radau<'a>,
    state: Vec<f64>,
}

impl<'a> Piece<'a> {
    fn new(full: &Radau<'a>, axes: u64) -> Result<Self> {
        let active = |i: usize| (axes & (1u64 << (i - 1))) != 0;
        let mut channels = vec![0];
        channels.extend((1..=full.layout.d).filter(|&i| active(i)));
        full.layout.second(|k, i, j| {
            if active(i) && active(j) {
                channels.push(k);
            }
        });
        let d = axes.count_ones() as usize;
        let order = if full.layout.size > full.layout.d + 1 {
            2
        } else {
            1
        };
        let layout = Layout::new(d, order)?;
        debug_assert_eq!(layout.size, channels.len());
        let field = full.field.restricted(layout, &channels);
        let compact = Radau::new(field, layout, full.n);
        Ok(Self {
            axes,
            channels,
            compact,
            state: vec![0.; full.n * layout.size],
        })
    }

    fn advance(
        &mut self,
        scales: &mut Amplitudes,
        x: &mut [f64],
        at: &Settings,
        h: f64,
        attempts: &mut usize,
        limit: usize,
    ) -> Result<()> {
        let n = self.compact.n;
        let (s, m) = (x.len() / n, self.channels.len());
        for (dst, src) in self.state.chunks_exact_mut(m).zip(x.chunks_exact(s)) {
            for (v, &j) in dst.iter_mut().zip(&self.channels) {
                *v = src[j];
            }
        }
        scales.restrict(&mut self.compact.amplitudes, &self.channels);
        self.compact
            .advance(&mut self.state, at, h, attempts, limit)?;
        scales.merge(&self.compact.amplitudes, &self.channels);
        for (dst, src) in x.chunks_exact_mut(s).zip(self.state.chunks_exact(m)) {
            for (&j, &v) in self.channels.iter().zip(src) {
                dst[j] = v;
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(in super::super) struct Family<'a> {
    full: Radau<'a>,
    scan: Option<Scan<'a>>,
    variants: Vec<Piece<'a>>,
}

impl<'a> Family<'a> {
    pub fn new(field: Tape<'a>, layout: Layout, n: usize, p: &'a Program) -> Self {
        Self {
            full: Radau::new(field, layout, n),
            scan: Scan::new(p, layout.d),
            variants: vec![],
        }
    }

    pub fn reset(&mut self, x: &[f64]) {
        self.full.amplitudes.reset(x);
    }

    pub fn advance(
        &mut self,
        x: &mut [f64],
        at: &Settings,
        h: f64,
        attempts: &mut usize,
        limit: usize,
    ) -> Result<()> {
        if let Some(scan) = &mut self.scan {
            let axes = scan.active(at, x, self.full.layout);
            if axes.count_ones() < (self.full.layout.d as u32) {
                if let Some(v) = self.variants.iter_mut().find(|r| r.axes == axes) {
                    return v.advance(&mut self.full.amplitudes, x, at, h, attempts, limit);
                }
                if self.variants.len() < 8 {
                    let mut v = Piece::new(&self.full, axes)?;
                    v.advance(&mut self.full.amplitudes, x, at, h, attempts, limit)?;
                    self.variants.push(v);
                    return Ok(());
                }
            }
        }
        self.full.advance(x, at, h, attempts, limit)
    }
}
