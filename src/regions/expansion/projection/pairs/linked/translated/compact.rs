//! Bound the work of testing a complete family of translated normals.
//! Single-column tests need just (gain, first coordinate), which we keep
//! intact. For pairs replace each cluster by its componentwise interval
//! hull, retaining every leaf. Different coordinates may then come from
//! different leaves. This only relaxes each lower bound.
use super::{Normal, Translations, I};
use std::rc::Rc;
const LIMIT: usize = 512;

#[derive(Clone, Default)]
pub(in super::super) struct Family {
    pub singles: Vec<(I, I)>,
    pub pairs: Translations,
}

fn cluster(items: &mut [Rc<Normal>], limit: usize, out: &mut Translations) {
    if items.len() <= limit {
        out.extend(items.iter().cloned());
        return;
    }
    let mut gain = items[0].gain;
    let mut vector = items[0].vector.clone();
    for x in &items[1..] {
        gain = gain.hull(x.gain);
        for (v, &y) in vector.iter_mut().zip(&x.vector) {
            *v = v.hull(y);
        }
    }
    if limit == 1 {
        out.push(Rc::new(Normal { gain, vector }));
        return;
    }
    // Median cuts keep both halves populated. Even a poor axis
    // ranking is harmless because no item is discarded.
    let mut spread = 1.5 * (gain.upper().sqrt() - gain.lower().max(0.).sqrt());
    let mut axis = None;
    for (j, p) in vector.iter().enumerate() {
        let width = p.upper() - p.lower();
        if width > spread {
            axis = Some(j);
            spread = width;
        }
    }
    let key = |v: &Normal| axis.map_or(v.gain, |j| v.vector[j]).midpoint();
    let split = items.len() / 2;
    items.select_nth_unstable_by(split, |a, b| key(a).total_cmp(&key(b)));
    let (a, b) = items.split_at_mut(split);
    cluster(a, limit / 2, out);
    cluster(b, limit - limit / 2, out);
}
impl Family {
    pub fn from_leaves(mut leaves: Translations) -> Self {
        let singles = leaves.iter().map(|x| (x.gain, x.vector[0])).collect();
        let mut pairs = Vec::with_capacity(leaves.len().min(LIMIT));
        cluster(&mut leaves, LIMIT, &mut pairs);
        pairs.sort_by(|x, y| x.gain.lower().total_cmp(&y.gain.lower()));
        Self { singles, pairs }
    }
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_normal_and_both_signs_of_its_gain_remain_covered() {
        let source = (0..713)
            .map(|i| {
                let x = (i % 11) as f64 / 8.;
                let y = (i % 17) as f64 / 4.;
                let z = ((i * 43) % 109) as f64 / 16.;
                let v = [x - y, y + z, z - x];
                let g = v.iter().map(|v| 0.5 * v * v).sum::<f64>();
                Rc::new(Normal {
                    gain: I::point(g),
                    vector: v.map(I::point).to_vec(),
                })
            })
            .collect::<Vec<_>>();
        let mut items = source.clone();
        let mut cover = vec![];
        cluster(&mut items, 31, &mut cover);
        assert_eq!(cover.len(), 31);
        for x in source {
            assert!(cover.iter().any(|c| {
                c.vector
                    .iter()
                    .zip(&x.vector)
                    .all(|(a, b)| a.contains(b.lower()))
                    && [-8., 0.75, 1.]
                        .into_iter()
                        .all(|t| (I::point(t) * c.gain).contains(t * x.gain.lower()))
            }));
        }
    }
}
