//! A profile is a vector of nonnegative loss lower bounds, indexed by
//! subject. A trajectory of the anchor visits some marked nuisance cell.
//! For every other local subject, use its smallest loss over cells
//! compatible with THAT mark. To keep the profiles small we group marks,
//! rounding each coordinate to the *minimum* in its group. Neither the
//! choice of split nor the order of the profiles enters the proof.

struct Group {
    indices: Vec<usize>,
    axis: usize,
    cut: f64,
    score: f64,
}

impl Group {
    fn new(indices: Vec<usize>, columns: &[(usize, Vec<f64>)], starts: &[f64]) -> Self {
        let mut axis = 0;
        let mut cut = 0.;
        let mut score = 0.;
        // Heuristic diameter in exp(-excess/2). Prefer resolving
        // low anchor losses where a leader can matter most.
        let mut weight = 1.;
        for (j, ((_, col), &start)) in columns.iter().zip(starts).enumerate() {
            let (mut lo, mut hi) = (f64::INFINITY, 0f64);
            for &idx in &indices {
                lo = lo.min(col[idx]);
                hi = hi.max(col[idx]);
            }
            if j == 0 {
                weight = ((start - lo) * 0.25).exp();
            }
            if lo >= hi {
                continue;
            }
            let width = ((start - lo) * 0.5).exp() - ((start - hi) * 0.5).exp();
            let candidate = weight * width * if j == 0 { 1.5 } else { 1. };
            if candidate > score {
                let t = lo - 2. * (0.5 + 0.5 * ((lo - hi) * 0.5).exp()).ln();
                cut = if t < hi && t >= lo { t } else { lo };
                score = candidate;
                axis = j;
            }
        }
        Self {
            indices,
            axis,
            cut,
            score,
        }
    }
}

pub(super) fn compress(n: usize, columns: &[(usize, Vec<f64>)]) -> Vec<Vec<f64>> {
    let Some((_, a)) = columns.first() else {
        return vec![];
    };
    if columns.iter().any(|(i, col)| {
        *i >= n || col.len() != a.len() || col.iter().any(|x| *x < 0. || x.is_nan())
    }) {
        return vec![];
    }
    let indices = (0..a.len())
        .filter(|&j| a[j].is_finite())
        .collect::<Vec<_>>();
    if indices.is_empty() {
        return vec![];
    }
    let starts = columns
        .iter()
        .map(|(_, v)| indices.iter().map(|&j| v[j]).fold(f64::INFINITY, f64::min))
        .collect::<Vec<_>>();
    let mut groups = vec![Group::new(indices, columns, &starts)];
    while groups.len() < 12 {
        let Some((idx, _)) = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.score > 1e-4)
            .max_by(|a, b| a.1.score.total_cmp(&b.1.score))
        else {
            break;
        };
        let Group {
            indices, axis, cut, ..
        } = groups.swap_remove(idx);
        let (left, right): (Vec<_>, Vec<_>) = indices
            .into_iter()
            .partition(|&j| columns[axis].1[j] <= cut);
        for ids in [left, right] {
            if !ids.is_empty() {
                groups.push(Group::new(ids, columns, &starts));
            }
        }
    }
    let mut out: Vec<Vec<f64>> = vec![];
    for group in groups {
        let mut v = vec![0.; n];
        for (i, col) in columns {
            v[*i] = group
                .indices
                .iter()
                .map(|&j| col[j])
                .fold(f64::INFINITY, f64::min);
        }
        // A smaller vector gives larger upper coefficients for every
        // possible price. Preserve at least one copy of coincident rows.
        let dominates = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(a, b)| a <= b);
        if out.iter().any(|x| dominates(x, &v)) {
            continue;
        }
        out.retain(|x| !dominates(&v, x));
        out.push(v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mutually_exclusive_penalties_stay_on_distinct_rows() {
        let columns = [
            (0, vec![4., 0., 0., 5.]),
            (1, vec![0., 4., 0., 5.]),
            (2, vec![0., 0., 4., 5.]),
        ];
        let rows = compress(3, &columns);
        assert_eq!(rows.len(), 3);
        for i in 0..3 {
            let mut expected = vec![0.; 3];
            expected[i] = 4.;
            assert!(rows.contains(&expected));
        }
    }

    #[test]
    fn compression_covers_every_mark_including_empty_peer_cells() {
        let mut state = 1u64;
        let mut sample = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let d = state >> 56;
            if d < 30 {
                f64::INFINITY
            } else {
                (d as f64 / 64.).powi(3)
            }
        };
        let columns = [1, 4, 0, 6].map(|i| (i, (0..4096).map(|_| sample()).collect::<Vec<_>>()));
        let rows = compress(7, &columns);
        assert!(!rows.is_empty() && rows.len() <= 12);
        for j in 0..4096 {
            if columns[0].1[j].is_finite() {
                assert!(rows
                    .iter()
                    .any(|v| columns.iter().all(|(i, c)| v[*i] <= c[j])));
            }
        }
        assert!(rows.iter().all(|r| r[2] == 0. && r[3] == 0. && r[5] == 0.));
    }
}
