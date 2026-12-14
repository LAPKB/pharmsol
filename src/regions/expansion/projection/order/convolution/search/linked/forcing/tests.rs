use super::super::bin;
use super::*;

#[test]
fn signed_chords_cover_interior_knots_and_both_extrapolated_sides() {
    let times = [0.125, 0.5, 1.5, 2., 4.5, 6., 9.];
    let samples = times.map(|time| Sample {
        time,
        y: time,
        variance: I::ONE,
    });
    for n in [1, 3] {
        let mut grid = Grid::new(&samples, 0., n).unwrap();
        grid.all_poles = true;
        let poles = vec![I::new(0.125, 0.375); n];
        let p = grid.profile(&poles).unwrap();
        for (u, v) in [(0, 6), (2, 4), (2, 2)] {
            let (a, b) = (grid.ends[u], grid.ends[v]);
            for h in [0.7, 1., 2.8] {
                let actual = |t: f64| {
                    if n == 1 {
                        -0.25 * h * t
                    } else {
                        h * ((0.5 * t * t).ln() - 0.25 * t)
                    }
                };
                let x = I::point(actual(times[u])) + I::new(-0.02, 0.01);
                let y = I::point(actual(times[v])) + I::new(-0.01, 0.03);
                for (j, &idx) in grid.ends.iter().enumerate() {
                    let bridge = Bridge::new(&grid, &p, a, b, idx);
                    let degree = I::new(h, h + 0.125);
                    let val = bridge
                        .value(x, y, degree * p.origin, degree, p.value[idx])
                        .unwrap();
                    let truth = actual(times[j]);
                    assert!(
                        val.lower() <= truth + 1e-12 && val.upper() >= truth - 1e-12,
                        "{u} {v} {j} {truth} {val:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_common_mark_covers_an_exact_trajectory_but_not_sustained_saturation() {
    // At k=hλ, inhibition odds exp(-kt) give the closed form
    // D=exp(-kt)[log(1+exp(kt))-log 2]. The terminal rate, both
    // logits and the baseline are deliberately on grid boundaries.
    let samples = [0., 0.25, 1.5, 3., 4.5, 8., 12.].map(|time: f64| {
        let x = 0.5 * time;
        let d = (-x).exp() * ((1. + x.exp()).ln() - 2f64.ln());
        Sample {
            time,
            y: 10. * (1. - d),
            variance: I::ONE,
        }
    });
    let mut grid = Grid::new(&samples, 0., 1).unwrap();
    grid.all_poles = true;
    let poles = vec![I::new(0.125, 0.375)];
    let profile = grid.profile(&poles).unwrap();
    let rate = I::new(0.25, 1.);
    let root = Leaf {
        range: [I::new(-10., 10.), I::new(0.5, 3.), rate],
        poles,
        profile,
        margin: None,
        translation: None,
        gain: 0.,
        id: 0,
    };
    let mut table = Linked {
        rate_domain: rate,
        base_domain: I::new(8., 12.),
        rates: vec![0.5],
        cells: vec![[f64::INFINITY; BASES]; 2 * ODDS * ODDS],
    };
    let actual = (ODDS + bin(-0.75)) * ODDS + bin(-2.25);
    let far = 2 * ODDS * ODDS - 1;
    table.cells[actual] = [0.; BASES];
    table.cells[far] = [0.; BASES];
    let bands = std::array::from_fn(|j| {
        let lo = 8. + 4. * j as f64 / BASES as f64;
        I::new(lo, lo + 4. / BASES as f64)
    });
    table.tighten(&grid, &root, &samples, [grid.ends[2], grid.ends[4]], bands);
    for j in [BASES / 2 - 1, BASES / 2] {
        assert!(table.cells[actual][j] < 1e-15, "{:?}", table.cells[actual]);
        assert!(table.cells[far][j] > 1., "{:?}", table.cells[far]);
    }
}
