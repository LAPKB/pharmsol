//! Synthetic fixed schedules. Timing is single-threaded and excludes DSL
//! compilation and preparation of the synthetic event lists.
use super::I;
use crate::regions::RegionalModel;
use crate::{
    AssayErrorModel as Error, AssayErrorModels as Errors, Data, ErrorPoly, Subject,
    SubjectBuilderExt,
};

const ODE: &str = r#"
name = multi_schedule
kind = ode
params = size, speed, threshold
covariates = body
states = amount
outputs = cp
volume = size * body / 80.0
level = max(amount,0.0) / volume
dx(amount) = infusion(iv) - speed * pow(body / 80.0,0.75) * level / (threshold + level)
out(cp) = amount / volume
"#;

fn make() -> RegionalModel {
    let subjects = (0..88)
        .map(|i| {
            let w = 40. + (i as f64) * 0.75;
            let mut patient = Subject::builder(format!("S{i}")).covariate("body", 0., w);
            let interval = [8., 12., 18.][i % 3];
            let base = 200. + 50. * ((i % 7) as f64);
            for j in 0..7 {
                let change = match i % 4 {
                    2 => (j % 2) as f64,
                    3 => j as f64,
                    _ => 0.,
                };
                patient = patient.infusion(interval * (j as f64), base + change * 12.5, "iv", 1.);
            }
            let sample = interval * 6. + [0.75, 1.25, 2.5, 4., 6.][i % 5];
            patient
                .observation(sample, 1. + (i % 8) as f64, "cp")
                .build()
        })
        .collect();
    let errors = Errors::new()
        .add(
            "cp",
            Error::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )
        .unwrap();
    RegionalModel::new(ODE, &Data::new(subjects), &errors, Default::default()).unwrap()
}

fn cell(i: usize) -> [(f64, f64); 3] {
    let k = [1., 10., 40., 200., 500.][i % 5];
    let b = [15., 42., 100., 250.][i % 4];
    [(1., 1.), (b * 0.98, b * 1.02), (k * 0.98, k * 1.02)]
}

#[test]
#[ignore = "88 synthetic subjects, 7 infusions, one reading, 20 parameter boxes"]
fn mixed_schedule_cpu() {
    let m = make();
    let _ = m.ode_screen(&cell(0)).unwrap().unwrap();
    let start = std::time::Instant::now();
    for i in 0..20 {
        let logs = m.ode_screen(&cell(i)).unwrap().unwrap();
        assert_eq!(logs.len(), 88);
        std::hint::black_box(logs);
    }
    eprintln!("88x7, 20 boxes: {:?}", start.elapsed());
}

#[test]
fn mixed_schedule_bounds_cover_singleton_replay() {
    let m = make();
    for i in [0, 2, 7, 9, 13, 16] {
        let bounds = cell(i);
        let region = m.ode_screen(&bounds).unwrap().unwrap();
        assert_eq!(region.len(), 88);
        for (rate, threshold) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)] {
            let select = |(l, h): (f64, f64), j: usize| [l, h, l.midpoint(h)][j];
            let site = [1., select(bounds[1], rate), select(bounds[2], threshold)];
            let point = m.ode_screen(&site.map(|p| (p, p))).unwrap().unwrap();
            let reference = m.ode_values(&site).unwrap().0;
            for ((p, q), r) in point.iter().zip(region.iter()).zip(reference) {
                for s in [p, q] {
                    assert!(
                        s.lower() <= r.upper() && s.upper() >= r.lower(),
                        "{site:?} {s:?} vs {r:?}"
                    );
                }
                let width = |v: &I| v.upper() - v.lower();
                assert!(width(p) < 1e-8 * (1. + p.magnitude()), "{site:?}: {p:?}");
            }
        }
    }
}

#[test]
fn cached_and_fresh_fields_agree_exactly() {
    use super::{Action, Plan, Scratch, Screen};
    let m = make();
    let map = m.scalar_map.as_ref().unwrap();
    let params = cell(6).map(|(l, h)| I::new(l, h));
    let mut cached = Screen {
        model: &m,
        map,
        params: &params,
        last: Vec::new(),
        scratch: Scratch::for_box(&params),
    };
    let mut count = 0;
    for (_, plans) in &m.subjects {
        for plan in plans {
            let Plan::Fixed(t) = plan else {
                panic!("expected a fixed schedule")
            };
            let mut x = I::ZERO;
            for event in &t.actions {
                if let Action::Advance(at, to) = event {
                    let h = to.range() - at.time.range();
                    let fresh = map.compare(&m.equations.rhs, at, &params, h, x).unwrap();
                    assert_eq!(cached.advance(at, h, x), Some(fresh));
                    // Same start and duration also exercises the endpoint hit.
                    assert_eq!(cached.advance(at, h, x), Some(fresh));
                    x = fresh;
                    count += 1;
                }
            }
        }
    }
    assert!(count >= 88 * 13);
}
