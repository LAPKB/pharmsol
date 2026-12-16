//! Sharp negative quadratic coefficient for f = log Phi. The inverse
//! Mills ratio M=f' is convex, hence c = -f'' decreases. In particular
//! k(t,z) = 2 int_0^1 (1-u) c((1-u)t+u z) du decreases in BOTH
//! endpoints, including z<t. At z=t use the removable value c(t).
//! See the mathematical specification for the proof.
use super::{intersect, tail, I};

#[derive(Clone, Copy)]
struct Contact {
    at: I,
    log: I,
    slope: I,
}
impl Contact {
    fn new(t: f64, norm: I) -> Self {
        let at = I::point(t);
        let (log, slope) = tail::range(at, norm);
        Self { at, log, slope }
    }

    fn curvature(self) -> I {
        let c = self.slope * (self.at + self.slope);
        if !c.is_valid() {
            return I::new(0., 1.);
        }
        intersect(c, I::new(0., 1.))
    }

    fn coefficient(self, z: Self) -> I {
        let delta = z.at - self.at;
        let range = self.curvature().hull(z.curvature());
        if self.at == z.at || !range.is_valid() {
            return range;
        }
        let s = I::point(2.) * (self.log + self.slope * delta - z.log) / delta.square();
        // Ill-conditioned close endpoints, or overflow. Either
        // endpoint curvature remains valid without subtracting log CDFs.
        if s.is_valid() {
            intersect(range, s)
        } else {
            range
        }
    }
}

pub(in super::super) fn contact(t: f64, h: f64, norm: I) -> Option<(I, I, f64)> {
    if t > h || !t.is_finite() || !h.is_finite() {
        return None;
    }
    let center = Contact::new(t, norm);
    let hi = if t == h {
        center
    } else {
        Contact::new(h, norm)
    };
    let k = center.coefficient(hi);
    (k.is_valid() && center.log.is_valid() && center.slope.is_valid()).then_some((
        center.log,
        center.slope,
        k.lower(),
    ))
}

pub(super) fn expand(a: I, z: I, norm: I) -> (I, I, I, I) {
    if !a.is_valid() || !z.is_valid() {
        return (I::INVALID, I::INVALID, I::INVALID, I::INVALID);
    }
    let al = Contact::new(a.lower(), norm);
    let ah = if a.lower() == a.upper() {
        al
    } else {
        Contact::new(a.upper(), norm)
    };
    let zl = Contact::new(z.lower(), norm);
    let zh = if z.lower() == z.upper() {
        zl
    } else {
        Contact::new(z.upper(), norm)
    };
    // The true anchor is uncertain and can lie outside this subcell.
    // Upper and lower endpoint coefficients have opposite order.
    let low = ah.coefficient(zh);
    let high = al.coefficient(zl);
    let k = I::new(low.lower(), high.upper());
    let second = if k.is_valid() {
        intersect(I::point(-0.5) * k, I::new(-0.5, 0.))
    } else {
        I::new(-0.5, 0.)
    };
    (
        al.log.hull(ah.log),
        al.slope.hull(ah.slope),
        second,
        zl.log.hull(zh.log),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_endpoint_orders_and_uncertain_contacts() {
        let norm = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let mut count = 0;
        for t in [
            -70., -18., -7., -1., -0.125, 0., 0.125, 0.625, 2., 5., 15., 32.,
        ] {
            for delta in [
                -32., -8., -0.25, -1e-14, 0., 1e-12, 0.02, 0.25, 4., 16., 48.,
            ] {
                for w in [0., 1e-4, 0.5] {
                    let u = I::new(t - w, t + w);
                    let v = I::new(t + delta - 2. * w, t + delta + w);
                    let (_, _, second, _) = expand(u, v, norm);
                    assert!(second.is_valid() && second.lower() >= -0.5 && second.upper() <= 0.);
                    for p in [u.lower(), t, u.upper()].map(I::point) {
                        let log = p.log_phi();
                        let g = super::super::mills(p, norm);
                        for q in [v.lower(), v.midpoint(), v.upper()].map(I::point) {
                            let true_log = q.log_phi();
                            let evaluated = log + g * (q - p) + second * (q - p).square();
                            assert!(
                                intersect(evaluated, true_log).is_valid(),
                                "{p:?} {q:?} {second:?}"
                            );
                            count += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(count, 3564);
    }

    #[test]
    fn secant_is_tighter_and_contact_is_at_the_far_endpoint() {
        let norm = I::point(0.5) * (I::point(2.) * I::pi()).ln();
        let a = Contact::new(-2., norm);
        let z = Contact::new(2., norm);
        let k = a.coefficient(z);
        assert!(k.lower() > z.curvature().upper() && k.upper() < a.curvature().lower());
        let delta = z.at - a.at;
        let quadratic = a.log + a.slope * delta - I::point(0.5) * k * delta.square();
        assert!(intersect(z.log, quadratic).is_valid());
        assert!(k.upper() - k.lower() < 1e-11);
    }
}
