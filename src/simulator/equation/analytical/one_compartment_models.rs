use crate::{data::Covariates, simulator::*};

use super::wrap_pmetrics_analytical;

/// Analytical solution for one compartment model.
///
/// # Assumptions
/// - `p` is a vector of length 1 with the value of the elimination constant
/// - `rateiv` is a vector of length 1 with the value of the infusion rate (only one drug)
/// - `x` is a vector of length 1
/// - covariates are not used
pub fn one_compartment(x: &V, p: &V, t: T, rateiv: &V, _cov: &Covariates) -> V {
    let mut xout = x.clone();
    let ke = p[0];

    xout[0] = x[0] * (-ke * t).exp() + rateiv[0] / ke * (1.0 - (-ke * t).exp());
    // dbg!(t, &rateiv, x, &xout);
    xout
}

pub fn pm_one_compartment(x: &V, p: &V, t: T, rateiv: &V, cov: &Covariates) -> V {
    wrap_pmetrics_analytical(x, p, t, rateiv, cov, one_compartment)
}

// Return exp(-rate*t) and the integral of input * exp(-rate*s) over [0,t].
fn decay_and_input(input: f64, rate: f64, t: f64) -> (f64, f64) {
    let z = -rate * t;
    // Includes zero rate. For a subnormal product the relative correction
    // to input * t is below machine precision.
    if z.abs() < f64::MIN_POSITIVE {
        return (1.0, input * t);
    }
    // Compute the smaller of exp(z) and 1-exp(z) directly. Only subtract
    // from one when the result is at least one half.
    let (decay, loss) = if z > -std::f64::consts::LN_2 {
        let loss = -z.exp_m1();
        (1.0 - loss, loss)
    } else {
        let decay = z.exp();
        (decay, 1.0 - decay)
    };
    let steady = input / rate;
    let amount = if steady.is_infinite() {
        // A finite infusion interval need not have a representable steady state.
        input * (loss / rate)
    } else {
        steady * loss
    };
    (decay, amount)
}

// Split only subnormal decays. Multiplying the initial amount between
// the two halves can preserve a representable result even if exp(z) is zero.
fn decay_parts(z: f64, decay: f64) -> (f64, f64) {
    if decay < f64::MIN_POSITIVE {
        let half = (0.5 * z).exp();
        (half, half)
    } else {
        (1.0, decay)
    }
}

// Keep the original arithmetic for unsupported inputs. In particular, the
// zero-rate limit must not hide a rate derived from an invalid volume.
pub(super) fn legacy_absorption(x: &V, ka: f64, ke: f64, t: T, rate: f64) -> V {
    let mut xout = x.clone();
    let gut = (-ka * t).exp();
    let central = (-ke * t).exp();
    xout[0] = x[0] * gut;
    xout[1] =
        x[1] * central + rate / ke * (1.0 - central) + ((ka * x[0]) / (ka - ke)) * (central - gut);
    xout
}

/// Analytical solution for one compartment model with first-order absorption.
/// Includes coincident and zero rates for finite nonnegative rates and time.
///
/// # Assumptions
/// - `p` is a vector of length 2 with ka and ke in that order
/// - `rateiv` is a vector of length 1 with the value of the infusion rate (only one drug)
/// - `x` is a vector of length 2
/// - covariates are not used
pub fn one_compartment_with_absorption(x: &V, p: &V, t: T, rateiv: &V, _cov: &Covariates) -> V {
    let ka = p[0];
    let ke = p[1];
    if !(ka >= 0.0 && ke >= 0.0 && t >= 0.0 && ka.is_finite() && ke.is_finite() && t.is_finite()) {
        return legacy_absorption(x, ka, ke, t, rateiv[0]);
    }
    let mut xout = x.clone();

    // Split off the slower exponential. The remaining exponent is
    // nonpositive for either rate order. At ka == ke this gives ka*t*exp(-ka*t).
    let (low, high) = if ka < ke { (ka, ke) } else { (ke, ka) };
    let gap = high - low;
    let (relative, gain) = decay_and_input(ka, gap, t);
    let (base, infused) = if rateiv[0] == 0.0 {
        ((-low * t).exp(), 0.0)
    } else {
        let (decay, amount) = decay_and_input(rateiv[0], ke, t);
        (if ka < ke { (-ka * t).exp() } else { decay }, amount)
    };
    let slow = decay_parts(-low * t, base);
    let (scale, slow_decay) = slow;
    let fast = decay_parts(-high * t, base * relative);
    let (gut, central) = if ka < ke { (slow, fast) } else { (fast, slow) };
    let fraction = gain * slow_decay;
    let absorbed = if fraction.is_normal() || ka == 0.0 {
        x[0] * scale * fraction
    } else {
        // At extreme scales the fraction can overflow or underflow before
        // it is multiplied by the dose. Scale the input first when possible.
        let amount = x[0] * scale;
        let input = amount * ka;
        if input.is_normal() {
            decay_and_input(input, gap, t).1 * slow_decay
        } else {
            decay_and_input(amount, gap, t).1 * ka * slow_decay
        }
    };
    xout[0] = x[0] * gut.0 * gut.1;
    xout[1] = x[1] * central.0 * central.1 + infused + absorbed;

    xout
}

pub fn pm_one_compartment_with_absorption(x: &V, p: &V, t: T, rateiv: &V, cov: &Covariates) -> V {
    wrap_pmetrics_analytical(x, p, t, rateiv, cov, one_compartment_with_absorption)
}

#[cfg(test)]
mod tests {
    use super::super::tests::SubjectInfo;
    use super::{one_compartment, one_compartment_with_absorption};
    use crate::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_one_compartment() {
        let infusion_dosing = SubjectInfo::InfusionDosing;
        let subject = infusion_dosing.get_subject();

        let ode = equation::ODE::new(
            |x, p, _t, dx, b, rateiv, _cov| {
                fetch_params!(p, ke, _v);

                dx[0] = -ke * x[0] + rateiv[0] + b[0];
            },
            |_p, _t, _cov| lag! {},
            |_p, _t, _cov| fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                fetch_params!(p, _ke, v);
                y[0] = x[0] / v;
            },
        )
        .with_nstates(1)
        .with_ndrugs(1)
        .with_nout(1);

        let analytical = equation::Analytical::new(
            one_compartment,
            |_p, _t, _cov| {},
            |_p, _t, _cov| lag! {},
            |_p, _t, _cov| fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                fetch_params!(p, _ke, v);
                y[0] = x[0] / v;
            },
        )
        .with_nstates(1)
        .with_ndrugs(1)
        .with_nout(1);

        let op_ode = ode
            .predict(&subject, &crate::parameters::dense([0.1, 1.0]))
            .unwrap();
        let op_analytical = analytical
            .predict(&subject, &crate::parameters::dense([0.1, 1.0]))
            .unwrap();

        let pred_ode = &op_ode.flat_predictions()[..];
        let pred_analytical = &op_analytical.flat_predictions()[..];

        println!("ode: {:?}", pred_ode);
        println!("analitycal: {:?}", pred_analytical);

        for (&od, &an) in pred_ode.iter().zip(pred_analytical.iter()) {
            assert_relative_eq!(od, an, max_relative = 1e-4, epsilon = 1.0,);
        }
    }

    #[test]
    fn test_one_compartment_with_absorption() {
        let oral_infusion_dosing = SubjectInfo::OralInfusionDosage;
        let subject = oral_infusion_dosing.get_subject();

        let ode = equation::ODE::new(
            |x, p, _t, dx, b, rateiv, _cov| {
                fetch_params!(p, ka, ke, _v);

                dx[0] = -ka * x[0] + b[0];
                dx[1] = ka * x[0] - ke * x[1] + rateiv[0] + b[1];
            },
            |_p, _t, _cov| lag! {},
            |_p, _t, _cov| fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                fetch_params!(p, _ka, _ke, v);
                y[0] = x[1] / v;
            },
        )
        .with_nstates(2)
        .with_ndrugs(2)
        .with_nout(1);

        let analytical = equation::Analytical::new(
            one_compartment_with_absorption,
            |_p, _t, _cov| {},
            |_p, _t, _cov| lag! {},
            |_p, _t, _cov| fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                fetch_params!(p, _ka, _ke, v);
                y[0] = x[1] / v;
            },
        )
        .with_nstates(2)
        .with_ndrugs(2)
        .with_nout(1);

        let op_ode = ode
            .predict(&subject, &crate::parameters::dense([1.0, 0.1, 1.0]))
            .unwrap();
        let op_analytical = analytical
            .predict(&subject, &crate::parameters::dense([1.0, 0.1, 1.0]))
            .unwrap();

        let pred_ode = &op_ode.flat_predictions()[..];
        let pred_analytical = &op_analytical.flat_predictions()[..];

        println!("ode: {:?}", pred_ode);
        println!("analitycal: {:?}", pred_analytical);

        for (&od, &an) in pred_ode.iter().zip(pred_analytical.iter()) {
            assert_relative_eq!(od, an, max_relative = 1e-4, epsilon = 1.0);
        }
    }
}
