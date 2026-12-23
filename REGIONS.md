# Regional likelihoods

Enable `regions` to score a parameter vector or bound a parameter box for a deterministic ODE or analytical model. Each result follows the input subject order. Supply bounded real parameters in declaration order and fixed assay errors.

## Build

This feature needs a C11 compiler, GMP and thread-safe MPFR 4.1 or later with thread-local storage. Default builds and `dsl` alone have no such requirement.

- On Debian or Ubuntu, install `build-essential pkg-config libmpfr-dev libgmp-dev`.
- On macOS, install the Command Line Tools and run `brew install pkgconf mpfr gmp`.
- On Windows x64 with MSVC, set `VCPKG_ROOT` to your vcpkg installation and run `vcpkg install mpfr:x64-windows-static-md` with the default Rust C runtime. Set `VCPKGRS_TRIPLET=x64-windows-static-md` if needed.

Outside MSVC, set `PKG_CONFIG_PATH` if MPFR or GMP is outside the `pkg-config` search path. Keep IEEE round-to-nearest and gradual underflow enabled on each worker. Avoid fast-math.

```sh
cargo test -p pharmsol --features regions --lib --test regions
```

## Declare the equation once

`ode_with_source!` returns a native equation and its DSL source. Given `data` and fixed `errors` for the output `cp`, the equation supplies its own source to the regional evaluator.

```rust
use pharmsol::{ode_with_source, regions::RegionalModel};

let (equation, _) = ode_with_source! {
    name: "decay",
    params: [ke, v],
    states: [central],
    outputs: [cp],
    diffeq: |x, _t, dx| {
        dx[central] = bolus[iv] - ke * x[central];
    },
    out: |x, _t, y| { y[cp] = x[central] / v; },
};
let model = RegionalModel::from_equation(&equation, &data, &errors, Default::default())?;
let point = model.at(&[0.35, 8.0])?;
let cell = model.enclose(&[(0.30, 0.40), (7.0, 9.0)])?;
```

Use `RegionalModel::new(source, &data, &errors, config)` for DSL text. The macro supports straight-line scalar expressions, immutable locals, named states and inputs, initialization and supported bolus lags. Arbitrary Rust callbacks require the ordinary simulator. Unsupported equations and invalid inputs return errors.

With the optional `macro-source` feature, the ordinary `ode!` and `analytical!` macros retain source for supported declarations. This feature enables `regions`. It keeps the native simulator and requires no JIT. Check `equation.regional_source().is_some()` to see whether a declaration can provide its source.

Simple arithmetic on declared inputs is supported. A captured constant, external helper or unsupported route can leave the equation without source. In that case the native simulator still works and `RegionalModel::from_equation` returns `RegionError::Unsupported`.

## Use the result

- `at` and `enclose` return a log likelihood enclosure for each subject. All observations for a subject use the same parameter vector. Measured values use Gaussian densities. Below- and above-limit observations use their respective tail probabilities.
- `ode_proposal` provides approximate scores and sensitivities for search. Use `ode_values` for directed point bounds and `ode_patch` for repeated subboxes of one enclosing box.
- `RegionError::Unresolved` means a bound could not be established. Subdivide or retain the uncertainty. Dropping that box can invalidate a global bound.

An enclosure concerns the real equations with the supplied binary64 inputs. A native solver can round differently. In particular, use one recorded time for coincident events. A sample at the time of a bolus precedes delivery. A fitted lag that can change event order can leave a box unresolved.
