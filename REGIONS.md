# Regional trajectory bounds

The optional `regions` feature scores one location or bounds a whole parameter box using the same model, patients and fixed assay. The intended consumer is a population optimizer. It needs one result per patient in a fixed order.

The model author supplies the usual DSL equations. There are no user derivatives, hand-written differential inequalities or Enzyme dependencies. The evaluator propagates truncated Taylor series automatically, which is a form of forward-mode automatic differentiation. It also bounds the omitted terms. A gradient at the center alone would leave the rest of the box unchecked.

## Use

```rust
use pharmsol::regions::{Integration, RegionalModel};

let model = RegionalModel::new(source, &data, &errors, Integration::default())?;
let point = model.at(&[0.35, 8.0])?;
let cell = model.enclose(&[(0.3, 0.4), (7.0, 9.0)])?;
let names = model.parameters();
```

Use stable Rust with a C compiler, `pkg-config`, GMP development headers and a thread-safe MPFR build with TLS, version 4.1 or later. These extra numerical dependencies apply only to `regions`. Neither the JIT nor a nightly compiler is required. The optional `dsl` feature lets the tests check agreement with the ordinary runtime.

```sh
cargo test -p pharmsol --features regions --lib --test regions
cargo test -p pharmsol --features regions,dsl --lib --test regions
```

## Declaring an ODE once in Rust

An opt-in wrapper returns the ordinary model and the corresponding text for the regional engine. It works without the JIT.

```rust
use pharmsol::{ode_with_source, regions::RegionalModel};

let (native, source) = ode_with_source! {
    name: "saturable",
    params: [v, vmax, km],
    states: [central],
    outputs: [cp],
    diffeq: |x, _t, dx| {
        let c = x[central] / v;
        dx[central] = infusion[iv] - vmax*c/(km+c);
    },
    out: |x, _t, y| { y[cp] = x[central]/v; },
};
let model = RegionalModel::new(source, &data, &errors, Default::default())?;
let bounds = [(0.8, 1.2), (0.4, 0.6), (0.6, 0.9)];
let anchor = [1.0, 0.5, 0.75];
let (per_patient, steps) = model.ode_values(&anchor)?;
let patch = model.ode_patch(&bounds, &anchor)?;
let scores = patch.scores(&bounds)?;
```

`ode_with_source!` accepts a straight-line subset of the native declaration. Use immutable scalar locals, statically named states and labels, bolus and infusion inputs, optional initialization and a single `lag!` expression. Allowed scalar operations include real arithmetic, `exp`, `ln`, `sqrt`, `sin`, `cos`, `min`, `max`, `powf` and positive literal `powi` through 16. Use floating literals such as `1.0`. Model identifiers share a closed namespace. Each state derivative and each output needs one assignment. The compiler checks the generated DSL and its layout before emitting the pair. Unsupported statements, hidden functions, dynamic indices and ambiguous bindings produce errors. Some valid formulas, especially those with nonsmooth operations, may still fail during enclosure. The ordinary `ode!` interface remains available separately.

A direct DSL declaration also works. The integer subset requires a proven absolute bound of $2^{53}$ on intermediate arithmetic. This avoids silently comparing exact reals to wrapped integers. Use explicit real variables for continuous parameters.

The ordinary model and its regional counterpart share a mathematical declaration. They can differ numerically. A parameter, a literal and a declared numeric constant enter the proof as their binary64 values. The regional compiler preserves arithmetic inside a real equation, including arithmetic on literal operands. For example, `(1.0 + 1e17) - 1e17` is one in real arithmetic and can be zero in a binary64 simulation. A lag `0.1 + 0.2` and a sample at `0.30000000000000004` can also have different event ordering. An ambiguous interval comparison may return an unresolved clock instead of treating a rounded time as an exact tie. For fixed study calendars use a single recorded time whenever two events are meant to coincide. Separate DSL files and hand-written closures still require an independent check that they specify the same problem.

### Second-order parameter enclosures

`ode_values` scores a single physical location with directed bounds. `ode_patch` propagates a value, first derivatives at the anchor and a symmetric quadratic remainder. At the anchor of a smooth cell, the second jet encloses the half Hessian there. At any other point the quadratic must enclose the **finite change** from the anchor. Its matrix entries need not enclose the Hessian at that point. In `OdeScore`, `log` is a quadratic enclosure and `bound` is an independent range. The packed order is $(0,0),(0,1),\ldots,(1,1),(1,2),\ldots$. Double off-diagonal terms when evaluating the quadratic. Use `patch.scores` to tighten many subcells without repeating the integration. A nonsmooth singleton can have a valid scalar score and no derivative.

A smooth nonlinear segment uses normalized time coefficients, a validated state tube and a directed bound for the next term. The compiler can also recognize linear evolution, a scalar rational field or a separable positive startup and select a cheaper verified rule. For fixed calendars, `ode_circuit` compiles acyclic affine transfers. `ode_circuit_panels` reduces time uncertainty when a rate or covariate varies over a segment. A structural shortcut is optional. Its absence gives no information about the likelihood. `ode_proposal` is an ordinary floating-point trial simulator. Only the separately enclosed physical likelihood and the region scores support a bound.

For an eligible smooth system with up to four states, the verified solver can also enclose the continuous residual of a collocation polynomial. It normally prefers Taylor integration on short, nonstiff intervals because this yields tighter bounds on parameter changes. If that path fails to enclose a parameter region after deferring the alternative, restart the affected occasion once with short collocation panels enabled. Roll back its partial readings, shared calendar entries, trajectory and mesh state. All earlier occasions remain intact. Charge both attempts to the same budget. On a successful patch, `OdePatch::retries()` counts repeated occasions and `OdePatch::attempts()` includes the work of both passes. A second patient sharing the trajectory does not double either counter. An invalid observation or assay does not select a different integration rule. Neither a failed first pass nor a second failure supplies a valid likelihood. An unresolved region must be split, bounded by a different proof or reported as unresolved.

For example, the inverse of $1+p$ about $p=0$ has the exact expansion $1-p+p^2/(1+p)$. At $p=1$ the remainder coefficient is $1/2$ and the half Hessian is $1/8$. Use the expansion as a whole. Entrywise intersections of different valid remainder matrices can lose coverage.

The optional `RegionalModel::with_ode_patch_control(Default::default())` permits larger local time remainders on wide parameter cells. With default controls, limit the general Taylor degree to five and use the larger of the ordinary target and $\min(10^{-4},10^{-3} R^2)$, where $R$ is the largest physical change radius divided by the greater of one and the magnitude of the corresponding parameter at the anchor. A radius below $10^{-10}$ keeps the original settings. This schedule affects the work and the width of the returned intervals. Every accepted step still includes the complete directed remainder. It leaves `ode_values` and numerical proposals unchanged.

`ode_patch_subset` and `ode_chart_subset` calculate only the strictly increasing list of requested patients. A full-population bound must still account for every other patient over the entire region. `ode_response_pair` looks for parameter changes that rescale two sets of readouts independently. `ode_projection` can remove outputs after checking the dependencies of all retained equations. `ode_impulse_cone` can recognize a positive compartment graph and supply bounds on its input histories. An unavailable shortcut leaves the general integration route in place.

## What an enclosure means

Write a site in the box as $\theta=c+h\odot u$, with midpoint $c$, half widths $h$ and $-1\le u_j\le1$. The same vector $u$ is used through all states, events, occasions and patients. Each `LogPlane` returns $a,b,e,H$ such that

$$
a+b^\top u-e\ \le\ \log k_i(\theta)\ \le\ \min(a+b^\top u+e,H).
$$

Here $k_i$ is the patient's complete conditional likelihood. `tangent` can supply another one-sided log upper bound. `proposal` is a numerical suggestion only. The singleton call uses a box with zero widths. The intervals refer to the real-valued equations with binary64 inputs, declared interpolation coefficients, resolved fixed schedule and fixed assay SDs. An approximate solution from an independent integrator can lie outside an enclosure of the exact solution.

### Propagation and rounding

- Each scalar carries an interval intercept and interval slope coefficients. Products retain linear terms and enclose cross terms in the intercept. Unary functions use a range remainder. The final plane transfers coefficient uncertainty into $e$.
- Each smooth ODE segment first needs a state tube $X$ with $X_0+[0,\Delta t]f(T,X,\Theta)$ strictly inside $X$. On a domain where the right side is smooth this gives existence through the step and prevents a first exit. A failed trial is bisected. Integration uses normalized derivatives through order $p$ at the start. The next coefficient is recomputed over the whole tube and multiplied by $\Delta t^{p+1}$. This interval is added to the solution on **every** accepted step. State remainders are temporarily lifted to local affine coordinates so stable flows can cancel part of the old error.
- The default time order is 8. The local remainder target is $10^{-12}\max(1,|x_j|_{\max})$ in each state. There are at most 8,192 attempted steps per patient and evaluation. These settings control effort. The returned interval determines the attainable accuracy. There is also a depth limit of 32 for time bisection.
- Scalar one-compartment decay without an active infusion uses one exponential. The general implementation for the 12 built-in one-, two- and three-compartment analytical structures uses an augmented matrix exponential for the constant infusion term. The matrix is scaled to infinity norm at most one half. With scaled norm $r$, the tail after degree 16 is at most $(r^{17}/17!)/(1-r/18)$. Interval squaring restores the duration. Equal rate constants require no special cancellation formula.
- Basic binary64 arithmetic is padded outwards. A small C shim calls MPFR with directed rounding for elementary functions. It checks thread-local MPFR limits and exact binary64 input conversion before use. A narrowed exponent range can round a nonzero argument to zero even with 128 precision bits. The shim rejects this environment and the table exponential also returns an invalid interval. Check `rounding_supported()` on every worker and leave the arithmetic environment unchanged. Very small Gaussian probabilities use log-domain Mills bounds. The feature requires normal IEEE rounding and gradual underflow on each worker. Keep fast-math disabled.

### Events and observations

The ordinary schedule resolver supplies event ordering, including a sample before a simultaneous bolus. Continuous pieces are separated at doses, infusion starts and ends, observations and the necessary covariate knots. Piecewise linear and held covariates, repeated occasions, multiple outputs, overlapping constant infusions and bolus availability are supported. The ODE starts at its first resolved event. Analytical initialization uses time zero and structural inputs refresh at the corresponding runtime segment boundaries.

Each constant infusion uses the same binary64 end time and rate as the
ordinary simulator. A large time origin can change the represented
duration substantially. Before fitting, the regional compiler checks
the interval for end minus start and for that interval times the
represented rate. It rejects the schedule if it cannot verify relative
errors of at most $2^{-26}$ against the nominal duration and amount of
each individual infusion. For a zero amount it requires exact zero. This
is a numerical precision guard before any accumulation of overlapping
rates. It is separate from the LL tolerance. Check units, time origin
and any dependence on absolute time before revising a schedule.
Regional errors identify patients and occasions by zero-based position
in the input. Preserve the private row mapping when investigating a failure.

A fitted bolus lag is evaluated at scheduled dosing time. Availability is evaluated at delivery. Moving dose times and durations carry their original parameter coordinates through integration. A normalized dyadic clock subdivides the same physical fraction of each candidate's segment. A possible change of event ordering can make the box unresolved. For direct fitted lags, `ode_breaks` identifies supported event cuts. The second-order routine can prove a common one-sided extension through a tie if the measurement and the jump commute. Other switches can prevent a finite bound. At equal times sampling precedes a bolus. The regional dose clock preserves a nonzero lag smaller than one unit in the last place of the scheduled time. An ordinary rounded schedule can put that event on a different side of a tie.

The assay SD is the ordinary observation-based value, including row overrides. Missing observations and outputs marked as ignored do not contribute. The likelihood uses a Gaussian density for measured values, $\Phi((y-\mu)/\sigma)$ for BLOQ and $\Phi((\mu-y)/\sigma)$ for ALOQ. A nonpositive SD or an estimated error factor is rejected. If SD depends on the observation itself, the calculation defines a fixed fitting criterion. It need not integrate to one as a density over future observations.

For a standardized residual $z$, both $-z^2/2$ and $\log\Phi(z)$ are concave. The latter has second derivative equal to the variance of a standard normal truncated above $z$ minus one. That second derivative lies in $[-1,0]$. Thus the tangent at **any** finite trial residual is an upper bound. The code recomputes the tangent with outward arithmetic and adds all the row slopes before maximizing. A poor projection can weaken the bound but cannot provide false evidence of convergence.

### A joint move along a correlated parameter direction

Let $z=a+Bu$ be the vector of approximate standardized residuals, with independent interval radii $e_i$. For a measured row use the closest value to zero in $[z_i-e_i,z_i+e_i]$. For a censored row, after reversing the sign for ALOQ, use $z_i+e_i$. Write $f_i$ for the log density or log probability evaluated at that optimistic residual. Each $f_i$ is concave with a 1-Lipschitz derivative, including where a measured residual enters or leaves the zero-penalty interval.

Put $g_i=f_i'(a_i)$. A lower quadratic model for the **relaxed** improvement is $g^T B u - \|Bu\|^2/2$. Maximizing it amounts to minimizing $\|Bu-g\|^2$. The implementation scales the columns by their Euclidean norms and uses at most 12 conjugate-gradient least-squares steps, stopping at the first face of the box. It uses products by $B$ and its transpose, with no dense inverse. At most 12 forward or reverse coordinate sweeps then refine the constrained move. Each sweep has work proportional to the number of residuals times the number of parameters. The Gaussian tail slope used to choose a site may be approximate. Only the separately enclosed tangent contributes to the proof.

### Identifying inputs for a replay

`RegionalModel::replay_fingerprint()` returns a SHA-256 digest of the declared
source, ordered input data, assay models, any output projection and the
integration and patch settings. It distinguishes missing values and the
individual floating-point bit patterns of ignored observations. It is
deliberately strict. Even a change to whitespace in the source can change
this digest. Keep the original data and model privately, with the exact
software versions and dependency locks. A matching digest alone cannot
authenticate a result or establish numerical correctness.

### Execution contract

`enclose_batch` takes independent boxes and returns indexed results in the input order, including failures. Both boxes and patients use the active Rayon pool. Patient order and the first reported error are independent of completion order. Reuse an existing pool when processing many fits. One worker gives a serial run. The caller owns the population, all weights and the subdivision history.

### Limits

The supported DSL is a deterministic scalar expression graph with fixed state layout and statically resolved indices. It includes algebra, exponentials, logs, positive-domain powers, integer powers, trigonometric functions, sigmoid, logit, and Hill effects with positive half-effect concentration. Static branches can take the hull of both possibilities. A time Taylor step must resolve branches throughout the tube. Evaluating an unsafe expression on either branch may therefore conservatively fail.

Stochastic equations, statement control flow, dynamically indexed states and external model utilities need separate treatment. Stiff or unstable dynamics, singular parameters, non-smooth switches, exponent range limits and wide boxes can prevent a finite bound. `Unsupported`, `Invalid` and `Unresolved` are explicit failures. They never mean zero likelihood. Numerical safety is conditional on the implementation, libraries and arithmetic assumptions above. Selected mathematical identities have been checked separately in Lean. The Rust implementation and its floating-point contract have no end-to-end machine-checked proof.
