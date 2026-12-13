# Plan: discrete (categorical) covariates

Status: proposal, targeting v0.32.0. File references are to v0.31.0 (`1b57114`).

## 1. Principles

1. **Data holds labels, the model owns the codes.** A categorical value in data is a validated label (`"male"`). The model declares the ordered levels, and code `i` is `levels[i]`. Codes never depend on the data, so they cannot drift between datasets or subjects.
2. **One kind per covariate.** Each covariate is numeric or categorical, set when it is created. Mixing the two kinds is an error. A numeric covariate never turns categorical silently.
3. **Categoricals are steps.** Categoricals are always LOCF and right-continuous. The type system makes linear interpolation of a category impossible to construct.
4. **Data errors come out before integration.** Unknown level, wrong kind and missing declared covariate are typed errors, raised before the solver runs. They never become NaN or a silent default level.
5. **The numeric path is unchanged.** Model fn-pointer signatures, the JIT `*const f64` ABI, solver breakpoint logic, numeric `fetch_cov!`, the numeric hash and the numeric JSON all stay the same.
6. **Typed reads in models.** A model reads a categorical as a Rust enum (exhaustive `match`, no arithmetic) or in the DSL as an exhaustive `match sex { "female" => .., "male" => .. }` or a checked `sex == "male"`. There is no reference level.

Non-goals for 0.32:
- Ordinal levels.
- One-hot slots in the ABI.
- Making the declared interpolation authoritative for continuous covariates.
- Changes to the PMcore parameter space.

## 2. Design

### 2.1 Shared vocabulary: `pharmsol-dsl/src/levels.rs` (new)

This lives in pharmsol-dsl because pharmsol already depends on it (`=0.31.0`) and `CovariateInterpolation` is already there. pharmsol re-exports it under `pharmsol::data` and in the prelude.

```rust
/// Validated label: non-empty, no surrounding whitespace, no control chars.
/// Exact, case-sensitive equality. Cheap to clone. "NA" and "." are valid here;
/// only the Pmetrics writer rejects them.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Level(Arc<str>);
impl Level { pub fn new(s: impl AsRef<str>) -> Result<Self, LevelError>; pub fn as_str(&self) -> &str; }
// Display, Borrow<str>, PartialEq<str>, PartialEq<&str>, and the symmetric impls.

/// A canonical name plus the spellings accepted in data ("F", "0", ...).
pub struct LevelSpec { name: Level, aliases: Vec<Level> }
impl LevelSpec {
    pub fn new(name: impl AsRef<str>) -> Result<Self, LevelError>;
    pub fn alias(self, a: impl AsRef<str>) -> Result<Self, LevelError>;
}

/// Ordered, duplicate-free. code i == levels[i]. Order is an internal detail:
/// there is no reference level, and models must handle every level explicitly.
/// The fingerprint is computed once in `new` and covers order, names and aliases.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]   // serde through validation (try_from)
pub struct LevelSet(Arc<LevelSetInner>);       // LevelSetInner { specs: Box<[LevelSpec]>, fingerprint: u64 }
impl LevelSet {
    pub fn new(levels: impl IntoIterator<Item = LevelSpec>) -> Result<Self, LevelSetError>;
    pub fn from_names<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Result<Self, LevelSetError>;
    pub fn len(&self) -> usize;
    pub fn names(&self) -> impl ExactSizeIterator<Item = &Level>;
    pub fn code_of(&self, data_label: &str) -> Option<u32>;   // name or alias, exact match
    pub fn level(&self, code: u32) -> Option<&Level>;
    pub fn suggest(&self, unknown: &str) -> Option<&Level>;   // reuses name_match.rs
    pub fn fingerprint(&self) -> u64;                         // stored field, read on the hot path
}

#[non_exhaustive]
pub enum CovariateKind {
    Continuous { interpolation: Option<CovariateInterpolation> },
    Categorical { levels: LevelSet },                         // always LOCF
}
```

Validation rules:
- A name or alias used twice is an error.
- Two spellings that differ only in ASCII case are an error only when they belong to **different** levels. So `female | "F" | "f"` is allowed, but `"Male"` and `"male"` as separate levels is not. The derive macro and the DSL analyzer use the same rule.

### 2.2 Data layer: `src/data/covariate.rs`

The current fields `observations: Vec<(f64, f64)>`, `segments` and `fixed` become a private enum:

```rust
enum Series {
    Continuous { obs: Vec<(f64, f64)>, segments: Vec<CovariateSegment>, interpolation: CovariateInterpolation },
    Categorical { obs: Vec<(f64, Level)>, steps: Vec<(f64, Level)>, encodings: EncodingCache },
}
```

`EncodingCache` maps a `LevelSet` to the encoded steps `[(f64, u32)]`. Requirements:
- **Keyed safely.** The key is the stored fingerprint. On a hit, the cache also checks `Arc::ptr_eq` (falling back to full equality) on the stored `LevelSet`, so a hash collision cannot return another set's codes.
- **Race-safe fill.** Each key is inserted at most once (`OnceLock` slots), because SDE particles fill it concurrently from rayon workers.
- **Cheap reads.** A read returns a borrow and does no shared atomic read-modify-write (no `RwLock` reader count, no `Arc` clone per read).
- **Shared by clones.** The cache sits behind an `Arc`, so a clone shares it. The ODE's existing per-solve clone (`closure.rs:692`) reads the cache that `check_covariates` warmed, instead of re-encoding. Only `&mut` mutation clears the cache, unlike the continuity marker, which a clone resets.

The exact structure gets chosen in P4 against a benchmark that includes a parallel SDE.

Public API:

```rust
#[non_exhaustive] pub enum CovariateValue { Numeric(f64), Label(String) }   // From<f64>, From<&str>, From<String>, From<Level>
#[non_exhaustive] pub enum CovariateValueRef<'a> { Numeric(f64), Level(&'a Level) }
#[non_exhaustive] pub enum ValueKind { Numeric, Categorical }
#[non_exhaustive] pub enum CovariateObservations<'a> { Numeric(&'a [(f64, f64)]), Categorical(&'a [(f64, Level)]) }

impl Covariate {
    pub fn new(name: String, fixed: bool) -> Self;                             // unchanged, numeric
    pub fn categorical(name: impl Into<String>) -> Self;
    pub fn kind(&self) -> ValueKind;
    pub fn add_observation(&mut self, t: f64, v: impl Into<CovariateValue>) -> Result<(), CovariateError>;     // BREAKING
    pub fn update_observation(&mut self, t: f64, v: impl Into<CovariateValue>) -> Result<bool, CovariateError>; // BREAKING
    pub fn observations(&self) -> CovariateObservations<'_>;                  // BREAKING
    pub fn interpolate(&self, t: f64) -> Result<f64, CovariateError>;        // categorical => Err(NotNumeric)
    pub fn level_at(&self, t: f64) -> Result<&Level, CovariateError>;
    pub fn value_at(&self, t: f64) -> Result<CovariateValueRef<'_>, CovariateError>;
}
```

Rules:
- `add_observation` and `update_observation` reject non-finite times for both kinds, and reject a value of the other kind (`KindMismatch { name, time, expected, found }`).
- `level_at` rejects a non-finite time (`NonFiniteTime`), and an empty categorical series gives `NoObservations { name }`. The numeric `interpolate` keeps `MissingSegments` for an empty series.
- Reading a categorical uses `partition_point` over `steps`, with no allocation:
  - Before the first observation, the first level is back-filled (as the numeric clamp does).
  - At a knot, the new level applies.
  - When the existing left-continuity marker is armed, the previous level applies.
- ODE helpers: the categorical arm returns the times where the label changes, as breakpoints and discontinuities. This applies to every categorical covariate, declared or not, because a handwritten RHS can read any of them. To keep text columns that no model reads out of the solver, use `PmetricsReadOptions::ignore`.
- `Covariate::into_categorical(self) -> Result<Self, CovariateError>` converts a numeric series whose values are all integers into labels through `canonical_label`. It is for programmatic users who hold 0/1 data.
- Hash: the numeric arm writes the same bytes as today. The categorical arm writes a distinct tag, then time bits and label bytes. Labels are hashed, codes never are. Numeric cache keys and SDE seeds stay identical.
- `Covariates` gains:
  - `level_at(&self, name: &str, t: f64) -> Result<&Level, CovariateError>`, which returns `UnknownCovariate { name }` when no covariate has that name;
  - `values_at(&self, t: f64) -> Result<BTreeMap<&str, CovariateValueRef<'_>>, CovariateError>`, which returns the first read error;
  - `categorical::<T>(name, t)` (P4).
- `to_hashmap` is deprecated and returns `Err(NotNumeric)` on categoricals.
- `Covariates::update_observation` on a missing name returns `Ok(false)`, but still checks the time and a label.
- The planned `debug_assert` on `add_covariate` key and name is dropped, because the existing test `covariate_key_and_name_may_differ_by_ascii_case` depends on them differing.

### 2.3 Ingestion

**`SubjectBuilder::covariate(name, t, impl Into<CovariateValue>)`**
- Existing f64 calls still compile, and `.covariate("sex", 0.0, "male")` now works.
- The builder records the first error, and `build()` now returns `Result<Subject, PharmsolError>` (BREAKING) with that error.

**`DataRow`**
- The `covariates` field becomes `HashMap<String, CovariateValue>` (BREAKING).
- `build_data` checks kinds across the whole dataset first, and returns `MixedCovariateKinds` with both locations if a name carries both kinds.

**Pmetrics reader**
- Covariate cells are read raw from the `StringRecord` and trimmed. They no longer go through `deserialize_covs` (`pmetrics/mod.rs:420`), whose type inference turns `"true"` into a bool.
- `""`, `"."` and `"NA"` mean no observation, as today.
- Each column is classified once, using the strict numeric grammar `[+-]digits[.digits][(e|E)[+-]digits]` of `pharmsol_dsl::is_numeric_label`, the same check `canonical_label` uses. That grammar never matches `inf`, `nan` or `infinity`, so `INF` (infusion) can be a level.

| Column | Result |
|---|---|
| Declared categorical in options | Categorical. Number-like labels are canonicalized (`"1.0"` becomes `"1"`, `"01"` becomes `"1"`) with the same `canonical_label` function that `into_categorical` uses. |
| Declared numeric | Every cell must be a finite number, otherwise `InvalidCovariateValue`. |
| Undeclared, all numeric | Numeric. This is today's behavior. |
| Undeclared, no numeric cells | Categorical. These files fail entirely today. |
| Undeclared, mixed, `!` header | Categorical. The writer emits categoricals this way, so mixed label sets round-trip. |
| Undeclared, mixed, no `!` | `MixedCovariateColumn`. A `7O` typo in WT is an error. |

- Options: `PmetricsReadOptions { categorical, numeric, ignore }` plus `PmetricsReadOptions::from_model(&metadata)`, exposed through new `read_pmetrics_with` and `Data::from_pmetrics_csv_bytes_with`. The existing entry points use `Default`.
- Errors name the column, line, ID and value.

**Pmetrics writer**
- Categorical columns are written as text with a `!` suffix.
- Empty, `"."` and `"NA"` levels return `UnrepresentablePmetricsData`.

**Serde**
- Numeric JSON is byte-identical: `{"name","observations":[[t,v]],"fixed"}`.
- Categorical JSON: `{"name","kind":"categorical","observations":[[t,"male"]]}`.
- When `kind` is missing, an old numeric payload is assumed, and `fixed` is required as today.
- Only self-describing formats are supported from now on, because the categorical shape needs `deserialize_any`. This is documented and listed as a breaking change (see decision 6).

### 2.4 Model declaration: `src/simulator/equation/metadata.rs`

- `metadata::Covariate` is renamed `CovariateSpec`, with a deprecated alias. The name `CovariateDecl` is not used because pharmsol-dsl's AST already has it.
- The macro expansion (`pharmsol-macros/src/expand/mod.rs:25`) is updated in the same PR, so downstream crates see no deprecation warnings.

```rust
impl CovariateSpec {
    pub fn new(name) -> Self;                         // Continuous { None }  (unchanged)
    pub fn continuous(name) -> Self;                  // Continuous { Linear } (unchanged)
    pub fn locf(name) -> Self;                        // unchanged
    pub fn categorical(name, levels: LevelSet) -> Self;
    pub fn categorical_of<T: Categorical>(name) -> Self;   // levels from T
    pub fn kind(&self) -> &CovariateKind;
}
impl ValidatedModelMetadata {
    /// Per occasion: validates and fills encoding caches. Called by simulate_occasion.
    pub fn check_covariates(&self, cov: &Covariates) -> Result<(), CovariateError>;
    /// Whole dataset, every error collected. For PMcore setup, before cycle 1.
    pub fn check_data(&self, data: &Data) -> Result<CovariateReport, Vec<CovariateCheckError>>;
}
```

`check_covariates` handles each declared covariate as follows:

| Declared | Data | Result |
|---|---|---|
| Continuous | Categorical | `KindMismatch` |
| Continuous | Numeric or absent | Unchanged from today |
| Categorical | Absent | `MissingDeclared` |
| Categorical | Labels | Each label resolves through `code_of` (name or alias), otherwise `UnknownLevel { name, label, time, expected, suggestion }` |
| Categorical | Numeric | `KindMismatch`, with a hint to read the file with `PmetricsReadOptions::from_model` / `.categorical("sex")`, or to call `into_categorical`. |

0/1 coded data is bridged at **ingestion**, never at check time. Reading with the column declared categorical stores `"0"` and `"1"` as labels, and the aliases `"female" | "0"` resolve them. This keeps one kind per series. It also avoids a numeric series being linearly interpolated (0.5 between knots), or missing its step breakpoints, while it is being read as a category.

`CovariateReport` lists:
- Declared levels never seen in the data. A parameter used only in that level's branch is not identifiable.
- Undeclared data covariates.

Native builders: `with_nstates`, `with_ndrugs` and `with_nout` currently drop the metadata. The affected places are `ode/native.rs:195-213`, `analytical/native.rs:160-178`, and `sde/native.rs:30-33,201-219` (`clear_metadata`). Change them to re-run `check_dimensions` and keep the metadata when it still fits, dropping it only on a mismatch, as today. Their signatures do not change. Without metadata, the model falls back to the lazy path in §2.5.

### 2.5 Where codes come from, and why nothing needs to be bound

There is no bound copy of `Covariates`. Whoever reads a covariate brings its own `LevelSet`:
- The typed Rust fetch uses `T::level_set()`, a static in the derive.
- A DSL slot uses its declared set.

The code comes from the series' `EncodingCache` for that fingerprint. This has several consequences:
- **No mapping can be swapped.** Codes always resolve by name against the reader's own levels. An enum whose variant order differs from the metadata cannot silently swap male and female.
- **No new clones.** The model signatures, `prepare_occasion` and `PMProblem` do not change. The ODE already clones `Covariates` per solve, and that clone shares the warmed cache. The analytical and SDE paths keep borrowing, since §2.9 needs no clone.
- **Errors come early when metadata exists.** `simulate_occasion` (`ode/mod.rs:270`, `analytical/mod.rs:154`, `sde/mod.rs:183`) calls `check_covariates` before integrating. That validates every label and warms the caches, so reads in the RHS cannot fail.
- **Without metadata, typed reads still work.** The encoding happens lazily on first read. An unknown label then panics inside the RHS with a clear message. This is the same class of failure as today's `fetch_cov!` of an undeclared name, and it is documented.
- **The remaining panic is a programmer error.** A handwritten model can fetch `sex: Sex` while declaring different levels for `sex`. If the data contains a label that `Sex` lacks, the fetch panics with the covariate name, the label and the type. Declaring with `categorical_of::<Sex>` rules this out, and the macros always do so.

### 2.6 Typed access in Rust

```rust
pub trait Categorical: Copy + Eq + Debug + Send + Sync + 'static {
    const NAMES: &'static [&'static str];
    fn from_code(code: u32) -> Option<Self>;
    fn code(self) -> u32;
    fn level_set() -> &'static LevelSet;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, pharmsol::Categorical)]
// #[categorical(crate = "pmcore::pharmsol")]   // for transitive users, as with ode!'s crate:
enum Sex {
    #[level("female", aliases("F", "f", "0"))] Female,
    #[level("male",   aliases("M", "m", "1"))] Male,
}
```

- `fetch_cov!` gains a typed form per item: `fetch_cov!(cov, t, wt, sex: Sex)`. Each item expands to `$crate::__fetch_cov_one!(..)`. Bare names behave exactly as today.
- The derive needs a `crate` attribute, because derives cannot receive `$crate`. The crate-path resolver in `crate_path.rs` handles the attribute value.

### 2.7 Proc macros

```rust
ode! {
    params: [ke0, v, theta_m],
    covariates: [wt, sex: Sex],
    diffeq: |x, t, dx| {
        let ke = ke0 * (wt / 70.0).powf(0.75) * match sex { Sex::Male => theta_m, Sex::Female => 1.0 };
        dx[central] = -ke * x[central];
    },
    ...
}
```

- `covariates:` is parsed into `{ name, Continuous | Categorical(syn::Type) }`, and `idents()` keeps the name validators unchanged.
- The bindings emit the typed `fetch_cov!`, and the metadata emits `categorical_of::<Sex>`. Both come from one declaration.
- Bare covariates keep emitting `CovariateSpec::continuous`, so the existing macro/handwritten parity tests stay valid.
- The `analytical!` derive validator accepts `match`, with definite assignment taken as the intersection across arms, the same rule as `if`/`else`.
- Inline string-level macro syntax and `@locf`/`@linear` in macros are deferred.

### 2.8 DSL

```
covariates {
    wt @linear,
    sex @categorical("female" | "F" | "0", "male" | "M" | "1"),
}
cl = tvcl * pow(wt / 70.0, 0.75) * match sex { "female" => theta_f, "male" => theta_m }
cl = tvcl * ifelse(sex == "male", theta_m, theta_f)
```

Lexer:
- String literals with `\"` and `\\` escapes. Today a `"` is a lex error.
- A single `|` token, and a `=>` token.
- `#` inside a string does not start a comment. The authoring splitter and comment masking become string-aware.

Analysis:
- New `ValueType::Category(SymbolId)`.
- `match`: the analyzer requires every declared **canonical** level exactly once, with no wildcard arm. Adding a level to the declaration then makes every `match` on it a compile error, which mirrors Rust's exhaustive `match`.
- `==` and `!=` are allowed between a category and a canonical level literal, or between two values of the same category.
- In both forms, an unknown level gets a "did you mean" hint and aliases are rejected. Arithmetic, ordering and `sex == 1` are rejected.
- Storing a category in a derived value or an output is rejected.

Lowering:
- A category load is lowered as a Real slot, and a level literal as `Real(code)`. So `sex == "male"` is one `fcmp`, and `match` is a chain of selects on the code. There is no new `MathFunction`.
- `jit.rs` gets `unreachable!` arms for `Category`, which is erased before codegen. The ABI and the artifact slot layout are unchanged.

Runtime:
- `RuntimeCovariateInfo` gains `levels: Option<LevelSet>`.
- `runtime_model_metadata` emits `CovariateSpec::categorical`, so DSL models go through the same check.
- `refresh_derived` fills categorical slots with codes, and returns an error instead of NaN.

### 2.9 Analytical and SDE step semantics (existing bug, fixed first)

The analytical model calls `step(ws, to, ...)` (`analytical/mod.rs:240`), which reads covariates at the segment **end**. For any LOCF change inside a segment, the new value is used too early. This already affects numeric `!` covariates, and it would make categorical switches wrong.

Fix:
- **Analytical.** Split segments at covariate discontinuities, then read covariates at the segment **start** `from`. After the split the value is constant on `[from, to)`. No clone is needed, and the shared continuity marker is not used.
- **SDE.** Euler-Maruyama already reads drift and diffusion at each sub-step's left time (`em.rs:117-121`). The only error is a sub-step that straddles a change, so the fix is to split `em::advance` at discontinuity times. The marker is never armed, because the particles share one `&Covariates` across rayon workers.

This lands **before** model-side categorical access, as its own changelogged PR, because it changes results.

## 3. Errors

| Stage | Type (all `#[non_exhaustive]`) | New variants |
|---|---|---|
| Declaration | `LevelSetError`, `ModelMetadataError` | `Duplicate`, `CaseCollision`, `InvalidLevel`, `CategoricalInterpolation` |
| Mutation and reads | `CovariateError` | `KindMismatch`, `InvalidLevel`, `NonFiniteTime`, `NotNumeric`, `NotCategorical`, `UnknownCovariate`, `NoObservations` |
| Ingestion | `DataError` | `InvalidCovariateValue`, `MixedCovariateColumn`, `MixedCovariateKinds` |
| Check | `CovariateError` | `MissingDeclared`, `UnknownLevel`, `NonIntegerCode` (from `into_categorical`) |

`UnknownCovariate` and `MissingDeclared` are distinct and must stay so:
- `UnknownCovariate { name }` (P3) is a read through the `Covariates` API of a name the collection does not hold. No model is involved.
- `MissingDeclared` (P4) is a model check: the model declares a covariate that the subject's data lacks. It carries the declaration context (and, from `check_data`, the subject id), so P4 must add it as its own variant and not reuse `UnknownCovariate`.

Policies:
- An unknown level is always an error.
- Matching is exact; leniency comes only from aliases.
- A missing cell carries the previous level forward. There is no implicit "missing" level; declare `"unknown"` if you need one.

## 4. Compatibility (one `feat!` release, 0.32.0)

**Unchanged:**
- Model fn-pointer types and model traits.
- `fetch_cov!(cov, t, a, b)`.
- `SubjectBuilder::covariate` with f64.
- Macro `covariates: [a, b]` and DSL `wt @linear`.
- The JIT ABI.
- Numeric JSON.
- The numeric hash. Its test compares against an in-process copy of the v0.31 hashing loop, not a stored u64, because ahash output differs by platform.
- All-numeric Pmetrics files.

**Breaking:**
- `DataRow.covariates` type, `DataRow::covariates()` return type, and `DataRowBuilder::covariate` value type.
- `Covariate::add_observation` and `update_observation` return `Result`, and so do the `Covariates` methods with the same names.
- `observations()` return type.
- `SubjectBuilder::build()` returns `Result`. Every caller, example and doc test is updated in P3.
- `#[non_exhaustive]` on the covariate, data and metadata error enums, on `CovariateKind`, and on `RuntimeCovariateInfo`, which gains `levels` (P0 adds a constructor).
- `metadata::Covariate` becomes `CovariateSpec` (with an alias).
- The root glob `pub use data::Interpolation::*` is removed (`src/lib.rs:123,344`).
- `Data` serde supports only self-describing formats.
- New DSL AST/IR variants. The DSL IR enums stay exhaustive, so the JIT must handle new variants.

**Behavior changes:**
- Text covariate columns load.
- Mixed numeric/text columns give a precise error.
- Cells are trimmed.
- Analytical and SDE results change where an LOCF covariate changes inside a dosing interval (§2.9).
- Known loss: a categorical whose labels all look like numbers (`"0"`, `"1"`) is written to Pmetrics and read back without options. It comes back numeric, and the model check reports `KindMismatch` with a hint. This is covered by a test.

## 5. Phases

Each phase compiles, passes the tests and merges on its own.

| # | Phase | Main files | Key tests |
|---|---|---|---|
| P0 | Semver groundwork: `#[non_exhaustive]` attributes (including `RuntimeCovariateInfo`), `CovariateSpec` rename with the macro expansion updated, drop the `Interpolation` glob | `covariate.rs`, `row.rs`, `metadata.rs`, `model_info.rs`, `lib.rs`, `expand/mod.rs` | existing suite |
| P1 | Analytical/SDE step fix (§2.9) | `analytical/mod.rs`, `analytical/native.rs`, `dsl/model.rs`, `sde/em.rs`, `sde/mod.rs` | ODE, analytical and SDE agree on an LOCF switch mid-interval |
| P2 | Vocabulary: `Level`, `LevelSpec`, `LevelSet`, `CovariateKind`, `canonical_label` | `pharmsol-dsl/src/levels.rs` | case-collision rule, aliases, fingerprint covers order and aliases, `suggest`, serde |
| P3 | Categorical storage, serde, hash, `into_categorical`, builder | `covariate.rs`, `structs.rs`, `builder.rs`, `csv.rs` and pmetrics tests (`observations()` callers) | numeric hash parity, old JSON, LOCF at knots, breakpoints at label changes, non-finite time |
| P4 | Declaration, check, `Categorical` trait (no derive yet), `Covariates::categorical::<T>`, encoding cache, native builders keep metadata | `metadata.rs`, `categorical.rs`, `covariate.rs`, `{ode,analytical,sde}/{mod,native}.rs` | unknown level carries the subject id, `KindMismatch` hint for numeric data, a clone shares the warmed cache, `check_data` report, analytical and parallel SDE benchmarks with and without a categorical |
| P5 | Ingestion: `DataRow`, Pmetrics read and write, `PmetricsReadOptions::from_model` | `row.rs`, `pmetrics/mod.rs`, `csv.rs`, fixtures | text SEX, 0/1 SEX declared and undeclared, `INF`/`ORAL` levels, `7O` typo, comma in a label, `{"1","male"}` and `{"0","1"}` round trips |
| P6 | Derive and typed `fetch_cov!` | `pharmsol-macros/src/categorical.rs`, `lib.rs` | trybuild (new dev-dependency) for the derive's own diagnostics, a transitive `crate =` path, an enum order that differs from the metadata still resolves by name |
| P7 | `ode!`, `analytical!`, `sde!` categorical declarations | `input/*`, `bindings.rs`, `expand/mod.rs`, `validate/derive.rs` | macro vs handwritten parity, `match` in analytical derive |
| P8 | DSL | lexer, parser, authoring, analyze, execution, `jit.rs`, `dsl/model.rs`, `model_info.rs` | new `tests/dsl_categorical.rs`, authoring parity, `dsl_numeric_equality` still passes |
| P9 | Docs, example, CHANGELOG migration section, release | `examples/categorical_covariates.rs`, README | — |

PMcore follow-up: call `check_data` at setup, and use `values_at` for covariate tables.

## 6. Decisions

1. **Undeclared text columns in CSV:** *Decided:* infer categorical, and make a mixed column without `!` an error.
2. **0/1 coded data:** *Recommended:* bridge it at ingestion (declare the column categorical, then alias `"female" | "0"`). There is no data-level schema, and numeric series are not read as categories.
3. **Reference level:** *Decided:* none. Rust models use an exhaustive `match`. The DSL offers an exhaustive `match` and also `==`.
4. **Before the first observation:** *Decided:* back-fill the first level.
5. **Macro surface:** *Decided:* the typed enum `sex: Sex` only.
6. **Serde:** *Decided:* self-describing formats only, documented.
7. **Builder:** *Decided:* `build()` returns `Result`.
8. **P1 analytical/SDE fix:** *Decided:* ship it in 0.32, as its own PR.
9. **Pmetrics R compatibility of text `!` columns:** *Open:* confirm with the Pmetrics maintainers before P5 is released.

## 7. Rejected alternatives

- **f64 codes assigned at ingestion:** codes drift between datasets, and they can still be interpolated.
- **A data-level schema that owns levels:** that would be a second authority next to the model.
- **Resolving labels on every RHS call:** puts string work on the hottest path, which JVPs multiply.
- **A bound `Cow<Covariates>` per occasion:** clones per solve, changes `prepare_occasion`, and a typed fetch could still disagree with it.
- **`fetch_cat!` that repeats the level list:** the two lists can disagree and silently swap levels.
- **Bare-identifier levels in the DSL (`sex == male`):** collide with the symbol namespace.
- **Guessing categoricals from 0/1 values:** cannot tell sex from a dose flag.
