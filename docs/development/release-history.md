# Release history

What each release did and why. Current plans are in the [roadmap](roadmap.md). What users must change is in the [migration notes](../guide/migration.md).

## v0.8.0 (December 2026, PRs #21 to #44)

`duckreg` is now `omnireg`, and `duckreg()` is now `ols()`. Existing scripts need changes, see the [migration notes](../guide/migration.md#080).

**One core for all models** (PRs #21, #22, #29, #30, #31, #33 to #35)

- OLS, fixed effects, 2SLS and mediation run on the same core, with NumPy or DuckDB. The [architecture](design/architecture.md) document describes it.
- One option, `engine`, replaces `fitter` and `demean_backend`.
- NumPy fits read tables in memory and Parquet files without DuckDB.
- The old fitting functions, such as `wls` and `ridge_closed_form`, are gone.

**Speed and memory** (PRs #24 to #26, #28)

- Three and more fixed effects are solved exactly in memory, and most fits skip the rounds of alternating means that came before the solve.
- At 100M rows, 2SLS and mediation take 11 to 49% less time than v0.7.0. See the [benchmark results](benchmark-results.md).

**Statistics** (PRs #22, #32)

- `I(-x^2)` had the wrong sign.
- With `compression=<digits>`, a cluster variable that is also a regressor was rounded, which gave wrong standard errors.
- HC2 and HC3 on DuckDB work with 40 and more regressors.
- With two-way clustering and very few clusters, a negative variance gives a standard error of `NaN` instead of zero.

**R, Windows and names** (PRs #39 to #43)

- First [R package](../../r/README.md). It takes `fixest`-style formulas and installs Python and the core by itself.
- `omnireg` runs on Windows. Before, every fit with default options failed there.
- Interactions are named as in the formula, `x:z`.

## v0.7.0 (December 2026, PRs #9 to #20)

**Statistics and accuracy** (PRs #9, #12)

- Checks for collinear and absorbed regressors no longer depend on the scale of the data.
- Regressors and instruments with a large offset are centred, so they keep full precision.
- Formulas without an intercept (`0 + ...`) work in OLS, fixed effects, 2SLS and mediation.
- Too few clusters or degrees of freedom give an error or `NaN`, not a misleading p-value.

**Speed and memory** (PRs #10, #11, #13)

- `fitter="auto"` sends uncompressed fits with 50,000 rows or more to DuckDB, which reads them through a view instead of a copy.
- Dense solves are limited to 2,000 levels and checked against the memory budget.
- Two-way clustering and the out-of-core solver need fewer scans; 2SLS gets all its cross-products in one.

**Benchmarks** (PR #14): four suites on sciCORE, see [benchmark results](benchmark-results.md).

**Audit fixes** (PRs #15 to #18)

- Wrong or lost results: merged terms such as `x + log(x)`, wrong groups for `log(g)^t`, dropped user tables, `log()` of zero, `i(t)` read as a number, and the missing covariance between the equations in clustered mediation.
- Inputs: `.feather`, `.arrow` and DuckDB relations. Compression also works with transformed columns.
- DuckDB 1.1 or newer is required. CI runs the comparison with `pyfixest`.

**Documentation** (PR #19): this structure, the feature survey and the design documents.

## v0.6.0 (December 2026, PRs #1 to #8)

- **Memory planning.** `resources="auto"` sets memory and scratch limits, calibrated on 100M rows.
- **New solvers for fixed effects.** The benchmark passed all three rules of the [benchmark plan](archive/demean-benchmark-plan.md), so the old full iteration, the nested-component decomposition and `residual_type="FLOAT"` were removed. Verdict: [demeaning plan, section 12](archive/demeaning-plan.md).
- **Regression features.** Collinear regressors are dropped with a warning; two-way clustered standard errors.
- **Balanced-panel Mundlak estimator**, rebuilt on the shared fitters. It refuses unbalanced panels.
- **Smaller interface.** `duckreg()` has 16 main parameters; low-level solver options moved to `demean_kwargs`.
- **Comparison with the original `duckreg`** v0.4.1, see the [upstream note](archive/upstream-pitch-v0.6.md).
