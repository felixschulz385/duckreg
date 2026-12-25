# Release history

What each release did and why. Current plans are in the [roadmap](roadmap.md). What users must change is in the [migration notes](../guide/migration.md).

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
