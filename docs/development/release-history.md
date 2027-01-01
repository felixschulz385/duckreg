# Release history

What each release did and why. Current plans are in the [roadmap](roadmap.md). What users must change is in the [migration notes](../guide/migration.md).

## v0.9.1 (January 2027, PRs #58 to #70)

`ols()` now covers a standard results table in Python and R: factors, weights, clustered standard errors and fit statistics. In Python, `se_method` is renamed to `vcov`, and some formulas with interactions change their meaning, see the [migration notes](../guide/migration.md#091).

**Formulas** (PRs #59, #60, #66)

- Factor variables: `i(year, ref=2000)`, `i(event_time, treated)`, `C(year)` and text columns, with up to 200 coefficients per model.
- Interactions of three and more variables, such as `x*z*w`.
- The instrument part needs no parentheses: `y ~ x | firm | d ~ z`.
- `subset` takes a formula, `~ year >= 2000`, in addition to SQL text.

**Weights** (PR #70)

- [Analytic and frequency weights](../guide/options.md#weights) for OLS, fixed effects, 2SLS and mediation, except with `fe_method="mundlak"`.
- With analytic weights, the log-likelihood, AIC, BIC and the R² of 2SLS [differ from `fixest`](../algorithms/variance.md#7-differences).

**Standard errors and tests** (PRs #63, #65, #68)

- Clusters as a formula with up to four terms: `vcov="~ firm^year + state"`.
- The small-sample correction is an option, `ssc`.
- Hypotheses as text, joint and nonlinear: `fit.test("x1 = x2")` in Python, `test_coef(fit, "x1 = x2")` in R.

**Fit statistics** (PR #58)

- R², adjusted and within R², RMSE, log-likelihood, AIC and BIC. 2SLS has no log-likelihood, AIC or BIC.
- `confint()` in Python takes a `level`.

**Tests** (PR #69): the Python tests are sorted by topic.

## v0.9.0 (December 2026, PRs #46 to #64)

All models now run in one core written in Rust, which Python and R share. There are no new features. Some options and internal functions are renamed or gone, see the [migration notes](../guide/migration.md#090).

**Rust core** (PRs #47, #49, #50, #52 to #54)

- OLS, fixed effects, 2SLS and mediation, the formula parser and the choice of the engine are in the [core](design/compiled-core.md). The Python versions are deleted.
- Coefficients and standard errors agree with v0.8.0 to a relative difference of at most 3e-11 in the benchmarks.
- `engine="numpy"` is now `engine="memory"`.
- Each release has one wheel per system, so users do not need Rust.

**R** (PRs #54, #64)

- The [R package](../../r/README.md) calls the core directly and no longer needs Python.
- Releases have ready-made packages for Windows and macOS.
- Ctrl-C during a fit is always reported as an interrupt.

**Speed and memory** (PRs #46, #56, #57, #61)

- At 10M rows with 8 GB, no model is slower than v0.8.0 in the median, and most take 6 to 43% less time.
- Every model tested at 100M rows with 2 GB finishes. See the [benchmark results](benchmark-results.md).
- More models without fixed effects are fitted in memory: the limit is now 10 million rows instead of 50,000.

**Wrong results fixed** (PRs #51, #54)

- The first-stage F is no longer reported when it cannot be computed. Before, it could be meaningless, for example negative.
- A column whose name differs from another only in case, such as `X` next to `x`, could give the slope of the wrong column. It is now an error.

## v0.8.0 (December 2026, PRs #21 to #44)

`duckreg` is now `omnireg`, and `duckreg()` is now `ols()`. Existing scripts need changes, see the [migration notes](../guide/migration.md#080).

**One core for all models** (PRs #21, #22, #29, #30, #31, #33 to #35)

- OLS, fixed effects, 2SLS and mediation run on the same core, with NumPy or DuckDB. The [plan](archive/exchangeable-engines.md) describes it.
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
