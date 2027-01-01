# Roadmap

Updated 2027-01-01. This is the only active plan. Finished work is in the [release history](release-history.md).

**Goal:** the regressions economists run every day, on data larger than memory, with results that match `fixest`.

**Rules**

- A feature belongs here if it can be computed from cross-products, sums by group or window functions, and if economists use it often. The [feature survey](surveys/fixest-feature-survey.md) applies this rule to each feature.
- Each feature works with every engine, or raises a clear error. It never returns a different model without a warning.
- Each feature is tested against `pyfixest`, or against `fixest` where `pyfixest` lacks it.
- Work goes through pull requests, see [`AGENTS.md`](../../AGENTS.md).

Sizes: S small, one layer · M several layers and both backends · L a new solver or estimation loop. The order is set; dates are not.

## Decisions taken (2026-12-25)

| Question | Decision | Reasons |
|---|---|---|
| When to rebuild the core? | Right after v0.7.0, before new features. Otherwise each feature is written once per backend and then moved | [plan](archive/exchangeable-engines.md) |
| New name? | `omnireg`, outside the `duckreg` fork (decided 2026-12-28) | The code shares little with the original, which owns the name on PyPI |
| Which functions? | One per numerical class: `ols()` now, `ppml()` with v0.9.6. The formula decides between OLS, 2SLS and mediation (decided 2026-12-28) | Matches how the core is built. A function called `poisson()` would break `glm(family = poisson)` in R |
| How do R and Julia connect? | Thin packages around the [Rust core](design/compiled-core.md) from v0.9.0 on (decided 2026-12-29). In v0.8.0, R calls the Python package | [plan](design/compiled-core.md) |
| Which further backend? | None yet. SQLite ran in the tests until the Rust core replaced the Python engines | [plan](archive/exchangeable-engines.md) |
| Own Rust code for speed? | No. The Rust core exists so that all languages share one implementation | [Rust note](design/rust-backend.md) |
| Library of algorithm definitions? | Yes, about eight short pages, each written when its algorithm next changes | [algorithm definitions](design/algorithm-specs.md) |
| Formulas for standard errors and tests? | Yes, from v0.9.1 on (decided 2026-12-29). The usual names stay as shorthands, and `se_method` becomes `vcov` | [plan](design/formula-syntax.md) |
| Tables and plots? | From the usual packages of each language, plus one plot function in Python (decided 2026-12-30) | [plan](design/tables-and-plots.md) |
| Poisson with fixed effects? | Yes, in v0.9.6, once weights exist. It is the most important missing estimator, in our judgment | [survey](surveys/fixest-feature-survey.md) |

## v0.7.0: release what is built

- [x] Merge pull requests #15, #16, #17, #18 and #19, in this order.
- [x] **Fix a wrong result:** `y ~ x + i(t)` was fitted with `t` as a number, without a warning. `i()` raises an error until factor variables exist. (S)
- [x] Tag `v0.7.0`.

## v0.8.0: exchangeable engines

The [plan](archive/exchangeable-engines.md) document describes the target. Each step is a separate pull request. The main function and its results stay the same, and the existing tests must pass each time.

- [x] 1. Define the model description, the engine contract and one set of tests that every engine must pass.
- [x] 2. Move OLS and fixed effects to the new core, with NumPy and DuckDB.
  - Fix a wrong sign: `I(-x^2)` is computed as `(-x)^2`. The model description already reads it correctly. Add a regression test.
  - Extend the contract: `prepare` reports how many rows each filter dropped, and `sql` text lists the columns it reads, so that missing values in them are checked.
  - Before the stop rule, reduce what a DuckDB frame stores. Today each numeric column is kept twice, as the original value for grouping and as the current value.
  - DuckDB needs its own absorption for very large effects. `group_sum` returns one row per level to Python, and `subtract` checks all levels on each call.
- [x] 3. Apply the stop rule below. [Passed on local disk](benchmark-results.md#v080-the-new-core-against-v070); large fixed effects are slower on a shared disk when memory is tight, cause open.
- [x] 4. Add the [faster solver](archive/faster-solver.md), after the stop rule so that its gain does not hide a loss elsewhere.
  - [x] In memory
  - [x] DuckDB, then the 10M-row and 100M-row runs
- [x] 5. Move 2SLS, then mediation. Delete each old version in the same pull request. The old fitting functions are removed too.
  - [x] 2SLS
  - [x] Mediation
- [x] 6. Add the loader registry. NumPy no longer needs DuckDB to read tables in memory and Parquet files.
- [x] 7. Run the engine tests on SQLite, in the test suite only.
- [x] 8. Merge `fitter` and `demean_backend` into one `engine` option. The old names raise an error, without a transition period.
- [x] 9. Rename the package to `omnireg` and `duckreg()` to `ols()`. The version numbers go on: `omnireg` 0.8.0 follows `duckreg` 0.7.0.
- [x] 10. First R package around the core ([plan](design/r-package.md)). Julia follows the same way later.

Steps 2, 4 and 5 also write the [algorithm definitions](design/algorithm-specs.md) for what they move.

**Stop rule:** after step 2, compare speed and memory with v0.7 on the sciCORE suites. If the 100M-row runs need more than 10% more time or no longer fit in 2 GB, revise the contract before going on.

## v0.9.0: Rust core

Decided on 2026-12-29: v0.9.0 is the first release with the [Rust core](design/compiled-core.md), and it contains no new features. All extensions follow as v0.9.x and are written in Rust once.

- [x] Trial in Rust, called from Python and R.
- [x] Port OLS, fixed effects, 2SLS and mediation. Delete the Python versions.
- [x] Port the formula parser. (M)
- [x] Port the preparation of the data in DuckDB, the choice of the engine and the first-stage F. (M)
- [x] R package that calls the core on R's own DuckDB connection, without Python. (L)
- [x] Repeat the 10M-row and 100M-row benchmarks before the release. [Results](benchmark-results.md#v090-the-rust-core-against-v080-at-100m-rows).

Julia follows later in the same way as R.

## v0.9.1: everyday regression

- [x] Factor variables: `i(f)`, `i(f, x)`, `C(f)`, text columns, reference level. Gives simple event studies. (M)
- [x] Interactions of three or more variables; IV part without parentheses. (S)
- [x] R², adjusted and within R², RMSE, information criteria, level of confidence intervals. (S)
- [x] [Tests written as formulas](design/formula-syntax.md#tests): `fit.test("x1 = x2")`, joint and nonlinear. (M)
- [x] [Clusters written as a formula](design/formula-syntax.md#standard-errors): `vcov="~ firm^year + state"`, up to four terms. Renames `se_method` to `vcov`. (M)
- [x] `subset` as a formula, in addition to SQL text. (S)
- [x] Small-sample correction as a public option. (S)
- [x] Sort the Python tests by topic, before weights. (S)
- [x] [Weights](../guide/options.md#weights): analytic and frequency. (M–L)

**Done when** a standard results table (controls, factors, weights, clustered errors, fit statistics) needs no other package for estimation.

## v0.9.2: panels, event studies and spatial errors

- [x] [Lags, leads and differences](../guide/formulas.md#lags-leads-and-differences), with a check for gaps in time. (M)
- [x] Driscoll-Kraay and Newey-West standard errors through `near()` in the [`vcov` formula](design/formula-syntax.md#standard-errors), and `panel = ~ firm + year`. (M)
- [x] [Sun-Abraham](../guide/formulas.md#staggered-treatment-sun-abraham) event studies, `sunab()`. (M)
- [x] [Local projections](../guide/formulas.md#local-projections), `lp()`, including difference-in-differences with clean controls: treated units are compared with units that are still untreated. This also largely covers stacked difference-in-differences. (M)
- [x] [Extended two-way fixed effects](../guide/formulas.md#extended-two-way-fixed-effects) (Wooldridge), `etwfe()`: the effects by cohort and period of `sunab()`, with all untreated periods as the comparison. (S–M)
- [ ] Conley (spatial) standard errors through `dist()`, also combined with the others. Sum the scores per location first, then pair nearby locations. (L)

## v0.9.3: many models, tables and plots

- [ ] Several outcomes and stepwise regressors from one set of cross-products. Decide first how missing values are treated, since models with different samples cannot share a scan. (M)
- [ ] Split samples and stepwise fixed effects. (M)
- [ ] Several kinds of standard errors from one fit. (M)
- [ ] [Tables and plots](design/tables-and-plots.md):
  - [ ] Report the levels of each factor, with the reference level, in Python and R. (S)
  - [ ] Python: tables through `maketables`, with several models side by side. (S)
  - [ ] Python: `coefplot()` for coefficients and event studies, with `matplotlib` as an optional dependency. It reads coefficients as the tests do. (S)
  - [ ] R: test `modelplot()`, and add examples for tables, coefficient plots and event studies. (S)

**Done when** ten models on the same sample take less than twice the time of one, without fixed effects.

## v0.9.4: few clusters and weak instruments

- [ ] Jackknife (CRV3) and wild cluster bootstrap from sums per cluster. (M each)
- [ ] Effective F, Cragg-Donald, Kleibergen-Paap, Wu-Hausman, Sargan. (M)
- [ ] Anderson-Rubin confidence intervals, valid with weak instruments. (M)

## v0.9.5: after estimation

- [ ] Estimated fixed effects, with unidentified ones marked. (M)
- [ ] Residuals, fitted values and predictions, written to a table or Parquet file. (M)

## v0.9.6: Poisson

- [ ] Test the running time out of core on 100M rows with a prototype. Each fit repeats a weighted fixed-effects fit about 10 to 25 times.
- [ ] `ppml()`: Poisson with fixed effects, including a check for observations that are predicted perfectly (separation). (L)

## v0.9.7: research designs

- [ ] Callaway-Sant'Anna, without covariates or with regression adjustment, and with never-treated or not-yet-treated units as controls. (M–L)
- [ ] `rd()`: regression discontinuity with local linear regression, robust bias correction, automatic bandwidth and the data for a binned plot. The fuzzy design uses 2SLS. (L)

## Later, if there is demand

Tables of descriptive statistics · Varying slopes · imputation and two-stage difference-in-differences (needs the estimated fixed effects of v0.9.5) · Goodman-Bacon decomposition · density test for regression discontinuity · de Chaisemartin-D'Haultfœuille for treatments that switch on and off · logit without fixed effects, after Poisson, and with it doubly robust Callaway-Sant'Anna · Gelbach decomposition · multiple-testing corrections · always-valid inference · PyTorch or a database server as an engine.

## Not planned

- From the original `duckreg`: the Ibis layer, compressed GLMs, DML, ridge estimators, bitpacked Mundlak.
- Quantile regression, negative binomial, logit and probit with fixed effects, randomization inference, HC2/HC3 with fixed effects.
- Synthetic control and synthetic difference-in-differences: the data are usually small once averaged by unit and period, and the work is an optimisation over weights.
- Honest difference-in-differences (Rambachan-Roth): existing packages need only our coefficients and covariance matrix. An example in the guide is enough.
- Formula macros, GPU solvers for fixed effects.
