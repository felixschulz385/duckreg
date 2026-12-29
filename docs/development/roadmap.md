# Roadmap

Updated 2026-12-28. This is the only active plan. Finished work is in the [release history](release-history.md).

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
| Which functions? | One per numerical class: `ols()` now, `ppml()` with v0.8.6. The formula decides between OLS, 2SLS and mediation (decided 2026-12-28) | Matches how the core is built. A function called `poisson()` would break `glm(family = poisson)` in R |
| How do R and Julia connect? | Thin packages around the Python core. A [compiled core](design/compiled-core.md) in Rust may replace it later. The trial runs now; we decide on the port after v0.8.1 | [plan](archive/exchangeable-engines.md#languages) |
| Which further backend? | None yet. SQLite ran in the tests until the Rust core replaced the Python engines | [plan](archive/exchangeable-engines.md) |
| Own Rust code for speed? | No. Faster SciPy solver first | [Rust note](design/rust-backend.md) |
| Library of algorithm definitions? | Yes, about eight short pages, each written when its algorithm next changes | [algorithm definitions](design/algorithm-specs.md) |
| Poisson with fixed effects? | Yes, in v0.8.6, once weights exist. It is the most important missing estimator, in our judgment | [survey](surveys/fixest-feature-survey.md) |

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

## Now: trial of the compiled core

Moved ahead of v0.8.1 on 2026-12-28, because it needs neither factor variables nor weights. It stays on the branch `feature/rust-trial`. The [plan](design/compiled-core.md#trial) lists what it must pass.

- [x] Test that R can run our SQL on its own DuckDB connection.
- [ ] Trial in Rust: OLS and two-way fixed effects on DuckDB, called from Python and R. (L)

## v0.8.1: everyday regression

- [ ] Factor variables: `i(f)`, `i(f, x)`, `C(f)`, text columns, reference level. Gives simple event studies. (M)
- [ ] Interactions of three or more variables; IV part without parentheses. (S)
- [ ] R², adjusted and within R², RMSE, information criteria, Wald tests, level of confidence intervals. (S)
- [ ] Small-sample correction as a public option. (S)
- [ ] Weights: analytic and frequency. Last in this release, because it touches the solvers and every variance. (M–L)

**Done when** a standard results table (controls, factors, weights, clustered errors, fit statistics) needs no other package for estimation.

## v0.9.0: compiled core, if needed

If the trial passes, the port is decided after v0.8.1, when the R package has users and weights have settled the engine contract. The [plan](design/compiled-core.md) lists the conditions. If they hold, this comes before v0.8.2, whose features and all later ones are then written in the new core and renumbered. If not, v0.8.2 is next.

- [ ] Check whether Python is a real obstacle for R users. If not, stop here.
- [ ] Port the estimators, then the formula parser. (several L)
- [ ] R package without Python, then Julia. (M each)

## v0.8.2: panels, event studies and spatial errors

- [ ] Lags, leads and differences, with a check for gaps in time. (M)
- [ ] Clustering on interactions and on three or more variables. (S)
- [ ] Driscoll-Kraay and Newey-West standard errors. (M)
- [ ] Sun-Abraham, then local projections. (M each)
- [ ] Conley (spatial) standard errors. Sum the scores per location first, then pair nearby locations. (L)

## v0.8.3: many models, tables and plots

- [ ] Several outcomes and stepwise regressors from one set of cross-products. Decide first how missing values are treated, since models with different samples cannot share a scan. (M)
- [ ] Split samples and stepwise fixed effects. (M)
- [ ] Several kinds of standard errors from one fit. (M)
- [ ] Regression tables with several models side by side, through a plug-in for `maketables`. (S)
- [ ] Coefficient and event-study plots, with `matplotlib` as an optional dependency. (S)

**Done when** ten models on the same sample take less than twice the time of one, without fixed effects.

## v0.8.4: few clusters and weak instruments

- [ ] Jackknife (CRV3) and wild cluster bootstrap from sums per cluster. (M each)
- [ ] Effective F, Cragg-Donald, Kleibergen-Paap, Wu-Hausman, Sargan. (M)
- [ ] Anderson-Rubin confidence intervals, valid with weak instruments. (M)

## v0.8.5: after estimation

- [ ] Estimated fixed effects, with unidentified ones marked. (M)
- [ ] Residuals, fitted values and predictions, written to a table or Parquet file. (M)

## v0.8.6: Poisson

- [ ] Test the running time out of core on 100M rows with a prototype. Each fit repeats a weighted fixed-effects fit about 10 to 25 times.
- [ ] `ppml()`: Poisson with fixed effects, including a check for observations that are predicted perfectly (separation). (L)

## Later, if there is demand

Varying slopes · two-stage difference-in-differences · Gelbach decomposition · multiple-testing corrections · always-valid inference · PyTorch or a database server as an engine.

## Not planned

- From the original `duckreg`: the Ibis layer, compressed GLMs, DML, ridge estimators, bitpacked Mundlak.
- Quantile regression, negative binomial, logit and probit, randomization inference, HC2/HC3 with fixed effects.
- Formula macros, GPU solvers for fixed effects.
