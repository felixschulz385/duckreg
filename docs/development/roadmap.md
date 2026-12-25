# Roadmap

Updated 2026-12-25. This is the only active plan. Finished work is in the [release history](release-history.md).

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
| When to rebuild the core? | Right after v0.7.0, before new features. Otherwise each feature is written once per backend and then moved | [architecture](design/architecture.md) |
| How do R and Julia connect? | Thin packages around the Python core. A shared Rust core stays possible | [architecture](design/architecture.md#languages) |
| Which further backend? | None yet. SQLite runs in the tests only, to keep the SQL portable | [architecture](design/architecture.md) |
| Own Rust code for speed? | No. Faster SciPy solver first | [Rust note](design/rust-backend.md) |
| Library of algorithm definitions? | Yes, about eight short pages, each written when its algorithm next changes | [algorithm definitions](design/algorithm-specs.md) |
| Poisson with fixed effects? | Decide once weights exist, after a test of its running time out of core. It is the most important missing estimator, in our judgment | [survey](surveys/fixest-feature-survey.md) |

## v0.7.0: release what is built

- [ ] Merge pull requests #15, #16, #17, #18 and #19, in this order.
- [ ] **Fix a wrong result:** `y ~ x + i(t)` is fitted with `t` as a number, without a warning. `i()` must raise an error until factor variables exist. (S)
- [ ] Tag `v0.7.0`.

## v0.8.0: exchangeable engines

The [architecture](design/architecture.md) document describes the target. Each step is a separate pull request. `duckreg()` and its results stay the same, and the existing tests must pass each time.

- [ ] 1. Define the model description, the engine contract and one set of tests that every engine must pass.
- [ ] 2. Move OLS and fixed effects to the new core, with NumPy and DuckDB.
- [ ] 3. Apply the stop rule below.
- [ ] 4. Add the [faster solver](design/fixed-effects-solvers.md#next-solver), after the stop rule so that its gain does not hide a loss elsewhere.
- [ ] 5. Move 2SLS, then mediation. Delete each old version in the same pull request.
- [ ] 6. Add the loader registry. NumPy then no longer needs DuckDB to read its data.
- [ ] 7. Run the engine tests on SQLite, in the test suite only.
- [ ] 8. Merge `fitter` and `demean_backend` into one `engine` option, with a transition period.
- [ ] 9. First R package around the core. Julia follows the same way later.

Steps 2, 4 and 5 also write the [algorithm definitions](design/algorithm-specs.md) for what they move.

**Stop rule:** after step 2, compare speed and memory with v0.7 on the sciCORE suites. If the 100M-row runs need more than 10% more time or no longer fit in 2 GB, revise the contract before going on.

## v0.8.1: everyday regression

- [ ] Factor variables: `i(f)`, `i(f, x)`, `C(f)`, text columns, reference level. Gives simple event studies. (M)
- [ ] Interactions of three or more variables; IV part without parentheses. (S)
- [ ] R², adjusted and within R², RMSE, information criteria, Wald tests, level of confidence intervals. (S)
- [ ] Small-sample correction as a public option. (S)
- [ ] Weights: analytic and frequency. Last in this release, because it touches the solvers and every variance. (M–L)

**Done when** a standard results table (controls, factors, weights, clustered errors, fit statistics) needs no other package for estimation.

## v0.8.2: panels and event studies

- [ ] Lags, leads and differences, with a check for gaps in time. (M)
- [ ] Clustering on interactions and on three or more variables. (S)
- [ ] Driscoll-Kraay and Newey-West standard errors. (M)
- [ ] Sun-Abraham, then local projections. (M each)

## v0.8.3: many models, one scan

- [ ] Several outcomes and stepwise regressors from one set of cross-products. Decide first how missing values are treated, since models with different samples cannot share a scan. (M)
- [ ] Split samples and stepwise fixed effects. (M)
- [ ] Several kinds of standard errors from one fit. (M)
- [ ] Plug-in for regression tables with `maketables`. (S)

**Done when** ten models on the same sample take less than twice the time of one, without fixed effects.

## v0.8.4: few clusters and weak instruments

- [ ] Jackknife (CRV3) and wild cluster bootstrap from sums per cluster. (M each)
- [ ] Effective F, Cragg-Donald, Kleibergen-Paap, Wu-Hausman, Sargan. (M)

## v0.8.5: after estimation

- [ ] Estimated fixed effects, with unidentified ones marked. (M)
- [ ] Residuals, fitted values and predictions, written to a table or Parquet file. (M)

## Later, if there is demand

Varying slopes · Conley standard errors · two-stage difference-in-differences · Anderson-Rubin intervals · Gelbach decomposition · multiple-testing corrections · always-valid inference · PyTorch or a database server as an engine.

## Not planned

- From the original `duckreg`: the Ibis layer, compressed GLMs, DML, ridge estimators, bitpacked Mundlak.
- Quantile regression, negative binomial, logit and probit, randomization inference, HC2/HC3 with fixed effects.
- Own tables and plots, formula macros, GPU solvers for fixed effects.
