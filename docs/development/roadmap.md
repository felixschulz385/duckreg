# Roadmap

Updated 2026-12-25. This is the only active plan. Finished work is in the [release history](release-history.md).

**Goal:** the regressions economists run every day, on data larger than memory, with results that match `fixest`.

**Rules**

- A feature belongs here if it can be computed from cross-products, sums by group or window functions, and if economists use it often. The [feature survey](surveys/fixest-feature-survey.md) applies this rule to each feature.
- Each feature works with both fitters, or raises a clear error. It never returns a different model without a warning.
- Each feature is tested against `pyfixest`, or against `fixest` where `pyfixest` lacks it.
- Work goes through pull requests, see [`AGENTS.md`](../../AGENTS.md).

Sizes: S small, one layer · M several layers and both backends · L a new solver or estimation loop. The order is set; dates are not.

## v0.7.0: release what is built

- [ ] Merge pull requests #15, #16, #17 and #18, in this order.
- [ ] Merge the documentation restructure (this branch).
- [ ] **Fix a wrong result:** `y ~ x + i(t)` is fitted with `t` as a number, without a warning. `i()` must raise an error until factor variables exist. (S)
- [ ] Tag `v0.7.0`.

## v0.8: everyday regression

- [ ] Faster in-memory solver for fixed effects: exact for three or more, sparse matrices otherwise. See the [Rust note](design/rust-backend.md). (S–M)
- [ ] Factor variables: `i(f)`, `i(f, x)`, `C(f)`, text columns, reference level. Gives simple event studies. (M)
- [ ] Interactions of three or more variables; IV part without parentheses. (S)
- [ ] R², adjusted and within R², RMSE, information criteria, Wald tests, level of confidence intervals. (S)
- [ ] Small-sample correction as a public option. (S)
- [ ] Weights: analytic and frequency. Last in this release, because it touches the solvers and every variance. (M–L)

**Done when** a standard results table (controls, factors, weights, clustered errors, fit statistics) needs no other package for estimation.

## v0.9: panels and event studies

- [ ] Lags, leads and differences, with a check for gaps in time. (M)
- [ ] Clustering on interactions and on three or more variables. (S)
- [ ] Driscoll-Kraay and Newey-West standard errors. (M)
- [ ] Sun-Abraham, then local projections. (M each)

## v0.10: many models, one scan

- [ ] Several outcomes and stepwise regressors from one set of cross-products. Decide first how missing values are treated, since models with different samples cannot share a scan. (M)
- [ ] Split samples and stepwise fixed effects. (M)
- [ ] Several kinds of standard errors from one fit. (M)
- [ ] Plug-in for regression tables with `maketables`. (S)

**Done when** ten models on the same sample take less than twice the time of one, without fixed effects.

## v0.11: few clusters and weak instruments

- [ ] Jackknife (CRV3) and wild cluster bootstrap from sums per cluster. (M each)
- [ ] Effective F, Cragg-Donald, Kleibergen-Paap, Wu-Hausman, Sargan. (M)

## v0.12: after estimation

- [ ] Estimated fixed effects, with unidentified ones marked. (M)
- [ ] Residuals, fitted values and predictions, written to a table or Parquet file. (M)

## Later, if there is demand

Varying slopes · Conley standard errors · two-stage difference-in-differences · Anderson-Rubin intervals · Gelbach decomposition · multiple-testing corrections · always-valid inference.

## Decisions needed

1. **Architecture.** The [proposal](design/architecture.md) separates languages, engines and data sources. Recommendation: do it right after v0.7.0 and before the features below, because each feature would otherwise be written once per backend and then moved. All later releases shift by one.
2. **Poisson with fixed effects.** Compressed GLMs were ruled out on 2026-12-09. Poisson with fixed effects is a different method, and in our judgment the most important missing estimator. It needs weights first. Recommendation: decide after v0.8, on the basis of a test of its running time out of core.
3. **Rust.** Recommendation: no own Rust code; faster SciPy solver first. See the [Rust note](design/rust-backend.md).
4. **Library of algorithm definitions.** Recommendation: yes, about eight short pages, starting with the algorithms that v0.8 changes. See the [proposal](design/algorithm-specs.md).

## Not planned

- From the original `duckreg`: the Ibis layer, compressed GLMs, DML, ridge estimators, bitpacked Mundlak.
- Quantile regression, negative binomial, logit and probit, randomization inference, HC2/HC3 with fixed effects.
- Own tables and plots, formula macros, GPU solvers.
