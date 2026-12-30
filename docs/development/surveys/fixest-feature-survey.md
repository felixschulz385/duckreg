# Feature survey: fixest, pyfixest and omnireg

Date: 2026-12-25. Status: basis for the [roadmap](../roadmap.md).

## Summary

- **`omnireg` covers the core:** OLS, multi-way fixed effects and 2SLS with the usual standard errors. It is the only one of the three that estimates from data larger than memory. It also handles several endogenous regressors, which `pyfixest` does not.
- **The largest gaps are in everyday use,** not in exotic estimators: factor variables, weights, R², Wald tests, residuals, several models at once.
- **Most gaps fit our design.** They need only cross-products, sums by group or window functions, which DuckDB computes in one or a few scans.
- **One area could become a strength.** Many models on the same sample can share one scan of the data. The other two packages work through the rows in memory.
- **Poor fits:** quantile regression, general non-linear models, randomization inference and GPU solvers.

## How it was done

| Package | Version | Source |
|---|---|---|
| `fixest` (R) | 0.14.2, commit `963d1e7` | exported functions, manual, source code, news |
| `pyfixest` (Python) | 0.70.1 and the repository on 2026-12-25 | source code, its bundled reference pages, test calls |
| `omnireg`, then called `duckreg` | open pull request #18, commit `0ceb51f` | test calls for each formula, standard-error and result feature |

The `fixest` column was read, not run: the R version on this machine is older (0.12.1). Features from add-on packages count only if the package calls them itself.

**Signs:** ● yes · ◐ partly · – no

**Size** is the work for `omnireg`: S (days of small changes in one layer), M (several layers, both backends), L (a new estimation loop or solver). **Plan** says whether we want it; the [roadmap](../roadmap.md) says in which release.

## Feature table

### 1. Estimators

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| OLS | ● | ● | ● | | | done |
| 2SLS | ● | ● | ● | | | done |
| Several endogenous regressors | ● | – | ● | | | done |
| Weighted least squares | ● | ● | – | Good: weighted sums per group. Touches all solvers and variances | M–L | planned |
| Frequency weights | – | ● | – | Good: the compressed counts already work this way | S | planned |
| Offset in OLS | ● | – | – | Trivial for users: subtract it from the outcome | S | no |
| Poisson with fixed effects | ● | ● | – | Possible: repeats a weighted fixed-effects fit 10 to 25 times, each with full scans | L | planned |
| Logit, probit | ● | ● | – | As Poisson, with less demand and the incidental-parameters problem | L | no |
| Negative binomial, non-linear in parameters | ● | – | – | Poor: general likelihood search over all rows | L | no |
| Quantile regression | – | ◐ no fixed effects | – | Poor: no sufficient statistics, and fixed effects cannot be subtracted | L | no |
| Mediation, several mediators, joint inference | – | ◐ decomposition | ● | | | done |
| Balanced-panel Mundlak | – | – | ● | | | done |

### 2. Formula language

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| `y ~ x \| fe \| endog ~ z` | ● | ● | ◐ needs parentheses | Parser only | S | planned |
| Fixed-effects interactions `a^b` | ● | ● | ● | | | done |
| `log()`, `exp()`, arithmetic in `I()` | ● | ● | ● | | | done |
| Any function of the host language | ● | ● | ◐ fixed list, SQL in `I()` | By design: terms must translate to SQL | | no |
| `a:b`, `a*b` with two variables | ● | ● | ● | | | done |
| Interactions of three or more | ● | ● | – | Product of columns | S | planned |
| Factor variables `i(f)`, `C(f)`, text columns | ● | ● | – raises an error | Good: one scan finds the levels, then one 0/1 column each | M | planned |
| `i(f, x)`, reference levels, binning | ● | ● | – | Same mechanism | M | planned |
| Lags, leads, differences `l()`, `f()`, `d()` | ● | – | – | Very good: window functions, with a check for gaps in time | M | planned |
| Polynomials, splines | ● | ● | – | Splines need knots first, then fixed SQL | M | no |
| No intercept | ● | ● | ● | | | done |
| Formula macros and interpolation | ● | – | – | Python f-strings do this | | no |

### 3. Fixed effects

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Any number of fixed effects | ● | ● | ● | | | done |
| Singleton removal | ● | ● | ● iterative | | | done |
| Exact two-way solution | – | – | ● up to 2,000 levels in the smaller one | | | done |
| Exact solution for three or more | – | – | – | Very good, see [algorithm](../../algorithms/absorption.md#4-algorithm) | S–M | planned |
| Preconditioned solver for sparse networks | – | ● | ◐ simpler preconditioner | | | done |
| Varying slopes `f[x]` | ● | ◐ no `predict()` | – | Possible: small blocks per level in place of means | L | later |
| Estimated effects `fixef()` | ● | ● | – | Good: the solvers already compute them, then discard them | M | planned |
| Unidentified effects reported | ● | ◐ in the `within` solver | ◐ only inside the two-way solver | Good | S | planned |

### 4. Standard errors

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| iid, HC1 | ● | ● | ● | | | done |
| HC2, HC3 without fixed effects | ● | ● | ● | | | done |
| HC2, HC3 with fixed effects | ● | – | – | Possible with one effect, or if all but the largest have few levels: leverage then follows from group counts and a small matrix. Hard otherwise | M–L | no |
| Clustered, one-way and two-way | ● | ● | ● | | | done |
| Clustered, three-way and more | ● up to 4 | ● | – | Good: the same formula with more terms | S | planned |
| Cluster on an interaction `a^b` | ● | – | – | Good: group by two columns | S | planned |
| Jackknife by cluster (CRV3) | – | ● | – | Very good if effects are nested in clusters: cross-products per cluster | M | planned |
| Wild cluster bootstrap | – | ● extra package | – | Very good: needs only sums per cluster | M | planned |
| Driscoll-Kraay | ● | ● | – | Very good: scores per period, then a small matrix | S–M | planned |
| Newey-West for panels | ● | ● | – | Good: self-join on lagged periods | M | planned |
| Conley (spatial) | ● | – | – | Possible: pairs of nearby places. Cheap only if many rows share a location | L | planned |
| Choice of small-sample correction | ● | ● | ◐ internal only | Expose what exists | S | planned |
| New standard errors without a new fit | ● | ● | – | Good: compute several kinds in one fit | M | planned |
| User-supplied variance function | ● | – | – | Needs row-level scores in memory | M | no |
| Causal cluster variance | – | ● | – | Low demand | M | no |
| Always-valid inference for monitoring | – | ◐ no fixed effects | – | Good fit, low demand here | S | later |

### 5. Instrumental variables

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| First-stage results and F | ● | ● | ● | | | done |
| Effective F (Olea-Pflueger) | – | ● | – | Very good: existing cross-products and variance | S | planned |
| Cragg-Donald, Kleibergen-Paap | ● | – | – | Good: small matrices | M | planned |
| Wu-Hausman, Sargan | ● | – | – | Good: small matrices | S | planned |
| Weak-instrument robust intervals | – | – | – | Good: Anderson-Rubin from the same cross-products. New to all three | M | planned |

### 6. Difference-in-differences

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Event study with `i(time, ref)` | ● | ● | – | Follows from factor variables | S | planned |
| Sun-Abraham | ● | ● | – | Good: interactions, then weighted averages | M | planned |
| Local projections | – | ● | – | Good once lags exist | M | planned |
| Two-stage (Gardner) | – | ● | – | Needs estimated effects and a two-step variance | L | later |
| Balance table of means | ● | – | – | Easy, but outside regression | S | no |
| Treatment-pattern plot | – | ● | – | Aggregate in DuckDB, plot elsewhere | S | no |

### 7. After estimation

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Coefficient table, confidence intervals | ● | ● | ● 95% only | Add the level | S | planned |
| R², adjusted, within, RMSE | ● | ● | – | Very good: sums of squares are mostly there | S | planned |
| Wald and joint tests | ● | ● | – | Very good: small matrices | S | planned |
| Log-likelihood, AIC, BIC | ● | ◐ log-likelihood, Poisson only | – | Trivial for OLS | S | planned |
| Residuals and fitted values | ● | ● | – | Good: written to a table or Parquet file, not returned as an array | M | planned |
| Prediction on new data | ● | ● | – | Good, after estimated effects | M | planned |
| Prediction intervals | ◐ no fixed effects | ◐ no fixed effects | – | Low priority | M | no |
| Randomization inference | – | ● | – | Poor: thousands of refits | L | no |
| Multiple-testing corrections | – | ● | – | Bonferroni trivial, others need a bootstrap | S–M | later |
| Gelbach decomposition | – | ● | ◐ related: mediation | Good: cross-products of the full model | M | later |
| Leverage, Cook's distance | ● | – | – | Row-level output | M | no |

### 8. Several models at once

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Several outcomes | ● | ● | – | Very good: one scan, one more column each | M | planned |
| Stepwise regressors `sw`, `csw`, `mvsw` | ● | ● | – | Very good: every model is a block of one matrix, if the sample is the same | M | planned |
| Stepwise fixed effects | ● | ● | – | One solve per set of effects | M | planned |
| Split samples | ● | ● | – | Good: group by the split variable without fixed effects, else one fit each | M | planned |

### 9. Tables and plots

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Regression tables | ● | ● | – | Python: connect to `maketables`, which accepts plug-ins. R: `modelsummary` works | S | planned |
| Coefficient and event-study plots | ● | ● | – | Python: one function on top of `tidy()`. R: `modelplot()` works | S | planned |

### 10. Data size and speed

| Feature | fixest | pyfixest | omnireg | Fit for omnireg | Size | Plan |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Data larger than memory | – | – | ● | | | done |
| Reads Parquet, CSV, JSON directly | – | – | ● | | | done |
| Memory planning, Slurm limits | – | – | ● | | | done |
| Compression to sufficient statistics | – | – removed | ● | | | done |
| pandas, Polars, Arrow input | – (R data) | ● | ● | | | done |
| Compiled core | C++ | Rust | DuckDB (C++), NumPy, SciPy | See [Rust note](../design/rust-backend.md) | | |
| GPU | – | ◐ experimental | – | Poor: the limit is reading the data | L | no |

## What follows for omnireg

**First:** factor variables, weights, R² and tests. Without them a user has to leave `omnireg` for ordinary work.

**Then:** lags, event studies and panel standard errors. SQL suits all of these.

**Our own strength:** many models from one scan. This follows from the design, and it needs no compiled code.

**Last step:** Poisson with fixed effects is the most important missing estimator, in our judgment, for example for counts in health and trade. It needs weights first.

## Sources

- `fixest`: <https://github.com/lrberge/fixest>, <https://cran.r-project.org/package=fixest>
- `pyfixest`: <https://github.com/py-econometrics/pyfixest>, including its [list of decided differences from `fixest`](https://github.com/py-econometrics/pyfixest/blob/master/docs/developer/fixest-compatibility.md)
- `within` solver: <https://github.com/py-econometrics/within>
- `maketables`: <https://github.com/py-econometrics/maketables>
