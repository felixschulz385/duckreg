# Feature survey: fixest, pyfixest and duckreg

Date: 2026-12-25. Status: basis for the [roadmap](../roadmap.md).

## Summary

- **`duckreg` covers the core:** OLS, multi-way fixed effects and 2SLS with the usual standard errors. It is the only one of the three that estimates from data larger than memory. It also handles several endogenous regressors, which `pyfixest` does not.
- **The largest gaps are in everyday use,** not in exotic estimators: factor variables, weights, R², Wald tests, residuals, several models at once.
- **Most gaps fit our design.** They need only cross-products, sums by group or window functions, which DuckDB computes in one or a few scans.
- **One area could become a strength.** Many models on the same sample can share one scan of the data. The other two packages work through the rows in memory.
- **Poor fits:** quantile regression, general non-linear models, randomization inference and GPU solvers.

## How it was done

| Package | Version | Source |
|---|---|---|
| `fixest` (R) | 0.14.2, commit `963d1e7` | exported functions, manual, source code, news |
| `pyfixest` (Python) | 0.70.1 and the repository on 2026-12-25 | source code, its bundled reference pages, test calls |
| `duckreg` | open pull request #18, commit `0ceb51f` | test calls for each formula, standard-error and result feature |

The `fixest` column was read, not run: the R version on this machine is older (0.12.1). Features from add-on packages count only if the package calls them itself.

**Signs:** ● yes · ◐ partly · – no

**Size** is the work for `duckreg`: S (days of small changes in one layer), M (several layers, both backends), L (a new estimation loop or solver). **Release** refers to the [roadmap](../roadmap.md); "no" means not planned.

## Feature table

### 1. Estimators

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| OLS | ● | ● | ● | | | done |
| 2SLS | ● | ● | ● | | | done |
| Several endogenous regressors | ● | – | ● | | | done |
| Weighted least squares | ● | ● | – | Good: weighted sums per group. Touches all solvers and variances | M–L | v0.8 |
| Frequency weights | – | ● | – | Good: the compressed counts already work this way | S | v0.8 |
| Offset in OLS | ● | – | – | Trivial for users: subtract it from the outcome | S | no |
| Poisson with fixed effects | ● | ● | – | Possible: repeats a weighted fixed-effects fit 10 to 25 times, each with full scans | L | decision |
| Logit, probit | ● | ● | – | As Poisson, with less demand and the incidental-parameters problem | L | no |
| Negative binomial, non-linear in parameters | ● | – | – | Poor: general likelihood search over all rows | L | no |
| Quantile regression | – | ◐ no fixed effects | – | Poor: no sufficient statistics | L | no |
| Mediation, several mediators, joint inference | – | ◐ decomposition | ● | | | done |
| Balanced-panel Mundlak | – | – | ● | | | done |

### 2. Formula language

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| `y ~ x \| fe \| endog ~ z` | ● | ● | ◐ needs parentheses | Parser only | S | v0.8 |
| Fixed-effects interactions `a^b` | ● | ● | ● | | | done |
| `log()`, `exp()`, arithmetic in `I()` | ● | ● | ● | | | done |
| Any function of the host language | ● | ● | ◐ fixed list, SQL in `I()` | By design: terms must translate to SQL | | no |
| `a:b`, `a*b` with two variables | ● | ● | ● | | | done |
| Interactions of three or more | ● | ● | – | Product of columns | S | v0.8 |
| Factor variables `i(f)`, `C(f)`, text columns | ● | ● | – **`i(t)` is read as numeric `t`** | Good: one scan finds the levels, then one 0/1 column each | M | bug v0.7, feature v0.8 |
| `i(f, x)`, reference levels, binning | ● | ● | – | Same mechanism | M | v0.8 |
| Lags, leads, differences `l()`, `f()`, `d()` | ● | – | – | Very good: window functions, with a check for gaps in time | M | v0.9 |
| Polynomials, splines | ● | ● | – | Splines need knots first, then fixed SQL | M | no |
| No intercept | ● | ● | ● | | | done |
| Formula macros and interpolation | ● | – | – | Python f-strings do this | | no |

### 3. Fixed effects

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Any number of fixed effects | ● | ● | ● | | | done |
| Singleton removal | ● | ● | ● iterative | | | done |
| Exact two-way solution | – | – | ● up to 2,000 levels in the smaller one | | | done |
| Exact solution for three or more | – | – | – | Very good, see [Rust note](../design/rust-backend.md) | S–M | v0.8 |
| Preconditioned solver for sparse networks | – | ● | ◐ simpler preconditioner | | | done |
| Varying slopes `f[x]` | ● | ◐ no `predict()` | – | Possible: small blocks per level in place of means | L | later |
| Estimated effects `fixef()` | ● | ● | – | Good: the solvers already compute them, then discard them | M | v0.12 |
| Unidentified effects reported | ● | ◐ in the `within` solver | ◐ only inside the two-way solver | Good | S | v0.12 |

### 4. Standard errors

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| iid, HC1 | ● | ● | ● | | | done |
| HC2, HC3 without fixed effects | ● | ● | ● | | | done |
| HC2, HC3 with fixed effects | ● | – | – | Hard: needs the leverage of each row | L | no |
| Clustered, one-way and two-way | ● | ● | ● | | | done |
| Clustered, three-way and more | ● up to 4 | ● | – | Good: the same formula with more terms | S | v0.9 |
| Cluster on an interaction `a^b` | ● | – | – | Good: group by two columns | S | v0.9 |
| Jackknife by cluster (CRV3) | – | ● | – | Very good if effects are nested in clusters: cross-products per cluster | M | v0.11 |
| Wild cluster bootstrap | – | ● extra package | – | Very good: needs only sums per cluster | M | v0.11 |
| Driscoll-Kraay | ● | ● | – | Very good: scores per period, then a small matrix | S–M | v0.9 |
| Newey-West for panels | ● | ● | – | Good: self-join on lagged periods | M | v0.9 |
| Conley (spatial) | ● | – | – | Possible: pairs of nearby places. Cheap only if many rows share a location | L | later |
| Choice of small-sample correction | ● | ● | ◐ internal only | Expose what exists | S | v0.8 |
| New standard errors without a new fit | ● | ● | – | Good: compute several kinds in one fit | M | v0.10 |
| User-supplied variance function | ● | – | – | Needs row-level scores in memory | M | no |
| Causal cluster variance | – | ● | – | Low demand | M | no |
| Always-valid inference for monitoring | – | ◐ no fixed effects | – | Good fit, low demand here | S | later |

### 5. Instrumental variables

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| First-stage results and F | ● | ● | ● | | | done |
| Effective F (Olea-Pflueger) | – | ● | – | Very good: existing cross-products and variance | S | v0.11 |
| Cragg-Donald, Kleibergen-Paap | ● | – | – | Good: small matrices | M | v0.11 |
| Wu-Hausman, Sargan | ● | – | – | Good: small matrices | S | v0.11 |
| Weak-instrument robust intervals | – | – | – | Good: Anderson-Rubin from the same cross-products. New to all three | M | later |

### 6. Difference-in-differences

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Event study with `i(time, ref)` | ● | ● | – | Follows from factor variables | S | v0.8 |
| Sun-Abraham | ● | ● | – | Good: interactions, then weighted averages | M | v0.9 |
| Local projections | – | ● | – | Good once lags exist | M | v0.9 |
| Two-stage (Gardner) | – | ● | – | Needs estimated effects and a two-step variance | L | later |
| Balance table of means | ● | – | – | Easy, but outside regression | S | no |
| Treatment-pattern plot | – | ● | – | Aggregate in DuckDB, plot elsewhere | S | no |

### 7. After estimation

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Coefficient table, confidence intervals | ● | ● | ● 95% only | Add the level | S | v0.8 |
| R², adjusted, within, RMSE | ● | ● | – | Very good: sums of squares are mostly there | S | v0.8 |
| Wald and joint tests | ● | ● | – | Very good: small matrices | S | v0.8 |
| Log-likelihood, AIC, BIC | ● | ◐ log-likelihood, Poisson only | – | Trivial for OLS | S | v0.8 |
| Residuals and fitted values | ● | ● | – | Good: written to a table or Parquet file, not returned as an array | M | v0.12 |
| Prediction on new data | ● | ● | – | Good, after estimated effects | M | v0.12 |
| Prediction intervals | ◐ no fixed effects | ◐ no fixed effects | – | Low priority | M | no |
| Randomization inference | – | ● | – | Poor: thousands of refits | L | no |
| Multiple-testing corrections | – | ● | – | Bonferroni trivial, others need a bootstrap | S–M | later |
| Gelbach decomposition | – | ● | ◐ related: mediation | Good: cross-products of the full model | M | later |
| Leverage, Cook's distance | ● | – | – | Row-level output | M | no |

### 8. Several models at once

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Several outcomes | ● | ● | – | Very good: one scan, one more column each | M | v0.10 |
| Stepwise regressors `sw`, `csw`, `mvsw` | ● | ● | – | Very good: every model is a block of one matrix, if the sample is the same | M | v0.10 |
| Stepwise fixed effects | ● | ● | – | One solve per set of effects | M | v0.10 |
| Split samples | ● | ● | – | Good: group by the split variable without fixed effects, else one fit each | M | v0.10 |

### 9. Tables and plots

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Regression tables | ● | ● | – | Do not build. Connect to `maketables`, which accepts plug-ins | S | v0.10 |
| Coefficient and event-study plots | ● | ● | – | Do not build. `tidy()` is enough for any plotting package | S | no |

### 10. Data size and speed

| Feature | fixest | pyfixest | duckreg | Fit for duckreg | Size | Release |
|---|:-:|:-:|:-:|---|:-:|:-:|
| Data larger than memory | – | – | ● | | | done |
| Reads Parquet, CSV, JSON directly | – | – | ● | | | done |
| Memory planning, Slurm limits | – | – | ● | | | done |
| Compression to sufficient statistics | – | – removed | ● | | | done |
| pandas, Polars, Arrow input | – (R data) | ● | ● | | | done |
| Compiled core | C++ | Rust | DuckDB (C++), NumPy, SciPy | See [Rust note](../design/rust-backend.md) | | |
| GPU | – | ◐ experimental | – | Poor: the limit is reading the data | L | no |

## What follows for duckreg

**Rule for new features.** Build a feature when it can be computed from cross-products, sums by group or window functions, and when economists use it often. Leave it out when it needs repeated passes over single rows, or when another package can do it from our output.

**First:** factor variables, weights, R² and tests. Without them a user has to leave `duckreg` for ordinary work.

**Then:** lags, event studies and panel standard errors. SQL suits all of these.

**Our own strength:** many models from one scan. This follows from the design, and it needs no compiled code.

**Open question:** Poisson with fixed effects is the most important missing estimator, in our judgment, for example for counts in health and trade. It was ruled out on 2026-12-09. See the [roadmap](../roadmap.md#decisions-needed).

## Sources

- `fixest`: <https://github.com/lrberge/fixest>, <https://cran.r-project.org/package=fixest>
- `pyfixest`: <https://github.com/py-econometrics/pyfixest>, including its [list of decided differences from `fixest`](https://github.com/py-econometrics/pyfixest/blob/master/docs/developer/fixest-compatibility.md)
- `within` solver: <https://github.com/py-econometrics/within>
- `maketables`: <https://github.com/py-econometrics/maketables>
