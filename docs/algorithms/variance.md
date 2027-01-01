# Variance of OLS estimates

Status: built (on the engine core since v0.8.0).
Last checked against the code: 2026-12-31.
References: MacKinnon and White (1985) for HC2 and HC3; Cameron, Gelbach and Miller (2011) for two-way clustering. The small-sample corrections follow `fixest` and `pyfixest`.

## 1. Purpose

Standard errors for OLS, with and without absorbed fixed effects: homoskedastic, robust to heteroskedasticity, and multi-way clustered (up to four terms).

## 2. Definition

`X` is the N x k matrix of regressors after [absorption](absorption.md) and after dropping collinear columns, `e` the residuals, `B = (X'X)^-1`.

```
V = c * B M B
```

| `vcov` | M | c |
|---|---|---|
| `"iid"` | `e'e / (N-1) * X'X` | `(N-1) / (N-K)` |
| `"HC1"`, `"hetero"` | `sum_i e_i^2 x_i x_i'` | `N / (N-K)` |
| `"HC2"` | `sum_i e_i^2 / (1-h_i) x_i x_i'` | `N / (N-K)` |
| `"HC3"` | `sum_i e_i^2 / (1-h_i)^2 x_i x_i'` | `N / (N-K)` |
| `"~ g"` (or `{"CRV1": "g"}`) | `sum_g s_g s_g'`, with `s_g = sum_(i in g) e_i x_i` | `(N-1) / (N-K) * G / (G-1)` |
| `"~ g + h"` (up to four terms) | inclusion-exclusion `sum_p w_p M_p` over non-empty subsets of terms (`M_g + M_h - M_gh` for two terms) | as CRV1, with `G` the smallest cluster count among the remaining terms |

The option `ssc` changes `c`, with the definitions of `fixest`:

- `k_adj = false` leaves out the factor with `N-K`.
- `G_adj = false` leaves out `G / (G-1)`.
- `G_df = "conventional"` multiplies each `M_p` by its own `G_p / (G_p - 1)`. The default takes the smallest `G` for all.
- `k_fixef` changes `K`, see section 5.

`h_i = x_i' B x_i` is the leverage, `G` the number of clusters, `gh` the combinations of both variables that occur, and `K` the number of parameters from section 5. For `iid` the two factors give the usual `e'e / (N-K)`. `fixest` uses the same smallest `G`.

### Weights

Frequency weights `w_i` give the results of the data with row i repeated `w_i` times, so `N = sum_i w_i`.

Analytic weights `w_i` change the definitions as follows. `W` is the diagonal matrix of the weights, and `N` still counts rows.

| | With analytic weights |
|---|---|
| Bread | `B = (X'WX)^-1` |
| Coefficients | `b = B X'Wy` |
| M for `iid` | `sum_i w_i e_i^2 / (N-1) * X'WX` |
| M for `HC1`, `HC2`, `HC3` | `w_i^2 e_i^2` in place of `e_i^2`, with `h_i = w_i x_i' B x_i` |
| M with clusters | `s_g = sum_(i in g) w_i e_i x_i` |

The code first multiplies the analytic weights by a constant so that their mean is 1. Coefficients, variances and fit statistics therefore do not depend on the unit of the weights, and `sum_i w_i = N`. `sigma2` in `vcov_meta` is on this scale: the error variance of a row with average weight.

[2SLS](2sls.md) uses weighted cross-products in both stages (`Z'WZ`, `Z'WD`, `Z'Wy`), and [mediation](mediation.md) weights every equation.

**Fit statistics.** R² and its variants use weighted sums of squares around weighted means. RMSE is `sqrt(sum_i w_i e_i^2 / sum_i w_i)`. The log-likelihood is that of `lm()` in R:

```
(sum_i log w_i - N (log(2 pi) + 1 - log N + log(sum_i w_i e_i^2))) / 2
```

## 3. Sample

The estimation sample. Rows with a missing value in any variable that remains after simplifying the `vcov` formula are dropped. `N` counts observations, also when the data are [compressed](compression.md). A row with a missing weight or a weight of zero is not in the sample.

## 4. Algorithm

1. Compute the cross-products and solve for the coefficients.
2. Make one pass over the data for `M`. Multi-way clustering gets all non-zero inclusion-exclusion products from the same call (`cluster_terms` in `rust/core/src/vcov.rs`).
3. Compute `V` and average it with its transpose.

With an intercept, steps 1 and 2 use regressors minus their means. A linear map then gives the variance of the original intercept. Without an intercept, and after absorption, plain cross-products are used.

## 5. Degrees of freedom

```
K = k + sum_j L_j - (m-1) - sum_(j in S) (L_j - 1)
```

`m` is the number of effects, `L_j` the number of levels of effect j. Without fixed effects `K = k`. `k` includes the intercept, if there is one. `S` contains the effects that cost no additional degrees of freedom. Each counts once:

- effects nested in another effect of the model, for every variance type;
- effects nested in at least one cluster term, for clustered variances. This includes an effect that equals a single-variable term (`firm` is not nested in `firm^year`, while `firm^year` is nested in `firm` and `firm^year`).

With `ssc`, `k_fixef = "full"` leaves out the last sum, and `k_fixef = "none"` gives `K = k`.

t-tests and confidence intervals use `N - K` degrees of freedom, with clusters `G - 1` (multi-way: the smallest `G` among the remaining terms).

## 6. Special cases

| Case | Result |
|---|---|
| `N <= K` | warning; standard errors are `NaN`, also with `k_adj = false` |
| Fewer than two clusters in a cluster variable | error |
| HC2 or HC3 with fixed effects | error |
| More than four cluster terms after simplification | error |
| Same variable named twice in a term, repeated terms, or superset terms (`~ a + a^b`) | simplified in `rust/core/src/dependence.rs` |
| Cluster is also a regressor | grouped by the original value, never by a rounded or demeaned one |
| Leverage of 1 | `1 - h_i` is set to at least 1e-10 |
| Multi-way matrix with negative eigenvalues | set to zero, with a warning ("Two-way" for two terms, "Multi-way" for three or more) if they exceed rounding error. Scale uses the absolute inclusion-exclusion weights. The warning does not depend on the units of the regressors. A coefficient whose variance is negative and would become zero gets `NaN` |
| Negative weight, or a frequency weight with decimals | error |
| `vcov="none"` | no variance is computed |

## 7. Differences

- HC2 and HC3 keep the factor `N / (N-K)`, as in `pyfixest`. R `sandwich` and `statsmodels` leave it out.
- More than two effects: `K` subtracts one level per additional effect, as `fixest` does. The exact number can be smaller when the effects fall into separate groups.

- Log-likelihood, AIC and BIC with analytic weights: `fixest` leaves the residuals unweighted there, so its values differ. The log-likelihood of `lm()` in R equals that of `omnireg`.
- R² of 2SLS with analytic weights: `fixest` 0.14.2 divides the unweighted sum of squared residuals of the second stage by the weighted sum of squares of the outcome. `omnireg` weights both.

## 8. Checks

- Weights: `test_weights.py`, analytic ones against closed forms and `pyfixest`, frequency ones against repeated rows and `pyfixest`; against `fixest` and `lm()` in `r/tests/testthat/test-ols.R`
- `pyfixest`: `test_vcov.py`, `test_pooled_ols.py`, `test_fe_demean.py`, `test_two_way_solve.py::test_staggered_panel_matches_pyfixest`
- `ssc`: `test_ssc.py`, all 24 choices against `pyfixest`, and against `fixest` in `r/tests/testthat/test-ols.R`
- Closed form, both engines: `test_no_intercept.py::test_pooled_ols_no_intercept_matches_closed_form`
- Nested effects: `test_fe_demean.py::test_fe_nesting_detected_in_either_fe_order`, `test_linear_engines.py::test_fe_nested_in_both_finer_fe_and_cluster_is_not_double_counted`
- Special cases: `test_vcov.py::test_single_cluster_raises_value_error`, `::test_saturated_n_le_dfk_warns_and_returns_nan_inference`, `::test_twoway_psd_warning_does_not_depend_on_units`
- Cluster as regressor: `test_linear_engines.py::test_cluster_on_regressor_with_digits_compression_keeps_unrounded_clusters`

Code: `variance` in `rust/core/src/vcov.rs`, with `M` from `meat` of each engine. [2SLS](2sls.md) and [mediation](mediation.md) use the same code.
