# Two-stage least squares

Status: built (in the Rust core since December 2026).
Last checked against the code: 2026-12-29.
References: Wooldridge (2010), *Econometric Analysis of Cross Section and Panel Data*, chapter 5. The corrections follow `fixest` and `pyfixest`.

## 1. Purpose

Estimate the effect of endogenous regressors with instruments, with or without absorbed fixed effects.

## 2. Definition

`Z = [X I]` holds the exogenous regressors `X` and the instruments `I`. `D` holds the endogenous variables and `y` is the outcome. All are taken after [absorption](absorption.md).

```
first stage    Pi = (Z'Z)^-1 Z'D          one column per endogenous variable
second stage   Xhat = [X  Z Pi] = Z L     L picks the columns of X and appends Pi
               b = (Xhat'Xhat)^-1 Xhat'y
residuals      e = y - [X D] b            with the actual D
```

The [variance](variance.md) is the OLS formula with `Xhat` as regressors and `e` as residuals: `V = c * B M B` with `B = (Xhat'Xhat)^-1` and scores `e_i xhat_i`. Since `xhat_i = L' z_i`, `M = L' M_z L`, where `M_z` is built from the columns of `Z`. `c` and the degrees of freedom are those of OLS, with `k` the number of columns of `[X D]`.

Each first stage is the OLS fit of one endogenous variable on `Z`, with the same variance type.

**First-stage F.** The Wald statistic that the coefficients on the instruments are zero, divided by their number `q`. It uses the chosen variance, so it is robust or clustered when `V` is. The p-value comes from `F(q, df)`. An instrument is called weak below `F = 10`. If the covariance matrix of these coefficients is singular, there is no F and a warning says so. This happens when there are no more clusters than instruments, and in some models with two-way clustering.

## 3. Sample

As for [absorption](absorption.md#3-sample). The columns of the outcome, `X`, `D`, `I`, the effects and the clusters all count. One sample serves both stages. Rows are never compressed.

## 4. Algorithm

1. Absorb the fixed effects from `y`, `X`, `D` and `I` together.
2. Compute the cross-products of `[y D Z]` once.
3. Drop collinear and absorbed columns of `Z`. A warning names them.
4. Solve each first stage.
5. Get `Xhat'Xhat = L'(Z'Z)L` and `Xhat'y = L'Z'y`, and solve. `Xhat` is never stored.
6. For each variance, make one pass over the data for `M_z`, then `M = L' M_z L`.

With an intercept, the cross-products are centred. A linear map gives the intercept and its variance. Without an intercept they are plain cross-products.

## 5. Numerics

Collinear columns are found as for OLS, with tolerance `1e-12`. The scale is that of the column before absorption, so a column that the effects absorb is dropped.

## 6. Special cases

| Case | Result |
|---|---|
| Fewer instruments than endogenous variables, after dropping | error: underidentified |
| Second-stage regressors collinear, such as two endogenous variables with the same first stage | error |
| Exogenous regressor collinear or absorbed | dropped from both stages |
| HC2 or HC3 | error |
| `se_method="none"` | no variance and no F |
| `method="mundlak"` | error |
| Not enough memory in NumPy | the fit is repeated with DuckDB |

Cluster and sample cases are those of [variance](variance.md#6-special-cases).

## 7. Differences

- `pyfixest` takes one endogenous variable only.
- `fixest` also reports Wu-Hausman and Sargan tests. `omnireg` does not yet.

## 8. Checks

- `pyfixest`, both engines, 0 to 3 effects, iid, HC1 and clustered: `test_2sls_pyfixest.py`
- Two endogenous variables against the closed form: `test_2sls_pyfixest.py`
- Large offset, collinear and absorbed instruments: `test_2sls_pyfixest.py`
- First stages, errors, dropped columns: `test_2sls.py`
- The earlier Python version, `rust/tests/python_iv.py`, with random models: `rust/tests/test_iv.py`

Code: `fit_iv` in `rust/core/src/vcov.rs`; `Duck2SLS` in `omnireg/estimators/Duck2SLS.py` adds the first-stage results.
