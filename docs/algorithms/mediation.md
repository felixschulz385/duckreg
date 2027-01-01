# Parallel linear mediation

Status: built (in the Rust core since December 2026).
Last checked against the code: 2026-12-29.
References: MacKinnon (2008), *Introduction to Statistical Mediation Analysis*; Sobel (1982) for delta-method standard errors; Cameron, Gelbach and Miller (2011) for two-way clustering.

## 1. Purpose

Estimate direct, specific indirect, total indirect, and total effects in a parallel mediation system, with or without absorbed fixed effects.

## 2. Definition

All variables are taken after [absorption](absorption.md): outcome `y`, exposures `X`, mediators `M = [m_1 ... m_p]`, and controls `C`.

```
mediator equations   m_k = X A_{.,k} + C G_k + u_k    for k = 1..p
outcome equation     y   = X D + M B + C P + e
direct effect        DE_j = D_j
specific indirect    IE_{j,k} = A_{j,k} B_k
total indirect       TIE_j = sum_k IE_{j,k}
total effect         TE_j = DE_j + TIE_j
```

Each equation is fitted by OLS with the chosen [variance](variance.md). Standard errors use the first-order delta method:

- Under `iid` and heteroskedastic (`HC1`, `HC2`, `HC3`) errors, mediator and outcome coefficients are treated as uncorrelated (`Cov(A, B) = 0`).
- Under clustered (`CRV1`) errors, `Cov(A_{.,k}, theta_out)` is included from the cross-product of scores between mediator equation `k` and the outcome equation, using the same inclusion-exclusion weights from `cluster_terms`. Each clustering term is weighted by `sign(c) * sqrt(|c_k * c_out|)`.
- For multiple mediators, the mediator-block contribution `B' Cov(A_{j,.}) B` comes from the variance of exposure `j` on the combined residual `sum_k B_k u_k` over the shared mediator regressors.

## 3. Sample

As for [absorption](absorption.md#3-sample). Columns of `y`, `X`, `M`, `C`, effects, and clusters all enter one shared sample. Rows are never compressed.

## 4. Algorithm

1. Absorb fixed effects from `y`, `X`, `M`, and `C` together.
2. Compute one cross-product matrix over `[y, X, M, C]`.
3. Check rank of `[X, C]` (if `p > 0`) and `[X, M, C]`. Stop with an error if any exposure or mediator is collinear or absorbed. Drop collinear or absorbed controls with a warning.
4. Solve each mediator equation and the outcome equation by least squares on the shared cross-products.
5. Under `CRV1`, make one pass per mediator for cluster-score cross-products with the outcome equation.
6. When `p >= 2`, make one pass for the combined residual `sum_k B_k u_k` to get `B' Cov(A_{j,.}) B`.

With an intercept, cross-products and scores are centred. Without an intercept, or after absorption, plain cross-products are used.

## 5. Numerics

Collinear and absorbed columns are detected with tolerance `collin_tol` (default `1e-12`), relative to the pre-absorption sum of squares when fixed effects are present. Centred scores preserve precision when variables have large offsets (such as mean `1e8`).

## 6. Special cases

| Case | Result |
|---|---|
| Exposure or mediator collinear or absorbed | error, no warning emitted |
| Control collinear or absorbed | dropped with a warning |
| Variance of an effect negative (two-way clusters, few of them) | its standard error is `NaN`, with a warning |
| Zero mediators | no mediator equations; `TIE = 0`, `TE = DE` |
| HC2 or HC3 with fixed effects | error |
| `vcov="none"` | point estimates only; all effect SEs are `None` |
| No intercept and no exposure or control (no FE) | error |
| `fe_method="mundlak"` | error |
| Not enough memory in NumPy | fit is repeated with DuckDB |

Cluster, singleton, and two-way non-PSD cases follow [variance](variance.md#6-special-cases).

## 7. Differences

- Parallel mediation only: no paths from one mediator to another.
- `fixest` and `pyfixest` do not provide a built-in mediation estimator.

## 8. Checks

- Each equation matches `omnireg` OLS/FE; stacked influence-function SEs for `iid`, `HC1`, `CRV1`, two-way `CRV1`, 0–2 effects, 1 and 3 correlated mediators, mean `1e8` exposure: `test_mediation.py`
- Clustered cross-equation SEs: `test_mediation.py`; rows with a non-positive value in a logarithm: `test_missing_values.py`
- Correlated mediators: `test_mediation.py`; collinearity rules: `test_collinearity.py`
- Saved results of the earlier Python version, with controls, random models, small samples and negative variances: `rust/tests/test_mediation_core.py`
- Two-way clustering and no-intercept parity: `test_vcov.py`, `test_no_intercept.py`

Code: `fit_mediation` in `rust/core/src/vcov.rs`; `DuckMediation` in `omnireg/estimators/DuckMediation.py`.
