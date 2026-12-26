# Migration notes

What to check when you update. The full list of changes is in the [release history](../development/release-history.md).

## 0.8.0 (not released)

- OLS and fixed effects use one engine per fit. If `fitter` or `demean_backend` is `"duckdb"`, both steps run in DuckDB. `fitter="numpy"` loads all rows into memory; before, DuckDB could compress them first. See [backends](options.md#backends).
- With DuckDB 1.x, OLS and fixed effects now drop rows where `log()` is not defined, with a warning, as with DuckDB 2. Before, `log(0)` stopped the fit with an error.
- `I(-x^2)` had the wrong sign. It was computed as `(-x)^2`.
- `compression=<digits>` without fixed effects: a cluster variable that is also a regressor is no longer rounded before clustering. The number of clusters and the standard errors were wrong.
- `model.agg_query` is gone, and so is the class `DuckLinearModel`.

## 0.7.0

- DuckDB 1.1 or newer is required.
- `db_name` with an existing file no longer writes into that file.
- Rows where `log()` of a regressor or fixed effect is not defined are dropped with a warning. Before, the regressor was dropped or the fit returned `NaN`.
- Clustered standard errors of indirect and total mediation effects change, because they now include the covariance between the equations.
- `x + I(x)` drops one term with a collinearity warning. Before, the two were merged silently.
- `i(t)` raises an error. Before, it was read as the numeric column `t` and gave one slope instead of one dummy per level.
- Estimates with `x + log(x)` in the formula, or with an interacted fixed effect such as `log(g)^t` where both columns are integers, were wrong in 0.5.1 and 0.6.0. Run them again.

## 0.4.6

The defaults are now `fitter="auto"`, `compression="auto"`,
`demean_backend="auto"`, and `retain_compressed=False`. Automatic compression
chooses only between two exact representations; rounded compression remains an
explicit opt-in.

`se_method="none"` now strictly skips covariance work. IV first-stage
coefficients remain available, while covariance-based F statistics and p-values
are `None`.

Models close their DuckDB connection after fitting. Use
`retain_compressed=True` to preserve `df_compressed`; otherwise accessing it
after fitting raises an error explaining how to opt in. `close()` is idempotent,
and models support `with` statements.

DuckDB resource settings are typed top-level arguments. In particular,
`threads=1` is now applied rather than treated as an implicit default.
