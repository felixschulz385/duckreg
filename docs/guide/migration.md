# Migration notes

What to check when you update. The full list of changes is in the [release history](../development/release-history.md).

## 0.9.1 (planned)

- In Python, `se_method` is renamed to `vcov`. Passing `se_method=` to `ols()` raises a `TypeError` that names `vcov`. There is no transition period.
- `vcov` accepts cluster formulas such as `"~ firm^year + state"` (up to four terms after simplification). `{"CRV1": "a^b"}` always groups by the columns `a` and `b`, without replacing `^` by `_` or emitting a warning. `{"CRV1": "a_b"}` always means the column `a_b`, even when the model has the fixed effect `a^b`.
- `SSCConfig` in `omnireg.core.vcov` and `model.ssc_config` use the names of `pyfixest`: `k_adj`, `k_fixef`, `G_adj` and `G_df`. `G_df` is always `"min"` by default. `VcovSpec.build(ssc_config=...)` is now `ssc=`. Results do not change.
- New: `weights` and `weights_type`, see [weights](options.md#weights).
- `x:x` and `x*x` raise an error. Before, `x:x` was the square of `x`, which `fixest` reads as `x`. Write `I(x^2)`.
- `z*w` among the instruments now means `z + w + z:w`, as in `fixest`. Before, it was only the product. Run such models again.

## 0.9.0

- `engine="numpy"` is now `engine="memory"`, and `model.resolved_engine` says `"memory"`. The old name raises an error.
- The core in Rust computes all fits. Results stay the same up to rounding.
- `fe_order` and `drop_constant_variables` are still accepted, but have no effect.
- These internal modules and functions are gone: `omnireg.core.engines`, `omnireg.core.transformers`, `omnireg.core.linalg`, `compute_ssc` and the `compute_*_vcov` functions in `omnireg.core.vcov`, and `VcovContext`.
- `DuckMediation` accepts only the default small-sample correction, as the other estimators do.
- `ols("y ~ X")` on data with the columns `x` and `X` raises an error. Before, it could use `x`. Run such models again.
- `omnireg.bridge`, `omnireg.core.duckdb_engine` and `FirstStageResults.compute_f_statistic()` are gone. `first_stage[...].f_statistic` stays.
- **R:** the package no longer uses Python, `reticulate` or, except for Arrow tables and Feather files, `arrow`. `engine = "numpy"` is now `"memory"`. See the [installation](../../r/README.md#installation).
- If a fit in memory runs out of memory and is repeated with DuckDB, `model.metadata` has `memory_fallback`. `numpy_memory_fallback` and `numpy_demean_memory_fallback` are gone.

## 0.8.0

- **The package is now called `omnireg`, and `duckreg()` is now `ols()`.** Write `from omnireg import ols`. The arguments stay the same. The old names are gone, without a transition period.
- The environment variable `DUCKREG_SCRATCH` is now `OMNIREG_SCRATCH`. The old one is ignored.
- `duckreg_version` in results and in `as_dict()` is now `omnireg_version`.
- Results name the estimator `OLS`, `2SLS` or `mediation`. Before, they gave the class name, such as `DuckFE`.
- Interactions are named as in the formula: `x:z` and `log(x):z`. Before, both were `x_x_z`.
- `engine="auto"`, `"numpy"` or `"duckdb"` replaces `fitter` and `demean_backend`. The old names raise an error. If either of them was `"duckdb"`, write `engine="duckdb"`. `model.resolved_engine` replaces `resolved_fitter` and `resolved_demean_backend`, also in `model.metadata`.
- Each fit uses one engine from start to end. `engine="numpy"` loads all rows into memory; before, DuckDB could compress them first. See [engines](options.md#engines).
- With DuckDB 1.x, OLS and fixed effects now drop rows where `log()` is not defined, with a warning, as with DuckDB 2. Before, `log(0)` stopped the fit with an error.
- `I(-x^2)` had the wrong sign. It was computed as `(-x)^2`.
- `compression=<digits>` without fixed effects: a cluster variable that is also a regressor is no longer rounded before clustering. The number of clusters and the standard errors were wrong.
- NumPy fits read tables in memory and Parquet files without DuckDB, see [engines](options.md#engines). `model.metadata` then has no `threads`, `memory_limit` or `max_temp_directory_size`.
- With `compression="auto"`, NumPy fits draw the sample of rows in NumPy. Near the threshold the choice can differ from before. Estimates stay the same, because automatic compression never rounds.
- `model.agg_query` is gone, and so is the class `DuckLinearModel`.
- 2SLS and mediation now choose the engine as OLS does.
- For 2SLS and mediation, `singleton_pruning="one_pass"` checks all effects once, so it may keep a few more rows.
- `prepare_data`, `compress_data`, `estimate` and `fit_vcov` raise an error on all estimators. Use `fit()`.
- With two-way clustering, standard errors change where negative eigenvalues of the variance matrix are set to zero. The adjustment now uses centred regressors.
- With two-way clustering and very few clusters, a negative variance now gives a standard error of `NaN`. Before, it was reported as zero.
- HC3 and HC2 on DuckDB work with 40 and more regressors. Before, they stopped with an error.
- These names are gone, without a deprecation period: `wls`, `wls_duckdb`, `NumpyFitter`, `DuckDBFitter`, `get_fitter` and `FitterResult`. Use `ols()` with `engine="numpy"` or `engine="duckdb"`. `ols()` has weights since 0.9.1.
- `ridge_closed_form` and `ridge_closed_form_batch` are gone. There is no replacement for ridge regression.
- `EquationSpec` is gone. No estimator used it.
- The helper modules behind these functions are gone too: `omnireg.core.fitters`, `suffstats`, `residual_aggregates`, `sql_builders` and `transformers.fe_prep`, and `NumpyDemeanTransformer`.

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
