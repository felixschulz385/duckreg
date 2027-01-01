# Options, compression and engines

## Main options

`ols()` exposes a concise top-level signature:

- `formula`: model specification string.
- `data`: file path, directory, or supported in-memory table object.
- `vcov`: inference specification (default `"HC1"`). Accepts `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"none"`, a cluster formula string such as `"~ firm^year + state"`, or a one-entry dict such as `{"CRV1": "firm + year"}`.
- `fe_method`: `"auto"` (default, selects `"demean"`), `"demean"` (general multi-way FE), or `"mundlak"` (strictly validated 1-way/2-way balanced panels only).
- `remove_singletons`: drop singleton FE groups before estimation (default `True`).
- `subset`: condition that selects rows before estimation, as a formula such as `"~ year >= 2000"` or as SQL text. See [selecting rows](#selecting-rows).
- `cache_dir`: location for DuckDB cache files for file-backed inputs.
- `db_name`: DuckDB database path. A missing file is created and kept; an existing file is never opened or changed (the fit uses a temporary database next to it, deleted afterwards).
- `engine`: `"auto"` (default), `"memory"`, or `"duckdb"`. See [engines](#engines).
- `compression`: `"auto"` (default), `None`, rounding digits `int >= 0`, or `-1`.
- `retain_compressed`: keep compressed intermediate DataFrame on `model.df_compressed` (default `False`).
- `resources`: `"auto"` (default, sizes DuckDB memory and scratch spill limits from dataset size and available RAM) or `"off"`.
- `collin_tol`: relative variance tolerance for dropping collinear or FE-absorbed regressors with a `UserWarning` (default `1e-12`; dropped names are recorded on `model.results.dropped_collinear`).
- `demean_kwargs`: optional dict of low-level FE solver knobs (`max_iterations`, `tolerance`, `singleton_pruning`, `fe_order`, `drop_constant_variables`). The last two have no effect any more.
- `ssc`: small-sample correction, a dict such as `{"k_adj": False}`. See [standard errors](standard-errors.md#small-sample-correction).
- `weights`, `weights_type`: a weight for each row, such as `weights="~ population"`. See [weights](#weights).
- `panel`: the unit and then the time, such as `panel="~ firm + year"`. Needed for [lags, leads and differences](formulas.md#lags-leads-and-differences), and read by [`NW` and `DK`](standard-errors.md#serial-correlation-newey-west-and-driscoll-kraay) if they have no right side.
- DuckDB session `**kwargs`: `threads`, `memory_limit`, `max_temp_directory_size`, `seed`.

## Selecting rows

A `subset` that starts with `~` is a formula. The same formula works in R, without the quotes around it:

```python
ols("y ~ x | firm", data=df, subset="~ year >= 2000 & state %in% c('CA', 'NY')")
```

| Part | Notation |
|---|---|
| Comparisons | `==`, `!=`, `<`, `<=`, `>`, `>=`, `%in% c(1, 2)` |
| And, or, not | `&`, `\|`, `!`, or the words `and`, `or`, `not` |
| Arithmetic | `+`, `-`, `*`, `/`, `^`, `log()` (natural), `log1p()`, `exp()`, `sqrt()` |
| Values | numbers, text in single or double quotes, `TRUE` and `FALSE` |
| Column names with other characters | in backticks: `` `my column` > 0 `` |

- The condition can use columns of the data only, no variables from Python or R.
- A comparison with a missing value is missing, and rows whose condition is missing are left out. This also holds for `%in%`, so `!(x %in% c(1, 2))` leaves out rows without `x`. In R, `%in%` itself gives `FALSE` for them.
- Anything else, such as `x = 1`, `1 < x < 2`, `2000:2005` or `is.na(x)`, raises an error in a formula.

Without `~`, `subset` is the text of an SQL `WHERE` clause: `subset="year BETWEEN 2000 AND 2010 AND x IS NOT NULL"`. `log()` has base 10 there.

## Weights

```python
ols("y ~ x | firm", data=df, weights="~ population")
ols("y ~ x | firm", data=df, weights="~ copies", weights_type="fweights")
```

In R, the formula has no quotes: `weights = ~population`.

| `weights_type` | Use it when | `N` counts |
|---|---|---|
| `"aweights"` (default), analytic | the error variance of a row is proportional to `1 / weight`, for example if the row is a mean over `weight` people | rows |
| `"fweights"`, frequency | the row stands for `weight` identical rows | the sum of the weights |

- The coefficients are the same with both types. Standard errors and fit statistics differ.
- Only the relative size of analytic weights matters: `population` and `population / 1000` give the same results. Frequency weights must be whole numbers.
- The formula takes one numeric column or a transformation of one, such as `"~ log(population)"`.
- Rows with a missing weight are dropped, as for any other variable. Rows with a weight of zero are dropped with a warning. A negative weight is an error.
- Weights work with all models, standard errors and engines, except `fe_method="mundlak"`.
- `df_compressed` has a column `weight` with the analytic weight. Its sums of the outcome are unweighted. Frequency weights are already part of the counts.

The formulas are in [variance](../algorithms/variance.md#weights).

## Compression behavior

Compression is one of the core ideas in the project.

- `compression="auto"` (default) samples at most 100,000 rows and chooses between exact grouping and no grouping; it never rounds values.
- `compression=None` keeps exact compression and still groups rows when the strata match exactly.
- `compression=5` rounds continuous strata-defining values to 5 decimals before grouping.
- `compression=-1` disables grouping entirely and leaves the compressed table at one row per observation.

Rounding can materially reduce the number of unique strata in continuous-data settings and improve memory use. The tradeoff is approximation in the compression stage, so it should be chosen deliberately and validated for the application.

## Engines

Every fit (OLS, fixed effects, 2SLS and mediation) runs on one engine from start to end, in memory or on DuckDB (out of core). `model.resolved_engine` tells which one was used.

| `engine` | What happens |
|---|---|
| `"duckdb"` | DuckDB |
| `"memory"` | in memory, for all rows. A `MemoryError` is not caught |
| `"auto"` (default) | chosen as below |

The automatic choice is `"memory"` if the estimated memory fits the budget, which is at most 2 GB. Without fixed effects, the source must also have fewer than 10 million rows. DuckDB is faster for such models if the regressors take few distinct values, because it compresses the data first. The difference was 0.1 s at 3 million rows.

**Reading the data.** With `"memory"`, the package reads pandas, Polars and Arrow tables and Parquet files itself, without opening DuckDB. For Parquet and Polars this needs `pyarrow`. DuckDB still reads the data for a fit in memory, with the same results, if

- the source is a CSV or JSON file, or a Parquet folder with partitions (`year=2020/`) or files with different columns,
- `subset` (as SQL text) or a formula term is SQL that the core cannot evaluate, such as `i = 3`, `IN` or an upper-case `AND`. `i == 3` and a lower-case `and` work without DuckDB,
- a needed column holds dates, times, decimals or other less common types, or its name differs from the formula in case,
- `db_name` or `cache_dir` is given, or `fe_method="mundlak"`.

This matters for many small fits: with 1,000 rows, a fit without DuckDB takes 4 to 10 ms instead of 50 to 60 ms.
