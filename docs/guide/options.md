# Options, compression and backends

## Main options

`duckreg()` exposes a concise top-level signature:

- `formula`: model specification string.
- `data`: file path, directory, or supported in-memory table object.
- `se_method`: inference specification (default `"HC1"`).
- `fe_method`: `"auto"` (default, selects `"demean"`), `"demean"` (general multi-way FE), or `"mundlak"` (strictly validated 1-way/2-way balanced panels only).
- `remove_singletons`: drop singleton FE groups before estimation (default `True`).
- `subset`: SQL `WHERE` filter applied before estimation.
- `cache_dir`: location for DuckDB cache files for file-backed inputs.
- `db_name`: DuckDB database path. A missing file is created and kept; an existing file is never opened or changed (the fit uses a temporary database next to it, deleted afterwards).
- `fitter`: `"auto"` (default), `"numpy"`, or `"duckdb"`.
- `compression`: `"auto"` (default), `None`, rounding digits `int >= 0`, or `-1`.
- `demean_backend`: `"auto"` (default), `"numpy"`, or `"duckdb"`.
- `retain_compressed`: keep compressed intermediate DataFrame on `model.df_compressed` (default `False`).
- `resources`: `"auto"` (default, sizes DuckDB memory and scratch spill limits from dataset size and available RAM) or `"off"`.
- `collin_tol`: relative variance tolerance for dropping collinear or FE-absorbed regressors with a `UserWarning` (default `1e-12`; dropped names are recorded on `model.results.dropped_collinear`).
- `demean_kwargs`: optional dict of low-level FE solver knobs (`max_iterations`, `tolerance`, `singleton_pruning`, `fe_order`, `drop_constant_variables`).
- DuckDB session `**kwargs`: `threads`, `memory_limit`, `max_temp_directory_size`, `seed`.

## Compression behavior

Compression is one of the core ideas in the project.

- `compression="auto"` (default) samples at most 100,000 rows and chooses between exact grouping and no grouping; it never rounds values.
- `compression=None` keeps exact compression and still groups rows when the strata match exactly.
- `compression=5` rounds continuous strata-defining values to 5 decimals before grouping.
- `compression=-1` disables grouping entirely and leaves the compressed table at one row per observation.

Rounding can materially reduce the number of unique strata in continuous-data settings and improve memory use. The tradeoff is approximation in the compression stage, so it should be chosen deliberately and validated for the application.

## Backends

Two fitting paths are exposed:

- `fitter="auto"` routes large uncompressed linear/2SLS fits (`≥ 50,000` rows) directly to DuckDB, selects NumPy otherwise when its conservative peak-memory estimate fits the configured budget, and safely retries with DuckDB after a `MemoryError`.
- `fitter="numpy"` performs the final weighted least squares step in memory.
- `fitter="duckdb"` keeps more of the workflow inside DuckDB and is the more relevant option for out-of-core use cases.

The project also uses DuckDB throughout the preprocessing pipeline even when the final fit is done with NumPy.
