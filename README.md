# duckreg

`duckreg` is a Python package for linear regression on large datasets using DuckDB-backed preprocessing and sufficient-statistics compression.

The project is based on [`py-econometrics/duckreg`](https://github.com/py-econometrics/duckreg) and extends it with a `fixest`-style formula API, out-of-core DuckDB fitting and resource planning, general multi-way fixed-effects solvers (exact two-way Cholesky + NumPy/SQL Jacobi-PCG), a balanced-panel Mundlak estimator, 2SLS/IV and mediation models, collinearity drop-with-warning, and analytical `iid`/`HC1`–`HC3`/one-way & two-way `CRV1` standard errors.

## Benchmarks

![duckreg v0.6.0 benchmarks](docs/img/benchmark-speed.svg)

Reproducible sciCORE HPC benchmarks comparing `duckreg` against R `fixest` and `pyfixest` (all validated fits match reference coefficients within `< 1.8e-6` and SEs within `< 8.1e-6`):

- **Out-of-core 100M-row Parquet (`ooc-20261209`, 2–192 GB SLURM caps):** `duckreg` completes **30/30** workloads down to a **2 GB cap** (peak RSS `1.11–1.46 GiB`), including 100M pooled `HC1` in `41.4 s` at `2 GB` (`18.9 s` / `8.75 GiB` at `192 GB` vs `26.0 s` `fixest` and `19.6 s` / `51.9 GiB` `pyfixest` — `5.9×` less RAM). `fixest` OOMs on `22/30` (every cap `≤ 16 GB`, plus `32 GB` IV) and `pyfixest` fails on `25/30` (every cap `≤ 32 GB`).
- **Hard 10M-row fixed-effect graphs (`demean-night`, validated `duckdb` backend):** On staggered panels (`W=5`), `duckreg` solves via exact two-way Cholesky in `30.1 s` (`5.8×` faster than `pyfixest` at `175.5 s`, `42×` faster than old MAP `1258 s`; `25.4 s` on `numpy` backend). On worker–firm mobility graphs (`m=3, 30, 300`), `duckreg` succeeds on `6/6` (`36.0–44.6 s` at 10M) while `pyfixest` raises on `5/6`. On 3-way staggered FE, `duckreg` finishes in `74.8 s` / `4.54 GiB` (`53.0 s` on `numpy` backend) vs `85.6 s` / `7.93 GiB` for `pyfixest`.
- **In-memory Parquet (`std-parquet-v06`, 28 scenarios, 504/504 valid):** `duckreg` uses `1.4×–8.4×` less peak RAM than `pyfixest` across all 28 scenarios (`2.5×–8.4×` at 10M rows) and beats R `fixest` on 10M pooled OLS (`5.52 s` vs `6.52 s`) and wide `K=20` regressions (`2.40–10.04 s` vs `4.16–13.46 s`), while C++/Numba in-memory `fixest`/`pyfixest` remain faster when unconstrained RAM holds high-cardinality continuous FE panels.

See [`benchmarks/README.md`](benchmarks/README.md) for reproduction instructions and [`notes/py-econometrics-pitch.md`](notes/py-econometrics-pitch.md) for the upstream `v0.4.1` comparison.

## What the package does

At a high level, `duckreg`:

- reads data from files or in-memory tabular objects,
- builds regression design matrices inside DuckDB,
- compresses repeated strata into sufficient statistics,
- fits weighted least squares on the compressed representation,
- computes analytical standard errors.

This design is useful when the original dataset is larger than comfortable in-memory workflows, or when repeated covariate patterns allow substantial compression before estimation.

## Current scope

The repository currently exposes:

- pooled OLS with sufficient-statistics compression,
- general multi-way fixed-effects absorption (`fe_method="demean"`: exact two-way Cholesky, NumPy/SQL Jacobi-PCG, singleton removal, nested-FE pruning, strict convergence checks),
- balanced-panel Mundlak regression (`fe_method="mundlak"` for verified 1-way and 2-way balanced panels with analytic `CRV1`, raising `ValueError` on unbalanced panels),
- 2SLS / instrumental-variables regression and mediation models (`via(...)`),
- automatic DuckDB memory/scratch resource planning (`resources="auto"`) alongside explicit `numpy` and out-of-core `duckdb` fitters,
- collinearity and FE-absorbed regressor dropping with `UserWarning` (parity with `fixest`/`pyfixest`),
- analytical `iid`, `HC1`, `HC2`, `HC3`, one-way `CRV1`, and two-way Cameron–Gelbach–Miller `CRV1` standard errors,
- notebooks, tests, generated API docs, and reproducible benchmark suites.

## Installation

Install from the repository root:

```bash
pip install .
```

For development:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install pytest
```

The project targets Python 3.10 through 3.13 in CI.

## Dependencies

Runtime dependencies are kept light:

- `duckdb`
- `numpy`
- `pandas`
- `scipy`

Documentation generation uses `pdoc`.

## Quick start

The main entry point is the high-level `duckreg()` function:

```python
from duckreg import duckreg

model = duckreg(
    "y ~ x1 + x2",
    data="data/example.parquet",
    se_method="HC1",
)

summary = model.summary()
tidy = model.tidy()
```

`data` can be:

- a path to `.parquet`, `.csv`, `.tsv`, `.json`, `.ndjson`, `.jsonl`, `.arrow`, or `.feather`,
- a directory of parquet files,
- a pandas `DataFrame`,
- a Polars `DataFrame`,
- a PyArrow table or record batch,
- a DuckDB relation.

File-backed inputs are resolved into a DuckDB database path and scan expression automatically. In-memory objects are registered as temporary DuckDB views.

## Formula syntax

The package uses a pipe-based formula syntax inspired by `lfe` / `fixest`.

Basic OLS:

```python
duckreg("y ~ x1 + x2", data=df)
```

Fixed effects:

```python
duckreg("y ~ x1 + x2 | unit + year", data=df, fe_method="demean")
```

IV / 2SLS:

```python
duckreg("y ~ x1 | unit + year | (endog ~ z1 + z2)", data=df)
```

Mediation using `via(...)` in the covariate slot:

```python
duckreg("y ~ x + c + via(m1, m2) | unit", data=df, fe_method="demean")
```

Supported formula features in the parser include:

- multiple covariates separated by `+`,
- fixed effects in the second pipe segment,
- IV specifications in the third pipe segment with `(endog ~ instruments)`,
- simple transforms such as `log(...)`, `log1p(...)`, `exp(...)`, and `sqrt(...)`,
- powers such as `x^2`,
- interaction handling,
- boolean expressions inside parentheses where supported by the parser.

## Standard errors

Supported `se_method` values:

- `"iid"` for homoskedastic standard errors,
- `"HC1"` (default), `"HC2"`, `"HC3"` for heteroskedasticity-robust standard errors,
- `{"CRV1": "cluster_var"}` for one-way cluster-robust standard errors,
- `{"CRV1": "cluster_1 + cluster_2"}` for two-way Cameron–Gelbach–Miller cluster-robust standard errors,
- `"none"` to skip variance estimation.

## Main options

`duckreg()` exposes a concise top-level signature:

- `formula`: model specification string.
- `data`: file path, directory, or supported in-memory table object.
- `se_method`: inference specification (default `"HC1"`).
- `fe_method`: `"auto"` (default, selects `"demean"`), `"demean"` (general multi-way FE), or `"mundlak"` (strictly validated 1-way/2-way balanced panels only).
- `remove_singletons`: drop singleton FE groups before estimation (default `True`).
- `subset`: SQL `WHERE` filter applied before estimation.
- `cache_dir`: location for DuckDB cache files for file-backed inputs.
- `db_name`: explicit DuckDB database path.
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

- `fitter="auto"` selects NumPy only when its conservative peak-memory estimate fits the configured budget, and safely retries with DuckDB after a `MemoryError`.
- `fitter="numpy"` performs the final weighted least squares step in memory.
- `fitter="duckdb"` keeps more of the workflow inside DuckDB and is the more relevant option for out-of-core use cases.

The project also uses DuckDB throughout the preprocessing pipeline even when the final fit is done with NumPy.

## Returned objects

`duckreg()` returns an estimator object rather than a plain coefficient table.

Depending on the model type, useful methods and attributes include:

- `summary()`: human-readable model summary,
- `as_dict()`: structured model summary for serialization,
- `tidy()`: tidy coefficient output,
- `coef()`, `se()`, `tstat()`, `pvalue()`, `confint()`: direct coefficient accessors,
- `results`: underlying result container,
- `first_stage`: first-stage IV results for 2SLS models.

Result containers track metadata such as:

- coefficient names and estimates,
- variance-covariance matrices,
- number of observations,
- number of compressed rows,
- compression ratio inputs,
- package version and computation timestamp.

## Typical examples

Pooled OLS:

```python
model = duckreg("y ~ x1 + x2", data=df, se_method="iid")
```

Two-way fixed effects with iterative demeaning:

```python
model = duckreg(
    "y ~ treatment + control | unit + year",
    data="panel.parquet",
    fe_method="demean",
    se_method="HC1",
    fitter="duckdb",
)
```

2SLS with one endogenous regressor:

```python
model = duckreg(
    "y ~ x1 | firm_id + year | (price ~ cost_shifter)",
    data=df,
    se_method="HC1",
)
```

Cluster-robust specification (one-way or two-way):

```python
model = duckreg(
    "y ~ x1 + x2 | firm_id + year",
    data=df,
    se_method={"CRV1": "firm_id + year"},
)
```

Balanced-panel Mundlak estimator with analytic `CRV1`:

```python
model = duckreg(
    "y ~ x1 + x2 | unit + year",
    data="balanced_panel.parquet",
    fe_method="mundlak",
    se_method={"CRV1": "unit"},
)
```

Subset a larger file-backed dataset:

```python
model = duckreg(
    "y ~ x1 + x2 | region",
    data="data/full_sample.parquet",
    subset="year >= 2015 AND treated IS NOT NULL",
)
```

## Repository layout

The top-level structure is:

- [`duckreg`](duckreg): package source.
- [`tests`](tests): unit and integration tests.
- [`notebooks`](notebooks): exploratory and usage notebooks.
- [`benchmarks`](benchmarks): benchmarking notebook and orchestration scripts.
- [`docs`](docs): generated HTML documentation.

Within the package:

- `duckreg/duckreg.py` contains the main high-level API.
- `duckreg/utils/formula_parser.py` implements formula parsing and SQL-safe expression handling.
- `duckreg/estimators/` contains estimator implementations such as pooled OLS, FE, 2SLS, and mediation.
- `duckreg/core/` contains result containers, sufficient-statistics logic, variance estimation, linear algebra helpers, and SQL builders.

## Development

Run the test suite from the repository root:

```bash
pytest
```

Generate API documentation:

```bash
pdoc duckreg -o docs/ --math
```

The GitHub Actions configuration currently:

- runs tests on Python 3.10, 3.11, 3.12, and 3.13 on `master`/`main` and `v*` tags,
- builds and deploys `pdoc` documentation on `master`/`main` and `v*` tags.

### Versioning and releases

Package versions are derived automatically from Git tags (`vX.Y.Z`) via `setuptools-scm` in [`pyproject.toml`](pyproject.toml). To cut a release from the main branch:

```bash
git tag -a v0.6.0 -m "v0.6.0"
git push origin master --tags
```

## Benchmarks and notebooks

The repository includes:

- an introduction notebook,
- an event-study notebook,
- a regularization notebook,
- a benchmark notebook and SLURM-oriented benchmark scripts.

See [`benchmarks/README.md`](benchmarks/README.md) for the benchmark workflow.

## Limitations and practical notes

- The current codebase is focused on linear-model workflows.
- Some advanced features, especially compression tuning and out-of-core operation, are best validated against the specific data-generating setting rather than treated as drop-in defaults.
- Cluster-robust inference can be materially more expensive than plain HC1 inference.

## References

The methodological motivation is tied to sufficient-statistics compression for large-scale regression workflows. The repository README and code reference:

- Lal, Fischer, and Wardrop, "Large Scale Longitudinal Experiments: Estimation and Inference", arXiv:2410.09952.
- the upstream `py-econometrics/duckreg` project.

## License

This repository is distributed under the MIT License. See [`LICENSE`](LICENSE).
