# Getting started

## How it works

`omnireg`:

- reads data from files or in-memory tables,
- builds the design matrix inside DuckDB,
- compresses repeated rows into sufficient statistics,
- fits weighted least squares on the compressed data,
- computes analytical standard errors.

This helps when the data are too large to hold comfortably in memory, or when covariate patterns repeat often enough to shrink the data before estimation.

## Installation

See the [README](../../README.md#installation). To work on the package itself, see [contributing](../development/contributing.md#development).

## Quick start

The main entry point is the high-level `ols()` function:

```python
from omnireg import ols

model = ols(
    "y ~ x1 + x2",
    data="data/example.parquet",
    se_method="HC1",
)

summary = model.summary()
tidy = model.tidy()
```

`data` can be:

- a path to `.parquet`, `.csv`, `.tsv`, `.json`, `.ndjson`, `.jsonl`, `.arrow`, or `.feather` (the last two need the optional `pyarrow`),
- a directory of parquet files,
- a pandas `DataFrame`,
- a Polars `DataFrame`,
- a PyArrow table or record batch,
- a DuckDB relation (copied to an Arrow table first; needs `pyarrow`).

File-backed inputs are resolved into a DuckDB database path and scan expression automatically. In-memory objects are registered as temporary DuckDB views.

## Typical examples

Pooled OLS:

```python
model = ols("y ~ x1 + x2", data=df, se_method="iid")
```

Two-way fixed effects with iterative demeaning:

```python
model = ols(
    "y ~ treatment + control | unit + year",
    data="panel.parquet",
    fe_method="demean",
    se_method="HC1",
    engine="duckdb",
)
```

2SLS with one endogenous regressor:

```python
model = ols(
    "y ~ x1 | firm_id + year | (price ~ cost_shifter)",
    data=df,
    se_method="HC1",
)
```

Cluster-robust specification (one-way or two-way):

```python
model = ols(
    "y ~ x1 + x2 | firm_id + year",
    data=df,
    se_method={"CRV1": "firm_id + year"},
)
```

Balanced-panel Mundlak estimator with analytic `CRV1`:

```python
model = ols(
    "y ~ x1 + x2 | unit + year",
    data="balanced_panel.parquet",
    fe_method="mundlak",
    se_method={"CRV1": "unit"},
)
```

Subset a larger file-backed dataset:

```python
model = ols(
    "y ~ x1 + x2 | region",
    data="data/full_sample.parquet",
    subset="year >= 2015 AND treated IS NOT NULL",
)
```

## Returned objects

`ols()` returns an estimator object rather than a plain coefficient table.

Depending on the model type, useful methods and attributes include:

- `summary()`: human-readable model summary,
- `as_dict()`: structured model summary for serialization,
- `tidy()`: tidy coefficient output,
- `coef()`, `se()`, `tstat()`, `pvalue()`, `confint()`: direct coefficient accessors,
- `results`: underlying result container,
- `first_stage`: first-stage IV results for 2SLS models.

`model.results.fit_stats` is a dictionary with `rmse`, `r2` and `adj_r2`, and with fixed effects also `within_r2` and `adj_within_r2`:

- They are defined as in `fixest`. `rmse` divides by the number of observations, not by the degrees of freedom.
- The adjusted R² counts every fixed effect as a parameter.
- For 2SLS, R² uses the residuals of the second stage, with the fitted endogenous variables, as `fixest` does since version 0.13. `rmse` uses the actual endogenous variables.
- Each first stage and each mediation equation has its own.
- `fe_method="mundlak"` leaves the dictionary empty, because its residuals differ from those of the fixed-effects regression.

Result containers track metadata such as:

- coefficient names and estimates,
- variance-covariance matrices,
- number of observations,
- number of compressed rows,
- compression ratio inputs,
- package version and computation timestamp.

## Limitations and practical notes

- The current codebase is focused on linear-model workflows.
- Some advanced features, especially compression tuning and out-of-core operation, are best validated against the specific data-generating setting rather than treated as drop-in defaults.
- Cluster-robust inference can be materially more expensive than plain HC1 inference.
