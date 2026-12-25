# Getting started

## How it works

`duckreg`:

- reads data from files or in-memory tables,
- builds the design matrix inside DuckDB,
- compresses repeated rows into sufficient statistics,
- fits weighted least squares on the compressed data,
- computes analytical standard errors.

This helps when the data are too large to hold comfortably in memory, or when covariate patterns repeat often enough to shrink the data before estimation.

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
pip install -e ".[test]"
```

The project targets Python 3.10 through 3.13 in CI.

## Dependencies

Runtime dependencies are kept light:

- `duckdb`
- `numpy`
- `pandas`
- `scipy`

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

## Limitations and practical notes

- The current codebase is focused on linear-model workflows.
- Some advanced features, especially compression tuning and out-of-core operation, are best validated against the specific data-generating setting rather than treated as drop-in defaults.
- Cluster-robust inference can be materially more expensive than plain HC1 inference.
