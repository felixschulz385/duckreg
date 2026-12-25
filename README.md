# duckreg

`duckreg` is a Python package for linear regression on large datasets using DuckDB-backed preprocessing and sufficient-statistics compression.

The project is based on [`py-econometrics/duckreg`](https://github.com/py-econometrics/duckreg) and extends it with a `fixest`-style formula API, out-of-core DuckDB fitting and resource planning, general multi-way fixed-effects solvers (exact two-way Cholesky + NumPy/SQL Jacobi-PCG), a balanced-panel Mundlak estimator, 2SLS/IV and mediation models, collinearity drop-with-warning, and analytical `iid`/`HC1`–`HC3`/one-way & two-way `CRV1` standard errors.

![duckreg v0.7.0 benchmarks](docs/img/benchmark-speed.svg)

On 100M-row Parquet files, `duckreg` finishes all 30 test cases down to a memory limit of 2 GB, while R `fixest` fails at limits of 16 GB and below and `pyfixest` at 32 GB and below. With enough memory and many fixed-effect levels, `fixest` and `pyfixest` are often faster. See the [full results](docs/development/benchmark-results.md).

## Installation

```bash
pip install .
```

Python 3.10 to 3.13. Runtime dependencies: `duckdb`, `numpy`, `pandas`, `scipy`.

## Quick start

```python
from duckreg import duckreg

model = duckreg(
    "y ~ x1 + x2 | firm_id + year",
    data="data/panel.parquet",
    se_method={"CRV1": "firm_id"},
)
print(model.summary())
model.tidy()
```

`data` can be a file, a folder of Parquet files, a pandas or Polars `DataFrame`, a PyArrow table or a DuckDB relation. IV models use a third part: `"y ~ x1 | firm_id + year | (price ~ cost_shifter)"`.

## What it does

- pooled OLS with sufficient-statistics compression,
- general multi-way fixed-effects absorption (`fe_method="demean"`: exact two-way Cholesky, NumPy/SQL Jacobi-PCG, singleton removal, nested-FE pruning, strict convergence checks),
- balanced-panel Mundlak regression (`fe_method="mundlak"` for verified 1-way and 2-way balanced panels with analytic `CRV1`, raising `ValueError` on unbalanced panels),
- 2SLS / instrumental-variables regression and mediation models (`via(...)`),
- automatic DuckDB memory/scratch resource planning (`resources="auto"`) alongside explicit `numpy` and out-of-core `duckdb` fitters,
- collinearity and FE-absorbed regressor dropping with `UserWarning` (parity with `fixest`/`pyfixest`),
- analytical `iid`, `HC1`, `HC2`, `HC3`, one-way `CRV1`, and two-way Cameron–Gelbach–Miller `CRV1` standard errors,
- notebooks, tests, generated API docs, and reproducible benchmark suites.

## Documentation

- **Use it:** [getting started](docs/guide/getting-started.md), [formulas](docs/guide/formulas.md), [standard errors](docs/guide/standard-errors.md), [options and backends](docs/guide/options.md)
- **Compare it:** [features of `fixest`, `pyfixest` and `duckreg`](docs/development/surveys/fixest-feature-survey.md)
- **Work on it:** [roadmap](docs/development/roadmap.md), [contributing](docs/development/contributing.md), [benchmark suite](benchmarks/README.md)
- [All documentation](docs/README.md)

## References

The methodological motivation is tied to sufficient-statistics compression for large-scale regression workflows. The repository README and code reference:

- Lal, Fischer, and Wardrop, "Large Scale Longitudinal Experiments: Estimation and Inference", arXiv:2410.09952.
- the upstream `py-econometrics/duckreg` project.

## License

This repository is distributed under the MIT License. See [`LICENSE`](LICENSE).
