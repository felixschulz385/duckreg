# omnireg for R

Linear regression with fixed effects, clustered standard errors, instruments and mediation, on data that can be larger than memory. The estimation runs in the Python package [`omnireg`](../README.md).

## Installation

```r
# install.packages("remotes")
remotes::install_github("felixschulz385/omnireg", subdir = "r")
```

You do not need to install Python. On first use, `reticulate` downloads it together with the core, which needs an internet connection. The development version, and any version on Linux with an ARM processor, also needs `git` and [Rust](https://rustup.rs).

On a cluster without internet access, install the Python package `omnireg` and `pyarrow` into an environment first, and point `reticulate` to it before you load the package:

```r
Sys.setenv(RETICULATE_PYTHON = "/path/to/env/bin/python")
```

## Use

```r
library(omnireg)

m <- ols(y ~ x + w | unit + year, "panel.parquet", vcov = ~unit)
m
modelsummary::modelsummary(m)
```

The data can be a data frame, an Arrow table, a file or a folder of Parquet files. Files are not loaded into R.

| Model | Formula |
|---|---|
| OLS | `y ~ x + w` |
| Fixed effects | `y ~ x \| unit + year` |
| 2SLS | `y ~ x \| unit \| d ~ z` |
| Mediation | `y ~ x + via(m) \| unit` |

`coef()`, `vcov()`, `confint()`, `nobs()`, `tidy()` and `glance()` work on the result. `modelsummary` also needs the package `broom`. You can save the result with `saveRDS()` and open it without Python.

## Differences from `fixest`

- Standard errors are robust to heteroskedasticity (`HC1`) unless you set `vcov`.
- `subset` is SQL text: `subset = "year >= 2000"`.
- R functions such as `poly()` and factor variables (`i()`, text columns as regressors) do not work in formulas. Create the columns first.
- Column names with spaces do not work.
- There is no `predict()` or `residuals()` yet.
- For data that fit in memory, `fixest` can be faster.
