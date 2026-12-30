# The R package

Date: 2026-12-28, updated 2026-12-29. Status: **from v0.9.0 on, the R package calls the Rust core directly and needs no Python.** The package is in [`r/`](../../../r/README.md). In v0.8.0 it called the Python package through `reticulate`; the interface for users is the same. As in Python, `engine = "numpy"` is now `"memory"`.

## What the user gets

```r
library(omnireg)
m <- ols(y ~ x + w | unit + year, "panel.parquet", vcov = ~unit)
summary(m)
modelsummary::modelsummary(m)
```

- Formulas as in `fixest`, for what the core supports: covariates, fixed effects, instruments, `via()` for mediation.
- Data: a file path, a data frame or an Arrow table.
- `coef`, `vcov`, `confint`, `nobs`, `print`, `summary`, and `tidy` and `glance` for `broom`. These are what `modelsummary` needs.
- The result is a plain R list. It can be saved with `saveRDS`.

## Design

```
 r/R/ols.R              formula as text, data source, result
 r/R/connection.R       functions that the core calls: run SQL, fetch, register a table
 r/src/omnireg.c        C layer, protects R objects and catches R errors
 r/src/rust/src/lib.rs  the connection of the core in terms of these functions
 rust/core              the core, copied into the package by r/tools/bundle.sh
```

- **R's own DuckDB connection.** Each fit opens a connection of the R package `duckdb`, and the core sends its SQL there. Data frames are registered without a copy.
- **One parser.** R passes the formula as text to the core. R functions inside a formula, such as `poly()`, therefore do not work.
- **The core decides** which engine runs, how much memory DuckDB gets and whether its database is a file. R only reports the installed memory, the Slurm variables and the folders for temporary files. R cannot tell how much space is free on a disk, so the core does not check it there.
- **Errors, warnings and Ctrl-C** pass through the core as R errors, warnings and interrupts. The connection is closed in every case.
- **`x` and `X`.** DuckDB does not distinguish them. The core refuses a model that would take one for the other.
- **`subset`** is a formula or SQL text, as in Python.

## Installation

The core lies outside `r/`, so a package needs `r/tools/bundle.sh` first. It copies the core and its dependencies into the package, which then builds without internet access. `remotes::install_github()` does not run this script.

Each release has the source package with the core bundled, which needs [Rust](https://rustup.rs) to install, and binaries for the current version of R on Windows and macOS, which do not.

## Not yet

CRAN, `predict` and `residuals`, `etable` from `fixest`, factor variables, weights, and the options for the solver.

## Why not Python

The first version showed three costs: starting Python took 3 to 6 s per session, the first use downloaded Python and its packages, and two copies of the Arrow library ran in one process. Clusters without internet access needed a Python environment made by hand.
