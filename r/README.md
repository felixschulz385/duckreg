# omnireg for R

Linear regression with fixed effects, clustered standard errors, instruments and mediation, on data that can be larger than memory. The package runs the same compiled core as the [Python package](../README.md) and does not need Python.

## Installation

Each [release](https://github.com/felixschulz385/omnireg/releases) from v0.9.0 on has these files:

- **Windows and macOS:** a binary for the current version of R, `.zip` or `.tgz`. On a Mac, take `ARM64` for Apple chips and `X64` for Intel.
- **Linux and older versions of R:** the source package `omnireg_<version>.tar.gz`. It needs [Rust](https://rustup.rs), but no internet access for the build.

Download the file and install it together with the packages it needs:

```r
install.packages(c("DBI", "duckdb", "generics", "jsonlite"))
install.packages("path/to/the/file", repos = NULL)
```

The development version needs Rust and a clone of the repository:

```bash
sh r/tools/bundle.sh
R CMD INSTALL r
```

## Use

```r
library(omnireg)

m <- ols(y ~ x + w | unit + year, "panel.parquet", vcov = ~unit)
m
modelsummary::modelsummary(m)
```

The data can be a data frame, an Arrow table, a file or a folder of Parquet files. Files are not loaded into R. Arrow tables and Feather files need the package `arrow`.

| Model | Formula |
|---|---|
| OLS | `y ~ x + w` |
| Fixed effects | `y ~ x \| unit + year` |
| 2SLS | `y ~ x \| unit \| d ~ z` |
| Mediation | `y ~ x + via(m) \| unit` |
| Lags, leads, differences | `y ~ l(x, 1:2) + d(z) \| unit`, with `panel = ~ unit + year` |
| Sun-Abraham event study | `y ~ sunab(cohort, year) \| unit + year`, then `aggregate(m, "att")` |
| Extended two-way fixed effects | `y ~ etwfe(cohort, year) \| unit + year`, then `aggregate(m, "att")` |
| Local projections | `lp(y, 0:5) ~ x \| unit + year`, with `panel = ~ unit + year` |
| Newey-West, Driscoll-Kraay | `vcov = NW(3) ~ unit + year`, `vcov = DK(3) ~ year` |
| Conley | `vcov = conley(50) ~ lat + lon`, `vcov = ~dist(lat, lon, 50)^year + unit` |

`coef()`, `vcov()`, `confint()`, `test_coef()`, `nobs()`, `logLik()`, `AIC()`, `BIC()`, `tidy()` and `glance()` work on the result. `glance()` includes R², adjusted and within R², and RMSE. Models with instruments have no log-likelihood. `modelsummary` also needs the package `broom`. You can save the result with `saveRDS()`.

## Differences from `fixest`

- Standard errors are robust to heteroskedasticity (`HC1`) unless you set `vcov`. Cluster formulas accept up to four terms, including interactions such as `vcov = ~firm^year + state`, as a formula or string.
- `NW`, `DK` and `near()` count one time step as 1, while `fixest` counts the periods in the sample. See [standard errors](../docs/guide/standard-errors.md#serial-correlation-newey-west-and-driscoll-kraay).
- `ssc` takes a list such as `list(K.adj = FALSE)`, or a call to `fixest::ssc()`.
- `weights = ~pop` takes analytic weights, as in `fixest`; `weights_type = "fweights"` makes them frequency weights. With analytic weights, the log-likelihood is that of `lm()`, so it differs from `fixest`, and so do AIC and BIC. R² of models with instruments differs too, see [differences](../docs/algorithms/variance.md#7-differences).
- `subset` is a formula, `subset = ~ year >= 2000 & state == "CA"`, or SQL text. The formula can use columns of the data only.
- `l()`, `f()` and `d()` take one time step as 1, while `fixest` takes the smallest step in the data. See [lags, leads and differences](../docs/guide/formulas.md#lags-leads-and-differences).
- `sunab()` leaves out cohorts that are treated in every period, while `fixest` uses those treated before the first period as controls. See [Sun-Abraham](../docs/guide/formulas.md#staggered-treatment-sun-abraham).
- R functions such as `poly()` do not work in formulas. Create the columns first.
- Column names with spaces do not work, and neither do two columns whose names differ only in case, such as `x` and `X`.
- There is no `predict()` or `residuals()` yet.
- For data that fit in memory, `fixest` can be faster.
