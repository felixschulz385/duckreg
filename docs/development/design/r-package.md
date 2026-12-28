# Plan: first R package

Date: 2026-12-28. Status: **built, not released.** The R package is in [`r/`](../../../r/README.md). The recommended options below were accepted on 2026-12-28. This is step 10 of the [roadmap](../roadmap.md#v080-exchangeable-engines). That R wraps the Python core is [already decided](architecture.md#languages). This plan settles how.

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
- The result is a plain R list. It can be saved with `saveRDS` and needs no Python afterwards.

## What a trial showed

R 4.4.3 called today's Python core through `reticulate`, with 1M rows, and compared with `fixest` 0.12.1:

- **Correct through Arrow and Parquet.** Two-way fixed effects, clustered errors, factor, text and date effects, and missing values agree with `fixest`. The largest relative difference is 2e-11.
- **Wrong through pandas.** `reticulate` turns a missing integer into the number -2147483648. The core then keeps the row, and the slope of that column was wrong, without any warning. Data frames must therefore go through Arrow.
- **Fast enough.** Handing over 1M rows takes 4 ms with Arrow and 1.3 s with pandas. A fit with 1,000 rows takes 3 ms. Starting Python takes 3 to 6 s, once per session.
- **Not faster than `fixest` in memory.** Two-way effects with 1M rows took 0.5 s against 0.3 s. The gain for R users is data that do not fit in memory.
- **pandas tables do not come back.** `reticulate` 1.44.1 could not convert a table of the installed pandas. Results must cross as plain lists.
- **`pip install duckreg` installs another package.** That name on PyPI belongs to the original project, now at 0.4.3, which has a different interface. This is one reason for the new name `omnireg`, which was free on PyPI and CRAN on 2026-12-28.

## Decisions

### 1. How does R describe the model?

| Option | Gain | Cost |
|---|---|---|
| **A. Pass the formula as text to the Python parser (recommended)** | One parser. New formula features reach R without R code | R functions inside a formula, such as `poly()`, do not work |
| B. Parse in R and send the model description | No formula text crosses the border | A second parser that must be kept equal to the first |

The architecture document describes B. A keeps its rule that only plain data and Arrow cross the border, since text is plain data. B stays possible.

### 2. How does Python get installed?

`reticulate` can create the environment itself (`py_require()`), so the user installs nothing by hand. It needs to know where the core is:

| Option | Gain | Cost |
|---|---|---|
| **A. The wheel attached to each GitHub release (recommended)** | No new name, nothing to register. The R version fixes the core version | Not enough for CRAN |
| B. Publish the core on PyPI under a new name | `pip install` works for Python users too, and CRAN becomes possible | A public name that is hard to change later |

A can be replaced by B later without changes for R users.

### 3. Where does the code live?

| Option | Gain | Cost |
|---|---|---|
| **A. Folder `r/` in this repository (recommended)** | One pull request changes the core and R together, and CI tests both | Installation needs `subdir = "r"` |
| B. Its own repository | Usual layout for R | Two repositories to keep in step |

## Design

- **One Python function as the border**, `omnireg.bridge.fit()`. It takes text, numbers and an Arrow table or a path, and returns a dictionary of lists: coefficients, variance matrix, sample sizes, dropped terms, first stage, warnings. Julia can use the same function.
- **Warnings and errors** become R warnings and errors. Dropped collinear terms must not go unnoticed.
- **`vcov`** takes `"iid"`, `"hetero"`, `"HC1"` to `"HC3"`, `~g` or `~g1 + g2`, and is translated to `se_method`.
- **Instruments** work with and without parentheses, `w ~ z` or `(w ~ z)`. The R side adds them.
- **`subset`** is SQL text, as in Python.

## Not in the first version

CRAN, `predict` and `residuals`, `etable` from `fixest`, `i()` (comes to the core in v0.8.1), weights, and the options for the solver.

## Steps

1. Done: [`omnireg.bridge.fit()`](../../../omnireg/bridge.py) with Python tests. It returns nothing but plain data.
2. Done: the R package with `ols()`, the methods above and its help pages.
3. Done: tests in R against `fixest`: OLS, fixed effects, instruments, clustering, missing values in each column type.
4. Done: CI job for R on Linux, macOS and Windows.
5. Done: a [release workflow](../../../.github/workflows/release.yml) that builds the wheel and attaches it. It runs for the first time with v0.8.0.

Steps 1 to 4 need no release: until then the R package installs the core from the repository. The first R version can only be published after v0.8.0, because it needs that wheel.

**Done when** a user with R and no Python can install the package, fit a model on a Parquet file and print it with `modelsummary`.

## Risks

- **Two copies of the Arrow library**, one from R and one from Python, run in one process. This worked on an Intel Mac. The CI job must show it on Linux and Windows. If it fails, `nanoarrow` is the lighter way to hand over a table.
- **First use downloads Python and its packages.** On a cluster without internet access, users must point `RETICULATE_PYTHON` to an environment that has the core.
