# Plan: tables and plots

Date: 2026-12-30. Status: **decided, not built.** The order of work is in the [roadmap](../roadmap.md).

`omnireg` fits and tests models. Tables and plots come from the packages that each language already has. `omnireg` gives them its results through their usual interfaces and has no table code of its own. The only plot code is one function in Python.

| | Tables | Plots |
|---|---|---|
| R | [`modelsummary`](https://modelsummary.com) | `modelsummary::modelplot()`; `ggplot2` with `tidy(m, conf.int = TRUE)` for event studies |
| Python | [`maketables`](https://github.com/py-econometrics/maketables) | one function with `matplotlib` |
| Julia, once the package exists | [`RegressionTables.jl`](https://jmboehm.github.io/RegressionTables.jl/dev/custom_regression_model) | `Makie` with the coefficient table |

## Why formulas do not describe the output

Formulas state the model, the standard errors and the [tests](formula-syntax.md). A table is a list of models with labels, an order and a number format. The packages above have arguments for these, and a formula would be one more syntax to learn.

One part of a plot does suit the formula syntax: which coefficients it shows. The Python plot function therefore reads them as the test formulas do. In R and Julia the packages select coefficients in their own way.

## Factor levels

Event-study plots need the period of each coefficient as a number, and the reference period. Both now exist only inside names such as `year::2001`.

The core therefore reports a table with one row per level of each factor, including the reference level:

| Column | Content |
|---|---|
| `term` | the coefficient, such as `year::2001:treated`; missing for the reference level |
| `variable` | the factor, `year` |
| `level` | the level, `2001`. Numbers stay numbers and dates stay dates |
| `by` | the second variable of `i(year, treated)`, if there is one |
| `reference` | whether it is the reference level |

A level that was dropped as collinear stays in the table and is marked as dropped, so that a plot does not show it as a reference. All languages return the table next to the coefficients. `tidy()` keeps its rows, because other packages expect one row per coefficient.

## R

`modelsummary` and `modelplot()` need `tidy()` and `glance()`, which exist. On 2026-12-30, `modelplot()` gave the same estimates and intervals for our result class as for `lm`. What is missing is a test, and examples for a table, a coefficient plot and an event study.

## Python

**Tables.** `maketables` reads attributes of the result and does not have to be installed for `omnireg` to work. The estimators get:

- `__maketables_coef_table__`: `b`, `se`, `t`, `p`, `ci95l`, `ci95u`
- `__maketables_stat__`: number of observations, fit statistics, type of standard errors, first-stage F
- `__maketables_depvar__`, `__maketables_fixef_string__` and `__maketables_vcov_info__`

`maketables` is at version 0.2.0, so its interface may change. A test with the package in CI shows when it does.

**Plots.** One function for one or several models:

```python
omnireg.coefplot(fit)                         # all coefficients except the intercept
omnireg.coefplot(fit, "x1, x1 + x1:post")     # selected ones, and a combination
omnireg.coefplot([fit1, fit2], "i(year)")     # event study with two models
```

- It draws points and confidence intervals. The arguments are the coefficients, `level` and `ax`.
- For a factor with numbers or dates as levels, the horizontal axis is the level, and the reference level is drawn at zero without an interval.
- It returns the `matplotlib` axes. Colours, labels and titles are set there.
- `matplotlib` is an optional dependency. Without it the function raises an error that says how to install it.

## Julia

The result type implements `StatsAPI.RegressionModel`: `coef`, `coefnames`, `responsename`, `vcov`, `nobs`, `dof_residual`, `r2` and `islinear`. `RegressionTables.jl` works with models that do. For plots we found only `Coefplots.jl`, listed at version 0.0.1, and do not build on it.

## Left out

- Own table formats, themes, and export to LaTeX or Word.
- Tables of descriptive statistics. A formula such as `income + age ~ mean + sd | treated` would suit them, and DuckDB could compute them in one scan. We wait for demand.

## Checks

- R: `modelplot()` on an `omnireg` model against the same model from `fixest`.
- Python: a `maketables` table of an `omnireg` model against the same model from `pyfixest`; the positions and intervals in the `matplotlib` axes against `confint()`.
- Factor levels: the same table in Python and R, with numbers, text and dates, with and without a reference, and with a dropped level.

## Sources

Read on 2026-12-30: the [plug-in format of `maketables`](https://github.com/py-econometrics/maketables/blob/main/PLUGIN_EXTRACTOR_FORMAT.md), the [guide for own models in `RegressionTables.jl`](https://jmboehm.github.io/RegressionTables.jl/dev/custom_regression_model), and the page of [`Coefplots.jl`](https://docs.juliahub.com/Coefplots/KjgWC/0.0.1).
