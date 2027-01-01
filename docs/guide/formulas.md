# Formula syntax

The package uses a pipe-based formula syntax inspired by `lfe` / `fixest`.

Basic OLS:

```python
ols("y ~ x1 + x2", data=df)
```

Fixed effects:

```python
ols("y ~ x1 + x2 | unit + year", data=df, fe_method="demean")
```

IV / 2SLS:

```python
ols("y ~ x1 | unit + year | endog ~ z1 + z2", data=df)
ols("y ~ x1 | endog ~ z1 + z2", data=df)  # without fixed effects
```

Mediation using `via(...)` in the covariate slot:

```python
ols("y ~ x + c + via(m1, m2) | unit", data=df, fe_method="demean")
```

Supported formula features in the parser include:

- multiple covariates separated by `+`,
- fixed effects in the second pipe segment,
- IV specifications in the last pipe segment with `endog ~ instruments`, with or without parentheses around it,
- simple transforms such as `log(...)`, `log1p(...)`, `exp(...)`, and `sqrt(...)`,
- powers such as `x^2`,
- interactions of two or more variables, see below,
- factor variables, see below,
- boolean expressions inside parentheses where supported by the parser.

Not supported yet: varying slopes (`fe[x]`), stepwise formulas and several outcomes. Create the columns in your data first. The [roadmap](../development/roadmap.md) says when each is planned.

## Interactions

| Term | Coefficients |
|---|---|
| `x:z:w` | the product of the three |
| `x*z` | `x`, `z` and `x:z` |
| `x*z*w` | the three variables, `x:z`, `x:w`, `z:w` and `x:z:w` |
| `x*z:w` | `x`, `z:w` and `x:z:w` |

- They also work for endogenous variables and instruments: `y ~ x | unit | d ~ z*w` has the instruments `z`, `w` and `z:w`.
- `x:z` and `z:x` are the same term. The first one in the formula counts.
- `x:x` raises an error. Write `I(x^2)` for the square.
- `*` can join up to 10 variables.

## Lags, leads and differences

```python
ols("y ~ l(x, 1:2) + d(z) | firm", data=df, panel="~ firm + year")
```

In R, the formula for the panel has no quotes: `panel = ~ firm + year`. `panel` names the unit and then the time.

| Term | Value | Coefficient names |
|---|---|---|
| `l(x)` | `x` at time `t - 1` | `l(x)` |
| `l(x, 2)` | `x` at time `t - 2` | `l(x, 2)` |
| `l(x, 1:3)`, `l(x, c(1, 3))` | one term per shift | `l(x, 1)`, `l(x, 2)`, ... |
| `f(x, k)` | `x` at time `t + k`, the same as `l(x, -k)` | `f(x, 1)` |
| `d(x, k)` | `x - l(x, k)`, by default `k = 1` | `d(x)` |

**A lag goes by time, not by row.** The order of the rows does not matter. If a unit has no row at time `t - k`, the lag is missing, and the row leaves the sample without a warning, like any row with a missing value.

**Lags see all rows of the data,** also those that `subset` removes. With `subset="~ year >= 2000"`, the lag in 2000 is the value of 1999. If you filter the data yourself before the call, that value is gone.

**The time must be whole numbers** below 1e15, and one step is always 1. Turn dates or text into whole numbers first. `fixest` takes the smallest step in the data instead, so for data every two years its `l(x)` is two years back. Here, write `l(x, 2)`.

- The unit can be a number or text. Rows without a unit or time have no lags and are no source of one.
- Two rows with the same unit and time are an error.
- Inside `l()`, `f()` and `d()` goes a numeric column or an expression of one or more columns, such as `l(log(x))`, `l(x^2)` or `l(I(x*z))`. Factors, SQL functions and `l(l(x))` are not possible, and neither is `log(l(x))`: write `l(log(x))`.
- They work for the outcome, regressors, endogenous variables, instruments and mediators, in `:` and `*`, and as `i(f, l(x))`. The outcome and each mediator take one shift, and so does each variable in `:` and `*`.
- They do not work in fixed effects, clusters, `weights` or `subset`.
- Tests use the names: `fit.test("l(x, 1) = 0, l(x, 2) = 0")`.

## Staggered treatment: Sun-Abraham

```python
fit = ols("y ~ x + sunab(cohort, year) | firm + year", data=df, vcov="~ firm")
fit.test("pretrends")   # joint test of the periods before the treatment
fit.aggregate("att")    # average effect on the treated
```

`sunab()` is the event study of [Sun and Abraham (2021)](https://doi.org/10.1016/j.jeconom.2020.09.006) for units that are treated at different times. `cohort` is the time of a unit's first treatment. The model has one effect per cohort and relative period, and reports their average for each period relative to the treatment: `year::-2`, `year::0`, `year::1`. The reference is the period before the treatment, or another one with `ref.p=-2`.

| Average | Python | R |
|---|---|---|
| by relative period | `fit.coef()`, `fit.aggregate("period")` | `coef(fit)`, `aggregate(fit, "period")` |
| of all treated rows | `fit.aggregate("att")` | `aggregate(fit, "att")` |
| by cohort, from the treatment on | `fit.aggregate("cohort")` | `aggregate(fit, "cohort")` |

Each average weights cohorts and periods by their rows, or by the sum of their `weights`. The standard errors treat these shares as known, as `fixest` does.

**The comparison group** is every cohort that is never treated in the sample. Give these units a year after the last one, such as 9999. If your data mark them with another value, name it: `sunab(cohort, year, ref.c=0)`. Rows with a missing cohort leave the sample, and infinite values are an error.

- **Treated in all of its rows:** such a cohort has no untreated period. Its rows leave the sample, with a warning. `fixest` uses cohorts treated before the first year as controls, so its results differ.
- **No cohort left untreated:** this is an error. Take the last cohort as the comparison group and end the sample before its treatment, for example `subset="~ year < 2010"`. `fixest` drops collinear variables instead.
- **No untreated row in a period:** this is an error, because a treated cohort would serve as the comparison. It names a `subset` that leaves such periods out. Only the final sample counts, without singletons and missing values. `fixest` gives results in this case.
- **No row in the reference period:** one effect of such a cohort is collinear and is dropped. The averages leave it out, with a warning.

Both variables are columns with whole numbers, and `year` is calendar time. `fixest` also takes the time relative to the treatment; here that is an error.

A model can have one `sunab()` or `etwfe()` with up to 200 effects by cohort and period, for example 10 cohorts in 20 years. Beyond that, shorten the sample with `subset` or combine cohorts. `sunab()` does not work with instruments, mediators, `fe_method="mundlak"`, or inside `*` and `:`.

### Extended two-way fixed effects

```python
fit = ols("y ~ etwfe(cohort, year) | firm + year", data=df, vcov="~ firm")
fit.aggregate("att")    # average effect on the treated
```

`etwfe()` is the estimator of [Wooldridge (2021)](https://doi.org/10.2139/ssrn.3906345). It has the same arguments, averages and treatment of cohorts as `sunab()`, without `ref.p`. The difference is the comparison:

| | `sunab()` | `etwfe()` |
|---|---|---|
| Compares with | never-treated units, and one period before the treatment | all untreated rows, also of units treated later |
| Effects before the treatment | yes, with `fit.test("pretrends")` | none, they are assumed to be zero |

`etwfe()` is often more precise because it uses more untreated rows. It is biased if treated and untreated units already develop differently before the treatment, and it cannot show this. Check this with `sunab()` first. In a balanced panel without further regressors, the estimates equal those of the imputation estimator of Borusyak, Jaravel and Spiess.

- **Each period needs an untreated row,** as for `sunab()`. Rows of units treated later count.
- **Regressors** enter with one coefficient each. Wooldridge also lets them differ by cohort and period; this is not built in.

## Local projections

```python
fit = ols("lp(y, 0:5) ~ shock + l(shock) | firm + year", data=df, panel="~ firm + year", vcov="~ firm")
fit.tidy()     # the coefficients of all horizons, with a column `horizon`
fit.fits[3]    # the ordinary fit for horizon 3
```

The outcome `lp(y, h)` is `f(y, h) - l(y)`: the change of `y` from the period before to `h` periods after. Each horizon is a regression of its own, on the rows that have both values. Write several horizons as `0:5` or `c(0, 4, 8)`. Negative ones show the development before. Horizon -1 is the reference and is left out. A single horizon, `lp(y, 3)`, returns an ordinary fit.

In R, `tidy(fit)` gives the table and `fit$fits[["3"]]` one fit.

### Difference-in-differences with clean controls

```python
ols("lp(y, -3:5, clean=treated) ~ d(treated) | year", data=df, panel="~ firm + year", vcov="~ firm")
```

This is the estimator of [Dube, Girardi, Jordà and Taylor](https://doi.org/10.3386/w31184) for staggered treatment. `treated` is a 0/1 column that is 1 from the first treatment on. `clean=treated` keeps two groups of rows for each horizon `h`:

- units at the time of their first treatment,
- units that are still untreated at `t + h`, or at `t` for negative horizons.

The coefficient of `d(treated)` is the effect after `h` periods. It weights the cohorts by the variance of the treatment. Without further regressors, no weight is negative.

- A unit whose treatment ends is an error.
- There is no joint covariance matrix across horizons, so a joint test of several horizons is not possible. For a joint test of the periods before the treatment, use [`sunab()`](#staggered-treatment-sun-abraham).
- `lp()` works with instruments and weights, but not with `via(...)` or `sunab()`.

## Factor variables

A factor gives one coefficient per level:

| Term | Coefficients |
|---|---|
| `i(year)` | one per year, without the first |
| `i(year, ref=2000)` | one per year, without 2000 |
| `i(year, treated)` | the slope of `treated` in each year |
| `i(year, treated, ref=2000)` | the same without 2000, a simple event study |
| `region`, a text column | as `i(region)` |

```python
ols("y ~ x + i(event_time, treated, ref=-1) | unit + year", data=df)
```

- `C()` means the same as `i()`. A capital `I()` is for expressions such as `I(t > 2)`.
- Names are `year::2001` and `year::2001:treated`, as in `fixest`.
- Without `ref`, `i(f)` leaves out the first level. A model without intercept and fixed effects keeps all levels of its first factor. `i(f, x)` keeps all levels.
- Levels are sorted by value, text alphabetically. The order of the levels in a pandas category or an R factor is not used, so give `ref` if another level is the reference.
- The levels are those in the rows of the model, after `subset` and without missing values.
- A factor can hold whole numbers, true and false, text or dates. Write text levels in quotes: `ref='north'`.
- Factors can be covariates and instruments. They cannot be used as outcome, endogenous variable or fixed effect, inside `*` and `:`, or together with `via(...)`.
- All factors of a model together can have up to 200 coefficients. Use a fixed effect for more.
