# Standard errors

Pass `vcov` to `ols()` in Python (default `"HC1"`) or R (default `"HC1"`).

| Input | Meaning |
|---|---|
| `"iid"` | homoskedastic standard errors |
| `"HC1"` (default), `"hetero"` | heteroskedasticity-robust standard errors |
| `"HC2"`, `"HC3"` | leverage-adjusted robust standard errors (without fixed effects or instruments) |
| `"~ firm"`, `"cluster ~ firm"`, `"CRV1 ~ firm"`, `{"CRV1": "firm"}` (Python), `~ firm` (R) | one-way cluster-robust standard errors |
| `"~ firm + year"`, `{"CRV1": "firm + year"}` (Python), `~ firm + year` (R) | two-way Cameron–Gelbach–Miller cluster-robust standard errors |
| `"~ firm^year"` | cluster on combinations of `firm` and `year` |
| `"~ firm^year + state"` | multi-way clustering (up to four terms after simplification) |
| `"NW(3) ~ firm + year"`, `"~ firm^near(year, 3)"` | Newey-West for panels: errors of one firm are correlated up to 3 periods apart |
| `"DK(3) ~ year"`, `"~ near(year, 3)"` | Driscoll-Kraay: errors of all firms are correlated up to 3 periods apart |
| `"conley(50) ~ lat + lon"`, `"~ dist(lat, lon, 50)"` | Conley: errors of places at most 50 km apart are correlated |
| `"none"` | skip variance estimation |

In Python, `vcov` accepts a string or a one-entry dictionary such as `{"CRV1": "firm + year"}`. In R, `vcov` accepts a string or a one- or two-sided formula such as `~ firm^year + state` or `cluster ~ firm + year`.

Column names are the trimmed text between `+` and `^`. Backticks keep any name literally, including names with `+`, `^`, `~`, brackets, or outer spaces. Repeated variables within a term and repeated terms count once. A term that contains all variables of another term is dropped (`~ firm + firm^year` becomes `~ firm`), and rows with missing values in a dropped variable stay in the sample.

Clustering uses inclusion and exclusion over the remaining terms. The small-sample factor `G / (G - 1)` and the `t`-test degrees of freedom `G - 1` use the smallest number of clusters `G` among the remaining terms (not the interaction products). `fixest` does the same.

`CRV3`, `jackknife` and `wild` are not supported yet and raise an error. `near` and `dist` without brackets are treated as column names.

## Serial correlation: Newey-West and Driscoll-Kraay

`near(year, 3)` gives two rows the weight `1 - d / 4` if their years differ by `d <= 3`, and 0 otherwise (the Bartlett kernel). In general the weight is `1 - d / (L + 1)` for a lag `L`, a whole number from 0 on. The time goes first, and the lag is required.

```python
ols("y ~ x | firm", data=df, vcov="NW(3) ~ firm + year")
ols("y ~ x | firm", data=df, vcov="DK", panel="~ firm + year")
```

```r
ols(y ~ x | firm, df, vcov = NW(3) ~ firm + year)
ols(y ~ x | firm, df, vcov = "DK", panel = ~ firm + year)
```

| Shorthand | Formula |
|---|---|
| `NW(L) ~ unit + time` | `~ unit^near(time, L)` |
| `DK(L) ~ time` | `~ near(time, L)` |

- With `panel="~ firm + year"`, `"NW(3)"`, `"DK(3)"`, `"NW"` and `"DK"` need no right side.
- Without a number, the lag of `NW` and `DK` is `T^0.25`, rounded down, for `T` periods in the estimation sample. `summary()` and the R print show the formula with the lag used and the number of periods.
- `near()` combines with other terms, as in `"~ state + firm^near(year, 3)"`. `NW` and `DK` take no further terms.
- A formula has one time variable and one lag.
- The time must be whole numbers below 1e15. Rows with a missing time leave the sample.
- A term with `near()` counts the `T` periods as its clusters: the factor is `T / (T - 1)` and t-tests use `T - 1` degrees of freedom. At least 2 periods are needed.
- Fixed effects nested in a `near()` term still count in `K`.
- `near(year, 0)` is `year`, a cluster like any other.
- Mediation models do not support `near()`, `NW` or `DK` yet.

Differences from `fixest`:

- `d` is the difference in the value of the time, so one step is always 1, as for [lags](formulas.md#lags-leads-and-differences). `fixest` counts the periods that occur in the sample. The results differ if a period is missing in all rows. For data every two years, use a lag of 2 to reach the period before. A warning says if the lag reaches no other period.
- `NW` accepts several rows with the same unit and time and gives them the weight 1. `fixest` stops with an error.

## Spatial correlation: Conley

`dist(lat, lon, 50)` gives two rows the weight 1 if their places are at most 50 km apart, and 0 otherwise. `conley(50) ~ lat + lon` is the shorthand for `~ dist(lat, lon, 50)`.

```python
ols("y ~ x | region", data=df, vcov="conley(50) ~ lat + lon")
ols("y ~ x | firm + year", data=df, vcov="~ dist(lat, lon, 50)^year + firm^near(year, 3)")
```

```r
ols(y ~ x | region, df, vcov = conley(50) ~ lat + lon)
ols(y ~ x | firm + year, df, vcov = ~ dist(lat, lon, 50)^year + firm^near(year, 3))
```

The second model allows correlation between nearby places in the same year, and within a firm up to 3 years apart. In a panel, `conley(50)` alone also links nearby places in different years, however far apart.

- Latitude and longitude are columns in degrees, in this order: latitudes from -90 to 90, longitudes from -360 to 360. Other values raise an error. Rows with a missing value leave the sample.
- The distance is the great circle on a sphere with a radius of 6376 km. The cutoff is in km and required.
- A formula has one pair of columns and one cutoff.
- If every term has `dist()`, also in a product such as `dist(lat, lon, 50)^year`, the factor is `N / (N-K)` and t-tests use `N - K` degrees of freedom, as in `fixest`. Next to other terms, `G` is the smallest number of clusters or periods among the terms without `dist()`. There is no convention for such combinations, so this is our choice.
- Fixed effects nested in a `dist()` term still count in `K`.
- The sharp cutoff can give a variance matrix with negative eigenvalues. They are set to zero with a warning, and a coefficient with a negative variance gets no standard error.
- Scores are summed by place first, so the time depends on the number of distinct places, or of combinations of place and the other variables in the term. With 1 million rows spread over an area the size of Europe and a cutoff of 50 km, a laptop needs 0.5 seconds for 100,000 places and 14 seconds for 1 million. A larger cutoff takes longer: 500 km needs 2.5 and 110 seconds.
- Mediation models do not support `dist()` or `conley` yet.

Differences from `fixest`:

- `omnireg` always uses the exact great-circle distance, which is `conley(50, distance = "spherical")` in `fixest`. The default of `fixest`, `"triangular"`, is an approximation that gives about 0.25% less at short distances and differs more at long ones. Pairs close to the cutoff can therefore fall on different sides, which changes the standard errors.
- `fixest` also accepts latitudes from 0 to 180 and can choose a cutoff itself. `omnireg` does neither.

## Small-sample correction

`ssc` changes the factors that multiply the variance. The defaults are those of `fixest` and `pyfixest`. In Python, pass a dictionary with the names of `pyfixest`. In R, pass a list with the names of `fixest`, or a call to `fixest::ssc()`:

```python
ols("y ~ x | firm", data=df, vcov="~ firm", ssc={"k_adj": False})
```

```r
ols(y ~ x | firm, df, vcov = ~firm, ssc = list(K.adj = FALSE))
```

| Python | R | Default | Meaning |
|---|---|---|---|
| `k_adj` | `K.adj` | `True` | multiply by `(N-1) / (N-K)`, or by `N / (N-K)` for `HC1`, `HC2`, `HC3` and `conley` |
| `k_fixef` | `K.fixef` | `"nonnested"` | levels of the fixed effects that `K` counts: all but those nested in clusters or in another effect; `"full"`: all; `"none"`: none |
| `G_adj` | `G.adj` | `True` | multiply clustered variances by `G / (G-1)` |
| `G_df` | `G.df` | `"min"` | with several cluster terms, `G` is the smallest number of clusters; `"conventional"`: each term and each intersection has its own `G` |

Without clusters, t-tests use `N - K` degrees of freedom, so `k_fixef` changes p-values and confidence intervals even with `k_adj=False`. With clusters they always use the smallest `G`, minus 1. The options `K.exact` and `t.df` of `fixest` are not supported.

## Weights

With analytic weights `w`, the scores are `w e x`, and `N` counts rows. With frequency weights, all standard errors equal those of the data with repeated rows. See [options](options.md#weights) for the two types.

## Tests

After fitting a model, `fit.test(hypothesis, level=0.95)` in Python and `test_coef(fit, hypothesis = NULL, level = 0.95)` in R test linear or nonlinear restrictions on the coefficients. The formula states the null hypothesis and uses only the coefficients and covariance matrix.

| Input | Result |
|---|---|
| `"x1 = x2"`, `"2*x1 + x2 = 1"` | estimate of the difference, standard error, confidence interval, t-test |
| `"x1 = 0, x2 = 0"`, `"x1 = x2 = 0"` | joint F-test |
| `"x1 / x2 = 1"` | delta-method t-test with exact derivatives |
| `"x1 + x2"` | same as `"x1 + x2 = 0"` |
| `"i(year) = 0"` | joint F-test of all non-dropped coefficients of the factor term (`C(...)`, `ref = ...` ignored, and plain text-column names also work) |
| no input | joint F-test of all coefficients except the intercept (t-test if only one remains) |

Supported operators and functions are `+`, `-`, `*`, `/`, `^` (or `**`, right-associative, tighter than unary minus), brackets, numbers including scientific notation, `log`, `exp`, and `sqrt`. The longest coefficient or factor-term name matching at a position wins before brackets, numbers, and functions; whitespace outside backticks is ignored, backticks match a name exactly, and `Intercept` and `(Intercept)` both match the intercept.

Degrees of freedom come from `df_t` (`df.residual` in R). If missing, the normal and chi-squared distributions are used. If `df_t <= 0`, p-values and intervals are NaN. A single restriction with zero standard error gives a missing statistic and p-value. Hypothesis tests are not supported for mediation models.
