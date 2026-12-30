# Standard errors

Supported `se_method` values:

- `"iid"` for homoskedastic standard errors,
- `"HC1"` (default), `"HC2"`, `"HC3"` for heteroskedasticity-robust standard errors,
- `{"CRV1": "cluster_var"}` for one-way cluster-robust standard errors,
- `{"CRV1": "cluster_1 + cluster_2"}` for two-way Cameron–Gelbach–Miller cluster-robust standard errors,
- `"none"` to skip variance estimation.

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
