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

Not supported yet: varying slopes (`fe[x]`), lags and leads, stepwise formulas and several outcomes. Create the columns in your data first. The [roadmap](../development/roadmap.md) says when each is planned.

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
