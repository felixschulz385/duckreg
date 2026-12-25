# Formula syntax

The package uses a pipe-based formula syntax inspired by `lfe` / `fixest`.

Basic OLS:

```python
duckreg("y ~ x1 + x2", data=df)
```

Fixed effects:

```python
duckreg("y ~ x1 + x2 | unit + year", data=df, fe_method="demean")
```

IV / 2SLS:

```python
duckreg("y ~ x1 | unit + year | (endog ~ z1 + z2)", data=df)
```

Mediation using `via(...)` in the covariate slot:

```python
duckreg("y ~ x + c + via(m1, m2) | unit", data=df, fe_method="demean")
```

Supported formula features in the parser include:

- multiple covariates separated by `+`,
- fixed effects in the second pipe segment,
- IV specifications in the third pipe segment with `(endog ~ instruments)`,
- simple transforms such as `log(...)`, `log1p(...)`, `exp(...)`, and `sqrt(...)`,
- powers such as `x^2`,
- interaction handling,
- boolean expressions inside parentheses where supported by the parser.

Not supported yet: factor regressors (`i()`, `C()`, text columns), interactions of more than two variables, varying slopes (`fe[x]`), lags and leads, stepwise formulas and several outcomes. Create the columns in your data first. The [roadmap](../development/roadmap.md) says when each is planned.

> **Warning:** `i(t)` does not raise an error at the moment. It is read as the numeric column `t` and gives one slope instead of one dummy per level.
