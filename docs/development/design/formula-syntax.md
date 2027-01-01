# Plan: formulas for standard errors and tests

Date: 2026-12-29. Status: **decided; the [tests](#tests), the [cluster formulas](#standard-errors) and [`subset`](#other-formulas) (steps 1 to 3) are built, as are `near`, `NW` and `DK` (step 4) with `panel`, and `dist` and `conley` (step 5).** The order of work is in the [roadmap](../roadmap.md).

A formula will describe three things: the model, which errors may be correlated, and the hypothesis to test. Calls in the style of `fixest` and `pyfixest` keep working, because the usual names are shorthands for these formulas.

## Decisions (2026-12-29)

| Question | Decision |
|---|---|
| What does `+` mean in `vcov`? | "Or": errors are correlated if either term matches. After `NW`, `DK` and `conley` it separates the variables, as in `fixest` |
| Name of the argument in Python | `vcov`, as in R and `pyfixest`. From v0.9.1 on, `se_method` raises an error that names `vcov`. No transition period |
| Clustering on `a^b` and on three or four variables | Moves from v0.9.2 to v0.9.1, together with the parser |

## Standard errors

```
vcov = method ~ dependence
```

The right side says which pairs of observations may have correlated errors. The left side is optional and names the estimator. In Python the formula is a string, `vcov="~ firm + year"`. In R it is a formula.

| Term | Weight of a pair of observations |
|---|---|
| `a` | 1 if both have the same `a`, else 0 |
| `near(t, L)` | `1 - d/(L+1)` if `t` differs by `d <= L`, else 0 (Bartlett) |
| `dist(lat, lon, c)` | 1 if they are at most `c` km apart, else 0 (uniform, as in `fixest`) |
| `p^q` | product of both weights: `p` and `q` |
| `p + q` | `p + q - p*q`: `p` or `q` |

`^` binds more tightly than `+`. `near` and `dist` are functions only in front of a bracket, so columns may have these names. Rows with a missing value in any variable that remains after simplification leave the sample; missing values in a dropped variable (such as `b` in `~ a + a^b`) do not remove rows.

### Shorthands

| Input | Meaning |
|---|---|
| `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"none"` | as today; the default stays `"HC1"` |
| `~firm`, `{"CRV1": "firm"}`, `cluster ~ firm` | `~ firm` |
| `~firm + year`, `{"CRV1": "firm + year"}` | two-way clustering |
| `~firm^year` | clusters are the combinations of both |
| `DK(3) ~ year` | `~ near(year, 3)`, Driscoll-Kraay |
| `NW(3) ~ firm + year` | `~ firm^near(year, 3)`, Newey-West for panels |
| `conley(50) ~ lat + lon` | `~ dist(lat, lon, 50)` |

Without a lag, `NW` and `DK` use the default of `fixest`, `T^0.25` for `T` periods. A cutoff for `conley` is required.

The terms can be combined. `~ dist(lat, lon, 50)^year + firm^near(year, 5)` allows spatial correlation within a year and serial correlation within a firm.

### Computation

```
M = sum_i sum_j w_ij s_i s_j'
```

`s_i` is the score of observation i and `w_ij` the weight from the formula. The parser expands the formula into products with signs. Repeated variables count once and equal products cancel, so `~ firm + firm^year` becomes `~ firm`. `near(t, 0)` is `t`, and `t^near(t, L)` is `t`. A product holds the Bartlett weight once: the intersection of `a^near(t, L)` and `b^near(t, L)` is `a^b^near(t, L)`. A formula has one time variable and one lag for now. Two-way clustering gives `M_a + M_b - M_ab`, which `cluster_terms` in `rust/core/src/vcov.rs` writes out by hand today.

For each product:

1. Sum the scores by its variables, including the time or place variables.
2. Without `near` and `dist`, add up the products of these sums. This is the present code.
3. With `near`, sum them by these variables and the time, and add the weighted sums of the `L` periods before: in DuckDB with two window sums per score, in memory with a look-back over the sorted groups. There is no self-join.
4. With `dist`, sum them by these variables, the time of `near` and the place. Both engines then pair the places in `rust/core/src/spatial.rs`: a k-d tree per group and time holds the sum of the scores of each box, so a box wholly within the cutoff counts at once. DuckDB hands the sums over in parts by group. There is no self-join in SQL.

A formula may have up to four terms, which gives at most 15 products.

### Small-sample correction

It stays an option of its own, `ssc` ([built](../../guide/standard-errors.md#small-sample-correction)), because it is no assumption about the errors. The defaults follow `fixest`:

| Formula | Factor besides `(N-1)/(N-K)` | Degrees of freedom of t |
|---|---|---|
| clusters | `G/(G-1)`, smallest `G` | `G-1` |
| `NW`, `DK` | `T/(T-1)`, `T` periods | `T-1` |
| `conley` | none, and `N/(N-K)` in place of `(N-1)/(N-K)` | `N-K`, as `fixest` computes it |

For combinations there is no convention to follow. We use the smallest number of clusters or periods among the terms, and the documentation has to say that this is our choice.

### Limits

- The matrix `M` can have negative eigenvalues, for combinations and for `dist` alone. The treatment stays that of two-way clustering: set them to zero, with a warning.
- `dist` needs all places of a group in memory, in the DuckDB engine too. Without an `a` term, that is every distinct place. Measured on 2027-01-01 with 1 million rows, on one thread: 0.1 seconds for 10,000 places, 0.5 for 100,000 and 14 for 1 million at a cutoff of 50 km in both engines; 110 for 1 million at 500 km. `fixest` needs 0.9 seconds on several threads for 100,000 places at 50 km. With 10 million rows, 1 million places in 10 years and `dist(lat, lon, 5)^year`, the DuckDB engine with a limit of 2 GB takes 25 seconds and the process 1 GB.
- `near` uses differences in the value of `t`, so `t` must be a whole number. Other types raise an error at first. `fixest` counts the periods that occur in the sample, so the results differ if a period is missing in all rows. Several rows with the same unit and time get the weight 1 in `NW`; `fixest` stops there.
- A term with `near` or `dist` does not make a fixed effect nested, so `NW`, `DK` and `conley` count all levels in `K`, as `fixest` does.
- HC2 and HC3 cannot be combined with a dependence formula.
- Mediation needs the same weights in `cross_meat`. Until it has them, `near`, `NW`, `DK` and `dist` raise an error there.

## Tests

`fit.test("...")` in Python and `test_coef(fit, "...")` in R. The formula states the null hypothesis.

| Input | Result |
|---|---|
| `"x1 = x2"`, `"2*x1 + x2 = 1"` | estimate of the difference, standard error, interval, t-test |
| `"x1 = 0, x2 = 0"`, `"x1 = x2 = 0"` | joint F-test |
| `"x1 / x2 = 1"` | the same with the delta method |
| `"x1 + x2"` | as `"x1 + x2 = 0"` |
| `"i(year) = 0"` | joint F-test of all coefficients of the term |
| no input | joint F-test of all coefficients but the intercept |

`"pretrends"` tests all periods before the treatment in a model with `sunab()`. Later shorthands arrive with their features: `"weak_iv"`, `"overid"` and `"endogeneity"` with the tests for instruments.

- **Names:** the longest text that is the name of a coefficient or of a term is read as that name. `log(x)` is therefore the coefficient `log(x)` if there is one. Backticks make a name explicit, as in `marginaleffects`.
- **Computation:** Rust computes the value `g(b)` and its exact derivatives `R` from the parsed expression. The statistic is `g' (R V R')^-1 g / q`, compared with F(q, df). It uses the coefficients and `V` only and does not read the data.
- **Errors:** unknown or dropped coefficients, restrictions that repeat each other, and more restrictions than `V` allows, for example with few clusters.
- **One restriction** gives a t-test with estimate and interval, several give an F-test.
- **Terms** such as `i(year)` stand alone or equal an expression without coefficients. Members dropped as collinear are left out. `C(year)` and `ref = ...` are accepted.
- **Mediation** models raise an error.
- **Left out at first:** one-sided and equivalence tests.

The wild cluster bootstrap in v0.9.4 takes its null hypothesis from the same formula, but needs sums per cluster.

## Other formulas

- `weights = ~pop`, in v0.9.1 (built, see [weights](../../guide/options.md#weights)).
- `subset = ~ year >= 2000`, in addition to SQL text, in v0.9.1 (built, see [selecting rows](../../guide/options.md#selecting-rows)).
- `panel = ~ firm + year`, declared once for lags, `NW(3)` and `DK(3)`, in v0.9.2 (built for [lags](../../guide/formulas.md#lags-leads-and-differences)).
- Later, if there is demand: several equations with tests across them. Mediation already computes the covariance between equations.

Random effects and GLS are left out: they change the estimates, not only the inference.

## Steps

Each step is one pull request, with the parser and the computation in Rust and the same tests for Python and R.

| Step | Release | Size |
|---|---|---|
| 1. Test formulas (built) | v0.9.1 | M |
| 2. Parser for `vcov`, with `a`, `^`, `+` and the cluster shorthands. Replaces the parsing in `omnireg/core/vcov.py` and `r/R/ols.R`. Renames `se_method` (built) | v0.9.1 | M |
| 3. `subset` as a formula (built) | v0.9.1 | S |
| 4. `near`, `NW`, `DK`, `panel` (built) | v0.9.2 | M |
| 5. `dist`, `conley` (built) | v0.9.2 | L |
| 6. `jackknife ~`, `wild ~` | v0.9.4 | M each |

`{"CRV1": "a^b"}` always groups by `a` and `b`. `{"CRV1": "a_b"}` means the column `a_b`, also if the model has the fixed effect `a^b`.

## Checks

- Every shorthand against `fixest` or `pyfixest`, on both engines.
- Every formula, combinations included, against the double sum over all pairs in `M`, on small data.
- Tests against `car::linearHypothesis` (linear) and `marginaleffects::hypotheses` (nonlinear).
- Formulas that must agree: `~ a + a^b` and `~ a`; `~ near(t, 0)` and `~ t`; `~ a^near(t, 0)` and `~ a^t`.

## Sources

Read on 2026-12-29: `fixest` manual for [`vcov`](https://lrberge.github.io/fixest/reference/vcov.fixest.html), [NW and DK](https://lrberge.github.io/fixest/reference/vcov_hac.html), [Conley](https://lrberge.github.io/fixest/reference/vcov_conley.html) and [`ssc`](https://lrberge.github.io/fixest/reference/ssc.html); [`pyfixest`](https://pyfixest.org/reference/estimation.api.feols.feols.html); [`marginaleffects`](https://marginaleffects.com/man/r/hypotheses.html); [`car`](https://rdrr.io/cran/car/man/linearHypothesis.html). The `fixest` manual does not name the kernel of `NW` and `DK`. Comparing results in step 4 confirmed Bartlett.
