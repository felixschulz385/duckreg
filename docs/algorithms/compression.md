# Compression and sufficient statistics

Status: built (on the engine core since v0.8.0).
Last checked against the code: 2026-12-31.
Reference: Wong, Forsell, Lewis, Mao and Wardrop (2021), "You Only Compress Once: Optimal Data Compression for Estimating Linear Models".

## 1. Purpose

Replace all observations with the same regressors and clusters by one row, without changing the estimates or their variance.

## 2. Definition

A pattern p is one combination of regressor values and cluster values that occurs in the data. For each pattern we keep:

| Symbol | Meaning |
|---|---|
| `x_p` | the regressors, the same for all its observations |
| `n_p` | number of observations |
| `m_p` | mean of the outcome |
| `w_p` | sum of squared deviations of the outcome from `m_p` |

These are enough for every OLS variance. With `r_p = m_p - x_p'b`:

```
X'X                     = sum_p n_p x_p x_p'
X'y                     = sum_p n_p m_p x_p
sum of e_i^2 in p       = n_p r_p^2 + w_p        iid, HC1, HC2, HC3
sum of e_i in p         = n_p r_p                clustered: a pattern lies in one cluster
```

The leverage is the same for all observations of a pattern, so HC2 and HC3 are exact too.

[Weights](variance.md#weights) are part of the pattern, so all rows of a pattern have the same weight `v_p`, and it only multiplies the sums. A frequency weight goes into the count: `n_p` is the number of rows times `v_p`. An analytic weight stays separate: `n_p v_p` replaces `n_p` in the cross-products and in the scores of clusters, `v_p w_p` replaces `w_p`, and the robust variances multiply the squares by `v_p` once more. Weights with many different values leave little to compress.

## 3. Sample

The estimation sample. With fixed effects, compression comes after [absorption](absorption.md), on the demeaned regressors.

## 4. Algorithm

| `compression` | What happens |
|---|---|
| `None` | group by the exact values |
| integer d >= 0 | round the regressors to d decimals, then group. An approximation. Weights are never rounded |
| `-1` | no grouping |
| `"auto"` (default) | choose between `None` and `-1`, never round |

`"auto"` counts patterns in a sample. If at most 75% of the sampled rows are distinct patterns, the data are grouped.

- Without fixed effects the sample comes from the source, with them from the demeaned data.
- Up to 200,000 rows: a random sample of at most 100,000 rows.
- Above that: random blocks of about 60,000 rows, cut at 50,000. If fewer than 1,000 rows pass `subset`, 20,000 rows are drawn from those that do.
- The same `seed` and data give the same choice. The ratio is stored in `metadata["compression_sample_ratio"]`.

## 5. Numerics

- Means and deviations are computed on outcomes shifted by a typical value, so that a large mean does not cost precision. DuckDB uses the mean of 2,048 rows for this.
- `gram` is accurate to 1e-10, relative to the spread of the columns, also for a mean of 1e8 and a standard deviation of 1.
- Rounding goes to the nearest value, ties away from zero. Decimals that a binary number cannot hold exactly, such as 2.65, may round differently in NumPy and in DuckDB 2.

## 6. Special cases

| Case | Result |
|---|---|
| Regressor is also a cluster | grouped by both its (rounded) regressor value and its original value |
| Intercept only | one pattern per cluster, or a single one |
| Sampling query fails | no grouping |
| Exact grouping after absorption hardly saves rows (at least 95% remain) | a message in the log suggests rounding, if `compression=None` was set |

`n_obs` always counts observations; `n_compressed_rows` counts patterns.

## 7. Differences

`fixest` and `pyfixest` do not compress by default, so there is no counterpart to `"auto"`. Results with `None`, `-1` and `"auto"` agree with theirs. Results with rounding do not have to.

## 8. Checks

- Same answers with and without grouping, both engines: `rust/tests/test_arrays.py::test_compression_options`, `rust/tests/test_trial.py::test_compression_options`, `test_vcov.py::test_e2e_pooled_ols_twoway_matches_oracle`
- HC2 and HC3: `test_compression.py::test_hc23_compressed_equals_raw_without_warning`
- Weights: `test_weights.py::test_analytic_weights_match_the_closed_form`, `::test_compressed_rows`
- Rounding: the same two tests, and `test_linear_engines.py::test_rounding_of_ties_is_the_same_in_both_engines`
- Automatic choice: `test_compression.py::test_discrete_transforms_are_compressed`, `::test_continuous_transforms_are_not_compressed`

Code: `compress`, `gram`, `meat` and the automatic choice are in `engine.rs` and `arrays.rs` in `rust/core/src/`.
