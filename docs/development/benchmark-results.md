# Benchmark results

## v0.9.1 against v0.9.0

### 10M rows

**No model is more than 3% slower than in v0.9.0 in the median of the pairs, with 8 GB or with 2 GB per job.**

| Model, 10M rows | Memory limit | Pairs | v0.9.0 | v0.9.1 | Ratio of times | Range over pairs | Ratio of processor times | Peak memory, v0.9.0 | Peak memory, v0.9.1 |
|---|---|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 8 GB | 5 | 2.13 s | 2.02 s | 0.98 | 0.91 to 1.03 | 1.02 | 0.9 GB | 1.1 GB |
| OLS without fixed effects, `HC3` | 8 GB | 5 | 2.29 s | 2.21 s | 0.97 | 0.95 to 1.03 | 0.99 | 1.0 GB | 1.2 GB |
| OLS, small fixed effects | 8 GB | 5 | 3.05 s | 3.06 s | 1.03 | 0.97 to 1.08 | 1.01 | 2.9 GB | 2.9 GB |
| OLS, large fixed effects | 8 GB | 5 | 16.2 s | 17.9 s | 1.02 | 0.97 to 1.10 | 1.01 | 2.7 GB | 2.8 GB |
| OLS, two-way, 5 periods per unit | 8 GB | 5 | 11.5 s | 11.9 s | 0.95 | 0.72 to 1.64 | 0.99 | 2.6 GB | 2.6 GB |
| OLS, three-way, 8 periods per unit | 8 GB | 5 | 11.6 s | 11.4 s | 1.02 | 0.87 to 1.11 | 1.01 | 3.3 GB | 3.3 GB |
| 2SLS, small fixed effects | 8 GB | 5 | 3.04 s | 3.01 s | 1.00 | 0.89 to 1.00 | 1.01 | 3.2 GB | 3.2 GB |
| 2SLS, large fixed effects | 8 GB | 5 | 14.0 s | 13.8 s | 0.98 | 0.97 to 1.00 | 0.99 | 2.9 GB | 3.0 GB |
| 2SLS, two-way, 5 periods per unit | 8 GB | 5 | 8.25 s | 8.23 s | 1.00 | 0.99 to 1.02 | 1.00 | 2.6 GB | 2.6 GB |
| Mediation, small fixed effects | 8 GB | 5 | 2.68 s | 2.64 s | 0.96 | 0.51 to 1.01 | 0.99 | 1.9 GB | 2.0 GB |
| Mediation, large fixed effects | 8 GB | 5 | 10.3 s | 10.4 s | 1.00 | 0.96 to 1.07 | 1.00 | 1.9 GB | 1.9 GB |
| Mediation, two-way, 5 periods per unit | 8 GB | 5 | 6.52 s | 6.53 s | 1.01 | 1.00 to 1.11 | 1.01 | 1.9 GB | 1.9 GB |
| Mediation, large fixed effects | 2 GB | 3 | 34.1 s | 32.7 s | 1.01 | 0.93 to 1.08 | 1.01 | 1.3 GB | 1.3 GB |
| OLS, large fixed effects | 2 GB | 3 | 44.5 s | 44.3 s | 1.00 | 0.56 to 1.00 | 1.00 | 1.3 GB | 1.3 GB |
| OLS, two-way, 5 periods per unit | 2 GB | 3 | 19.6 s | 19.3 s | 0.98 | 0.97 to 1.04 | 0.98 | 1.4 GB | 1.4 GB |
| 2SLS, large fixed effects | 2 GB | 3 | 49.3 s | 49.3 s | 1.01 | 1.00 to 1.20 | 1.00 | 1.3 GB | 1.4 GB |
| OLS, three-way, 8 periods per unit | 2 GB | 3 | 24.1 s | 24.6 s | 1.02 | 0.87 to 1.12 | 1.00 | 1.4 GB | 1.4 GB |

Coefficients and standard errors agree to a relative difference of at most 3e-11. The wide ranges come from single fits on a shared node: the median processor times differ by at most 2%.

### 100M rows

**In the cases below, no model is more than 2% slower in the median, and every fit finishes.**

| Model, 100M rows | Memory limit | Pairs | v0.9.0 | v0.9.1 | Ratio of times | Range over pairs | Ratio of processor times | Peak memory, v0.9.0 | Peak memory, v0.9.1 |
|---|---|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 4 GB | 4 | 34.5 s | 34.6 s | 1.00 | 1.00 to 1.01 | 1.00 | 1.2 GB | 1.1 GB |
| OLS without fixed effects, `HC1` | 2 GB | 4 | 35.5 s | 35.8 s | 1.01 | 0.98 to 1.04 | 0.99 | 0.8 GB | 0.8 GB |
| OLS, small fixed effects | 4 GB | 4 | 363 s | 364 s | 1.00 | 0.97 to 1.02 | 0.99 | 2.6 GB | 2.6 GB |
| OLS, small fixed effects | 2 GB | 2 | 821 s | 622 s | 0.81 | 0.63 to 0.99 | 0.96 | 1.4 GB | 1.4 GB |
| 2SLS, small fixed effects | 4 GB | 2 | 862 s | 748 s | 0.94 | 0.74 to 1.15 | 1.01 | 2.6 GB | 2.6 GB |
| 2SLS, small fixed effects | 2 GB | 2 | 677 s | 674 s | 1.00 | 0.98 to 1.02 | 0.99 | 1.4 GB | 1.4 GB |
| Mediation, small fixed effects | 4 GB | 2 | 308 s | 301 s | 0.97 | 0.95 to 1.00 | 1.02 | 2.6 GB | 2.6 GB |
| Mediation, small fixed effects | 2 GB | 4 | 358 s | 358 s | 0.99 | 0.97 to 1.03 | 0.97 | 1.4 GB | 1.4 GB |
| OLS, two-way, 5 periods per unit | 8 GB | 1 | 616 s | 505 s | 0.82 | one pair | 1.00 | 5.4 GB | 5.4 GB |
| 2SLS, two-way, 5 periods per unit | 8 GB | 1 | 607 s | 598 s | 0.98 | one pair | 0.98 | 5.4 GB | 5.4 GB |
| Mediation, two-way, 5 periods per unit | 8 GB | 1 | 268 s | 265 s | 0.99 | one pair | 0.98 | 5.3 GB | 5.3 GB |
| OLS, large fixed effects | 8 GB | 1 | 4,323 s | 4,283 s | 0.99 | one pair | 0.99 | 5.0 GB | 5.1 GB |
| 2SLS, large fixed effects | 8 GB | 1 | 4,461 s | 4,540 s | 1.02 | one pair | 1.02 | 5.1 GB | 5.0 GB |
| Mediation, large fixed effects | 8 GB | 1 | 3,074 s | 3,024 s | 0.98 | one pair | 0.98 | 5.0 GB | 5.0 GB |

Coefficients and standard errors agree to a relative difference of at most 4e-11.

Two cases were run again with four pairs, which the table shows: OLS with small fixed effects at 4 GB and mediation with small fixed effects at 2 GB. Their first two pairs had ratios of times of 1.20 and 1.35, and of processor times of 0.97 and 1.13. Both had run on one node, which other jobs joined while v0.9.1 was running. Large fixed effects at 2 GB are still running.

**Setup.** The published wheel of v0.9.0 against a wheel of `master` at `863a86b`, with [`compare_versions.py`](../../benchmarks/README.md#compare-two-versions-or-two-engines). Both versions alternate on the same node, which other jobs shared, with data and temporary files on its own disk. Four threads, DuckDB 2.0.1 as the engine with 60% of the job's memory, sciCORE, January 2027. Small fixed effects have 1,000 and 100 levels. Large ones have one level per 100 and per 500 rows. Errors are clustered by the first effect unless noted.

## v0.9.1: the in-memory engine against DuckDB

**With four threads, the in-memory engine is between 47% faster and 8% slower than DuckDB.** It needs 29 to 48% less memory and 49 to 85% less processor time.

| Model | Rows | DuckDB | In memory | Ratio of times | Range over pairs | Ratio of processor times | Peak memory, DuckDB | Peak memory, in memory |
|---|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 1,000,000 | 0.41 s | 0.28 s | 0.68 | 0.52 to 0.73 | 0.32 | 0.3 GB | 0.2 GB |
| OLS, small fixed effects | 1,000,000 | 0.58 s | 0.43 s | 0.75 | 0.59 to 0.76 | 0.25 | 0.4 GB | 0.3 GB |
| OLS without fixed effects, `HC1` | 10,000,000 | 1.98 s | 1.64 s | 0.83 | 0.78 to 0.87 | 0.30 | 1.1 GB | 0.8 GB |
| OLS, small fixed effects | 10,000,000 | 2.92 s | 2.97 s | 1.00 | 0.95 to 1.04 | 0.28 | 2.9 GB | 1.6 GB |
| OLS, large fixed effects | 10,000,000 | 15.9 s | 15.3 s | 0.97 | 0.95 to 0.98 | 0.51 | 2.7 GB | 1.7 GB |
| OLS, two-way, 5 periods per unit | 10,000,000 | 8.00 s | 4.28 s | 0.53 | 0.53 to 0.58 | 0.15 | 2.9 GB | 1.9 GB |
| OLS, three-way, 8 periods per unit | 10,000,000 | 10.2 s | 5.95 s | 0.59 | 0.57 to 0.64 | 0.18 | 3.5 GB | 2.1 GB |
| 2SLS, small fixed effects | 10,000,000 | 3.51 s | 3.61 s | 0.99 | 0.91 to 1.13 | 0.27 | 3.2 GB | 1.7 GB |
| 2SLS, large fixed effects | 10,000,000 | 15.3 s | 14.9 s | 0.97 | 0.95 to 1.02 | 0.48 | 3.0 GB | 1.9 GB |
| Mediation, small fixed effects | 10,000,000 | 3.13 s | 3.40 s | 1.08 | 1.04 to 1.11 | 0.40 | 2.0 GB | 1.0 GB |

**Setup.** As above, five pairs, 64 GB per job. Results with 16 threads are in the [section on v0.9.0](#v090-the-in-memory-engine-against-duckdb).

## v0.9.1 against `fixest` on data that fit in memory

**`omnireg` is faster than `fixest` in 17 of 19 cases and at most 28% slower in the other two.** 2SLS takes 26 to 58% less time. Peak memory is 22 to 70% lower.

Each fit starts from a Parquet file, and `omnireg` chooses the engine itself:

| Model | Rows | Engine chosen | `fixest` | `omnireg` | Ratio of times | Peak memory, `fixest` | Peak memory, `omnireg` |
|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 100,000 | memory | 0.04 s | 0.02 s | 0.50 | 0.3 GB | 0.1 GB |
| OLS without fixed effects, `HC1` | 1,000,000 | memory | 0.37 s | 0.24 s | 0.64 | 0.6 GB | 0.2 GB |
| OLS without fixed effects, `HC1` | 10,000,000 | DuckDB | 3.11 s | 1.93 s | 0.62 | 3.8 GB | 1.2 GB |
| Small fixed effects | 100,000 | memory | 0.05 s | 0.04 s | 0.81 | 0.3 GB | 0.1 GB |
| Small fixed effects | 1,000,000 | memory | 0.56 s | 0.26 s | 0.46 | 0.6 GB | 0.3 GB |
| Small fixed effects | 10,000,000 | DuckDB | 3.00 s | 3.84 s | 1.28 | 3.9 GB | 3.1 GB |
| 2SLS, small fixed effects | 100,000 | memory | 0.10 s | 0.04 s | 0.42 | 0.4 GB | 0.1 GB |
| 2SLS, small fixed effects | 1,000,000 | memory | 0.84 s | 0.39 s | 0.46 | 1.0 GB | 0.3 GB |
| 2SLS, small fixed effects | 10,000,000 | DuckDB | 6.38 s | 4.72 s | 0.74 | 7.5 GB | 3.2 GB |
| Large fixed effects | 100,000 | memory | 0.05 s | 0.05 s | 0.93 | 0.3 GB | 0.1 GB |
| Large fixed effects | 1,000,000 | memory | 0.95 s | 0.85 s | 0.90 | 0.6 GB | 0.3 GB |
| Large fixed effects | 10,000,000 | DuckDB | 19.0 s | 15.0 s | 0.79 | 4.1 GB | 3.0 GB |
| 2SLS, large fixed effects | 100,000 | memory | 0.13 s | 0.06 s | 0.42 | 0.4 GB | 0.1 GB |
| 2SLS, large fixed effects | 1,000,000 | memory | 1.60 s | 0.90 s | 0.56 | 1.0 GB | 0.4 GB |
| 2SLS, large fixed effects | 10,000,000 | DuckDB | 28.3 s | 14.2 s | 0.50 | 7.3 GB | 3.5 GB |
| Two-way, 5 periods per unit | 1,000,000 | memory | 0.98 s | 0.53 s | 0.54 | 0.7 GB | 0.3 GB |
| Two-way, 5 periods per unit | 10,000,000 | DuckDB | 9.18 s | 7.76 s | 0.84 | 4.1 GB | 3.1 GB |
| Workers and 2,000 firms, 300 movers | 1,000,000 | memory | 1.03 s | 0.82 s | 0.80 | 0.7 GB | 0.4 GB |
| Workers and 2,000 firms, 300 movers | 10,000,000 | DuckDB | 7.89 s | 8.27 s | 1.05 | 4.1 GB | 3.1 GB |

Coefficients agree to a relative difference of at most 1e-7, standard errors to 2.2e-6.

**Setup.** As for [v0.9.0](#v090-against-fixest-on-data-that-fit-in-memory), with the wheel above, January 2027. Differences below about 10% mean little.

## v0.9.1 against `fixest` and `pyfixest`

### Data that fit in memory

**With the DuckDB engine, `omnireg` needs the least memory in every case here. At 10M rows it is faster than `fixest` in 11 of 15 cases and faster than `pyfixest` in 13 of 15.** `pyfixest` is faster for OLS without fixed effects and for OLS with large balanced fixed effects.

| Model, 10M rows | Threads | `fixest` | `pyfixest` | `omnireg` | Peak memory, `fixest` | Peak memory, `pyfixest` | Peak memory, `omnireg` |
|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 1 | 6.10 s | 3.06 s | 4.29 s | 3.5 GB | 8.4 GB | 0.2 GB |
| OLS without fixed effects, errors clustered two ways | 4 | 4.99 s | 34.5 s | 4.01 s | 4.4 GB | 10.2 GB | 2.1 GB |
| OLS, large fixed effects | 4 | 17.5 s | 9.91 s | 14.0 s | 4.0 GB | 10.8 GB | 2.7 GB |
| OLS, large fixed effects, errors clustered two ways | 4 | 20.6 s | 38.6 s | 15.2 s | 4.3 GB | 11.4 GB | 2.8 GB |
| OLS, two-way, 5 periods per unit | 4 | 10.6 s | 17.0 s | 7.99 s | 3.5 GB | 7.3 GB | 2.8 GB |
| OLS, three-way, 8 periods per unit | 4 | 17.5 s | 15.7 s | 9.15 s | 3.6 GB | 8.0 GB | 3.4 GB |
| OLS, workers and firms, 3 movers | 4 | 10.2 s | 23.8 s | 9.21 s | 3.5 GB | 7.9 GB | 2.9 GB |
| OLS, workers and firms, 30 movers | 4 | 6.45 s | 25.0 s | 8.70 s | 3.5 GB | 8.0 GB | 2.8 GB |
| OLS, workers and firms, 300 movers | 4 | 9.00 s | 24.7 s | 11.1 s | 3.5 GB | 7.9 GB | 2.9 GB |
| OLS, panel with 15% of rows missing | 4 | 4.62 s | 6.58 s | 5.59 s | 3.4 GB | 6.2 GB | 2.7 GB |
| OLS, panel with 40% of rows missing | 4 | 5.13 s | 7.11 s | 6.47 s | 3.4 GB | 6.4 GB | 2.7 GB |
| 2SLS without fixed effects, `HC1` | 4 | 6.09 s | 4.64 s | 1.80 s | 5.5 GB | 13.4 GB | 1.1 GB |
| 2SLS, large fixed effects | 4 | 27.8 s | 18.6 s | 13.5 s | 7.3 GB | 17.1 GB | 3.0 GB |
| 2SLS, large fixed effects, errors clustered two ways | 4 | 32.4 s | 74.0 s | 15.7 s | 8.2 GB | 17.7 GB | 3.0 GB |
| 2SLS, two-way, 5 periods per unit | 4 | 17.3 s | 26.2 s | 8.70 s | 7.0 GB | 10.6 GB | 3.0 GB |

The suites also have smaller data. In the `standard-parquet` suite (28 cases, 100,000 to 10M rows, mostly one thread), `omnireg` is faster than `fixest` in 19 cases and faster than `pyfixest` in 13. At 100,000 rows it takes up to 3.1 times as long, because this suite always uses DuckDB. The automatic choice takes the in-memory engine there.

Coefficients agree to a relative difference of at most 1.3e-6, standard errors to 6.8e-6.

### 100M rows with many fixed effects

**`omnireg` finishes at every memory limit from 4 to 192 GB. `pyfixest` finishes only at 192 GB, and `fixest` at 32 GB in one of the two models.** With 192 GB, `fixest` is as fast on the panel and almost three times as fast on workers and firms.

| Model, 100M rows | Memory limit | `fixest` | `pyfixest` | `omnireg` | Peak memory, `omnireg` |
|---|---|---|---|---|---|
| Two-way, 5 periods per unit | 192 GB | 75.6 s | 212 s | 76.5 s | 22.6 GB |
| Two-way, 5 periods per unit | 32 GB | 72.6 s | fails | 76.9 s | 18.1 GB |
| Two-way, 5 periods per unit | 16 GB | fails | fails | 296 s | 9.5 GB |
| Two-way, 5 periods per unit | 8 GB | fails | fails | 443 s | 5.3 GB |
| Two-way, 5 periods per unit | 4 GB | fails | fails | 1,055 s | 2.9 GB |
| Workers and firms, 300 movers | 192 GB | 56.1 s | 528 s | 152 s | 22.9 GB |
| Workers and firms, 300 movers | 32 GB | fails | fails | 162 s | 18.5 GB |
| Workers and firms, 300 movers | 16 GB | fails | fails | 271 s | 9.6 GB |
| Workers and firms, 300 movers | 8 GB | fails | fails | 989 s | 5.3 GB |
| Workers and firms, 300 movers | 4 GB | fails | fails | 2,793 s | 3.0 GB |

**Setup.** Profiles `standard-parquet`, `v07-additions` and `demean` of the [benchmark suite](../../benchmarks/README.md), with the wheel above, `pyfixest` 0.70.1 and DuckDB 2.0.1, sciCORE, January 2027. Medians of three to five fits after a first fit that does not count. The rows with 5 or 8 periods per unit, workers and firms, or missing rows, and all models at 100M rows, have one fit each. Packages ran one after the other on the same node.

## v0.9.0: the Rust core against v0.8.0 at 10M rows

**With 8 GB per job, no model is slower than v0.8.0 in the median, and most take 6 to 43% less time.** Mediation with small fixed effects or 5 periods per unit takes the same time. With 2 GB, the first version was slower in one case and has been fixed, see [below](#solving-in-sql).

| Model, 10M rows | v0.8.0 | Rust core | Ratio of times | Range over pairs | Ratio of processor times | Peak memory, v0.8.0 | Peak memory, Rust core |
|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 2.65 s | 2.06 s | 0.79 | 0.52 to 0.82 | 0.89 | 1.2 GB | 0.9 GB |
| OLS without fixed effects, `HC3` | 2.84 s | 2.33 s | 0.82 | 0.80 to 1.14 | 0.91 | 1.2 GB | 1.1 GB |
| OLS, small fixed effects | 3.34 s | 3.10 s | 0.92 | 0.62 to 0.95 | 0.93 | 2.9 GB | 3.0 GB |
| OLS, large fixed effects | 22.1 s | 16.4 s | 0.74 | 0.73 to 0.76 | 0.81 | 3.0 GB | 2.7 GB |
| OLS, two-way, 5 periods per unit | 9.38 s | 8.36 s | 0.90 | 0.88 to 0.92 | 0.92 | 2.9 GB | 2.6 GB |
| OLS, three-way, 8 periods per unit | 13.6 s | 10.6 s | 0.79 | 0.77 to 0.79 | 0.89 | 3.4 GB | 3.2 GB |
| 2SLS, small fixed effects | 3.84 s | 3.63 s | 0.94 | 0.75 to 1.02 | 0.93 | 3.1 GB | 3.2 GB |
| 2SLS, large fixed effects | 24.6 s | 16.8 s | 0.70 | 0.66 to 0.83 | 0.81 | 2.9 GB | 3.0 GB |
| 2SLS, two-way, 5 periods per unit | 11.1 s | 10.2 s | 0.91 | 0.71 to 1.15 | 0.94 | 2.9 GB | 2.7 GB |
| Mediation, small fixed effects | 3.26 s | 3.17 s | 1.00 | 0.42 to 1.07 | 0.97 | 1.9 GB | 2.0 GB |
| Mediation, large fixed effects | 21.2 s | 12.2 s | 0.57 | 0.47 to 0.65 | 0.70 | 2.1 GB | 1.9 GB |
| Mediation, two-way, 5 periods per unit | 8.71 s | 8.31 s | 0.99 | 0.59 to 1.08 | 0.96 | 2.2 GB | 1.9 GB |

Coefficients and standard errors agree to a relative difference of at most 3e-11.

In the first five pairs, mediation with small fixed effects took 14% more time in the median, with 4% less processor time. The table shows a later repetition with 11 pairs on the same node.

### Solving in SQL

With 2 GB, large systems do not fit in memory and an iterative solver works in SQL. The first version of the Rust core (`bd2d8a0`) was slower there than v0.8.0 for mediation with large fixed effects. Each step joined the level effects as registered data, where v0.8.0 used a table. The fix ([PR #57](https://github.com/felixschulz385/omnireg/pull/57)) uses a table again:

| Model, 10M rows, 2 GB | Pairs | v0.8.0 | First version | With the fix | First version, ratio of times | Fix, ratio of times | Fix, ratio of processor times |
|---|---|---|---|---|---|---|---|
| Mediation, large fixed effects | 3 | 56.8 s | 67.1 s | 45.9 s | 1.18 | 0.81 | 0.84 |
| OLS, large fixed effects | 3 | 101.8 s | 89.4 s | 65.8 s | 0.89 | 0.65 | 0.74 |
| 2SLS, large fixed effects | 3 | 130.1 s | 97.5 s | 69.8 s | 0.77 | 0.57 | 0.69 |
| OLS, two-way, 5 periods per unit | 3 | 105.2 s | 31.3 s | 30.1 s | 0.30 | 0.29 | 0.38 |
| OLS, three-way, 8 periods per unit | 3 | 140.6 s | 32.1 s | 29.8 s | 0.25 | 0.22 | 0.30 |

v0.8.0 first tries up to eight rounds of alternating means, which do not help on panels with 5 periods per unit.

**Setup.** `master` at `bd2d8a0` against v0.8.0 (`3a01ea6`), five pairs unless noted, with [`compare_versions.py`](../../benchmarks/README.md#compare-two-versions-or-two-engines). Both versions alternate on the same node, which other jobs shared, with data and temporary files on its own disk. Four threads, DuckDB 2.0.1 as the engine with 60% of the job's memory, December 2026. Small fixed effects have 1,000 and 100 levels, large ones 100,000 and 20,000. Errors are clustered by the first effect unless noted.

## v0.9.0: the Rust core against v0.8.0 at 100M rows

**Every model tested at 2 GB finishes. Where both versions ran in pairs, the median time is between 61% lower and 3% higher than in v0.8.0.** This leaves out one 2SLS run on a crowded node with a larger gain. With large fixed effects at 2 GB, 2SLS and mediation take 11% and 7% less time (one pair each), see [below](#large-fixed-effects-at-2-gb). OLS has no paired run there.

| Model, 100M rows | Memory limit | Pairs | v0.8.0 | Rust core | Ratio of times | Range over pairs | Ratio of processor times | Peak memory, v0.8.0 | Peak memory, Rust core |
|---|---|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 4 GB | 4 | 34.4 s | 34.4 s | 1.03 | 0.40 to 1.23 | 0.90 | 1.3 GB | 1.2 GB |
| OLS without fixed effects, `HC1` | 2 GB | 4 | 38.6 s | 34.1 s | 0.88 | 0.85 to 0.89 | 0.89 | 0.9 GB | 0.9 GB |
| OLS, small fixed effects | 4 GB | 2 | 704 s | 564 s | 0.80 | 0.79 to 0.82 | 0.80 | 2.6 GB | 2.6 GB |
| OLS, small fixed effects | 2 GB | 2 | 665 s | 548 s | 0.82 | 0.80 to 0.84 | 0.83 | 1.5 GB | 1.4 GB |
| 2SLS, small fixed effects | 4 GB | 2 | 798 s | 698 s | 0.88 | 0.81 to 0.95 | 0.79 | 2.6 GB | 2.6 GB |
| 2SLS, small fixed effects | 2 GB | 2 | 4,116 s | 3,008 s | 0.83 | 0.56 to 1.10 | 0.80 | 1.5 GB | 1.5 GB |
| Mediation, small fixed effects | 4 GB | 2 | 427 s | 290 s | 0.71 | 0.55 to 0.87 | 0.85 | 2.6 GB | 2.6 GB |
| Mediation, small fixed effects | 2 GB | 2 | 2,638 s | 2,102 s | 0.83 | 0.69 to 0.97 | 0.88 | 1.4 GB | 1.4 GB |
| OLS, two-way, 5 periods per unit | 8 GB | 1 | 1,267 s | 500 s | 0.39 | one pair | 0.52 | 5.5 GB | 5.4 GB |
| 2SLS, two-way, 5 periods per unit (before the fix) | 8 GB | 1 | 4,967 s | 1,216 s | 0.24 | one pair | 0.49 | 5.5 GB | 5.4 GB |
| Mediation, two-way, 5 periods per unit | 8 GB | 1 | 727 s | 291 s | 0.40 | one pair | 0.52 | 5.4 GB | 5.3 GB |
| OLS, large fixed effects (1M and 200,000 levels) | 8 GB | 1 | 6,477 s | 5,078 s | 0.78 | one pair | 0.97 | 5.1 GB | 5.0 GB |
| 2SLS, large fixed effects | 8 GB | 1 | 7,285 s | 5,424 s | 0.74 | one pair | 0.90 | 5.1 GB | 5.1 GB |
| Mediation, large fixed effects | 8 GB | 1 | 4,552 s | 3,564 s | 0.78 | one pair | 0.97 | 5.0 GB | 5.0 GB |

Coefficients and standard errors agree to a relative difference of at most 3e-11.

Elapsed times are rough. 2SLS and mediation with small fixed effects at 2 GB, and 2SLS with 5 periods per unit, ran on a node crowded with other jobs. With v0.8.0, the first pair of 2SLS at 2 GB took twice as long as the second. Processor time is the steadier measure there.

### Large fixed effects at 2 GB

2SLS and mediation ran as one pair each, v0.8.0 first and then the Rust core on the same node:

| Model, 100M rows, 2 GB | v0.8.0 | Rust core | Ratio of times | Ratio of processor times | Peak memory, v0.8.0 | Peak memory, Rust core |
|---|---|---|---|---|---|---|
| 2SLS | 21,079 s | 18,738 s | 0.89 | 0.92 | 1.7 GB | 1.6 GB |
| Mediation | 16,312 s | 15,204 s | 0.93 | 0.92 | 1.6 GB | 1.5 GB |

Coefficients and standard errors agree to a relative difference of at most 3e-12.

OLS has no pair. The Rust core took 29,539 s and 1.6 GB. An earlier run of v0.8.0 on a crowded node took 41,689 s, with 8% more processor time.

In earlier unpaired runs, the Rust core took 30,741 s for 2SLS and 26,920 s for mediation. That was 9 to 20% longer than v0.8.0 on other nodes. All three Rust fits ran at the same time on one node then.

Before the fix, OLS did not finish in the time left after the v0.8.0 run in the same 16-hour job. Panels with 5 periods per unit were not run at 2 GB with 100M rows; the lowest limit tested there was 4 GB, before the fix, and OLS finished.

**Setup.** As for 10M rows, on nodes shared with other jobs. Models with large fixed effects or 5 periods per unit use the code of PR #57 (`6ddb223`), except 2SLS with 5 periods per unit. The other rows use `bd2d8a0`. That fix does not affect them, because they do not use the solver in SQL.

## v0.9.0: the in-memory engine against DuckDB

**With four threads, the in-memory engine is at most 4% slower than DuckDB and up to 47% faster. With 16 threads, DuckDB is faster at 10M rows in four of the six models tested.** The in-memory engine needs 30 to 47% less memory and much less processor time.

| Model | Rows | DuckDB, 4 threads | In memory, 4 threads | Ratio, 4 threads | Ratio, 16 threads | Peak memory, DuckDB | Peak memory, in memory |
|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 1,000,000 | 0.44 s | 0.25 s | 0.57 | 0.51 | 0.3 GB | 0.2 GB |
| OLS, small fixed effects | 1,000,000 | 0.60 s | 0.39 s | 0.62 | 0.58 | 0.4 GB | 0.3 GB |
| OLS without fixed effects, `HC1` | 10,000,000 | 2.06 s | 1.71 s | 0.83 | 0.88 | 1.1 GB | 0.8 GB |
| OLS, small fixed effects | 10,000,000 | 3.02 s | 3.05 s | 1.00 | 1.33 | 2.9 GB | 1.6 GB |
| OLS, large fixed effects | 10,000,000 | 16.2 s | 15.7 s | 0.97 | 1.14 | 2.7 GB | 1.7 GB |
| OLS, two-way, 5 periods per unit | 10,000,000 | 8.53 s | 4.51 s | 0.53 | 0.91 | 2.8 GB | 1.9 GB |
| OLS, three-way, 8 periods per unit | 10,000,000 | 9.96 s | 5.64 s | 0.60 |  | 3.5 GB | 2.1 GB |
| 2SLS, small fixed effects | 10,000,000 | 3.62 s | 3.67 s | 1.00 | 1.46 | 3.2 GB | 1.7 GB |
| 2SLS, large fixed effects | 10,000,000 | 15.9 s | 15.5 s | 0.97 |  | 3.0 GB | 1.9 GB |
| Mediation, small fixed effects | 10,000,000 | 3.13 s | 3.26 s | 1.04 | 1.20 | 1.9 GB | 1.0 GB |

The automatic choice sends fixed-effects models to memory while they need less than 2 GiB by its estimate, which is just below 10M rows in these models. That limit still makes sense, because the better engine above it depends on the number of threads. Models without fixed effects went to DuckDB from 50,000 rows on in these versions. For them, the in-memory engine was faster at 1M and 10M rows with either number of threads, so PR #57 raises the limit to 10 million rows.

**Setup.** Code and data as above, five pairs, 64 GB per job. Peak memory is from the runs with four threads.

## v0.9.0 against `fixest` on data that fit in memory

**`omnireg` is faster than `fixest` in 14 of 19 cases and at most 23% slower in the others.** 2SLS takes 33 to 59% less time at every size. Peak memory is 22 to 71% lower.

Each fit starts from a Parquet file, and `omnireg` chooses the engine itself:

| Model | Rows | Engine chosen | `fixest` | `omnireg` | Ratio of times | Peak memory, `fixest` | Peak memory, `omnireg` |
|---|---|---|---|---|---|---|---|
| OLS without fixed effects, `HC1` | 100,000 | memory | 0.05 s | 0.04 s | 0.86 | 0.3 GB | 0.2 GB |
| OLS without fixed effects, `HC1` | 1,000,000 | memory | 0.32 s | 0.24 s | 0.75 | 0.6 GB | 0.3 GB |
| OLS without fixed effects, `HC1` | 10,000,000 | DuckDB | 2.36 s | 1.73 s | 0.73 | 4.1 GB | 1.4 GB |
| Small fixed effects | 100,000 | memory | 0.06 s | 0.06 s | 1.06 | 0.3 GB | 0.1 GB |
| Small fixed effects | 1,000,000 | memory | 0.39 s | 0.42 s | 1.07 | 0.6 GB | 0.3 GB |
| Small fixed effects | 10,000,000 | DuckDB | 2.84 s | 3.48 s | 1.23 | 4.0 GB | 3.1 GB |
| 2SLS, small fixed effects | 100,000 | memory | 0.11 s | 0.04 s | 0.41 | 0.4 GB | 0.1 GB |
| 2SLS, small fixed effects | 1,000,000 | memory | 0.88 s | 0.47 s | 0.54 | 1.0 GB | 0.3 GB |
| 2SLS, small fixed effects | 10,000,000 | DuckDB | 6.69 s | 4.50 s | 0.67 | 7.3 GB | 3.1 GB |
| Large fixed effects | 100,000 | memory | 0.07 s | 0.08 s | 1.12 | 0.3 GB | 0.1 GB |
| Large fixed effects | 1,000,000 | memory | 1.00 s | 0.92 s | 0.92 | 0.7 GB | 0.3 GB |
| Large fixed effects | 10,000,000 | DuckDB | 19.0 s | 15.1 s | 0.79 | 4.1 GB | 2.9 GB |
| 2SLS, large fixed effects | 100,000 | memory | 0.12 s | 0.08 s | 0.63 | 0.4 GB | 0.1 GB |
| 2SLS, large fixed effects | 1,000,000 | memory | 1.75 s | 0.96 s | 0.55 | 1.0 GB | 0.4 GB |
| 2SLS, large fixed effects | 10,000,000 | DuckDB | 33.0 s | 16.4 s | 0.50 | 7.4 GB | 3.5 GB |
| Two-way, 5 periods per unit | 1,000,000 | memory | 0.93 s | 0.47 s | 0.50 | 0.7 GB | 0.3 GB |
| Two-way, 5 periods per unit | 10,000,000 | DuckDB | 10.2 s | 8.95 s | 0.88 | 4.1 GB | 3.0 GB |
| Workers and 2,000 firms, 300 movers | 1,000,000 | memory | 0.99 s | 0.78 s | 0.78 | 0.7 GB | 0.4 GB |
| Workers and 2,000 firms, 300 movers | 10,000,000 | DuckDB | 8.14 s | 8.96 s | 1.10 | 4.1 GB | 3.0 GB |

Coefficients agree to a relative difference of at most 1e-7, standard errors to 2.2e-6.

Reading the file is part of the time. A `fixest` user whose data are already loaded saves that time on each fit.

**Setup.** Code of `master` at `bd2d8a0`, for OLS without fixed effects at `5c01499` with the higher limit for fits in memory, `fixest` 0.14.2, DuckDB 2.0.1, four threads, sciCORE, December 2026. Median of five fits after one untimed first fit. Both packages ran one after the other on the same node, which other jobs shared, so differences below about 10% mean little. Each model has five covariates and a treatment. Small fixed effects have 1,000 and 100 levels, large ones one level per 100 and per 500 rows. Errors are clustered by the first effect unless noted. To repeat it, use the profile `fixest` of the [benchmark suite](../../benchmarks/README.md).

## v0.8.0: 2SLS and mediation at 100M rows

**Every fit finishes, down to 2 GB, in less time than v0.7.0 and with about the same memory or less.** Time of v0.8.0 (`aa01708`) relative to v0.7.0 (`7c0709e`):

| Model, 100M rows | Memory limit | Pairs | v0.7.0 | v0.8.0 | Ratio of times | Ratio of processor times | Peak memory, v0.7.0 | Peak memory, v0.8.0 |
|---|---|---|---|---|---|---|---|---|
| 2SLS, small fixed effects (1,000 and 100 levels) | 4 GB | 2 | 1,121 s | 570 s | 0.51 | 0.61 | 3.1 GB | 2.6 GB |
| 2SLS, small fixed effects | 2 GB | 2 | 1,905 s | 1,296 s | 0.70 | 0.78 | 1.8 GB | 1.5 GB |
| Mediation, small fixed effects | 4 GB | 2 | 1,320 s | 693 s | 0.53 | 0.61 | 3.1 GB | 2.6 GB |
| Mediation, small fixed effects | 2 GB | 2 | 1,433 s | 944 s | 0.68 | 0.68 | 1.7 GB | 1.4 GB |
| 2SLS, two-way, 5 periods per unit | 8 GB | 1 | 1,603 s | 1,430 s | 0.89 | 0.92 | 5.5 GB | 5.5 GB |
| Mediation, two-way, 5 periods per unit | 8 GB | 1 | 890 s | 703 s | 0.79 | 0.83 | 5.4 GB | 5.4 GB |
| 2SLS, large fixed effects (1M and 200,000 levels) | 8 GB | 1 | 8,758 s | 7,279 s | 0.83 | 0.99 | 5.2 GB | 5.1 GB |
| Mediation, large fixed effects | 8 GB | 1 | 5,157 s | 4,191 s | 0.81 | 0.99 | 5.0 GB | 5.1 GB |
| 2SLS, large fixed effects | 2 GB | 1 | 30,112 s | 25,564 s | 0.85 | 0.97 | 1.7 GB | 1.7 GB |
| Mediation, large fixed effects | 2 GB | 1 | 27,402 s | 24,371 s | 0.89 | 0.99 | 1.6 GB | 1.6 GB |

Coefficients and standard errors agree to a relative difference of at most 6e-11.

Elapsed times are rough: there are one or two pairs per case, and the jobs shared nodes with each other. Repeated on another node, the two v0.8.0 fits at 2 GB with large fixed effects took 28,170 s (2SLS) and 22,467 s (mediation).

HC3 without fixed effects takes 2.6 s instead of 3.4 s at 10M rows (three pairs, 64 GB).

**Setup.** 2SLS has five covariates, one endogenous variable and one instrument. Mediation has one exposure and two mediators. Errors are clustered by the first effect. Four threads, DuckDB as the engine with 60% of the job's memory, data and temporary files on the node's own disk, December 2026.

## v0.8.0: solving without trial rounds at 10M rows

**Fits that need the solver take 34 to 57% less time when they skip the rounds of alternating means before a solve in memory.** Easy panels, which converged in those rounds, take 6 to 35% less, except one: a panel of 10,526 x 1,000 levels with 5% of cells missing takes 44% more on DuckDB (2.0 s).

Time without the rounds (`2ffda60`) relative to the version with them (`2bf1a36`), median of three pairs:

| Panel, 10M rows | Backend | With rounds | Without | Ratio of times | Range over pairs | Peak memory, with | Peak memory, without |
|---|---|---|---|---|---|---|---|
| Two-way, 5 periods per unit | DuckDB | 17.3 s | 8.7 s | 0.50 | 0.49 to 0.54 | 3.8 GB | 3.1 GB |
| Three-way, 8 periods per unit | DuckDB | 23.1 s | 12.3 s | 0.53 | 0.47 to 0.55 | 4.5 GB | 3.8 GB |
| Workers and firms, 3 movers | DuckDB | 23.6 s | 12.9 s | 0.55 | 0.54 to 0.55 | 3.7 GB | 3.1 GB |
| Workers and firms, 300 movers | DuckDB | 23.1 s | 12.6 s | 0.54 | 0.53 to 0.55 | 3.7 GB | 3.1 GB |
| Two-way, 5 periods per unit | NumPy | 18.9 s | 10.1 s | 0.54 | 0.53 to 0.54 | 3.5 GB | 3.5 GB |
| Three-way, 8 periods per unit | NumPy | 29.4 s | 17.4 s | 0.59 | 0.59 to 0.59 | 3.6 GB | 3.6 GB |
| Workers and firms, 3 movers | NumPy | 20.8 s | 13.8 s | 0.66 | 0.64 to 0.69 | 3.5 GB | 3.6 GB |
| Workers and firms, 300 movers | NumPy | 20.4 s | 13.5 s | 0.66 | 0.65 to 0.67 | 3.5 GB | 3.5 GB |
| 2SLS, two-way, 5 periods per unit | DuckDB | 20.5 s | 10.4 s | 0.51 | 0.51 to 0.51 | 5.2 GB | 4.2 GB |
| 2SLS, two-way, 5 periods per unit | NumPy | 18.2 s | 8.8 s | 0.48 | 0.47 to 0.52 | 4.5 GB | 4.5 GB |
| 15% of cells missing | DuckDB | 6.5 s | 6.1 s | 0.94 | 0.91 to 0.98 | 3.9 GB | 3.0 GB |
| 40% of cells missing | DuckDB | 8.1 s | 6.8 s | 0.86 | 0.75 to 0.88 | 3.9 GB | 3.0 GB |
| 10,526 x 1,000 levels, 5% missing | DuckDB | 4.9 s | 6.9 s | 1.44 | 1.43 to 1.44 | 4.1 GB | 3.0 GB |
| 15% of cells missing | NumPy | 10.3 s | 7.0 s | 0.68 | 0.65 to 0.71 | 2.7 GB | 3.4 GB |
| 10,526 x 1,000 levels, 5% missing | NumPy | 8.9 s | 7.8 s | 0.88 | 0.87 to 0.99 | 2.7 GB | 3.5 GB |
| 2SLS, 15% of cells missing | DuckDB | 7.7 s | 7.1 s | 0.92 | 0.91 to 0.93 | 5.2 GB | 4.1 GB |
| 2SLS, 15% of cells missing | NumPy | 11.7 s | 7.6 s | 0.65 | 0.64 to 0.69 | 3.6 GB | 4.3 GB |

With 4 GB per job, on DuckDB:

| Panel, 10M rows | With rounds | Without | Ratio of times | Range over pairs |
|---|---|---|---|---|
| Two-way, 5 periods per unit | 25.6 s | 11.3 s | 0.43 | 0.33 to 0.46 |
| Workers and firms, 3 movers | 31.2 s | 15.9 s | 0.51 | 0.49 to 0.53 |
| 15% of cells missing | 9.1 s | 7.6 s | 0.83 | 0.75 to 0.86 |
| Three-way, 8 periods per unit | 35.8 s | 36.2 s | 0.98 | 0.97 to 1.16 |

The three-way panel does not fit in memory there. It is solved in SQL and keeps the rounds, so nothing changes. Peak memory is 2.3 to 2.5 GB in all four cases, with and without the rounds.

NumPy needs up to 0.8 GB more on easy panels, because they now reach the solver. Coefficients and standard errors agree to a relative difference of at most 1.2e-12.

**Setup.** As for the comparison with v0.7.0 below.

## v0.8.0: the faster solver at 10M rows

**No case is more than 2% slower than v0.7.0, and OLS fits that need the solver take 11 to 16% less time on DuckDB and 7 to 37% less on NumPy.** The comparison is with v0.7.0 (`7c0709e`), so it covers all changes to the core since then. The gain from the solver alone was not measured.

Time of the new code (`e0ed7fa`) relative to v0.7.0, median of three pairs:

| Panel, 10M rows | Backend | v0.7.0 | New code | Ratio of times | Range over pairs | Peak memory, v0.7.0 | Peak memory, new code |
|---|---|---|---|---|---|---|---|
| Three-way, 8 periods per unit | DuckDB | 27.7 s | 25.1 s | 0.84 | 0.83 to 0.92 | 4.2 GB | 4.4 GB |
| Two-way, 5 periods per unit | DuckDB | 21.3 s | 18.4 s | 0.89 | 0.82 to 0.89 | 3.6 GB | 3.8 GB |
| Workers and 20,000 firms, 3 movers | DuckDB | 24.6 s | 20.9 s | 0.85 | 0.83 to 0.85 | 3.8 GB | 3.9 GB |
| Workers and firms, 30 movers | DuckDB | 24.0 s | 20.7 s | 0.86 | 0.86 to 0.87 | 3.9 GB | 3.8 GB |
| Workers and firms, 300 movers | DuckDB | 23.9 s | 20.5 s | 0.86 | 0.86 to 0.86 | 3.6 GB | 3.7 GB |
| Three-way, 8 periods per unit | NumPy | 55.4 s | 34.3 s | 0.63 | 0.59 to 0.66 | 5.0 GB | 3.7 GB |
| Two-way, 5 periods per unit | NumPy | 21.2 s | 20.0 s | 0.93 | 0.84 to 0.95 | 5.4 GB | 3.6 GB |
| Workers and firms, 3 movers | NumPy | 32.1 s | 20.9 s | 0.65 | 0.64 to 0.65 | 5.0 GB | 3.5 GB |
| Workers and firms, 30 movers | NumPy | 31.6 s | 20.9 s | 0.67 | 0.66 to 0.67 | 4.9 GB | 3.5 GB |
| Workers and firms, 300 movers | NumPy | 30.2 s | 20.8 s | 0.69 | 0.69 to 0.76 | 5.0 GB | 3.5 GB |
| 2SLS, two-way, 5 periods per unit | DuckDB | 22.1 s | 21.0 s | 0.96 | 0.94 to 0.97 | 5.1 GB | 5.1 GB |
| 2SLS, two-way, 5 periods per unit | NumPy | 23.5 s | 20.7 s | 0.86 | 0.81 to 0.88 | 6.9 GB | 4.4 GB |

These panels converge in the first rounds of alternating means and do not reach the solver:

| Panel, 10M rows | Backend | v0.7.0 | New code | Ratio of times | Range over pairs | Peak memory, v0.7.0 | Peak memory, new code |
|---|---|---|---|---|---|---|---|
| 15% of cells missing | DuckDB | 8.2 s | 6.5 s | 0.79 | 0.72 to 0.81 | 4.2 GB | 3.8 GB |
| 40% of cells missing | DuckDB | 10.1 s | 8.3 s | 0.82 | 0.80 to 0.84 | 3.8 GB | 3.9 GB |
| 15% of cells missing | NumPy | 12.0 s | 11.1 s | 0.99 | 0.90 to 0.99 | 2.9 GB | 2.7 GB |
| 40% of cells missing | NumPy | 13.5 s | 12.9 s | 0.95 | 0.89 to 1.03 | 3.0 GB | 2.7 GB |
| 2SLS, 15% of cells missing | DuckDB | 7.8 s | 7.9 s | 1.01 | 1.01 to 1.02 | 5.1 GB | 5.0 GB |
| 2SLS, 15% of cells missing | NumPy | 11.4 s | 11.7 s | 1.02 | 1.01 to 1.03 | 3.8 GB | 3.6 GB |

Coefficients and standard errors of the two versions agree to a relative difference of at most 1.1e-12.

**Setup.** The 10M-row panels of the `demean` profile, five covariates and a treatment, errors clustered by the first effect, four threads, 64 GB per job, DuckDB limited to 60% of that, DuckDB 2.0.1, December 2026. Both versions alternate on the same node, with data and temporary files on its own disk. The backend in the table is both `fitter` and `demean_backend`, except for 2SLS, where it is `demean_backend` and `fitter="duckdb"`. For OLS, the new core runs the whole fit on one engine: `fitter="duckdb"` with `demean_backend="numpy"` uses DuckDB throughout, while v0.7.0 absorbed with NumPy.

## v0.8.0: the faster solver at 100M rows

**Every fit finishes, down to 4 GB, with about the same peak memory as v0.7.0 and 8 to 15% less processor time.** One pair per case, so the times are rough:

| Panel, 100M rows | Memory limit | Solver | v0.7.0 | New code | Processor time, ratio | Peak memory, v0.7.0 | Peak memory, new code |
|---|---|---|---|---|---|---|---|
| Two-way, 5 periods per unit | 8 GB | iterative, in SQL | 3,191 s | 2,373 s | 0.90 | 5.5 GB | 5.4 GB |
| Two-way, 5 periods per unit | 4 GB | iterative, in SQL | 4,249 s | 2,826 s | 0.92 | 2.9 GB | 3.2 GB |
| Workers and firms, 300 movers | 32 GB | iterative, in memory | 1,318 s | 1,290 s | 0.85 | 19.0 GB | 19.0 GB |
| Workers and firms, 300 movers | 8 GB | iterative, in SQL | 5,252 s | 2,850 s | 0.92 | 5.4 GB | 5.3 GB |

Do not read the elapsed times as a speed-up. The jobs shared one node, v0.7.0 always ran first, and the new code ran later, when some of the other jobs had ended. Coefficients and standard errors agree to a relative difference below 1e-12.

**Setup.** As for the 10M-row runs above, with 20M units, DuckDB as the backend and the memory limit in the table.

## v0.8.0: the new core against v0.7.0

**The new core passes the [stop rule](roadmap.md#v080-exchangeable-engines)** when temporary files are on the node's own disk: at most 4% more time in the median on 100M rows (the rule allows 10%), and every fit runs in 2 GB. On the shared network disk, large fixed effects at 8 GB and below were 13 to 37% slower. The cause of that gap is not established; see [below](#large-fixed-effects-on-the-shared-disk).

Time of the new core (`a44a6ee`) relative to v0.7.0 (`7c0709e`), median of four pairs (three for large fixed effects at 16 GB):

| Model | Memory limit | v0.7.0 | New core | Ratio of times | Range over pairs | Peak memory, new core |
|---|---|---|---|---|---|---|
| Pooled OLS, `HC1` | 4 GB | 47.0 s | 34.0 s | 0.73 | 0.71 to 0.74 | 1.3 GB |
| Pooled OLS, `HC1` | 2 GB | 46.7 s | 33.9 s | 0.73 | 0.72 to 0.74 | 0.8 GB |
| Small fixed effects (1,000 and 100 levels), `CRV1` | 4 GB | 589.6 s | 563.7 s | 0.95 | 0.95 to 1.04 | 3.1 GB |
| Small fixed effects, `CRV1` | 2 GB | 609.5 s | 611.2 s | 0.98 | 0.95 to 1.04 | 1.4 GB |
| Large fixed effects, `CRV1` | 16 GB | 4,514 s | 4,368 s | 0.98 | 0.97 to 0.98 | 9.9 GB |
| Large fixed effects, `CRV1` | 8 GB | 5,499 s | 5,511 s | 1.00 | 0.98 to 1.03 | 5.0 GB |
| Large fixed effects, `CRV1` | 4 GB | 6,404 s | 6,774 s | 1.04 | 0.98 to 1.19 | 2.7 GB |
| Large fixed effects, `CRV1` | 2 GB | 6,862 s | 6,825 s | 1.00 | 0.97 to 1.04 | 1.4 GB |

Coefficients and standard errors of the two versions agree to a relative difference below 1e-12 in every fit.

**Setup.** 100M rows, five covariates, four threads, DuckDB 2.0.1, December 2026, the datasets of `ooc-v07`. Both versions alternate on the same node within one Slurm job, because the single `ooc-v07` fits ran on different nodes and vary by more than 10%. Data and temporary files of the runs in the table were on the node's own disk. The ratio is the median of the ratios within pairs, so it can differ from the ratio of the two median times.

**Small models at higher limits, on the shared disk.** These runs share a network disk with other jobs, and elapsed time varies too much between pairs to judge a 10% rule. Processor time is steadier but does not show time spent waiting for the disk:

| Model | Memory limit | Pairs | Processor time, ratio | Elapsed time, ratio | Range of elapsed time |
|---|---|---|---|---|---|
| Pooled OLS | 192 GB | 6 | 0.75 | 0.80 | 0.77 to 0.86 |
| Pooled OLS | 32 GB | 6 | 0.72 | 0.59 | 0.18 to 0.93 |
| Pooled OLS | 16 GB | 6 | 0.75 | 0.86 | 0.68 to 2.48 |
| Pooled OLS | 8 GB | 6 | 0.73 | 0.59 | 0.32 to 1.08 |
| Small fixed effects | 192 GB | 4 | 0.91 | 0.67 | 0.54 to 0.85 |
| Small fixed effects | 32 GB | 4 | 0.91 | 0.96 | 0.62 to 1.42 |
| Small fixed effects | 16 GB | 4 | 0.91 | 0.87 | 0.73 to 1.00 |
| Small fixed effects | 8 GB | 4 | 0.98 | 1.02 | 0.76 to 1.33 |

2SLS at 192 GB, whose code did not change, shows a median ratio of 1.14 in elapsed time and 1.01 in processor time on the same disk. On the node's own disk, the new core uses 5 to 6% more processor time for small fixed effects at 4 and 2 GB.

### Large fixed effects on the shared disk

| Memory limit | Pairs | Processor time, ratio | Elapsed time, ratio | Range of elapsed time |
|---|---|---|---|---|
| 192 GB | 2 | 1.00 | 1.00 | 1.00 to 1.00 |
| 32 GB | 2 | 1.00 | 0.86 | 0.71 to 1.01 |
| 16 GB | 2 | 0.99 | 1.05 | 1.00 to 1.10 |
| 8 GB | 1 | 0.99 | 1.37 | |
| 4 GB | 2 | 0.98 | 1.17 | 1.13 to 1.22 |
| 2 GB | 2 | 1.02 | 1.25 | 1.18 to 1.32 |

The second pair at 8 GB reached the job's time limit and is left out.

All five pairs at 8 GB and below are slower, with the same processor time. To see whether the new core uses the disk more, one further pair per limit counted the bytes each process read and wrote, on the node's own disk:

| Memory limit | v0.7.0, read and written | New core, read and written | Ratio |
|---|---|---|---|
| 8 GB | 373 GB | 385 GB | 1.03 |
| 4 GB | 522 GB | 561 GB | 1.08 |
| 2 GB | 787 GB | 824 GB | 1.05 |

The new core moves 3 to 8% more data, mostly in writes (6 to 10% more). That is too little to explain 13 to 37% more time by volume alone. Varying load on the shared disk is a likely reason, since unchanged 2SLS code differed by up to 39% between paired runs there, but five slower pairs out of five leave room for a real effect. Temporary files belong on a local disk when memory is tight: at 2 GB, both versions also ran faster there.

## v0.7.0 against `fixest` and `pyfixest`

![duckreg v0.7.0 benchmarks](../img/benchmark-speed.svg)

Reproducible sciCORE HPC benchmarks comparing `duckreg` v0.7 against R `fixest` and `pyfixest` (reusing identical v0.6.0 baseline records on the same node pool and Parquet datasets; all validated fits match reference coefficients within `< 1.8e-6` and SEs within `< 8.1e-6`):

- **Out-of-core 100M-row Parquet (`ooc-v07`, 2–192 GB SLURM caps):** `duckreg` completes **30/30** workloads down to a **2 GB cap** (peak RSS `0.71–1.41 GiB`), finishing 100M pooled `HC1` in `23.5 s` / `0.71 GiB` at `2 GB` (`22.8 s` / `1.29 GiB` at `192 GB` vs `26.0 s` / `26.1 GiB` `fixest` and `19.6 s` / `51.9 GiB` `pyfixest` — **`40×` less RAM**), 100M low-FE 2-FE in `350 s` at `2 GB` (`58.2 s` at `192 GB`), and 100M low-FE 2SLS in `366 s` at `2 GB` (`48.9 s` / `38.8 GiB` at `192 GB`, faster than both `fixest` at `61.9 s` and `pyfixest` at `126.8 s`). `fixest` OOMs on `22/30` (every cap `≤ 16 GB`, plus `32 GB` IV) and `pyfixest` fails on `25/30` (every cap `≤ 32 GB`).
- **Hard 10M-row fixed-effect graphs (`demean-v07`, validated `duckdb` backend):** On staggered panels (`W=5`), `duckreg` solves via exact two-way Cholesky in `22.9 s` (`7.7×` faster than `pyfixest` at `175.5 s`, `55×` faster than old MAP `1258 s`; `20.2 s` on `numpy` backend). On worker–firm mobility graphs (`m=3, 30, 300`), `duckreg` succeeds on `6/6` (`29.4–31.9 s` at 10M) while `pyfixest` raises on `5/6`. On 3-way staggered FE, `duckreg` finishes in `33.5 s` / `4.40 GiB` (`2.6×` faster than `pyfixest` at `85.6 s` / `7.93 GiB`).
- **In-memory Parquet (`std-parquet-v07`, 28 scenarios, 504/504 valid):** `duckreg` uses `1.4×–25×` less peak RAM than `pyfixest` across all 28 scenarios (`2.4×–25×` at 10M rows; 10M pooled OLS drops to `0.34 GiB` vs `8.42 GiB` `pyfixest` and `3.53 GiB` `fixest`) and beats R `fixest` on 10M pooled OLS (`6.08 s` vs `6.52 s`) and wide `K=20` regressions (`3.21–6.80 s` vs `4.16–13.46 s`; also faster than `pyfixest` on `K=20` 2SLS at `6.80 s` vs `8.32 s`). Virtual-view Parquet scans trade a slight single-thread pooled/192 GB high-FE wall-time uptick for large RAM savings, and C++/Numba in-memory `fixest`/`pyfixest` remain faster when unconstrained RAM holds high-cardinality continuous FE panels.
- **Two-way `CRV1`, no-FE 2SLS, and `fitter="auto"` routing (`v07-additions`, 33 scenarios, 332/332 valid):** On 10M-row Parquet no-FE 2SLS (4 threads), `duckreg` beats both `fixest` (`2.1×–2.8×` faster) and `pyfixest` (`2.0×–13.3×` faster, `5.8×–10×` less RAM) across every VCOV (`iid`: `1.60 s`, `HC1`: `2.65 s`, `CRV1`: `2.33 s`, `CRV1_2way`: `5.55 s` vs `11.75 s` `fixest` / `73.56 s` `pyfixest`). On 10M two-way `CRV1`, `duckreg` finishes pooled OLS in `4.02 s` (`1.25×` faster than `fixest`, `9.2×` faster than `pyfixest` at `36.9 s`) and 2-FE 2SLS in `50.2 s` (`1.5×` faster and `3.5×` less RAM than `pyfixest`). On 1M in-memory pandas inputs, default `fitter="auto"` beats explicit `fitter="numpy"` on every model (`0.29–1.25 s` vs `0.33–1.55 s`) and beats `pyfixest` on both 1M IV tracks.

See [`benchmarks/README.md`](../../benchmarks/README.md) for reproduction instructions and the [upstream note](archive/upstream-pitch-v0.6.md) for the upstream `v0.4.1` comparison.
