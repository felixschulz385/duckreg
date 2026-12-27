# Benchmark results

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
