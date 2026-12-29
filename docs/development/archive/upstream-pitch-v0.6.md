# `duckreg` Fork (`v0.6.0`) — Technical Summary & Collaboration Note for `py-econometrics`

*Prepared for Apoorva Lal, Alexander Fischer, and Grant McDermott · Baseline: merge-base `dfed06e` (2025-08-28), compared against `py-econometrics/duckreg` `v0.4.1` (`19f8ef6`, 2026-12-02).*

## 1. Context & Architectural Split

Since `dfed06e`, the two trees pursued complementary goals:

- **Upstream `py-econometrics/duckreg` (`v0.4.1`)** prioritized multi-warehouse portability via Ibis (`DB*` estimators, pinning `duckdb<2`), compressed GLMs (Logistic, Poisson, Multinomial), DML, `DuckRidge`, and DuckDB bitpacked Mundlak (`BitmapMundlak`), while dropping `demean.py` in #28 to eliminate the `numba` dependency.
- **This fork (`v0.6.0`)** stayed DuckDB-native (running on `duckdb 2.x` with light runtime deps: `duckdb`, `numpy`, `pandas`, `scipy`) and built an out-of-core, `fixest`-style linear / FE / 2SLS / mediation engine with orthogonal layers: `utils/formula_parser.py` → `core/transformers/` → `core/fitters/` → `core/vcov.py` + `core/residual_aggregates.py` → `core/results.py`.

We deliberately did **not** rebuild Ibis `DB*`, compressed GLMs, DML, `DuckRidge`, or `BitmapMundlak`. Every addition below targets gaps that remain open in `v0.4.1`.

## 2. Direct Map to Open Problems in Upstream `v0.4.1`

### (a) Closed-Form Compressed CRSE & Stable $O(k^2)$ VCOV Numerics
Upstream's `notebooks/variance_estimation.md` sketches closed-form compressed CRSE, but `v0.4.1` still relies on cluster bootstrap (`n_bootstraps=100`) for CRSE and computes `HC1` via `SUM(POW(y, 2))` and dense $O(M^2)$ `np.diag(n)`. Our `core/vcov.py` + `core/residual_aggregates.py` (zero imports from `estimators/`) provide:

- **Exact analytic `iid`, `HC1`–`HC3`, one-way `CRV1`, and two-way Cameron–Gelbach–Miller `CRV1`** on both in-memory NumPy and out-of-core DuckDB SQL in $O(k^2)$ memory (no $M \times M$ diagonal matrix).
- **Cancellation-free within-stratum sums of squares** via `COUNT(*) * VAR_POP(y)` instead of `SUM(y^2) - SUM(y)^2 / n`, eliminating catastrophic cancellation on large-offset outcomes.

### (b) Numba-Free Multi-Way & Out-of-Core FE Absorption (Plus Guarded Balanced Mundlak)
Following the DuckDB-only precedent upstream already set in `bitpacking.py`, our FE layer (`core/transformers/two_way_solve.py`, `core/transformers/iterative_demean.py`, `core/transformers/numpy_demean.py`) removes `numba` without losing general FE support:

- **General unbalanced & multi-way FE (`fe_method="demean"`):** 8-sweep MAP probe → exact two-way Schur Cholesky (`R ≤ 10k`) or Jacobi-PCG in NumPy / out-of-core DuckDB SQL (on a cell table clustered by the eliminated FE), with nested-FE pruning, iterative singleton removal, collinearity drop-with-warning (`collin_tol=1e-12`), and strict post-solve residual checks.
- **Guarded balanced-panel Mundlak (`fe_method="mundlak"`):** Rebuilt (~160 LOC) on top of the shared fitters and analytic `CRV1`, enforcing a fast SQL balance check (`COUNT(*) == nFE1 * nFE2 == COUNT(DISTINCT (fe1, fe2))`) and raising `ValueError` pointing to `fe_method="demean"` on unbalanced panels so users never silently obtain biased estimates.

## 3. Reproducible Benchmark Evidence

### Table 1 — Direct Comparison vs Upstream `v0.4.1` (`19f8ef6`) and `pyfixest`
Reproduced locally via `python benchmarks/upstream_comparison.py` (deleted in December 2026, still in the Git history; artifact: `benchmarks/runs/upstream-v041/results.csv`, 1 thread, median of 3 runs after 1 warmup — 1 run for upstream 100-rep bootstrap arms; all errors relative to `pyfixest.feols` exact oracle):

| Scenario | Fork (`v0.6`) | Upstream (`v0.4.1`) | `pyfixest` | Key takeaway |
|---|---|---|---|---|
| **1M Pooled compressed `HC1`** (32 strata) | `0.29s` / `153 MB` (`se_err 5.5e-15`) | `0.05s`* / `210 MB` (`se_err 9.2e-15`) | `0.30s` / `1017 MB` | Exact parity; fork reads Parquet directly at `6.6×` less RAM than `pyfixest` |
| **1M Pooled compressed `CRV1`** (200 cl.) | **`0.34s`** / `158 MB` (**`se_err 2.4e-12`**) | `5.54s` / `188 MB` (`se_err 1.3e-1`, boot100) | `0.52s` / `1052 MB` | **`16.4×` faster** than upstream bootstrap; exact analytic CRV1 (`1.5×` faster & `6.7×` less RAM than `pyfixest`) |
| **200k Pooled `HC1`, 15k strata** | **`0.13s` / `142 MB`** (`se_err 2.9e-14`) | `2.99s` / **`3531 MB`** (`se_err 2.8e-14`) | `0.06s` / `245 MB` | **`22.7×` faster, `24.8×` less RAM** — avoids upstream's $O(M^2)$ `np.diag(n)` blowup |
| **100k Pooled `HC1`, `y + 1e8` offset** | `0.07s` / **`se_err 2.1e-9`** | `0.03s` / **`se_err 4.37` (437% error!)** | `0.03s` / ref | Eliminates upstream's `SUM(y^2)` catastrophic cancellation |
| **200k Balanced 2-FE `CRV1`** (`1k×200`) | Mundlak `0.37s` (`se_err 5.8e-13`); Demean `0.33s` (`3.7e-16`) | Mundlak `4.05s` (`se_err 2.3e-2`); DoubleDemean `2.39s` (`3.1e-1`) | `0.09s` / `280 MB` | Exact $\hat\beta$ across all; **`7–11×` faster** analytic CRV1 than upstream bootstrap |
| **200k Staggered 2-FE `CRV1`** (`W=5`) | Demean `0.49s` (**`coef_err 4.4e-16`**, `se_err 5.4e-11`); Mundlak raises `ValueError` | Mundlak **`34.7%` $\hat\beta$ bias**; DoubleDemean **`6.2%` $\hat\beta$ bias** | `0.23s` / `329 MB` | Exact on unbalanced panels; upstream silently returns biased $\hat\beta$ |
| **250k Worker–Firm 2-FE `CRV1`** (`m=30`) | Demean `2.22s` (**`coef_err 8.8e-16`**, `se_err 9.7e-11`) | Mundlak **`1.2%` $\hat\beta$ bias**; DoubleDemean **`138%` $\hat\beta$ bias** | `0.55s` / `425 MB` | Exact on sparse mobility graphs; upstream silently biased |
| **200k 3-Way FE `CRV1`** | Demean `0.96s` / `200 MB` (**`coef_err 2.2e-16`**, `se_err 1.0e-10`) | *Unsupported* | `0.28s` / `413 MB` | General $k$-way FE absorption with `2.1×` less RAM than `pyfixest` |

*\*Upstream `DuckRegression` timed on a pre-materialized DuckDB table; fork and `pyfixest` timed end-to-end from Parquet.*

### Table 2 — Large-Scale sciCORE HPC Highlights (`ooc-20261209`, `demean-night`, `std-parquet-v06`)
Every validated fit matched exact reference $\hat\beta$ within `< 1.8e-6` and SE within `< 8.1e-6` (`504/504` valid in `std-parquet-v06`, `30/30` `duckreg` successes in `ooc-20261209`, `184/184` in `demean-night`):

- **100M-row out-of-core Parquet (`2–192 GB` SLURM caps):** `duckreg` (`resources="auto"`) finishes **30/30** cells down to **2 GB** (peak RSS `1.11–1.46 GiB`; 100M pooled `HC1` in `41.4 s` at 2 GB and `18.9 s` / `8.75 GiB` at 192 GB vs `26.0 s` `fixest` and `19.6 s` / `51.9 GiB` `pyfixest`, `5.9×` less RAM). `fixest` OOMs on `22/30` (`≤ 16 GB`, plus 32 GB IV) and `pyfixest` fails on `25/30` (`≤ 32 GB`).
- **Hard 10M-row FE graphs (validated `duckdb` backend):** Staggered `W=5`: `30.1 s` (`5.8×` faster than `pyfixest` `175.5 s`, `42×` faster than old MAP `1258 s`; `25.4 s` on `numpy` backend). Worker–firm `m=3, 30, 300`: `duckreg` succeeds on `6/6` (`36.0–44.6 s` at 10M) while `pyfixest` raises on `5/6`. 3-way staggered: `74.8 s` / `4.54 GiB` (`53.0 s` on `numpy` backend) vs `85.6 s` / `7.93 GiB` (`pyfixest`).
- **Honest tradeoff:** On unconstrained in-memory high-cardinality continuous FE (`10M`, `100k×20k`), C++/Numba `fixest` (`20.4 s`) and `pyfixest` (`10.5 s`) remain faster than `duckreg` (`56.7 s`, 4T), though `duckreg` uses `2.5×` less RAM (`4.34 GiB` vs `10.70 GiB`; `1.4×–8.4×` across all 28 `std-parquet-v06` scenarios).

## 4. Proposed Collaboration Paths

Because the two codebases now reflect distinct design bets (Ibis multi-warehouse compressed model families vs DuckDB-native out-of-core `fixest`-style engine), a monolithic merge PR would be counterproductive. Two clean options are open — happy to pursue whichever fits `py-econometrics` best:

1. **Upstream standalone core modules into `py-econometrics/duckreg`:** Port our zero-estimator-dependency inference module (`core/vcov.py` + `core/residual_aggregates.py` — fixing `np.diag`, `SUM(y^2)`, and delivering closed-form 1-way/2-way `CRV1`) and/or the Numba-free DuckDB FE solver (`core/transformers/two_way_solve.py` + SQL-PCG) as self-contained PRs.
2. **Complementary sibling package under/alongside `py-econometrics`:** Keep `py-econometrics/duckreg` focused on Ibis multi-backend compressed models (GLMs, DML, Ridge, Bitpacked Mundlak) and position this DuckDB-native engine as a companion `fixest`-style out-of-core linear/FE/IV backend (with shared benchmarks and cross-links).
