# duckreg Roadmap

Single active tracker for `duckreg` (updated 2026-12-25).
Design details and historical specs live in:

- [demeaning-plan.md](demeaning-plan.md) — FE solver review, experiments, and architecture
- [demean-benchmark-plan.md](demean-benchmark-plan.md) — hard-FE benchmark suite and full-MAP deletion criteria (R1–R3)

---

## Current State (2026-12-25)

`v0.6.0` is shipped on `master` (PRs `#1`–`#8`, tagged `v0.6.0`). Five stacked post-`v0.6.0` econometric audit and performance batches plus v0.7 benchmarks/docs (`v0.6.1` → `v0.7.0`) are implemented on stacked feature branches:

1. `gemini/econ-batch-1` — scale-invariant rank checks & `collin_tol` wiring (**E1**), pre-demean SS & FE SD guards (**E3**), and degenerate cluster/df `NaN` guards (**E5**).
2. `gemini/perf-batch-2` — dense-level threshold & memory guard (**S2**), fast >200k system sampling (**S5**), skipped unused fit-stats scans (**S3**), debug F-stat guard (**S1**), and linear `VIEW` + `>=50k` `fitter="auto"` routing to `duckdb` (**S3**, **S4**).
3. `gemini/perf-batch-3` — single-scan `GROUPING SETS` two-way `CRV1` (**S6**), cross-estimator FE nesting reuse (**S7**), uncompressed `DuckFE` in-memory handoff (**S8**), and `NumpyDemeanTransformer` / SQL-PCG optimizations (**S5**–**S8**).
4. `gemini/econ-batch-4` — centered moments in `NumpyFitter` and `DuckDBFitter` for large-offset stability including shifted IV instruments (**E2**), no-intercept `0 + ...` support across OLS, FE, 2SLS, and mediation (**E4**), and `HC2`/`HC3` SSC docs & mediation CRV polish (**E6**).
5. `gemini/perf-batch-5` — `Duck2SLS` virtual staging/compressed views (**S7**), single-pass joint `[Z, D, y]` sufficient statistics with `iv_matrices` reuse in `DuckDBFitter.fit_vcov`, single-fetch / in-memory NumPy handoff, and `>=50k` `fitter="auto"` routing to `duckdb`.
6. `gemini/bench-v07` — canonical sciCORE v0.7 benchmarks (`std-parquet-v07`, `ooc-v07`, `demean-v07`) reflected in `README.md` and `docs/img/benchmark-speed.svg`, plus `benchmarks/configs/v07-additions.json` (`CRV1_2way`, `iv_nofe`, `iid`, `fitter` routing).

**Remaining for `v0.7.0`:** verify green CI on stacked PRs across Python 3.10–3.13 (note: GitHub Actions runs `pytest -m "not slow"` without `pyfixest`; verify live `pyfixest` parity locally), collect `v07-additions` Slurm results, review/merge PRs on approval, and tag `v0.7.0`.

**Workflow:** work via feature branches and pull requests targeting `master` (see [AGENTS.md](../AGENTS.md)).

---

## Release History (`v0.6.0` — Shipped on `master`, PRs `#1`–`#8`)

### 1. Calibrate & land automatic resource planning (`resources.py`) — Done (PR #2)
- Calibrated constants (`C_MAP = 4.0`, `C_POOLED = 1.5`, `MEM_FRACTION = 0.55`) in `duckreg/utils/resources.py` against 100M-row OOC runs (`ooc-20261209` vs `ooc-cal-mem`).
- Kept `start_heartbeat` / DEBUG worker logging opt-in via env flag in `benchmarks/benchlib.py`.
- Kept `notes/demeaning-experiments/` untracked/out of commits.

### 2. Run & evaluate sciCORE demeaning and OOC benchmarks — Done (PR #3)
- Executed `benchmarks/configs/demean.json` (`demean-night`) and `benchmarks/configs/ooc.json` (`ooc-20261209`) on sciCORE.
- Evaluated pre-committed full-MAP deletion rules in [demean-benchmark-plan.md](demean-benchmark-plan.md) §4 (**R1–R3 all PASS**) and recorded the verdict in [demeaning-plan.md](demeaning-plan.md).

### 3. Delete full MAP, nested-component decomposition, & `residual_type="FLOAT"` — Done (PR #3)
- Removed the full-iteration MAP loop, nested-component decomposition (**D2**), deprecated `residual_type="FLOAT"`, and the `duckreg-map` benchmark arm; updated tests.

### 4. Integrate `session` branch via PR — Done (PR #4)
- Rebased `session` (`T1`, `T2`, `T4`, `T5`) and cherry-picked `gemini/tests-summary-stars` (`8b697b7`) into PR #4 (`feat/session-integration`), including `pyarrow` in CI and test dependencies.

### 5. Implement balanced-panel Mundlak estimator (`T6`, **D1**) — Done (PR #5)
- Rebuilt strictly validated balanced-panel-only `Mundlak` estimator (`fe_method="mundlak"` for 1-way and 2-way panels) on top of shared fitters and analytic `CRV1`, verified against `fe_method="demean"` and `pyfixest`.

### 6. API slim-down & `DuckEstimator` decomposition (`T3`, `T7`) — Done (PR #6)
- Slimmed `duckreg()` to 16 top-level parameters (`demean_kwargs` for low-level solver options) and extracted `duckreg/core/session.py` and `duckreg/core/transformers/fe_prep.py` from `base.py`.

### 7. Headline benchmarks, README speed figure & `py-econometrics` outreach (`T8`) — Done (PR #7)
- Completed `std-parquet-v06`, `ooc-20261209`, and upstream `v0.4.1` comparison (`benchmarks/upstream_comparison.py`), updated `README.md`, wrote `notes/py-econometrics-pitch.md`, and generated `docs/img/benchmark-speed.svg`.

### 8. Release `v0.6.0` — Done (PRs #7 & #8)
- Rebuilt `pdoc` API docs (`docs/`), merged PRs `#1`–`#8`, and tagged `v0.6.0`.

### 9. Econometric Audit & Performance (`v0.6.1` → `v0.7.0`) — Implemented on Stacked Branches
- Completed Batches 1–5 (`gemini/econ-batch-1` → `gemini/perf-batch-2` → `gemini/perf-batch-3` → `gemini/econ-batch-4` → `gemini/perf-batch-5`) and refreshed canonical sciCORE benchmarks (`std-parquet-v07`, `ooc-v07`, `demean-v07`), `README.md`, and `docs/img/benchmark-speed.svg` on `gemini/bench-v07`.
- Remaining: verify green CI on Python 3.10–3.13, inspect `v07-additions` Slurm results, review/merge PRs, and tag `v0.7.0`.

---

## Decisions Made (2026-12-09) & Non-Goals

- **D1 — Mundlak (Add):** Rebuild a small, strictly validated balanced-panel-only `Mundlak` estimator (`T6`) on top of `core/fitters` + `core/vcov` for direct parity with Lal-Fischer-Wardrop (2024).
- **D2 — Nested-component decomposition (Remove):** Delete alongside full MAP in step 3, as recommended in [demeaning-plan.md](demeaning-plan.md) §9.1.
- **Non-goals (explicit):** Do not rebuild upstream's Ibis `DB*` layer, compressed GLMs, DML, `DuckRidge`, or bitpacked Mundlak.
