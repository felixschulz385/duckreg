# duckreg Roadmap

Single active tracker for `duckreg` (consolidated 2026-12-08).
Design details and historical specs live in:

- [demeaning-plan.md](demeaning-plan.md) — FE solver review, experiments, and architecture
- [demean-benchmark-plan.md](demean-benchmark-plan.md) — hard-FE benchmark suite and full-MAP deletion criteria (R1–R3)
- `.worktrees/session/notes/upstream-divergence-and-roadmap.md` — `py-econometrics/duckreg` (`v0.4.1`) divergence analysis and outreach framing (currently untracked in `.worktrees/session`)

---

## Current State (2026-12-08)

| Track | Location | Status |
|---|---|---|
| Audit fixes, MAP patches, exact two-way Cholesky, NumPy/SQL Jacobi-PCG, hard-FE benchmark suite (`configs/demean.json`), OOC/SQL-PCG perf (`fetchnumpy`, `preserve_insertion_order=false`, scratch override) | `master` (20 commits ahead of `origin/master` / `v0.5.1`) | Committed locally; not yet pushed |
| Automatic memory/disk resource planner (`duckreg/utils/resources.py`, `resources="auto"` in `duckreg()`, `duckreg-memory` benchmark arm, worker OOM heartbeat) | `master` (uncommitted) | Implemented, unit-tested; constants (`C_MAP`, `MEM_FRACTION`) not yet calibrated on 100M OOC runs |
| Dead `mundlak`/`auto_fe` removal (`T1`), Python 3.10–3.13 packaging/CI (`T2`), drop-collinear-with-warning (`T4`), two-way `CRV1` (`T5`), 2SLS/mediation hardening | `.worktrees/session` (`session`, 5 commits off `ac75da3`) | Implemented & committed on branch; awaiting rebase/PR after demeaning track |
| `significance_stars` threshold test | `gemini/tests-summary-stars` (`8b697b7`) | Small standalone commit (prunable worktree) |

**Workflow going forward:** work via feature branches and pull requests targeting `master` (see [AGENTS.md](../AGENTS.md)). Current local commits/worktrees will be split into clean PRs once the baseline is synced.

---

## Sequenced Next Steps

### 1. Calibrate & land automatic resource planning (`resources.py`)
- Calibrate placeholder constants (`C_MAP = 3.5`, `MEM_FRACTION = 0.5`) in `duckreg/utils/resources.py` against 100M-row OOC runs (`duckreg` vs `duckreg-memory`).
- Decide whether `start_heartbeat` / DEBUG worker logging in `benchmarks/benchlib.py` stays opt-in (env flag) or always-on.
- Keep `notes/demeaning-experiments/` out of commits (untracked/gitignored).

### 2. Run & evaluate sciCORE demeaning and OOC benchmarks
- Execute `benchmarks/configs/demean.json` (`crossover`, `shapes`, `models`, `ooc_demean`) and the fixed `benchmarks/configs/ooc.json` on sciCORE.
- Evaluate the pre-committed full-MAP deletion rules in [demean-benchmark-plan.md](demean-benchmark-plan.md) §4:
  - **R1 (no regression):** `duckreg` ≤ 1.10× `duckreg-map` on `random_missing` and `crossover` (tune `PROBE_SWEEPS` to 12–16 if only the crossover band misses).
  - **R2 (no new failures):** `duckreg` matches exact reference β (1e-6) everywhere `duckreg-map` did, with no new raises.
  - **R3 (out of core):** `pcg-sql` finishes at every `ooc_demean` memory cap where `duckreg-map` finishes.
- Record the verdict in [demeaning-plan.md](demeaning-plan.md).

### 3. Delete full MAP, nested-component decomposition, & `residual_type="FLOAT"` (if R1–R3 pass)
- Remove the full-iteration MAP loop; keep the capped probe + direct/PCG finish.
- Remove the nested-component decomposition in `iterative_demean.py` alongside full MAP (**D2**, decided 2026-12-09 — the Schur system already handles that block structure).
- Remove deprecated `residual_type="FLOAT"`.
- Rewrite MAP-forcing tests (`PROBE_SWEEPS = 0` in `test_fe_demean.py`, `test_two_way_solve.py`) and drop the `duckreg-map` benchmark arm.

### 4. Integrate `session` branch via PR
- Rebase `session` (`c3688ad..58223c6` — `T1`, `T2`, `T4`, `T5`) onto `master` after step 3, resolving overlaps in `duckreg/duckreg.py` and `duckreg/estimators/base.py`.
- Verify full `pytest` (including `pyfixest` oracles) and CI across Python 3.10–3.13, merge via PR, and remove `.worktrees/session`.
- Cherry-pick or drop `gemini/tests-summary-stars` (`8b697b7`).

### 5. Implement balanced-panel Mundlak estimator (`T6`, **D1**)
- Rebuild a small (~150 LOC), strictly validated balanced-panel-only `Mundlak` estimator (`fe_method="mundlak"` for 1-way `unit` and 2-way `unit + time`) on top of `core/fitters` + `core/vcov` for direct parity with Lal-Fischer-Wardrop (2024) plus out-of-core DuckDB fitting and analytic `CRV1`.
- Verify panel balance via a fast SQL check (`COUNT(*) == COUNT(DISTINCT fe1) * COUNT(DISTINCT fe2)` and `COUNT(*) == COUNT(DISTINCT (fe1, fe2))` for 2-way); raise an explicit `ValueError` pointing to `fe_method="demean"` on unbalanced panels.
- Verify exact coefficient and `iid`/`HC1`/`CRV1` SE parity against `fe_method="demean"` and `pyfixest` on balanced 1-way and 2-way panels.

### 6. API slim-down & `DuckEstimator` decomposition (`T3`, `T7`)
- **T3 (API slim-down):** Reduce `duckreg()` in `duckreg/duckreg.py` to ≤ ~16 user-facing parameters once MAP knobs are gone (retaining `fe_method="demean"|"mundlak"`); move remaining low-level solver options into `demean_kwargs` and document `resources`.
- **T7 (`base.py` split):** Pure structural refactor (zero behavior change) splitting `duckreg/estimators/base.py` (~950 LOC) by extracting DuckDB session/memory/temp-table management (`duckreg/core/session.py`) and FE nesting/singleton prep (`duckreg/core/transformers/fe_prep.py`), keeping `core/vcov.py`, `core/residual_aggregates.py`, and `core/transformers/two_way_solve.py` free of estimator imports.

### 7. Headline benchmarks, README speed figure & `py-econometrics` outreach (`T8`)
- Run final `standard`, fixed `ooc`, and an upstream `py-econometrics/duckreg` (`v0.4.1`) comparison slice (pooled compressed OLS + analytic CRV1 vs cluster bootstrap, and hard FE shapes).
- Generate `docs/img/benchmark-speed.svg` (light/dark GitHub safe) and update `README.md` (speed figure, two-way `CRV1`, collinear drop-with-warning, balanced-panel `Mundlak`, `resources="auto"`).
- Write `notes/py-econometrics-pitch.md` (≤ 1.5 pages) backed by saved run artifacts, keeping both collaboration paths open (upstreaming standalone VCOV/FE modules vs complementary DuckDB-native `fixest`-style engine).

### 8. Release `v0.6.0`
- Rebuild `pdoc` API docs (`docs/`).
- Verify green CI on Python 3.10–3.13.
- Tag `v0.6.0` with release notes highlighting user-visible/breaking changes: Python ≥ 3.10, raise on non-convergence, collinear drop-with-warning, removed `auto_fe`/`residual_type="FLOAT"`, rebuilt balanced-panel-only `Mundlak`, two-way `CRV1`, exact/PCG FE solvers, and automatic resource planning.

---

## Decisions Made (2026-12-09) & Non-Goals

- **D1 — Mundlak (Add):** Rebuild a small, strictly validated balanced-panel-only `Mundlak` estimator (`T6`) on top of `core/fitters` + `core/vcov` for direct parity with Lal-Fischer-Wardrop (2024).
- **D2 — Nested-component decomposition (Remove):** Delete alongside full MAP in step 3, as recommended in [demeaning-plan.md](demeaning-plan.md) §9.1.
- **Non-goals (explicit):** Do not rebuild upstream's Ibis `DB*` layer, compressed GLMs, DML, `DuckRidge`, or bitpacked Mundlak.
