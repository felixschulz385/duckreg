# duckreg Roadmap

Single active tracker for `duckreg` (consolidated 2026-12-08).
Design details and historical specs live in:

- [demeaning-plan.md](demeaning-plan.md) — FE solver review, experiments, and architecture
- [demean-benchmark-plan.md](demean-benchmark-plan.md) — hard-FE benchmark suite and full-MAP deletion criteria (R1–R3)
- `.worktrees/session/notes/upstream-divergence-and-roadmap.md` — `py-econometrics/duckreg` (`v0.4.1`) divergence analysis and outreach framing (currently untracked in `.worktrees/session`)

---

## Current State (2026-12-10)

All v0.6.0 implementation, calibration, benchmark, and documentation work (steps 1–7 below) is open in 7 stacked PRs targeting `master` (`#1` `feat/fe-solvers` → `#2` `feat/auto-resources` → `#3` `feat/delete-map` → `#4` `feat/session-integration` → `#5` `feat/mundlak` → `#6` `feat/api-and-base-split` → `#7` `feat/benchmarks-docs-v06`). Remaining work: finalize README SVG figure, review/merge PRs `#1`–`#7`, delete `.worktrees/session`, verify green CI on `master`, and tag `v0.6.0`.

**Workflow:** work via feature branches and pull requests targeting `master` (see [AGENTS.md](../AGENTS.md)).

---

## Sequenced Next Steps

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

### 7. Headline benchmarks, README speed figure & `py-econometrics` outreach (`T8`) — Done (PR #7; SVG revision pending)
- Completed `std-parquet-v06`, `ooc-20261209`, and upstream `v0.4.1` comparison (`benchmarks/upstream_comparison.py`), updated `README.md`, wrote `notes/py-econometrics-pitch.md`, and generated initial `docs/img/benchmark-speed.svg`.

### 8. Release `v0.6.0` — In Progress (PR #7)
- Rebuilt `pdoc` API docs (`docs/`).
- Remaining: revise `docs/img/benchmark-speed.svg` & rebuild `docs/`, merge PRs `#1`–`#7`, verify green CI on `master` (Python 3.10–3.13), delete `.worktrees/session`, and tag `v0.6.0`.

---

## Decisions Made (2026-12-09) & Non-Goals

- **D1 — Mundlak (Add):** Rebuild a small, strictly validated balanced-panel-only `Mundlak` estimator (`T6`) on top of `core/fitters` + `core/vcov` for direct parity with Lal-Fischer-Wardrop (2024).
- **D2 — Nested-component decomposition (Remove):** Delete alongside full MAP in step 3, as recommended in [demeaning-plan.md](demeaning-plan.md) §9.1.
- **Non-goals (explicit):** Do not rebuild upstream's Ibis `DB*` layer, compressed GLMs, DML, `DuckRidge`, or bitpacked Mundlak.
