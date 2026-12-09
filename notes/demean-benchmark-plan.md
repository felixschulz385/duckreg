# Benchmark plan: delete full MAP, README speed figure

> Active tracker moved to [roadmap.md](roadmap.md); this document is kept as the benchmark spec and R1–R3 deletion-rule archive.

Status: plan only, nothing implemented. Written 2026-12-04.

## Decisions taken

1. **Option (a):** delete the full-iteration MAP. Keep the 8-sweep probe (`_run_map` with a cap,
   then the direct solve or PCG). Deletion is conditional on the rule in section 4.
2. **README shows only the current approach** (DuckReg `auto` against pyfixest and fixest). The MAP
   arm exists only inside the benchmark, to settle the deletion.
3. **Fix the nested-FE bug in `generate_parquet`** and rerun `ooc`.

## 1. Why the current suite cannot decide

- **Easy graphs only.** In-memory data uses independent shuffles (`_balanced_ids`) or random
  integers. Both give a well-connected level graph, the probe converges, and `auto` *is* MAP.
- **Nested FEs in parquet.** `fe1 = i % nFE1` and `fe2 = (31 i) % nFE2`. When nFE2 divides nFE1, fe2
  is a function of fe1. All ooc pairs (1000 x 100, 1M x 200K) and every `fe_divisors` parquet
  track meet this, so the ooc "two-way FE" runs were one-way after nested-FE removal, and SQL-PCG
  has never run out of core. Found by reading the code, not by running it.
- **Regressors independent of the FEs.** Under-converged demeaning barely moves beta, so the parity
  check cannot detect it.

## 2. Suite changes (`benchmarks/benchlib.py`, `benchmarks/configs/`)

1. **Nesting fix.** Use `fe2 = (31 i + i // nFE1) % nFE2` (or independent draws) for `balanced`.
   Bump `SCHEMA_VERSION` to 2 and add it to `DATA_FIELDS`, so cached parquet from old runs is
   never reused. Add an assert in `generate_parquet` on the first chunk: fe2 is not constant
   within fe1 when nFE1 > nFE2.
2. **New `fe_structure` values**, in `generate_data`, `generate_parquet` and `_validate_case`. Take
   the generators from `notes/demeaning-experiments/pcg1.py`:
   - `random_missing`: units x periods with a share of cells missing at random (near-balanced; MAP's
     best case, ~6 sweeps).
   - `staggered`: each unit observed in a contiguous window of W of T periods (~1,100 MAP sweeps).
     A `window` case field sets W.
   - `workfirm`: two blocks joined by m movers (two large FEs, few-mover conditioning).
   - `staggered_3fe`: staggered plus a 50-level third FE. Needs `nFE3`, column `fe3`, `fe3` in
     both formulas (`formulas`, `fixest_worker.R` reads the formula as given), and `nFE3` in
     `IDENTITY_FIELDS` / `DATA_FIELDS` (default absent).
   - In all of them, X loads on the FE effects, as in `pcg1.py`, so slow convergence shows up in beta.
   - In parquet, generate whole units per chunk so a window never spans two chunks.
   - Interpret `nFE1` / `nFE2` as units / periods (workers / firms) for these shapes, so `N` follows
     from them; document this in the README table.
3. **MAP arm.** Add the pseudo-package `duckreg-map` to `PACKAGES` (not `BASELINES`). It is the same
   fit as `duckreg`, with `PROBE_SWEEPS = 0` set on `duckreg.core.transformers.iterative_demean` and
   `numpy_demean` before the warm-up. Set it on the importing modules, as the tests do.
   Check that this forces `_run_map` at `iterative_demean.py:419` and `numpy_demean.py:160`.
4. **Record the path.** In `_extract_result`, add `demean_method`, `resolved_demean_backend` and
   `map_iterations` to `extra`. Report check: a `duckreg` cell on a hard shape that ended in `map`
   is flagged (it tested nothing new). A `duckreg-map` cell that did not end in `map` is an error.
5. **Pin the demean backend.** A case field `demean_backend` (`numpy` | `duckdb`) passed to
   `duckreg()`, in `IDENTITY_FIELDS`. Both values in the demean profile; otherwise the
   memory-based auto choice mixes backends across cells.
6. **Censoring.** The MAP arm gets `time_minutes` per scenario. A timeout is reported as a
   lower bound (">T"), not dropped. In speedups it counts as "auto faster by at least T / t_auto".
7. **Reference beta on hard shapes.** pyfixest and fixest can stop early on staggered and
   workfirm data. At 1M rows, compute an exact reference (dense two-way solve or
   `pcg1.py`-style solve at tight tolerance, run untimed in the worker, stored in the dataset
   meta JSON next to `truth`) and judge parity of every package against it. Baseline mismatches are
   reported, not used to drop the DuckReg cell.

## 3. New profile `configs/demean.json`

Packages: `duckreg`, `duckreg-map`, `pyfixest`, `fixest`. Parquet input throughout (fixest needs
it). Model `fe`, CRV1 on the first FE. One cold fit; 5 steady fits only at 1M.

| track | shapes | sizes | purpose |
|---|---|---|---|
| `crossover` | `staggered`, W in {T, 20, 10, 5, 3, 2} of T=40 | 1M | traces MAP sweeps from ~6 to ~1,000; the middle band (9-20 sweeps) is where `auto` (8 sweeps + solve) can lose to MAP |
| `shapes` | `random_missing` (15%, 40%), `staggered`, `workfirm` (m = 3, 30, 300), `staggered_3fe` | 1M, 10M | the main grid |
| `models` | `staggered`, `random_missing`; models `fe`, `iv` | 10M | 2SLS goes through the same demeaning |
| `ooc_demean` | `staggered`, `workfirm` (m = 300) | 100M at caps 192, 32, 16, 8, 4 GB | SQL-PCG out of core |

The fixed `ooc` profile (after the nesting fix) is rerun as is.

## 4. Deletion rule (fixed before the run; thresholds confirmed 2026-12-04)

Delete full MAP if all three hold:

- **R1 no regression:** on every `random_missing` and `crossover` cell, DuckReg time ≤ 1.10x
  `duckreg-map` time (steady median at 1M, cold at 10M).
- **R2 no new failures:** DuckReg never raises where `duckreg-map` reached the reference beta
  (relative 1e-6), and DuckReg matches the reference wherever it finishes.
- **R3 out of core:** in `ooc_demean`, DuckReg (`pcg-sql`) finishes at every cap where `duckreg-map`
  finishes.

If R1 fails only in the crossover band, tune `PROBE_SWEEPS` (try 12-16) and rerun `crossover`;
that is not a reason to keep MAP. If R2 or R3 fails, MAP stays as the fallback for the failing
shape, and the failure goes into `demeaning-plan.md` 9.7.

## 5. README figure

- New `bench.py figure --run-id ...` (or a step in `build_report`) writing
  `docs/img/benchmark-speed.svg` (committed; `runs/` is ignored).
- Packages: `duckreg` (auto), pyfixest, fixest. `duckreg-map` is excluded.
- Panels: estimator (pooled, FE, IV) x panel shape (random-missing, staggered, two large FEs).
  x = rows (1M, 10M, 100M), y = wall time on a log axis. OOM and timeout marked and labelled.
- Second panel or figure: the existing memory-budget plot (time against cap / data size), from the
  fixed `ooc` run.
- Caption from `run.json`: CPU, threads, memory, package versions, run id.
- Read the `dataviz` skill before writing the chart code; check it on GitHub's light and dark themes
  (transparent background, mid-tone colours, or a `<picture>` with two files).

## 6. Order of work

1. Nesting fix + assert + schema bump; rerun `ooc-smoke`.
2. Generators + `fe3` + validation; unit-check each generator at 10k rows (shape and connectivity).
3. `duckreg-map` arm, `demean_backend` field, `extra` fields, censoring, reference beta.
4. `demean.json`; dry run locally at 100k rows (`smoke`-sized copy); then submit on sciCORE.
5. Apply the rule in section 4; record the result in `demeaning-plan.md`.
6. If deleted: remove the full-MAP loop; keep the capped probe; rewrite the tests that force MAP
   with `PROBE_SWEEPS = 0` (`tests/test_fe_demean.py`, `tests/test_two_way_solve.py`), and the
   benchmark arm goes with it.
7. Fixed `ooc` rerun + full `standard` run with fixest on parquet; generate the README figure.

## Open points

- The benchmark README still says `conda env create`; local runs use `uv`. Fix in step 1.
- The nested-component decomposition path also calls MAP; decide in step 6 whether it goes too.
