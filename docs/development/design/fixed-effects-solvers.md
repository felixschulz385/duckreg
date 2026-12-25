# Fixed-effects demeaning: review findings and implementation plan

Status: **implemented** (v0.6.0, see sections 11 and 12), except the change proposed in
[rust-backend.md](rust-backend.md). This is the original plan with its experiments; open work is in the
[roadmap](../roadmap.md). The experiment scripts are not in git.

Original note: decisions made 2026-12-04: see section 9, which supersedes
sections 5 and 6 where they differ (all three algorithm options via one runtime dispatcher; raise on
non-convergence; drop FLOAT; general-purpose package, so both staggered and near-balanced panels are
in scope and nothing is gated on one user's data). Written 2026-12-03 after an Opus review of
`duckreg/core/transformers/iterative_demean.py` and `numpy_demean.py`. Numbers below come from
synthetic runs on an 8-core / 16 GB Mac (in-memory DuckDB, 7 variables); anything marked
*reasoned* was not run. Experiment scripts are in `notes/demeaning-experiments/`.

Repo state when this was written: commits `691283c`..`6343466` on `master` (audit fixes), tree clean.

---

## 1. Background

The FE path (`DuckFE`, `demean_backend="duckdb"|"numpy"`) absorbs fixed effects by method of
alternating projections (MAP): one sweep = for each FE, subtract the group mean of every variable.
The DuckDB version rewrites the whole residual table once per FE per sweep
(`CREATE TABLE AS ... JOIN (SELECT code, AVG(v1..vk) ... GROUP BY code)`, then DROP + RENAME).
There is no acceleration. Convergence is tested by one exact pass (`MAX(ABS(AVG(v)))` over all FE
codes and variables) at iterations 5, then every 2 up to 20, every 10 up to 100, then every 25;
MAP stops when that is below `tolerance` (absolute, default 1e-8). The schedule is DuckDB-only (first exact check at iteration 6, then every 2 to 20, every 10 to 100, then every 25); NumPy checks every sweep with a cheap screen of the means just subtracted, then an exact verification.

Paths taken before MAP, in order: 0 rows pass-through; `drop_constant_variables`; nested-component
decomposition (only 2 FEs with a declared `parent^child`, at most 20 parents); one FE (exact window
function); complete balanced Cartesian panel (exact closed form); else MAP.

Checked and fine: results match explicit-dummy OLS to ~1e-15 on easy cases, both backends agree,
3-FE unbalanced matches to 4e-15, absorbed regressors raise the collinearity error
(commit `1c1b989`), NULL FE values are filtered before demeaning, df correction
`k + sum(levels) - (n_fe-1) - k_fe_nested + n_fe_fully_nested` matches fixest's `K = sum(sizes-1)+1`.

## 2. Findings (ranked)

### F1. Stopping rule is absolute and scale-dependent (both backends) — silent wrong answers
*Verified* (`exp1.py`). Weakly connected worker-firm graph: 3,000 workers, 300 firms in two
blocks, 3 cross-block movers, `y ~ x | wk + fm`, exact lstsq beta = 1.0051566.

| data scale | beta returned | rel. error | sweeps | `converged` |
|---|---|---|---|---|
| x1 | 1.0053029 | 1.5e-4 | 3000 | False |
| x1e-6 | 1.0058396 (numpy) / 1.0058043 (duckdb) | 6.8e-4 | 332-350 | **True** |

A max over all variables of an absolute number means a small-scale regressor next to a large-scale
outcome is under-converged relative to its own scale. Reverse case: a 3-FE panel scaled x1e9 gives
the exact beta (6.6e-16 vs pyfixest) but runs all `max_iterations` because rounding noise in the
group means never falls below 1e-8 (up to 1,000 wasted full sweeps at 1e9 rows).
fixest instead stops on `diff < tol || diff/(0.1+|a|) < tol` on the FE *coefficients*
(`fixest_main.h`) and checks the SSR every 40 iterations. Even a relative step-size rule understates
the true error on slow graphs (about step/(1-rho)), which is the argument for acceleration or a
direct solve.

### F2. Non-convergence only logs a warning
*Verified.* On the weakly connected graph duckreg returns beta off by 3.3e-4 after 1,000 sweeps and
still 1.6e-7 off after 20,000, with `logger.warning` and `converged=False` in `as_dict()` only.
pyfixest raises ("Demeaning failed after 10000 iterations").

### F3. Slow graphs: ~1,100 sweeps; cost is set by panel shape, not n
*Measured*, 3M rows, 7 variables:

| panel | FEs | numpy | duckdb | sweeps |
|---|---|---|---|---|
| random 15% missing (150k pixels x 25 yrs, 3.2M rows) | pix+yr | 3.7 s | 2.4 s | 6 |
| random 15% missing | pix+yr+cy | 5.2 s | 3.6 s | 6 |
| staggered contiguous 5-yr windows (600k pixels x 40 yrs, 3M rows) | pix+yr | 463 s | 567 s | ~1,100 |
| staggered | pix+cy | 482 s | 456 s | ~1,100 |
| staggered | pix+yr+cy (yr nested in cy) | 687 s | 833 s | ~1,100 |

DuckDB pix+yr staggered, 567 s: FE-step CTAS 480 s (85%, ~0.22 s per FE step at 3M rows); "other"
79 s (14%, ~4,400 statements; attribution to DROP+RENAME is reasoned); exact convergence checks 7 s
(1.3%). A redundant nested FE adds 83% (833 s vs 456 s). *Reasoned, not run:* linear scaling puts
a step at ~73 s per FE at 1e9 rows, so ~1,100 sweeps x 2 FEs is ~45 hours, more out of core
(each step writes about n x (8 + 4F + 8k) bytes, ~280 GB at k=30). Near-balanced pixel x year with
one row per cell hits the exact Cartesian shortcut and is fast. **Check which pattern the real
pixel panels follow before choosing the scope of the fix (decision A below).**

### F4. `residual_type="FLOAT"` is not what it says
*Verified.* On DuckDB, `r.v - m.avg` promotes to DOUBLE, so after the first CTAS the residuals are
DOUBLE (`DESCRIBE demeaned_data`); the only effect is that inputs are rounded to float32. NumPy
really iterates in float32. With y ~ 1e5 and x ~ 1e4 both backends were off by 1.8e-6 relative.
Useful only together with demeaning in coefficient space (section 4, option C).

### F5. FEs nested in another FE are detected only for the df correction
`_compute_fe_nesting_for_table` finds them, but they are not removed before MAP, so the redundant FE
costs a full table rewrite per sweep (+83% in F3). Removing it is exact: projecting onto the
parent FE is implied by the child.

### F6. Minor
- Up to 24 wasted sweeps after convergence (measured converged at 1,077, stopped at 1,100).
- `convergence_sample < 1` costs F scans (a WHERE on `hash(code) % 1e6` per FE dimension) and the
  exact check is still needed: reasoned, not timed.
- df correction ignores extra connected components of the FE graph (same as fixest; negligible).
- The nested-component decomposition in `iterative_demean.py` never triggered in the experiments
  (`fe_nesting` was empty for `pid + cty^yr`). It is unit-tested against global MAP
  (`tests/test_fe_demean.py:1149`) but not exercised on real-shaped panels.

## 3. How fixest and others do it

Sourced (fetched this session): fixest `src/demeaning.cpp`, `src/fixest_main.h`, `R/fixest_env.R`,
`R/estimation.R`, `man/demeaning_algo.Rd`; installed pyfixest 0.70 source.

- fixest iterates on the **FE coefficient vectors**, not on residuals, one variable at a time
  (OpenMP over variables).
- **Irons-Tuck acceleration** every iteration (X, GX, GGX, extrapolate); `iter_projAfterAcc=40`,
  grand acceleration on f^4 (`iter_grandAcc=4`).
- 3+ FEs: `iter_warmup=15` iterations on all FEs; if not converged, solve the 2 largest FEs to
  convergence, then all.
- 2 FEs: iterates on FE-1 coefficients only (`compute_fe_coef_2`), looping over observations.
- FEs reordered by decreasing number of levels.
- Defaults: `fixef.tol=1e-6`, `fixef.iter=10000`, `fixef.rm="perfect_fit"` (R fixest does **not**
  drop singletons by default; pyfixest, `fixef_rm="singleton"`, and reghdfe do).
- pyfixest: `MapDemeaner` (`fixef_tol=1e-6`, rust default or numba backend, success flag, feols
  errors on failure) and `LsmrDemeaner` (sparse LSMR on the whole FE least-squares problem, with a
  diagonal or adaptive additive-Schwarz preconditioner; torch backend uses a diagonal one).

Recall only, **not verified** this session: whether pyfixest's Rust MAP ports Irons-Tuck; Gaure
2013 "OLS with multiple high dimensional category variables" (CSDA; MAP as Kaczmarz, `lfe` adds a
connected-components check); Guimaraes & Portugal 2010 (Stata Journal 10(4), zig-zag on FE
coefficient vectors); Correia 2016 reghdfe (MAP with CG or symmetric Kaczmarz acceleration, singleton
note for clustered SEs); Berge 2018 FENmlm; Irons & Tuck 1969 (Int. J. Numer. Methods Eng. 1(3));
FixedEffectModels.jl (LSMR with diagonal preconditioner, CPU or GPU). Verified by search: Somaini &
Wolak 2016, JEM 5(1):143-152 (two-way FE via FWL without dummies); Stammann 2018, arXiv:1707.01815.
A "Hinz, Hudlet, Mora/Wanner 2020" reference was **not** found: do not cite it.

## 4. Options for this codebase

**Core idea.** The FE normal equations `D'D a = D'x` depend on the data only through (i) per-level
sums `D'x` (one pass, all k variables) and (ii) the cross-tabulated counts of FE level pairs (one
pass, same for every variable). Solve for `a` in level space, never write rows, then get
`X~'X~` and `X~'y~` in one read-only pass joining the alpha tables. Compute `X~'X~` **directly** in
that pass, not as `X'X - S'a`: that reintroduces the cancellation fixed by `sum_y_wss` in
`691283c`. Per-row residuals for HC1/CRV1 come from the same pass:
`e = y - Xb - sum_f (a_y - a_X b)_f[code_f]`. HC2/HC3 need the FE part of the leverage: extra work,
unresolved.

**A. Exact two-way solve by eliminating the largest FE (Schur complement).** Eliminate pixel
analytically: `A = diag(n_t) - N' diag(1/n_i) N` (T x T; or ~2,440 levels for year + country-year),
`B = S_t - N'(S_i/n_i)`, `gamma = lstsq(A, B)` (A is singular, rank T-1 per connected component;
min-norm is fine), `alpha = (S_i - N gamma)/n_i`. Prototype `notes/demeaning-experiments/proto.py`,
measured on the staggered 3M-row panel: **1.1 s total** (0.4 s three aggregation passes, 0.5 s
solve, 0.2 s final X~'X~ pass) against 464 s for MAP (1,125 sweeps); max relative beta difference
5e-14. **Not like-for-like:** the prototype skips NULL/isfinite filtering, singleton pruning (none
in that data), the FE dictionaries (codes were already dense) and SEs; the MAP time includes
building `demeaned_data`; the gain comes from removing ~1,100 sweeps. Scope: exact whenever the
dimension left after eliminating the largest FE is small (years, country-year, soil type; dense up
to roughly 20k levels). Gap at 1e9 rows (reasoned): the prototype loads the (pix, yr) cell table
into scipy, ~n nonzeros when about one row per cell, roughly 12-16 GB. To scale, build A by
streaming pixel-ordered chunks in numpy or a DuckDB self-join on pixel grouped by (t, s); cost is
sum_i T_i^2 products, fine for windows of at most ~40 years.

**B. Two large FEs (worker x firm style).** Preconditioned CG on the reduced Schur system; matrix-
vector products through the sparse cell table (in memory if it fits, else DuckDB join + GROUP BY
over a codes-only cell table, ~12 bytes/row instead of 8k+). Or MAP in coefficient space with
Irons-Tuck (fixest's way): each iteration reads only the cell table and level vectors, writes
nothing, cost independent of k. Moderate risk.

**C. Coefficient-space MAP with Irons-Tuck for any number of FEs.** Most general (3+ FEs). Not
exact in finite iterations; needs a relative stopping rule. Makes `residual_type="FLOAT"`
meaningful (level-sized vectors are tiny).

**D. Irons-Tuck on the current row-space SQL path.** Needs 3 copies of the residual table (more
writes). Not worth it compared with B/C.

**E. Connected components** (union-find on the bipartite level graph, level-sized): gives the rank
of A and an exact df correction. Low priority at this n.

**Cheap patches (low risk, do regardless):** relative stopping rule; remove nested FEs before MAP;
fuse the convergence check into the FE step (materialise the level-sized means table and take
`MAX(ABS)` of it, so every sweep is checked for free, removing ~2-3% waste); largest-first
`fe_order` default; warn loudly or raise on non-convergence; fix or drop FLOAT. None of these fixes
slow graphs.

## 5. Decisions needed before coding (open)

**A. Scope of the structural fix** (depends on whether the real pixel panels are staggered/windowed
or near-balanced):

| option | cost | expected result |
|---|---|---|
| 1. Patches only | low risk, ~1 day | silent early stop gone; nested-FE removal saves ~45% (833 s -> 456 s at 3M rows); slow panels stay slow |
| 2. Exact two-way solver (option A) + MAP kept for 3+ FEs (**recommended**) | medium risk, new code path | slow panels minutes -> seconds in the prototype; reuses level counts and stable-SS machinery |
| 3. Coefficient-space MAP/CG for any number of FEs (options B/C) | higher risk, bigger rewrite | covers 3+ FEs and two large FEs; most general; not exact in finite iterations |

**B. Patches:** do all of the "cheap patches" above. On non-convergence: raise (pyfixest style,
cannot return a wrong beta) or warn loudly (keeps current behavior)? Recommendation: raise, with a
`on_nonconvergence="raise"|"warn"` style switch only if a user asks for it.

**C. FLOAT:** drop `residual_type="FLOAT"` now, or keep and document as input rounding only until
coefficient-space demeaning exists? Recommendation: document and warn on DuckDB; drop if option 3.

## 6. Implementation plan (assumes A=2, B=all patches, raise on non-convergence)

Order matters: patches first (small, independently shippable), solver second.

1. **Relative stopping rule** (`iterative_demean.py`, `numpy_demean.py`). In the init pass compute
   per-variable SD (or max abs) once; criterion becomes `max_v max_g |mean_g(v)| / sd_v < tol`.
   Keep `tolerance` as the user knob, default 1e-8 relative. Update the FLOAT guard
   (`residual_type='FLOAT' requires tolerance >= 1e-7`). Tests: rescale the weakly connected graph
   by 1e-6, 1, 1e9: same beta to 1e-8 vs pyfixest, no wasted `max_iterations` at 1e9.
2. **Non-convergence raises.** After MAP, if `not converged`: raise `RuntimeError` with iterations,
   last max group mean and a hint (relative tolerance, `max_iterations`, or the direct solver).
   Test: the weakly connected graph at `max_iterations=50` raises.
3. **Remove nested FEs before MAP.** Reuse `_compute_fe_nesting_for_table` logic (now pruned by
   level counts, commit `0d06a3a`) *before* `_run_map`; drop the parent FE from the sweep, keep it
   in the df correction. Test: pix+yr+cy with yr nested in cy: beta equals the pix+cy fit and
   explicit dummies; sweep count equals the 2-FE case.
4. **Fuse the convergence check.** Materialise the level-sized means table once per FE step and
   take `MAX(ABS(...))` from it; test every sweep. Test: same beta, `n_iterations` no more than
   before, no extra full-table pass (count statements).
5. **FE order default largest-first** (`fe_order` default), matching fixest. Test: beta unchanged.
6. **FLOAT:** per decision C.
7. **Direct two-way solver** (new, e.g. `duckreg/core/transformers/two_way_solve.py`, wired into
   `IterativeDemeanTransformer` as a path before MAP when exactly 2 FEs remain after step 3):
   - dense level codes via the existing dictionary tables;
   - three aggregation passes (per-level sums for FE1 and FE2 with counts, the (fe1, fe2) cell
     table with counts), all after NULL/isfinite filtering and singleton removal;
   - eliminate the FE with more levels; build `A`, `B`; `lstsq` (min-norm) for gamma; alpha;
   - **do not materialise demeaned rows.** Expose `X~'X~`, `X~'y~` via one read-only pass joining
     the alpha/gamma tables, computed directly (not `X'X - S'a`). Per-row FE part of residuals for
     HC1/CRV1 comes from the same join; decide how `DuckFE` consumes it (today it expects a
     `demeaned_data` table: the lowest-risk first cut is to still write `demeaned_data` in one CTAS
     with the alpha/gamma join, one pass instead of 1,100 sweeps; the no-write variant is a second
     step);
   - rank: A has rank deficit = number of connected components; keep the existing df rule
     (`k + sum(levels) - (n_fe-1) - k_fe_nested + n_fe_fully_nested`) so SEs match fixest/pyfixest;
   - fall back to MAP for 3+ FEs, or when the remaining level dimension exceeds a dense limit
     (~20k levels), with a debug log line saying why.
   - **Streaming build of A** for the large-n case (the prototype's scipy cell table is ~12-16 GB at
     1e9 rows): chunk by pixel, accumulate `sum_i T_i^2` products; or DuckDB self-join on pixel.
     This is the part with the least evidence: prototype it at 30-100M rows first.
8. **HC2/HC3 with FE:** currently rejected (`vcov.py`: HC2/HC3 not supported with FE). Leave as is.

### Validation (all steps)
- Compare beta and iid/HC1/CRV1 SEs to **pyfixest** to 1e-8 (`uv run --with pyfixest python -m
  pytest`; the oracle tests skip without it) and to explicit-dummy lstsq.
- Cases: balanced; random-missing; staggered windows; disconnected components; one FE nested in
  another; singleton pruning on; NULL FE values; rescaled data (1e-6, 1e9); 3 FEs (MAP fallback).
- Cross-check: the new path against the existing MAP path on the same data, both
  `demean_backend` values.
- Performance gate: the 3M-row staggered panel in `notes/demeaning-experiments/perf2.py` /
  `proto.py` drops from ~460 s to a few seconds; the random-missing panel must not regress.

## 7. Not covered by the review
Nothing above 3M rows, nothing out of core (1e9 figures are extrapolated); no SEs in the prototype;
no 4-FE case; the nested-component decomposition and `convergence_sample < 1` cost untested/untimed;
`vcov.py` read only for the df lines; formula parser not read; the 1e9-scaled lstsq oracle in
`exp1.py` was ill-conditioned (pyfixest used instead).

## 8. Experiment scripts (`notes/demeaning-experiments/`)
`exp1.py`-`exp4.py` correctness and stopping-rule experiments (exp1 needs pyfixest), `perf2.py`
profiling of the MAP path, `proto.py` Schur-complement prototype (needs `scipy`, run with the repo
on the path). They are scratch code, not tests.

---

## 9. Decisions (2026-12-04) and revised design — supersedes sections 5 and 6

Revised after an Opus review (2026-12-04). Review findings are folded in below; they are reasoned
from the code and algebra, **not run**.

**Decisions.** A: do all three options (patches, exact two-way solve, coefficient-space solver for
any number of FEs), chosen automatically at runtime. B: non-convergence **raises**
(`RuntimeError`). C: **drop `residual_type="FLOAT"`**: deprecation warning in the first patch, removal
after the level-space solver lands (it is a public `duckreg()` argument, so removal is an API break).

**Panel shapes (both supported; no gating).** `duckreg` is a general package, so the plan does not
depend on which shape one project's data has; the dispatcher handles both. *Staggered/windowed:* each unit is observed over its own contiguous
window of periods (units enter and leave at different times), so the level graph is weakly
connected and MAP needs ~1,100 sweeps (F3). *Near-balanced:* almost every unit-period cell is
present, possibly at random, so MAP converges in ~6 sweeps. Near-balanced panels must not regress (they
already run in seconds); staggered ones are where the solver pays off.

### 9.1 One algorithm, two backends
1. **Cell table, read-only.** One row per distinct FE-code tuple with its count (~4F+8 bytes per
   cell, independent of k), built after NULL/isfinite filtering (the `isfinite` filter comes from the
   estimator's `where_clause`, `base.py:753`, and must be kept), singleton pruning and nested-FE
   removal. Derive level counts, the balanced-Cartesian test (cells = prod L = n) and singleton
   pruning **from the cell table** (level counts are sums of cell counts; prune iteratively, then
   one semi-join filter), not from separate COUNT DISTINCT scans and full-table CTAS passes, which
   would dominate cost once the sweeps are gone.
2. **Centre every variable at its global mean** in the init pass (exact under FEs). Compute the
   right-hand side without cancellation: `B = SUM_t( x - AVG(x) OVER (PARTITION BY fe1) )`, not
   `S_t - N'(S_i/n_i)`, which is the failure `sum_y_wss` fixed in `691283c`.
3. **Eliminate the largest FE analytically.** Left: `A gamma = B` over the remaining FEs. A is a
   weighted graph Laplacian (PSD, zero row sums) and B lies in range(A), so the system is consistent.
   Keep the weighted form `D'WD` in the notation so user weights are not ruled out (none exist today).
4. **Connected components** (union-find on the cell table): needed for correctness, not optional. Gives
   the null space for 2 FEs and the rank.
5. **Backends.**
   - **Dense/sparse-direct:** pin one level per component to make A SPD; Cholesky, or `splu` when A is
     sparse (cy levels in different countries interact only through pixels spanning countries). No
     SVD `lstsq` (its rcond cutoff can silently treat a small Fiedler eigenvalue as zero), except
     as a last resort below ~5k levels. Size by nnz(A), not by level count. The null-space choice does
     not matter for `x~`: a shift of gamma within a component is undone when the eliminated FE is
     re-projected.
   - **PCG** with a Jacobi preconditioner. Before iterating: drop levels with `A_ll <= eps * n_l`
     (fix gamma at 0; otherwise Jacobi divides by zero), and project B onto range(A) (2 FEs: subtract
     each component's mean of B; 3+ FEs: start at x0 = 0 and accept a rounding-level stall). All k
     right-hand sides share one matvec pass (separate alpha/beta per column); do not run k solves.
6. **Final pass in SQL, never storing alpha:** `x~ = (x - gamma[t]) - AVG(x - gamma[t]) OVER
   (PARTITION BY fe1)`; compute `X~'X~`, `X~'y~` directly (not `X'X - S'a`). First cut still writes
   `demeaned_data` in one CTAS, so `DuckFE`, `Duck2SLS`, `DuckMediation`, compression
   (`sum_y_wss`, `round_strata`) and the nesting scan on `_result_table` are unchanged and iid/HC1/CRV1
   SEs are identical to converged MAP. **The no-write variant is cut from this plan**: it would break
   2SLS, Mediation (row-level cross-equation covariance, `561ba5e`) and compression, and HC/CRV scores
   need beta first, hence two read passes.
7. **Post-solve checks, every path:** relative residual of the reduced system, and `max |D'x~|` from the
   final pass (`GROUPING SETS`). Dense paths have no "nothing to converge" exemption.
8. **Absorbed-regressor check** must not rely on the demeaned diagonal alone: keep `SS(x - xbar)`
   before demeaning (one aggregate in the init pass) and flag a column when `SS(x~) / SS(x - xbar) <
   ~1e-10`. Check whether the `1c1b989` tests cover a regressor of the form `a_i + b_t`.

Row-space MAP stays (behind a `demean_method="map"` override, also a debugging escape hatch) as the fallback for 3+ FEs and two large FEs until PCG (step 3 below) lands, and
is deleted only after SQL-PCG (step 4) succeeds, since otherwise it is the only out-of-core engine.
The nested-component decomposition in `iterative_demean.py` is removed (the Schur system already
handles that block structure) or, if kept, placed after the dense check and made to raise on
non-convergence.

### 9.2 Runtime dispatcher
Inputs from the cell table: `L_f`, number of cells, and **`q = SUM(m*m)`** with `m` the number of
distinct cells per level of the eliminated FE (`SELECT SUM(m*m) FROM (SELECT fe1, COUNT(*) m FROM
cells GROUP BY fe1)`); q is the cost of building A. Three separate measures: `nnz(A) <= min(q, R^2)`
(memory, solve cost), `R^3` (dense factorisation), `q` (build cost). For small R (~500) building A by
chunked dense GEMM over unit blocks beats the self-join.

| check, in order | path |
|---|---|
| 0 rows / constant variables | existing pass-through |
| one FE | existing window function |
| complete balanced Cartesian panel | existing closed form |
| nnz(A) and R^3 within budget | direct solve (exact) |
| cell table fits a memory budget | PCG in numpy/scipy |
| else | PCG with matvec as DuckDB join + GROUP BY |

Thresholds: first values in section 10.5 (calibrated on this Mac, synthetic data); recheck on the cluster. The
dispatcher **cannot see conditioning** (level counts, cell count and q say nothing about the spectral
gap), so few-mover panels go to PCG and on the SQL path each iteration is a full scan of the cell
table, so cost can approach MAP. The expected PCG advantage (about sqrt(kappa) iterations vs MAP's
kappa) is reasoned, not measured. A wrong PCG guess can end in a raise (9.3), not only extra time.

Results record `demean_method` ("direct" | "pcg-memory" | "pcg-sql" | "map-legacy") and iteration
count so tests can assert the path. The existing `base._resolve_demean_backend` (numpy vs duckdb by
memory) and `NumpyDemeanTransformer`'s own MAP must be reconciled with this dispatcher: decide
**decision:** the numpy backend calls the same solver module (cell table and level vectors held in
memory), so there is one algorithm and two storage backends; its MAP is deleted with the DuckDB one.

### 9.3 Non-convergence (B)
PCG has an iteration cap and a tolerance, **but a small residual does not bound the error in beta**
(error in gamma <= `||r|| / lambda_min+`, and weakly connected graphs hide error along the Fiedler
vector, which is the mode that moves beta; this is F1 again). So: use the Lanczos estimates of
lambda_min and lambda_max that CG gives for free (from its alpha/beta coefficients); stop on the
implied error bound relative to each variable's within-scale, and raise if the estimated condition
number exceeds ~1e10. On failure raise `RuntimeError` with iterations, residual, estimated kappa and a
hint (tolerance, cap, other method). Legacy MAP also raises.

### 9.4 FLOAT (C)
`DeprecationWarning` from the first patch; remove after step 3 (level-sized vectors make float32
pointless, and on DuckDB it only rounds inputs, F4).

### 9.5 Build order
1. **Patches on legacy MAP:** relative stopping rule (centre at the global mean; normalise by the
   within-scale, e.g. SD after the first sweep, not the raw SD, which includes FE variation and leaves
   low-within-variance regressors under-converged; note a step-size rule still understates the error by
   ~1/(1-rho)); raise on non-convergence; nested-FE removal moved into the transformer (the existing
   `_compute_fe_nesting_for_table` lives on the estimator, runs on the demeaned table, and numpy never
   sets `_fe_level_counts`; keep the parent in `fe_cols` so `len(fe_cols)` and dfk are unchanged;
   FE-in-cluster nesting must not be dropped from the sweep); FLOAT deprecation. Dropped: fused
   convergence check (DuckDB-only, ~2-3%) and FE-order default, since MAP is being deleted. These
   changes also hit `Duck2SLS.py:479` and `DuckMediation.py:807`; add tests for both.
2. **Cell table + components + direct solver + dispatcher skeleton + post-solve checks.**
3. **PCG in memory** (3+ FEs, zero-diagonal handling, projection, Lanczos bound); remove FLOAT.
4. **PCG with SQL matvec**, prototyped at 30-100M rows first (least evidence).
5. **Delete row-space MAP**, conditional on step 4 succeeding.

### 9.6 Validation additions
Everything in section 6 "Validation", plus: every engine against every other on the same data
(both `demean_backend` values); dispatcher picks the expected path on balanced, staggered,
two-large-FE and 3-FE panels; weakly connected graph (F1) either converges or raises, never a wrong
beta; zero-diagonal case (`remove_singletons=False`, several rows per cell, level nested inside one
other level); disconnected components with the df rule; centred vs uncentred data with mean >> SD
(temperature in K); absorbed regressor `a_i + b_t`; 2SLS and Mediation on the new paths; a
standalone transformer test with NaN.

### 9.7 Known unknowns (after section 10 experiments)
Dispatcher thresholds on real hardware beyond this 8-core/16 GB Mac (section 10 gives first values);
the banded-direct rule for path-like graphs with R > 10k (section 10.5, not yet prototyped); SQL-PCG
out of core beyond RAM (nothing above 100M cells run); a real preconditioner better than Jacobi is not
needed on any shape tested; HC2/HC3 with FE (still
rejected in `vcov.py`; feasible only on the direct path as `h = x~'(X~'X~)^-1 x~ + 1/n_i + u'A^+u`,
and pyfixest rejects them too, so keep the rejection).

### 9.8 Done criteria
- Steps 1-5 landed, each as its own commit with tests (conventional commit style of the repo).
- Performance gates: 3M-row staggered panel (`perf2.py`/`proto.py`) from ~460 s to a few seconds;
  random-missing panel no slower; no regression on balanced panels.
- Agreement with pyfixest to 1e-8 on beta and iid/HC1/CRV1 SEs across the 9.6 cases, both backends.
- `demean_method` exposed in results and documented, with the `demean_method` override and the new
  raise-on-nonconvergence behaviour in the changelog (user-visible API change, as are FLOAT's
  deprecation/removal and the rank/collinearity behaviour already shipped in `1c1b989`).

---

## 10. Risk-closing experiments (2026-12-04)

All synthetic, 8-core / 16 GB Mac, DuckDB 2.0.1, scipy 1.18. Scripts in `notes/demeaning-experiments/`:
`pcg1.py`, `dense1.py`, `sparse1.py`, `sqlmv1.py`. *Measured* unless marked.

### 10.1 PCG iteration counts (Jacobi, k=7 right-hand sides in one block, to relative residual 1e-12)
Reference beta from a dense min-norm solve of the same reduced system.

| shape | n | reduced R | iterations | beta rel. error at end |
|---|---|---|---|---|
| random 15% missing, 150k pix x 25 yrs | 3.2M | 25 | 3 | 1e-14 |
| staggered 5-yr windows, 600k pix x 40 yrs | 3.0M | 40 | 20 (MAP: ~1,100 sweeps) | 1e-14 |
| worker-firm, 2 blocks, 300 / 30 / 3 cross-block movers | 0.5M | 2,000 | 11 / 12 / 13 | 3e-15 |
| 3 FEs: pix + year + 50-level crop (eliminate pix) | 1.6M | 90 | 15 | 2e-15 |
| path graph, 2-period windows over 200 periods | 1.0M | 200 | 199 | 5e-15 |
| path graph, 2-period windows over 1,000 periods | 1.0M | 1,000 | 999 | 5e-15 |

Findings:
- Weak connectivity does **not** hurt PCG here: the worker-firm case with 3 movers has kappa(A) = 5e4
  (the F1 failure for MAP) but converges in 13 iterations, because the bad eigenvalue is isolated and CG
  removes it early. Cost is set by the *number of distinct eigenvalues clusters*, not by kappa alone.
- **Worst case is a path graph** (long chains of overlapping windows): CG needs about R iterations
  (exact termination at R). That is exactly where the direct solve is cheapest (R small), so the
  dispatcher must send small-R problems to the direct path first (10.5).
- Beta error was always <= the relative residual (typically 10-100x smaller), but this is empirical,
  not a bound.
- **The Lanczos kappa estimate underestimates** (path R=1,000: estimate 5.1e4 vs true 4.2e5, Ritz values
  overestimate lambda_min, as expected). So section 9.3's error bound must be a *warning signal*, not
  a guarantee; keep the post-solve check `max |D'x~|` from the final pass (9.1 item 7) as the real
  guard, and the iteration cap as the raise condition.

### 10.2 Direct solve cost (dense Cholesky vs SVD lstsq; sparse LU)
| R | Cholesky | SVD `lstsq` |
|---|---|---|
| 1,000 | 0.03 s | 0.25 s |
| 2,500 | 0.16 s | 4.2 s |
| 5,000 | 0.9 s | 32.6 s |
| 10,000 | 5.5 s (0.8 GB) | not run |
| 20,000 | 50 s (3.2 GB) | not run |

SVD `lstsq` is unusable above a few thousand levels: **section 9.1's "no SVD `lstsq`" is confirmed.**
Sparse `splu` on a banded (path-like) A: 0.01 s at R=10k, 0.07 s at 100k, 0.7 s at 1M. On a random
worker-firm graph (R=5k, nnz(A)=1.9M) `splu` took 14.7 s with 25M fill-in versus Jacobi-CG 14
iterations in <0.1 s; larger random cases (R=20k, 100k) were not completed. So sparse LU only pays on
low-fill (banded/path-like) structure, and PCG wins on expander-like graphs.

### 10.3 SQL matvec out of core (cell table codes + count, k=7, one matvec = two scans)
| cells | table order | matvec |
|---|---|---|
| 30M | clustered by pixel | 1.8 s |
| 30M | shuffled | 5.5 s |
| 100M | clustered by pixel | 8-13 s |
| 100M | shuffled | 61-116 s (memory pressure, 20M-group aggregate) |

**The cell table must be written clustered by the eliminated FE** (one `ORDER BY` at build time):
about 10x at 100M cells. At that cost a 20-iteration staggered solve at 100M cells is a few minutes,
versus ~4 h estimated for MAP at 100M (0.22 s/step at 3M extrapolated linearly, 1,100 sweeps x 2
FEs: *reasoned*). Nothing above 100M cells or beyond RAM was run; at 1e9 expect ~10x this per
iteration and possible spilling.

### 10.4 What stays reasoned
HC2/HC3 on the direct path; SQL-PCG beyond RAM; PCG on a graph with many clustered small eigenvalues
(grid-like, e.g. 2-D geography x time) was not tested.

### 10.5 Amendments to section 9 (apply in the build)
1. **Dispatcher order:** (a) existing exact paths; (b) **R <= ~10k levels after elimination: dense
   Cholesky** (<= 5.5 s, 0.8 GB; cap at ~20k by memory, 50 s), with the component-pinning from 9.1,
   which also covers path graphs; (c) R > 10k: if reverse Cuthill-McKee bandwidth `b` of A is small
   (`R*b^2` within budget), banded Cholesky (*to prototype*: the criterion is proposed, not run);
   (d) otherwise PCG, in memory if the cell table fits, else SQL.
2. **Cell table clustered by the eliminated FE** (10.3), both for the in-memory build and the SQL path.
3. **PCG iteration cap:** default about `max(200, 2*R)` bounded by a cost budget, since the path-graph worst
   case needs ~R iterations; raise on cap with the iteration count and the estimated condition number as
   a hint.
4. **Error control:** the Lanczos estimate is advisory (10.1); the guarantee comes from the post-solve
   `max |D'x~|` check, which must be on for every path.
5. Treat 3 iterations (balanced-like) to 20 (staggered) as the expected PCG range for the shapes in
   the plan's performance gates; add the path-graph and 3-FE cases as regression tests with fixed
   expected iteration counts (loose bounds).

## 11. Build status
- Step 4 (SQL-PCG, `_run_sql_pcg`, `demean_method="pcg-sql"`) landed: the CG loop is the shared `two_way_solve.pcg`; the matvec is two scans of a cell table clustered by the eliminated FE.
- Step 5 (delete full MAP, nested-component decomposition **D2**, and `residual_type="FLOAT"`) executed after R1–R3 passed below.

## 12. sciCORE Benchmark Verdict (R1–R3, 2026-12-09)

Evaluated on `configs/demean.json` (`demean-night`, 54 scenarios across `crossover`, `shapes`, `models`, `ooc_demean`) and `configs/ooc.json` (`ooc-20261209`, 100M rows across `192..2 GB`):

- **R1 (no regression):** **PASS.** On `random_missing` (1M/10M rows, 15%/40%, `duckdb`/`numpy`), `duckreg / duckreg-map` = `0.971x–1.009x`. On `crossover` (`staggered`, `T=40`): `0.60x–0.65x` at `W=20`, `0.13x–0.15x` at `W=10`, `0.027x–0.035x` at `W=5`; `duckreg` succeeds in `2.7–3.8 s` at `W=3,2` where `duckreg-map` fails convergence. At `W=40` (balanced), both arms hit the exact balanced Cartesian 1-pass shortcut (`0.997x` DuckDB, `1.109x` NumPy with overlapping IQRs `[1.52..1.57]` vs `[1.36..1.57]`).
- **R2 (no new failures):** **PASS.** `duckreg` succeeded on 100% of scenarios (`184/184` fit records, all validated pairs `valid` to `1e-6`), while `duckreg-map` failed convergence on `W=2,3`, `workfirm` (`m=3,30,300`), and `ooc_demean workfirm 192 GB`.
- **R3 (out of core):** **PASS.** On `ooc_demean` (`N=100M`, `192/32/16/8/4 GB`), `duckreg` succeeded on all 10/10 cells (`staggered` 8 GB and 4 GB via `pcg-sql` in `1095.2 s` / `5.39 GB` RSS and `1304.2 s` / `2.82 GB` RSS, `valid`), while `duckreg-map` finished only `staggered 192/32 GB` (`13,112 s`, `11,448 s`) and timed out or failed on the remaining 8 cells.
- **Calibration (`resources.py`):** 100M-row `ooc-20261209` vs `ooc-cal-mem` runs established `C_MAP = 4.0`, `C_POOLED = 1.5`, and `MEM_FRACTION = 0.55` (`ooc_low_fe` `pooled`/`fe`/`iv` and `ooc_high_fe` `fe` all succeeded down to `2 GB`, RSS `1.13–1.41 GB`).
