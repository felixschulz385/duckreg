# Plan: the faster solver for fixed effects

Date: 2026-12-26, updated 2026-12-27. Status: **both pull requests built.** The [stop rule](../roadmap.md#v080-exchangeable-engines) is passed.

## Result to expect

In memory, a three-way panel with 1M rows takes about 1.1 s in the solver instead of 13 to 15 s. The [method](../../algorithms/absorption.md#4-algorithm): solve exactly for three or more effects, and iterate on small sparse matrices where today every step passes over all rows.

Solver time for 1M rows, 200,000 units and 7 columns on an 8-core Intel Mac that was also doing other work (best of three runs, except one run for today's three-way solver):

| Panel | Today | Prototype | Peak memory today | Peak memory, prototype |
|---|---|---|---|---|
| Two-way, 5 periods per unit | 0.9 s | 0.4 to 0.6 s | 306 MB | 194 MB |
| Workers and 10,000 firms, few movers | 3.5 to 3.9 s | 1.0 to 1.1 s | 253 MB | 194 MB |
| Three-way, 5 periods per unit | 13.4 to 14.6 s | 1.1 to 1.5 s | 250 MB | 208 MB |

With the solver shares in the [Rust note](rust-backend.md#where-the-time-goes), a full fit should be roughly 1.2, 1.8 and 3.7 times as fast. That is an estimate.

## What the tests for this plan changed

- **Use pivoted Cholesky for the exact solve, for two effects and more.** The first prototype used an eigenvalue decomposition, which takes 1.4 s at the limit of 2,000 levels. Pivoted Cholesky takes 0.1 s and finds the undetermined levels itself, so the search for connected components is no longer needed. It matched a regression on dummies within 1e-8 on six small difficult graphs, among them separate blocks, a repeated effect and two blocks joined by three movers.
- **Build the small matrices from pairs of codes.** The first prototype stored a sparse matrix with one line per row of data and needed 353 MB on the three-way panel, more than today's solver. The memory in the table was measured with cell counts from sorted pairs of codes.
- **Keep forming the right-hand side from demeaned rows**, as the code does now. Subtracting totals was equally accurate in these tests and up to 0.15 s faster, which is too little to give up the protection against rounding.

## Pull request 1: in memory

| File | Change |
|---|---|
| `duckreg/core/transformers/two_way_solve.py` | One function `demean_reduced(codes, values, ...)` replaces `demean_two_way` and `demean_pcg`. `solve_reduced` takes the finished system and uses pivoted Cholesky (`scipy.linalg.lapack.dpstrf`). `pcg` stays as it is. |
| `duckreg/core/transformers/iterative_demean.py` | `_run_direct_two_way` builds the system for the new `solve_reduced`. No other change. |
| `duckreg/core/transformers/numpy_demean.py` | `absorb_arrays` calls the one function. The choice between exact and iterative depends on the total number of levels outside the largest effect. |
| `docs/algorithms/absorption.md` | The "next solver" becomes the current method; table of cases, numerics and checks follow. |

`absorb_arrays` serves OLS and fixed effects through the array engine, and 2SLS and mediation through `NumpyDemeanTransformer`. All of them get the new solver at once. Names reported as `demean_method` stay, but a three-way fit in memory with at most 2,000 remaining levels reports `direct` instead of `pcg-memory`.

Tests to change:

- `test_three_fe_numpy_matches_pyfixest` and the three-way case in `test_econ_audit_batch1.py` expect `pcg-memory`; they will get `direct`.
- `test_s6_sql_pcg_grouping_sets_3fe_and_4fe_with_level_nested` compares the SQL solver with the one in memory; it keeps its purpose with `direct` on the memory side.
- Tests that import `demean_two_way` or `demean_pcg` move to the new function.

Tests to add: the six difficult graphs against a regression on dummies, once with the exact and once with the iterative solver.

### Result

Same panels and Mac as above, best of three runs (one for the old three-way solver). Peak memory is what the solver allocates.

| Panel | Before | Now | Peak memory before | Peak memory now |
|---|---|---|---|---|
| Two-way, 5 periods per unit | 0.78 s | 0.45 s | 306 MB | 119 MB |
| Workers and 10,000 firms, few movers | 3.60 s | 0.90 s | 253 MB | 121 MB |
| Three-way, 5 periods per unit | 13.3 s | 1.04 s | 250 MB | 159 MB |

Old and new results differ by at most 1.3e-9. Memory is below the prototype's because the rows are processed one column at a time.

Repeated runs of the two-way panel, all without a failure: 10,000 on sciCORE with 1M rows; on the Mac 10,200 with 100,000 rows and 300 with 1M rows.

## Pull request 2: DuckDB

Today the exact solve and the iterative solve are two long methods that repeat the same steps: number the levels, count the cells, form the right-hand side, write the result, check the group means. They become one method with three ways to solve the small system:

1. The table of cells fits in memory and at most 2,000 levels remain: exact, now also for three or more effects.
2. The table fits, but more levels remain: iterate with the sparse matrices in memory.
3. The table does not fit: iterate in SQL, as today.

Way 3 stays as it is, because it is what makes very large effects possible with little memory. Today's memory check counts 64 bytes per row and allows 45% of DuckDB's limit. It must grow with the number of effects. The tests that expect `pcg-sql` on small data then need a tight memory limit to reach it.

### Result

At 10M rows, OLS fits that need the solver take 11 to 16% less time than v0.7.0 on DuckDB and 7 to 37% less on NumPy, and no case is more than 2% slower. At 100M rows, the staggered panel still finishes at 8 and 4 GB. The comparison covers all changes to the core since v0.7.0, not the solver alone. Tables: [benchmark results](../benchmark-results.md#v080-the-faster-solver-at-10m-rows).

## Done when

- The test suite passes, and coefficients and standard errors match `pyfixest` within the tolerances the tests use now.
- In memory, the solver takes at most half of today's time on the last two panels above, and no more memory on any of the three.
- Full fits on the three-way and the mobility panel with 10M rows on sciCORE are faster than v0.7.0, and no other case of that benchmark is more than 10% slower. Old and new run alternately on the same node, on its own disk.
- The 100M-row staggered panel at 8 and 4 GB (`ooc_demean`) still finishes.

The package `within` ([Rust note](rust-backend.md#when-to-look-again)) was not run. In DuckDB fits with 2M rows on the Mac, solving the small system takes 7 to 15% of the time, so a faster solver there cannot make a full fit twice as fast.

## Open points

- **One unexplained error.** While preparing this plan, `demean_two_way` stopped once with "direct two-way solve left relative group means 1.19e+00" on the two-way panel above. The final check caught it, so no wrong result was returned. The same call then succeeded in about 3,500 further runs, about 110 of them on that panel and the rest on a smaller one, and the cause is unknown. The new solver did not show it in [20,500 runs](#result). `benchmarks/stress_solver.py` repeats the test and saves the inputs if a run fails.
- **Accuracy with very large unit effects.** The iterative solver measures its tolerance against the spread of a column before absorption. If unit effects vary 1e6 times as much as the remaining noise, the result is off by about 1e-4 of its standard deviation in a panel of 100,000 rows, and by up to 0.2 in the prototype's mobility panel with 1M rows. At 1e4 times it was 1e-6 in the smaller panel. This rule is not new, and the plan does not change it.

## Not part of this

Weights (v0.8.1), a better preconditioner for the iterative solver, and moving 2SLS to the new core.
