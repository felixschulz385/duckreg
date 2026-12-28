# Absorbing fixed effects

Status: built (v0.6.0, tuned in v0.7.0, on the engine core since v0.8.0). Three or more effects are solved exactly since v0.8.0.
Last checked against the code: 2026-12-27.

## 1. Purpose

Remove one or more fixed effects from the outcome and the regressors, so that OLS on the result gives the same slopes as OLS with one dummy per level.

## 2. Definition

Let `V` be the N x k matrix of outcome and regressors and `D = [D1 ... Dm]` the dummies of all effects. The result is the residual of a regression of each column on `D`:

```
V* = V - D (D'D)^- D'V          ^- is any generalized inverse
```

`V*` is unique, the coefficients on `D` are not. Equivalent statement, used as the check: every group mean of `V*` is zero, for every effect.

## 3. Sample

Rows are dropped in this order:

1. Rows where `subset` is not true, or where a column used by the model is missing or not finite. This includes clusters and the parent named in `child %in% parent`.
2. Rows where a computed term is not finite, such as `log` of zero. A warning gives the number.
3. Singletons: rows that are alone in a level of any effect.
   - `iterative` (default): repeat until none is left, because dropping a row can create a new singleton.
   - `one_pass`: check all effects once.
   - `remove_singletons=False`: keep them.

A declared nesting `child %in% parent` is then checked. If a child level has more than one parent level, the fit stops with an error.

## 4. Algorithm

**Effects that add nothing are skipped.** If every level of effect F lies within one level of effect P, the dummies of P are sums of those of F, so P is not swept. It still counts for the [degrees of freedom](variance.md#5-degrees-of-freedom).

Then the first case that applies is used:

| Case | Method | Engine |
|---|---|---|
| One effect left | subtract group means, exact | both |
| Complete balanced panel | closed form, exact | DuckDB; NumPy for OLS |
| At most 2,000 levels outside the largest effect, solve fits in memory | exact: eliminate the largest effect, solve the rest by pivoted Cholesky | both |
| More levels, solve fits in memory | eliminate the largest effect, solve the rest by conjugate gradients with a diagonal preconditioner | both |
| Solve does not fit in memory, OLS | conjugate gradients in SQL, out of core | DuckDB |
| Solve does not fit in memory, 2SLS and mediation | up to 8 rounds of alternating group means; if they do not converge, conjugate gradients in SQL, out of core | DuckDB |

NumPy always solves in memory.

**Alternating means** stop early in two cases: they have converged, or the change from round 2 to round 3 shows that 8 rounds will not be enough. They run only before the solve in SQL, which is slow. A solve in memory takes less time than the rounds.

**Eliminating the largest effect** `D1` leaves this system in the levels of the others, `Dr = [D2 ... Dm]`:

```
A = Dr'Dr - N' diag(1/n1) N      N = D1'Dr, the cell counts; n1 = rows per level of D1
b = Dr'(x - group means of x by D1)
solve A g = b            exact, or conjugate gradients
t = x - Dr g
result = t - group means of t by D1
```

`Dr'Dr` and `N` are sparse tables of counts per pair of levels, so an iteration of conjugate gradients does not pass over the rows. DuckDB counts the rows per combination of levels once, in a table of cells. If the counts per pair of levels fit in memory, DuckDB uses the same solver as NumPy. Otherwise each iteration is a query on the table of cells.

DuckDB solves in memory if the estimated need is at most 45% of its memory limit:

```
64 bytes x sum over pairs of effects of min(N, L_f x L_g)
  + 16 bytes x R^2            exact solve
  + 16 bytes x L_1 x k        conjugate gradients
```

`L_f` is the number of levels of effect f, `L_1` that of the largest effect, `R` the number of levels outside it and `k` the number of columns.

`A` is singular. In the exact solve, pivoted Cholesky finds the levels that the others determine and fixes them at zero. With conjugate gradients, levels that the largest effect already determines are fixed at zero.

## 5. Numerics

| Quantity | Limit | Relative to |
|---|---|---|
| Group means after alternating rounds | `tolerance`, default 1e-8 | standard deviation of the column after the first round |
| Group means after the exact or iterative solve | `tolerance` | standard deviation of the column before absorption |
| Stopping rule of conjugate gradients | 0.1 x `tolerance` | standard deviation before absorption, per level mean |
| Level counted as already determined, both solvers | 1e-10 | number of rows in the level |
| Iterations of conjugate gradients | the larger of 200 and twice the number of levels left, unless `max_iterations` is set | |

The two solvers work on columns with their mean subtracted. If they do not reach the tolerance, the fit stops with an error.

The sum of squares of each regressor before absorption is kept. A regressor whose sum of squares falls below `collin_tol` (default 1e-12) of that value is treated as absorbed and dropped.

## 6. Special cases

| Case | Result |
|---|---|
| Regressor constant within an effect | dropped with a warning |
| All regressors absorbed | error |
| No row left after dropping singletons | error |
| Two effects with a one-to-one relation | one of them is skipped |
| Graph of the effects falls into several parts, or an effect appears twice | exact, one level fixed per undetermined direction |
| `drop_constant_variables=True` | constant columns are set to zero and not swept (2SLS and mediation; OLS drops them as collinear) |
| Fixed effects without a regressor | error |

## 7. Differences

- `fixest` and `pyfixest` iterate until the values change little. We check the remaining group means, which are zero in the exact solution.
- For 2SLS and mediation, only the DuckDB engine has the balanced-panel shortcut. NumPy reaches the same result with the exact or iterative solve.
- `fe_method="mundlak"` does not absorb. It adds group means as regressors, for balanced panels only.

## 8. Checks

- Regression on dummies: `test_two_way_solve.py::test_matches_dummy_regression`, six difficult graphs with both solvers in memory; `::test_duckdb_matches_dummy_regression`, the same graphs with all three solvers of DuckDB
- `pyfixest`: `::test_staggered_panel_matches_pyfixest`, `::test_three_fe_numpy_matches_pyfixest`
- Conjugate gradients in SQL against NumPy: `::test_duckdb_sql_pcg_matches_numpy`
- Compiled core against the Python core: `rust/tests/`
- Choice of the solver by memory: `::test_solver_choice_by_memory`
- Repeated runs: `benchmarks/stress_solver.py` repeats the exact solve and saves the input if a run fails
- Weakly connected effects: `::test_weakly_connected_graph_exact_at_any_scale`
- Singletons: `test_engine_contract.py::test_singletons`, `test_fe_demean.py::TestSingletonRemovalDemean`
- Nested effects: `test_fe_demean.py::test_nested_fe_dropped_from_sweeps`, `::test_nested_formula_matches_plain_absorption`
- Trial rounds only before the solve in SQL: `test_perf_batch3.py::test_s5_solve_in_memory_runs_without_sweeps`, `::test_s5_early_probe_abort_on_staggered_panel`
- Absorbed regressors: `test_econ_audit_batch1.py::test_near_balanced_2fe_probe_drops_absorbed_sum`, `::test_3fe_pcg_drops_absorbed_sum`
- Balanced panel: `test_fe_demean.py::TestDuckDBMemoryBehavior::test_balanced_cartesian_shortcut_matches_solver`

Code for OLS: `absorb.rs` (DuckDB), `arrays.rs` (in memory) and `linalg.rs` in `rust/core/src/`. For 2SLS and mediation: `two_way_solve.py`, `numpy_demean.py` and `iterative_demean.py` in `omnireg/core/transformers/`, called by `absorb` of each engine. The [demeaning plan](../development/archive/demeaning-plan.md) keeps the original experiments.
