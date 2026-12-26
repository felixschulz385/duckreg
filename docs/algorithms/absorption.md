# Absorbing fixed effects

Status: current method built (v0.6.0, tuned in v0.7.0, on the engine core since v0.8.0). The [next solver](#next-solver) is decided and planned in the [roadmap](../development/roadmap.md).
Last checked against the code: 2026-12-26.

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
| Complete balanced panel | closed form, exact | DuckDB |
| Any other | up to 8 rounds of alternating group means | both |
| Not converged, two effects, the smaller has at most 2,000 levels | exact: eliminate the larger effect, solve the rest by Cholesky | both; DuckDB only if the solve fits in memory |
| Not converged, all others | eliminate the largest effect, solve the rest by conjugate gradients with a diagonal preconditioner | NumPy in memory; DuckDB in SQL, out of core |

**Alternating means** stop early in two cases: they have converged, or the change from round 2 to round 3 shows that 8 rounds will not be enough.

**Eliminating the largest effect** `D1` leaves this system in the levels of the others, `Dr = [D2 ... Dm]`:

```
A = Dr'Dr - N' diag(1/n1) N      N = D1'Dr, the cell counts; n1 = rows per level of D1
b = Dr'(x - group means of x by D1)
solve A g = b
t = x - Dr g
result = t - group means of t by D1
```

`A` is singular. In the exact solve, one level per connected component is fixed at zero. With conjugate gradients, levels that the largest effect already determines are fixed at zero.

## 5. Numerics

| Quantity | Limit | Relative to |
|---|---|---|
| Group means after alternating rounds | `tolerance`, default 1e-8 | standard deviation of the column after the first round |
| Group means after the exact or iterative solve | `tolerance` | standard deviation of the column before absorption |
| Stopping rule of conjugate gradients | 0.1 x `tolerance` | standard deviation before absorption, per level mean |
| Level counted as already determined | 1e-10 | number of rows in the level |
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
| Graph of the two effects falls into several parts | exact, one level fixed per part |
| `drop_constant_variables=True` | constant columns are set to zero and not swept |
| Fixed effects without a regressor | error |

## 7. Differences

- `fixest` and `pyfixest` iterate until the values change little. We check the remaining group means, which are zero in the exact solution.
- The balanced-panel shortcut exists only in the DuckDB engine. NumPy reaches the same result with alternating means.
- `fe_method="mundlak"` does not absorb. It adds group means as regressors, for balanced panels only.

## 8. Checks

- Regression on dummies: `test_two_way_solve.py::test_matches_dummy_regression`, `::test_pcg_matches_dummy_regression`
- `pyfixest`: `::test_staggered_panel_matches_pyfixest`, `::test_three_fe_numpy_matches_pyfixest`, `::test_duckdb_sql_pcg_matches_numpy_and_pyfixest`
- Weakly connected effects: `::test_weakly_connected_graph_exact_at_any_scale`
- Singletons: `test_engine_contract.py::test_singletons`, `test_fe_demean.py::TestSingletonRemovalDemean`
- Nested effects: `test_fe_demean.py::test_nested_fe_dropped_from_sweeps`, `::test_nested_formula_matches_plain_absorption`
- Absorbed regressors: `test_econ_audit_batch1.py::test_near_balanced_2fe_probe_drops_absorbed_sum`, `::test_3fe_pcg_drops_absorbed_sum`
- Balanced panel: `test_fe_demean.py::TestDuckDBMemoryBehavior::test_balanced_cartesian_shortcut_matches_solver`

Code: `two_way_solve.py`, `numpy_demean.py` and `iterative_demean.py` in `duckreg/core/transformers/`, called by `absorb` of each engine. The [demeaning plan](../development/archive/demeaning-plan.md) keeps the original experiments.

## Next solver

Today the three-way case in memory applies the iterative solver to all rows. But after removing the largest fixed effect, the system has only as many unknowns as the other effects have levels. If that number is small, it can be solved exactly. We already do this for two effects; the same algebra holds for more.

```
Input:  effects D1 (most levels), D2..Dm; columns V; limit Rmax = 2000
Dr <- [D2 ... Dm]                     sparse, one 1 per row and effect
x  <- V - mean(V)
N  <- D1' Dr                          cell counts, sparse
A  <- Dr' Dr - N' diag(1/n1) N        R x R, R = levels in D2..Dm
b  <- Dr' x  - N' diag(1/n1) D1' x
if R <= Rmax:  g <- pseudo-inverse(A) b            exact
else:          g <- preconditioned CG on A g = b   product with A uses Dr'Dr and N, not the rows
t  <- x - Dr g
return t - (group means of t by D1)
check: all group means of the result are below tolerance
```

Two changes bring the gain: the exact solution for three or more effects, and products with small sparse matrices where the iterative solver used all rows. Measured times are in the [Rust note](../development/design/rust-backend.md#where-the-time-goes).
