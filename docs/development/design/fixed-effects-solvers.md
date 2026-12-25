# How fixed effects are absorbed

Status: **current method built** (v0.6.0, tuned in v0.7.0); the [next solver](#next-solver) is decided and planned in the [roadmap](../roadmap.md).

This page describes the method. The [demeaning plan](../archive/demeaning-plan.md) keeps the original findings, experiments and benchmark verdict.

## Current method

Both backends first drop rows with missing values and singletons, then drop effects that are nested in a finer effect. Constant columns are skipped. Then the first case that applies is used:

| Case | Method | Backend |
|---|---|---|
| One effect left | subtract group means, exact | both |
| Complete balanced panel | closed form, exact | DuckDB |
| Any other | up to 8 rounds of alternating group means. Stops early if they converge, or if the first three rounds show they will not | both |
| Not converged, two effects, smaller one has at most 2,000 levels | exact: eliminate the larger effect, solve the rest by Cholesky | both; DuckDB only if the solve fits in memory |
| Not converged, all others | eliminate the largest effect, solve the rest by conjugate gradients with a diagonal preconditioner | NumPy in memory; DuckDB in SQL, out of core |

**Accuracy.** Tolerances are relative to the spread of each column. The direct and iterative solvers check all remaining group means at the end and raise an error if one is too large. There is no silent non-convergence.

**Code:** `two_way_solve.py`, `numpy_demean.py` and `iterative_demean.py` in `duckreg/core/transformers/`; the choice of backend is in `fe_prep.py`.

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

Two changes bring the gain: the exact solution for three or more effects, and products with small sparse matrices where the iterative solver used all rows. Measured times are in the [Rust note](rust-backend.md#where-the-time-goes).
