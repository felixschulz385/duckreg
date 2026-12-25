# Would Rust help next to NumPy?

Date: 2026-12-25. Status: **recommendation, not yet decided.**

## Answer

**No, not now.** A better algorithm in SciPy gains more than a compiled solver would, without a build step. If a gap remains after that, use the existing Rust package `within` as an optional dependency before writing our own.

## Where the time goes

`duckreg` already runs mostly compiled code: DuckDB does the reading, grouping and out-of-core work in C++, and NumPy and SciPy call compiled routines. Rust could replace only the in-memory solver for fixed effects. It would not help the out-of-core path, which is what sets `duckreg` apart.

I timed that solver on three difficult panels: 1M rows, 200,000 units, 7 columns, 8-core Intel Mac, best of three runs. Seconds:

| Panel | Solver share of a full fit | NumPy today | SciPy prototype | `within` (Rust), 1 thread | `within`, 8 threads |
|---|:-:|:-:|:-:|:-:|:-:|
| Two-way, 5 periods per unit | 33% | 0.73 | **0.43** | 2.08 | 0.78 |
| Workers and 10,000 firms, few movers | 61% | 3.34 | **0.85** | 3.78 | 1.92 |
| Three-way, 5 periods per unit | 81% | 12.26 | **1.26** | 4.32 | 1.60 |

- All methods agree within 1e-7 standard deviations.
- `within` is version 0.4.0. The 8-thread column uses tolerance 1e-8, the 1-thread column 1e-10, so the two columns are not a pure thread comparison.
- The prototype's sparse products use one thread. Its small dense solve can use more.
- Peak memory of the prototype: 287, 301 and 353 MB, against 306, 253 and 250 MB today.

**Limits.** This is one laptop, one size and three panels. The prototype has not been tested on 10M rows, on weights or in the test suite.

## The better algorithm

Today the three-way case applies an iterative solver to all rows, one column at a time. But after removing the largest fixed effect, the system has only as many unknowns as the other effects have levels, here 1,100. That is small enough to solve exactly. We already do this for two effects; the same algebra holds for more.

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

Two changes bring the gain: the exact solution for three or more effects, and products with small sparse matrices where the iterative solver used all rows.

This note is about speed only. Sharing one core between Python, R and Julia is a separate argument for Rust, see [architecture.md](architecture.md#languages).

## Options

| Option | Gain | Cost |
|---|---|---|
| **A. SciPy solver (recommended)** | 1.7 to 9.7 times faster solver in the test | Small change in one file, no new dependency |
| B. `within` as an optional extra | Strong on very sparse networks, weights and varying slopes included | 3 MB package, still changing (0.4 to 0.5), used only in memory |
| C. Our own Rust core | Control over everything | Build system, wheels for each platform and Python version, a third implementation of each algorithm to keep equal, Rust knowledge for each contributor |

`pyfixest` has taken path C and B: about 1,000 lines of Rust for clustering, collinearity, singletons and panel standard errors, plus `within` as its default solver. It works in memory only, so its row loops are its bottleneck. Ours run in DuckDB.

## When to look again

After option A, run the difficult 10M-row benchmark on sciCORE against `within` with the same threads.

- `within` more than twice as fast on at least one panel, in a full fit: add option B.
- Our own Rust only if a feature we want has no SQL, NumPy or SciPy form that is fast enough, and no package offers it.
