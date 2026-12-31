# Plan: a compiled core for Python, R and Julia

Date: 2026-12-28, updated 2026-12-29. Status: **decided.** The core is written in Rust and becomes v0.9.0. The [progress](#progress-of-step-1) is recorded below, the order of work is in the [roadmap](../roadmap.md).

## Purpose

R and Julia users could fit models without Python in the background, and all three languages would run the same code. This is way B in the [plan for v0.8.0](../archive/exchangeable-engines.md#languages). Speed is not the reason, see the [Rust note](rust-backend.md).

## Size

Lines of Python in `omnireg/` today, without blank lines and full-line comments:

| Part | Lines | Moves to the core |
|---|---:|---|
| Estimators | 2,700 | yes |
| Solvers for fixed effects | 1,800 | yes |
| Engines and their contract | 1,450 | yes |
| Formula parser and model description | 1,350 | yes |
| Standard errors and linear algebra | 750 | yes |
| Loaders, connections, memory limits | 450 | yes |
| Results, printing, `ols()` | 1,500 | no, each language has its own |

The part that moves has 8,500 lines. A rough guess for the new code is 9,000 to 13,000 lines, plus 1,000 to 2,000 to connect the three languages.

## Design

```
 Python        R        Julia       formula text, data, printing
     \         |         /
      C interface                   plain data and Arrow
               |
        compiled core               parser, planner, estimators, solvers, inference
               |
     SQL through the DuckDB connection of the calling language
```

- **The core does not contain DuckDB.** It writes SQL, and the calling language runs it on its own DuckDB connection. `SQLEngine` already needs only `execute`, `register` and `unregister` from a connection, plus fetching results. This keeps builds small. It also works in R, see [the test](#test-our-sql-on-a-duckdb-connection-in-r).
- **Arrays:** the core also needs an engine for data in memory, because small fits are much faster without DuckDB. It replaces the NumPy engine.
- **Engine contract:** unchanged. The [algorithm definitions](../../algorithms/) are the specification.

## Language: Rust

Decided on 2026-12-28. An earlier version of this plan preferred C++.

| Option | Gain | Cost |
|---|---|---|
| **Rust with a C interface (chosen)** | The compiler catches most memory errors. Good package tools. Well suited to a parser, a planner and SQL generation, which are a large part of the code | CRAN builds need Rust, and dependencies [should be bundled](https://cloud.r-project.org/web/packages/using_rust.html), which makes the package larger |
| C++ with a C interface | R's usual build tools compile it. Eigen covers sparse and dense matrices | Memory errors are easier to make |

We expect no difference in speed between the two. `within`, a Rust solver for fixed effects under the MIT licence, already has an [R package](https://py-econometrics.r-universe.dev/withinr). It shows that the route to R works, and it is a candidate for the solver in memory.

Open: whether the package with bundled dependencies stays within CRAN's size limit. The trial measures it.

## Test: our SQL on a DuckDB connection in R

**R runs the SQL of our fits on its own DuckDB connection and returns the same numbers, at a small extra cost in time.** Tested on 2026-12-28.

We recorded every query and every registered table of three fits in Python and ran them again from R and from Python. Seconds, two runs each:

| Fit, 500,000 rows | Queries | Python | R |
|---|---:|---:|---:|
| OLS | 24 | 0.13, 0.13 | 0.25, 0.23 |
| Two-way fixed effects, direct solver | 54 | 0.80, 0.81 | 1.02, 0.92 |
| Two-way fixed effects, iterative solver in SQL, first part | 501 | 10.60, 10.75 | 11.51, 11.50 |

- **Results:** they agree to a relative difference below 1e-13. The exceptions are means and sums that are zero up to rounding, which differ by at most 7e-9 in absolute terms.
- **Errors and interrupts:** R reports a failed query as a normal error. Ctrl-C stops a running query at once. The connection still works after both.
- **Time per query:** 1.2 ms in R against 0.2 ms in Python for `SELECT 1`. The 501 queries of the iterative solver took 7 to 9% longer in R. The extra time per query should matter less as the queries themselves get longer; we did not test larger data.

The core has to respect two differences:

1. The number of rows that a `DELETE` removed comes from `dbExecute()` in R, and from the result of the query in Python. The interface needs a separate call for it.
2. R returns `BIGINT` as a double by default, so whole numbers above 2^53 lose digits. Large identifiers must stay in DuckDB or be fetched as text or `integer64`.

**Limits.** The queries came from a finished fit, so R did not steer the solver. No compiled code was involved: errors and interrupts that pass through Rust are still to be tested. One laptop, four threads, DuckDB 1.5.4 on both sides, no memory limit.

## Conditions for the port

These were the conditions of 2026-12-28. On the same day we decided to port at once, and on 2026-12-29 to finish the port before factor variables and weights, so that these are written only in Rust.

1. The thin R package has been released, and Python is a real obstacle for its users: they cannot install it, or they need a CRAN package that works without it.
2. Factor variables and weights are finished. Weights change the solvers and every variance, so porting earlier means porting twice.
3. The trial below passes.

If the conditions hold, the port comes before further estimators and standard errors. Each of those would otherwise be written in Python first and ported later.

## Trial

Pooled OLS and two-way fixed effects on DuckDB, with `iid`, `HC1` and `CRV1` errors. Input is the model description as JSON, so no parser is needed. It is called from Python and R and stays on its own branch. Rough guess: 3,000 to 4,000 lines.

It passes if

- coefficients and standard errors match the Python core within the tolerances of the current tests,
- 10M-row fits take at most 10% more time and memory than the Python core,
- R fits a model on a Parquet file without Python installed,
- errors and Ctrl-C during a query pass through Rust and leave the connection usable,
- the R source package, with its dependencies bundled, meets CRAN's size limit,
- CI builds it on Linux, macOS and Windows.

If it fails, the Python core and the thin packages stay.

### Results (28 December 2026)

The code is in `rust/` on `feature/rust-trial`: `core` (the shared core), `python` and `r` (the two bindings), `tests`.

Time and memory of the Rust core relative to the Python core, 10M rows, 5 regressors, 4 cores, 8 GB, median of 3 alternating pairs on one cluster node:

| Model | Python core | Time ratio | Memory ratio |
| --- | ---: | ---: | ---: |
| Pooled, `HC1` | 2.1 s | 0.79 | 0.99 |
| Pooled, clustered | 2.1 s | 0.78 | 1.04 |
| Pooled, discrete regressors | 0.5 s | 0.67 | 1.00 |
| One fixed effect | 1.5 s | 0.86 | 0.92 |
| Two fixed effects, small | 2.8 s | 0.91 | 1.06 |
| Two fixed effects, 100,000 and 20,000 levels | 18.7 s | 0.69 | 0.93 |
| Two fixed effects, staggered panel | 8.6 s | 0.90 | 0.98 |

Coefficients and standard errors agree to 12 digits in all seven. At 2 GB, pooled OLS takes 0.79 of the time and 1.07 of the memory (6 pairs), and the small model with two fixed effects 0.81 and 1.00 (1 pair).

2,690 random small models with moderately scaled data were also compared. 10 differ by more than 1e-7: 6 contain collinear regressors that both cores fail to drop, and 4 are rounding. With badly scaled data (means of 1e6), 26 of 905 differ. Ill-conditioning is the likely cause, but not every case was examined.

The R source package is 0.7 MB with its dependencies bundled.

What the trial leaves open:

- **Solves that do not fit in memory.** The Rust core stops with an error. The Python core falls back to SQL, which it needed at 2 GB for the last two models in the table. The port has to add this.
- **Dense solve with 2,000 levels.** It takes about 0.7 s longer than LAPACK in the Python core. This shows at 1M rows (1.7 s against 1.0 s) and disappears at 10M.
- **Rust 1.101 and Rtools45.** On Windows, a Rust panic stops R when the package is built with Rust 1.101, because the linker in Rtools45 (binutils 2.43.1) mishandles the thread storage this version uses. Rust 1.100 works, and CI uses it.

## Port

Steps 1 to 3 were one pull request each. Steps 4 and 5 go into one pull request. Each step deletes the Python version it replaces.

1. OLS and fixed effects, on both engines, with all standard errors.
2. 2SLS.
3. Mediation.
4. Formula parser and choice of engine.
5. The R package calls the core directly and no longer needs Python. Then Julia.

### Progress of step 1

On branch `feature/rust-port-ols`, 28 December 2026. `ols()` uses the Rust core for OLS and fixed effects.

- [x] Every kind of standard error on DuckDB, with HC2, HC3 and two-way clustering.
- [x] Three or more fixed effects and declared nesting.
- [x] Solves that do not fit in memory. The iterative solver then keeps its data in DuckDB. It starts at once, while the Python core first tries up to eight sweeps over the rows.
- [x] Faster dense solve. A fit with 1M rows and 2,000 levels in the smaller effect takes 1.3 s, against 1.5 s in the Python core (laptop, 4 threads, median of 3).
- [x] Data in memory, without DuckDB, with one or two fixed effects. Fits with 1M rows took 11 to 32% of the time of the NumPy engine (laptop, median of 3).
- [x] Three or more fixed effects in memory.
- [x] Mundlak estimator, and access to the compressed data (`retain_compressed`).
- [x] The Python package calls the Rust core for OLS and fixed effects. Time of `ols()` against the Python core, 1M rows: 15 to 35% in memory, 84 to 103% on DuckDB (laptop, 4 threads, median of 3, pooled models and one to three effects). `rust/tests` compares the two cores.
- [x] Packaging, decided on 28 December 2026: `omnireg` stays one package and contains the core as `omnireg._core`. Each release has a wheel for Linux and Windows (x86-64) and for Intel and Apple Macs. One wheel serves every Python from 3.10 on. Other systems build from source and need Rust.

The Python function `fit_linear` and both engines stayed until step 3, because mediation used them.

`fe_order` and `drop_constant_variables` are not options of the Rust core. The solvers order the effects by size, and a constant column is dropped as collinear either way.

If an allocation fails inside the Rust core, the process stops and there is no `MemoryError`, so the automatic change to DuckDB does not happen. The memory estimate before the fit still sends large problems to DuckDB.

### Progress of step 2

29 December 2026. `ols()` uses the Rust core for 2SLS too.

- [x] First and second stage on both engines, with zero or more fixed effects and `iid`, `HC1` and clustered errors.
- [x] First-stage results and `retain_compressed` with the fitted values.
- [x] `fit_iv` in Python is deleted.

In 1,335 random small models, the two cores agree in all but one (163 of them give the same error in both). That one has 36 observations and fits exactly, so its first-stage F is rounding error in both.

Time of `ols()` against the Python core, 1M rows, one endogenous variable and two instruments (laptop, 4 threads, median of 3):

| Model | In memory | DuckDB |
| --- | ---: | ---: |
| Pooled, `HC1` | 0.19 | 1.00 |
| Pooled, clustered | 0.26 | 0.99 |
| One fixed effect, clustered | 0.38 | 0.81 |
| Two fixed effects, clustered | 0.36 | 0.76 |

`fe_order` and `drop_constant_variables` no longer affect 2SLS, as for OLS.

The comparison leaves out the first-stage F when the covariance matrix of the instruments' coefficients is singular. Both cores then reported a meaningless number. Now they report none, see [2SLS](../../algorithms/2sls.md#2-definition).

### Progress of step 3

29 December 2026. `ols()` uses the Rust core for every model.

- [x] Mediation on both engines, with zero or more fixed effects, controls and every kind of standard error, including the covariance between the equations under clustering.
- [x] `fit_mediation` in Python is deleted.
- [x] The Python engines, solvers and variance formulas are deleted. 1,355 of their results are saved in `rust/tests/reference.json.gz`, and the tests in `rust/tests` compare the Rust core with them. The file cannot be written again without the old code. SQLite, the example of another database, is gone too.

2,891 random small models were compared. The numbers differ in 2 models without mediators: where a variance is undefined, the standard error of the total indirect effect is 0 instead of `NaN`. In 14 more, both cores give an error, but with another text.

Time of `ols()` against the Python core, 1M rows, one exposure and two mediators (laptop, 4 threads, median of 3):

| Model | In memory | DuckDB |
| --- | ---: | ---: |
| Pooled, `HC1` | 0.16 | 0.97 |
| Pooled, clustered | 0.22 | 1.03 |
| One fixed effect, clustered | 0.53 | 0.84 |
| Two fixed effects, clustered | 0.38 | 0.87 |

`fe_order` and `drop_constant_variables` now have no effect in any model. `DuckMediation` accepts only the default small-sample correction, as the other estimators do.

### Progress of steps 4 and 5

29 December 2026, in one pull request.

- [x] Choice of the engine, plan for memory and disk, first-stage F.
- [x] Fits in memory of data that DuckDB reads. The core fetches the columns itself; DuckDB numbers the levels of keys that a floating-point number cannot hold.
- [x] Formula parser.
- [x] The [R package](r-package.md) calls the core without Python. Its tests compare it with `fixest`.
- [ ] Julia.

Time of `ols()` in memory for data that DuckDB reads, against the version before, 1M rows (laptop, median of 3):

| Model | Time ratio | Peak memory ratio |
| --- | ---: | ---: |
| Text and integer fixed effects | 0.53 | 0.72 |
| Two integer fixed effects | 1.22 | 1.00 |
| Text and integer merged into one effect | 0.60 | 0.74 |
| Pooled, `HC1` | 1.18 | 1.01 |

A column name that differs from another only in case, such as `X` next to `x`, gave the slope of the wrong column. It is now an error.

### Benchmarks before the release

30 December 2026, on sciCORE. Every model tested at 100M rows with 2 GB finishes. In paired runs on the code for the release, no median time is more than 3% above v0.8.0. 2SLS and mediation with large fixed effects at 100M rows and 2 GB take 11% and 7% less time (one pair each, 31 December 2026). OLS with large fixed effects has no paired run at 2 GB. All numbers are in the [benchmark results](../benchmark-results.md#v090-the-rust-core-against-v080-at-10m-rows).

## Risks

- **Calls between languages:** the iterative solver in SQL sends many queries. Errors and interrupts must pass through the core cleanly.
- **Upkeep:** builds for each platform and Python version, CRAN rules, and a second programming language for contributors.
- **Tests that use Python internals** must be rewritten. Their number is not known.
