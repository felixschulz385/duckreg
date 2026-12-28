# Plan: a compiled core for Python, R and Julia

Date: 2026-12-28. Status: **initial plan, not decided.** When the decision falls is in the [roadmap](../roadmap.md).

## Purpose

R and Julia users could fit models without Python in the background, and all three languages would run the same code. This is way B in the [architecture](architecture.md#languages). Speed is not the reason, see the [Rust note](rust-backend.md).

Until then, R and Julia use thin packages around the Python core. They keep their user interface if the core is replaced later.

## Size

Lines of Python in `duckreg/` today, without blank lines and full-line comments:

| Part | Lines | Moves to the core |
|---|---:|---|
| Estimators | 2,700 | yes |
| Solvers for fixed effects | 1,800 | yes |
| Engines and their contract | 1,450 | yes |
| Formula parser and model description | 1,350 | yes |
| Standard errors and linear algebra | 750 | yes |
| Loaders, connections, memory limits | 450 | yes |
| Results, printing, `duckreg()` | 1,500 | no, each language has its own |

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

- **The core does not contain DuckDB.** It writes SQL, and the calling language runs it on its own DuckDB connection. `SQLEngine` already needs only `execute`, `register` and `unregister` from a connection, plus fetching results. This keeps builds small. Whether it works equally well in R is the first thing to test.
- **Arrays:** the core also needs an engine for data in memory, because small fits are much faster without DuckDB. It replaces the NumPy engine.
- **Engine contract:** unchanged. The [algorithm definitions](../../algorithms/) are the specification.

## Which language?

| Option | Gain | Cost |
|---|---|---|
| **C++ with a C interface (preferred for the trial)** | R's usual build tools compile it. Eigen covers sparse and dense matrices | Memory errors are easier to make |
| Rust with a C interface | Safer memory handling, good package tools | CRAN builds need Rust, and dependencies [should be bundled](https://cloud.r-project.org/web/packages/using_rust.html), which makes the package larger |

## Conditions for starting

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
- CI builds it on Linux, macOS and Windows.

If it fails, the Python core and the thin packages stay.

## Port

One pull request per step. Each deletes the Python version it replaces, as in the last rebuild, so no estimator has two versions for long.

1. OLS and fixed effects, on both engines, with all standard errors.
2. 2SLS.
3. Mediation.
4. Formula parser and choice of engine.
5. The R package calls the core directly and no longer needs Python. Then Julia.

## What we do until then

- Only formula text, plain data and Arrow cross the border to R and Julia.
- New tests call public functions or the engine contract, so that they can check a new core.
- Shared estimator code gets no new special cases for one engine.

## Risks

- **Calls between languages:** the iterative solver in SQL sends many queries. Errors and interrupts must pass through the core cleanly.
- **Upkeep:** builds for each platform and Python version, CRAN rules, and a second programming language for contributors.
- **Tests that use Python internals** must be rewritten. Their number is not known.
