# Architecture

Updated 2026-12-29. The core in Rust reads the formula, chooses the engine and does all estimation. Python and R open the data and show the results.

```
 formula, options, data            omnireg/api.py, core/loaders.py; r/R/ols.R
        |
 Rust core                         rust/core/src
   formula.rs, spec.rs             formula and model description (plain data, sent as JSON)
   resources.rs                    memory and disk that DuckDB may use
   memory.rs                       choice of the engine, columns fetched from DuckDB
   vcov.rs                         estimators and standard errors, written once
   engine.rs                       operations on rows, SQL on the caller's DuckDB connection
   arrays.rs                       the same operations on arrays in memory
   absorb.rs, linalg.rs            solvers for fixed effects
        |
 results                           omnireg/core/results.py, utils/summary.py; r/R/methods.R
```

## Rules

- **The core contains no DuckDB.** It writes SQL and the calling language runs it on its own connection.
- **Rows stay in the engine.** What leaves it is small: matrices of regressors by regressors, or one row per group.
- **Every estimator gives the same two things to the variance code:** a bread matrix and a definition of its scores. So each type of standard error is written once.
- **Estimators do not know which engine runs.** They use the operations of the trait `Engine` in `engine.rs`.
- **Only plain data and Arrow cross the border to another language.**

## Data sources

A loader brings one type of source to one engine. Without a direct loader, `load` goes through Arrow.

| Source | In memory | DuckDB |
|---|---|---|
| Parquet file | reads only the needed columns | scans in place |
| pandas, Polars or Arrow table | uses the columns | registers the table |
| CSV, JSON, other relations | DuckDB reads them first | scans in place |

A loader refuses data that it cannot reproduce exactly as DuckDB reads them, for example dates, decimals, or a column name in the wrong case. It also cannot evaluate SQL text in `subset`. DuckDB then evaluates the terms, and the core fetches the resulting columns (`memory.rs`). So the route never changes a result.

`engine="memory"` tries to load any source, however large. `"auto"` takes DuckDB if the estimated memory exceeds the budget.

## Languages

Python and R each connect the core to their own DuckDB connection, see the [R package](r-package.md). Julia can follow the same way, see the [plan for the compiled core](compiled-core.md).

## What we do not abstract

- **No third-party engines** until someone writes one. The trait stays internal.
- **No Ibis layer.** The original `duckreg` took that way. Our SQL is small.
- **Not equal speed everywhere.** An engine that lacks a feature raises an error.

The [plan for v0.8.0](../archive/exchangeable-engines.md) has the reasons, the prototype and the alternatives.
