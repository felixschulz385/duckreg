# Architecture: exchangeable languages, backends and data sources

Date: 2026-12-25. Status: **engine contract and loaders built, for NumPy and DuckDB.** The rest is decided, not built.

## The idea in short

Three things should be exchangeable: the language a user writes in, the engine that computes, and the source of the data. That works if the parts meet at three narrow contracts:

1. **Model description.** Plain data that says what to estimate. Every language produces the same one.
2. **Engine operations.** Six operations on rows. Every backend provides them, and all statistics are built on them.
3. **Table stream.** Arrow, as the common form of any data source. Fast direct routes are optional extras.

```
 Python     R     Julia            frontends: formula, data handle, printing
    \       |       /
     model description             contract 1 (plain data, can be JSON)
            |
         planner                   picks engine and solver, checks memory
            |
 estimators, inference, solvers    all statistics, written once
            |
     engine operations             contract 2
      /     |      \
  arrays  DuckDB  other SQL, torch
      \     |      /
     loaders (source x engine)     contract 3 (Arrow, or a direct route)
      /     |      \
 Parquet  data frame  database table
```

## Where we are

- The variance formulas and the result classes contain no SQL.
- OLS, fixed effects, 2SLS and mediation use the engine contract. The old fitting code is removed.
- One option, `engine`, chooses the engine for the whole fit.
- Sources reach the engines through loaders (`omnireg/core/loaders.py`). NumPy reads tables in memory and Parquet files without DuckDB.

## Components

| Component | Task | Knows about | Must not know about |
|---|---|---|---|
| Frontend | formula to model description, show results | its language | engines, SQL |
| Model description | terms, effects, instruments, sample, weights, variance type | nothing | everything else |
| Source | what and where the data are | its format | engines, statistics |
| Loader | brings one source into one engine | that source and engine | statistics |
| Engine | runs six operations on rows | its library or SQL dialect | estimators, variance types |
| Solver | absorbs fixed effects | engine operations | SQL, arrays of rows |
| Estimator | coefficients and scores | small matrices, engine operations | which engine runs |
| Inference | variance, degrees of freedom, tests | bread, scores, groups | which estimator ran |
| Planner | chooses engine and solver within the memory budget | sizes, capabilities | statistics |
| Result | numbers and metadata | nothing | live connections |

## The engine contract

Rows never leave the engine. What leaves is small: matrices of regressors by regressors, or one row per group.

```python
class Engine(Protocol):
    capabilities: frozenset[str]                              # {"compress", "sql", "absorb"}

    def prepare(self, relation, terms, sample, effects=(), keys=()) -> Frame: ...  # evaluate, filter
    def compress(self, frame, keys, cols, by=(), digits=None) -> Frame: ...       # optional: one row per pattern
    def gram(self, frame, cols) -> Gram: ...                  # count, means, centred cross-products
    def count_groups(self, frame, keys) -> int: ...           # distinct group count
    def group_sum(self, frame, keys, cols) -> LevelTable: ... # counts and sums per group
    def subtract(self, frame, cols, tables) -> Frame: ...     # subtract one value per level
    def meat(self, frame, left, right=None, by=((),)) -> tuple[Meat, ...]: ...  # cross-products of scores
    def absorb(self, frame, effects, cols, *, max_iterations=1000, tolerance=1e-8,
               order="input", drop_constant=False) -> Absorbed: ...  # optional: absorb FEs (drops input frame)
    def patterns(self, frame) -> dict: ...                    # pattern counts, values, by-identities, within SS
    def drop(self, frame) -> None: ...                        # free a frame
```

`Frame` is opaque except for its column names, observation count (`n_obs`, lazy) and dropped-row counts (`dropped`): a temporary view or table for SQL, arrays for NumPy. Only declared `effects` or `keys` can group rows; each column keeps the identity it had at `prepare` and a current value, which `subtract` and `absorb` change. The exact rules are in the docstrings of `omnireg/core/engines/contract.py`, and one set of tests checks them for every engine. `gram` has no `by` argument, because nothing needs it before v0.8.4.

Two ideas keep the list this short:

- **OLS is 2SLS with the regressors as their own instruments.** One estimator covers both.
- **Every estimator returns the same two things:** a bread matrix and a definition of its scores, "these columns times this linear combination". So each variance type is written once and works for every estimator. Mediation needs scores of two equations, which is why `meat` has a left and a right side.

## Class structure

```python
# spec: frozen data, no behaviour
Term, ModelSpec, SampleSpec, VcovSpec

# data
FrameSource, ArrowSource, ParquetSource, ScanSource    # ScanSource: only DuckDB reads it (CSV, JSON)
register_loader(source_type, engine_type)(function)    # or ArrowSource as target: the export
load(source, engine, columns)                          # direct loader, else through Arrow

# engines
Engine (Protocol)
├── ArrayEngine             # NumPy with SciPy
├── TorchEngine             # later
└── SQLEngine               # portable SQL
    ├── DuckDBEngine        # adds GROUPING SETS, out-of-core solver
    ├── SQLiteEngine        # in the tests only, tests/sqlite_engine.py
    └── PostgresEngine, ... # connection, temporary tables, dialect

# statistics
LinearEstimator             # OLS, 2SLS
MediationEstimator          # several linear equations
PoissonEstimator            # later: a loop around the weighted linear one
absorb(engine, frame, effects, cols)
covariance(engine, estimate, vcov_spec)

# control
Planner -> Plan(engine, solver, compression)
Result
```

Estimators do not inherit from each other. They share one pipeline, `omnireg/estimators/linear.py`. OLS, fixed effects and 2SLS are computed in the [Rust core](compiled-core.md). Mediation is still computed in Python, by `fit_linear` and `fit_mediation`, which use only engine operations. `DuckEstimator` still holds shared connection, options and result helpers.

`SQLEngine` holds all SQL that DuckDB and SQLite share. A new database needs a connection with three methods (`execute`, `register`, `unregister`) and says how it combines several columns into one key and how it reports column types. It must have the functions listed in the docstring of `SQLEngine`; the SQLite tests define the missing ones in Python. SQLite has no solver for fixed effects of its own, so the tests absorb them through `group_sum` and `subtract`.

NumPy and SciPy form **one** engine. SciPy has no tables or grouping of its own; it supplies sparse matrices and factorizations.

## Loaders

A full grid of sources times engines would need a loader for every pair. With Arrow in between, each source needs one export and each engine one import. A direct loader is added only where it is faster.

| Source | Array engine | DuckDB | Other database | Torch |
|---|---|---|---|---|
| Parquet file | read only the needed columns | **scan in place** | through Arrow | through Arrow |
| pandas, Polars, Arrow, R or Julia table | **use the columns** | **register** | through Arrow | through Arrow |
| Table in that database | through Arrow | attach, if DuckDB can | **use the table** | through Arrow |

`load` looks for a direct loader first, then takes the Arrow route. Built so far: the columns for NumPy and DuckDB, without database tables. CSV and JSON files have no loader for NumPy.

A loader refuses data that it cannot reproduce exactly as DuckDB reads them, for example dates, decimals, or a column name in the wrong case. DuckDB then reads the source and NumPy fetches the result, as before the loaders. So the choice of route never changes a result.

Not built: an error when a source larger than the memory budget is copied into NumPy. `engine="numpy"` tries it, as before, and `"auto"` takes DuckDB.

## Languages

| Way | What it means | Cost | Which engines can R and Julia use? |
|---|---|---|---|
| **A. Thin packages around the Python core (chosen)** | R and Julia build the model description, pass a path or an Arrow table, and turn the result into native objects | Small. Users need Python in the background; `reticulate` can set it up through `py_require()` | All |
| B. Shared compiled core with a C interface ([initial plan](compiled-core.md)) | Each language, Python included, calls the same library | Large: rewrite of parser, planner, statistics and SQL generation; builds for each platform | DuckDB, databases, a compiled array engine. Not NumPy or torch |
| C. Separate implementation per language | Common definitions and test cases, separate code | Grows with each language | Those written for it |

For speed alone, Rust is not worth it, see the [Rust note](rust-backend.md). **Reach across languages is the better argument for a compiled core**, but only once there are R or Julia users for whom way A is not good enough.

The rule that keeps B open costs nothing: only plain data and Arrow cross the border to a frontend, never a Python object.

## What the prototype showed

It implements `load`, `gram`, `group_sum`, `subtract` and `meat` for three engines: NumPy, DuckDB and SQLite, the last as a stand-in for "another database". The shared part contains one estimator for OLS and 2SLS, and exact absorption for any number of effects.

- **Correct:** five models (OLS; two and three effects; 2SLS; one-way and two-way clustering; 100,000 rows) match `pyfixest` on all three engines. The largest relative difference is 7e-13.
- **Small:** 26 lines for the NumPy engine, 23 for portable SQL, 7 more for DuckDB, 5 more for SQLite. The shared solver and estimator take 14 dense lines each.
- **Not slower**, on 1M rows, in seconds:

| Model | Engine | Prototype | `omnireg` today |
|---|---|:-:|:-:|
| Two effects, clustered | NumPy | 0.82 | 2.53 |
| Two effects, clustered | DuckDB | 2.07 | 1.95 |
| Three effects, clustered | NumPy | 1.70 | 13.65 |
| Three effects, clustered | DuckDB | 3.77 | 8.21 |

The comparison favours the prototype: it skips checks for missing values, singletons and collinearity. Much of its gain comes from the [better solver](../../algorithms/absorption.md#4-algorithm), not from the structure.

**Not tested, and where the design could still fail:**

1. **Compression.** A compressed row stands for many observations, so `gram` and `meat` need the spread within each pattern. The operations stay the same, but each engine must handle both kinds of frame.
2. **Very large effects out of core.** `group_sum` returns one row per level to Python. With 100M units that is too much. DuckDB then needs its own `absorb`, as today, offered as an optional capability.
3. **Large offsets.** Today's code centres columns to keep precision. That belongs into `gram`, for every engine.
4. **Torch.** Not run. GPUs with only 32-bit numbers cannot reach the accuracy we test for.
5. **Database servers.** Some do not allow temporary tables, and number types differ.

## What we should not abstract

- **No general array layer.** Six operations are enough; a wrapper for all of NumPy is not needed.
- **No automatic discovery of third-party engines** until someone writes one.
- **No public engine interface at first.** It stays internal until two very different engines have used it for a release.
- **No Ibis layer.** The original `duckreg` took that way. Our SQL surface is small, so a small dialect class is enough.
- **Not equal speed or features everywhere.** An engine states its capabilities, and the planner refuses clearly what is missing.

## How to get there

The steps and the stop rule are in the [roadmap](../roadmap.md#v080-exchangeable-engines).
