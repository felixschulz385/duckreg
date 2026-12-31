# omnireg documentation

| I want to… | Read |
|---|---|
| fit my first model | [guide/getting-started.md](guide/getting-started.md) |
| use it from R | [the R package](../r/README.md) |
| write a formula | [guide/formulas.md](guide/formulas.md) |
| choose standard errors | [guide/standard-errors.md](guide/standard-errors.md) |
| tune memory, compression or engines | [guide/options.md](guide/options.md) |
| update old code | [guide/migration.md](guide/migration.md) |
| know exactly what is computed | [algorithms/](algorithms/): [absorption](algorithms/absorption.md), [variance](algorithms/variance.md), [2SLS](algorithms/2sls.md), [mediation](algorithms/mediation.md), [compression](algorithms/compression.md) |
| know what comes next | [development/roadmap.md](development/roadmap.md) |
| compare `fixest`, `pyfixest` and `omnireg` | [development/surveys/fixest-feature-survey.md](development/surveys/fixest-feature-survey.md) |
| contribute or cut a release | [development/contributing.md](development/contributing.md) |

The function reference is generated from the docstrings with `pdoc` and published on the project website. It is not stored in git.

## Structure

```
docs/
├── guide/            for users: how to use the package
├── algorithms/       definitions: what each method computes, and which tests check it
├── development/      for developers
│   ├── roadmap.md            the only active plan
│   ├── release-history.md    what each release did
│   ├── contributing.md       setup, tests, releases, writing docs
│   ├── benchmark-results.md  measured speed and memory
│   ├── design/               how something works or why we chose it
│   ├── surveys/              what other packages do
│   └── archive/              finished plans, kept for the record, not updated
└── img/              figures
```

Design documents:

- [design/architecture.md](development/design/architecture.md): the parts of the package and how they fit together
- [design/rust-backend.md](development/design/rust-backend.md): why Rust would not make fits faster
- [design/r-package.md](development/design/r-package.md): how the R package calls the core
- [design/algorithm-specs.md](development/design/algorithm-specs.md): which algorithm definitions we will write, and the template
- [design/compiled-core.md](development/design/compiled-core.md): the core in Rust, shared by all languages
- [design/formula-syntax.md](development/design/formula-syntax.md): the plan for standard errors and tests written as formulas
- [design/tables-and-plots.md](development/design/tables-and-plots.md): which packages make tables and plots, and what we add

Archive:

- [archive/exchangeable-engines.md](development/archive/exchangeable-engines.md): the plan behind v0.8.0, with engines in Python
- [archive/faster-solver.md](development/archive/faster-solver.md): the plan behind the v0.8.0 solver for fixed effects
- [archive/demeaning-plan.md](development/archive/demeaning-plan.md): the plan and experiments behind the v0.6 solvers
- [archive/demean-benchmark-plan.md](development/archive/demean-benchmark-plan.md): the benchmark that decided the removal of the old solver
- [archive/upstream-pitch-v0.6.md](development/archive/upstream-pitch-v0.6.md): comparison with the original `duckreg`, v0.4.1

The [benchmark suite](../benchmarks/README.md) is documented next to its code.
