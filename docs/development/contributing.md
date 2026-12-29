# Contributing

## Repository layout

The top-level structure is:

- [`omnireg`](../../omnireg): package source.
- [`r`](../../r): R package, connects the core to R.
- [`tests`](../../tests): unit and integration tests.
- [`benchmarks`](../../benchmarks): benchmark suite.
- [`docs`](../../docs): documentation, see its [overview](../README.md).

Within the package:

- `omnireg/api.py` contains the main high-level API.
- `omnireg/utils/formula_parser.py` holds the parsed formula. The parser itself is in `rust/core/src/formula.rs`.
- `omnireg/estimators/` contains estimator implementations such as pooled OLS, FE, 2SLS, and mediation.
- `rust/` contains the compiled core, installed as `omnireg._core`. It parses formulas and fits every model; `omnireg/estimators/compiled.py` calls it.
- `omnireg/core/` contains the loaders, the DuckDB connection, the options for standard errors and the result containers.

## Development

All work goes through pull requests, see [`AGENTS.md`](../../AGENTS.md). Install [Rust](https://rustup.rs), set up an environment and run the test suite from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pytest
```

After a change to the Rust code, run `pip install -e .` again.

Test the core itself, and compare it with the saved results of the former Python core:

```bash
(cd rust && cargo clippy --all-targets -- -D warnings && cargo test --release)
pytest rust/tests
```

Install and test the R package, from the repository root. Bundle again after each change to the core:

```bash
sh r/tools/bundle.sh
R CMD INSTALL r && (cd r/tests && Rscript testthat.R)
Rscript -e 'roxygen2::roxygenise("r")'  # after a change to the help pages
```

Generate API documentation:

```bash
pdoc omnireg -o site/ --math
```

The GitHub Actions configuration currently:

- runs tests on Python 3.10, 3.11, 3.12, and 3.13 on `master`/`main` and `v*` tags,
- checks the Rust core and the R package on Linux, macOS and Windows,
- on `v*` tags, builds one wheel per system, the R source package and R binaries for Windows and macOS, and attaches them to the GitHub release,
- builds and deploys `pdoc` documentation on `master`/`main` and `v*` tags.

### Versioning and releases

Package versions are derived automatically from Git tags (`vX.Y.Z`) via `setuptools-scm` in [`pyproject.toml`](../../pyproject.toml). To cut a release from the main branch:

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin vX.Y.Z
```

The tag builds the packages and creates the GitHub release. Before the tag, set `Version` in `r/DESCRIPTION` to `X.Y.Z`. Afterwards set it to `X.Y.Z.9000`.

## Writing documentation

- One topic has one home. Link to it instead of repeating it.
- Plans go into the [roadmap](roadmap.md) only. A design document explains one decision or one method, and starts with its status.
- Version numbers of planned features appear in the roadmap only.
- When a plan is finished, move it to `archive/` and add one line to the [release history](release-history.md).
- A change to the public API updates the guide in the same pull request.
