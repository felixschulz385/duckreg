# Contributing

## Repository layout

The top-level structure is:

- [`omnireg`](../../omnireg): package source.
- [`r`](../../r): R package, a thin layer that calls `omnireg/bridge.py`.
- [`tests`](../../tests): unit and integration tests.
- [`benchmarks`](../../benchmarks): benchmark suite.
- [`docs`](../../docs): documentation, see its [overview](../README.md).

Within the package:

- `omnireg/api.py` contains the main high-level API.
- `omnireg/utils/formula_parser.py` implements formula parsing and SQL-safe expression handling.
- `omnireg/estimators/` contains estimator implementations such as pooled OLS, FE, 2SLS, and mediation.
- `rust/` contains the compiled core, installed as `omnireg._core`. It fits OLS and fixed effects; `omnireg/estimators/compiled.py` calls it.
- `omnireg/core/` contains the model description, the engines, fixed-effect solvers, variance estimation, linear algebra helpers, and result containers.

## Development

All work goes through pull requests, see [`AGENTS.md`](../../AGENTS.md). Install [Rust](https://rustup.rs), set up an environment and run the test suite from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pytest
```

After a change to the Rust code, run `pip install -e .` again.

Test the R package against the core in this checkout, from the repository root:

```bash
export RETICULATE_PYTHON="$PWD/.venv/bin/python"
Rscript -e 'roxygen2::roxygenise("r")'
R CMD INSTALL r && (cd r/tests && Rscript testthat.R)
```

Generate API documentation:

```bash
pdoc omnireg -o site/ --math
```

The GitHub Actions configuration currently:

- runs tests on Python 3.10, 3.11, 3.12, and 3.13 on `master`/`main` and `v*` tags,
- checks the R package on Linux, macOS and Windows,
- builds one wheel per system on `v*` tags and attaches them to the GitHub release, where the R package finds them by name,
- builds and deploys `pdoc` documentation on `master`/`main` and `v*` tags.

### Versioning and releases

Package versions are derived automatically from Git tags (`vX.Y.Z`) via `setuptools-scm` in [`pyproject.toml`](../../pyproject.toml). To cut a release from the main branch:

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin vX.Y.Z
```

The tag builds the wheel and creates the GitHub release. Before the tag, set `Version` in `r/DESCRIPTION` to `X.Y.Z`; the R package installs the core of the same version. Afterwards set it to `X.Y.Z.9000`, which installs the core from `master`.

## Writing documentation

- One topic has one home. Link to it instead of repeating it.
- Plans go into the [roadmap](roadmap.md) only. A design document explains one decision or one method, and starts with its status.
- Version numbers of planned features appear in the roadmap only.
- When a plan is finished, move it to `archive/` and add one line to the [release history](release-history.md).
- A change to the public API updates the guide in the same pull request.
