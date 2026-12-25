# Contributing

## Repository layout

The top-level structure is:

- [`duckreg`](../../duckreg): package source.
- [`tests`](../../tests): unit and integration tests.
- [`notebooks`](../../notebooks): exploratory and usage notebooks.
- [`benchmarks`](../../benchmarks): benchmark suite.
- [`docs`](../../docs): documentation, see its [overview](../README.md).

Within the package:

- `duckreg/duckreg.py` contains the main high-level API.
- `duckreg/utils/formula_parser.py` implements formula parsing and SQL-safe expression handling.
- `duckreg/estimators/` contains estimator implementations such as pooled OLS, FE, 2SLS, and mediation.
- `duckreg/core/` contains result containers, sufficient-statistics logic, variance estimation, linear algebra helpers, and SQL builders.

## Development

All work goes through pull requests, see [`AGENTS.md`](../../AGENTS.md). Set up an environment and run the test suite from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pytest
```

Generate API documentation:

```bash
pdoc duckreg -o site/ --math
```

The GitHub Actions configuration currently:

- runs tests on Python 3.10, 3.11, 3.12, and 3.13 on `master`/`main` and `v*` tags,
- builds and deploys `pdoc` documentation on `master`/`main` and `v*` tags.

### Versioning and releases

Package versions are derived automatically from Git tags (`vX.Y.Z`) via `setuptools-scm` in [`pyproject.toml`](../../pyproject.toml). To cut a release from the main branch:

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin master --tags
```

## Writing documentation

- One topic has one home. Link to it instead of repeating it.
- Plans go into the [roadmap](roadmap.md) only. A design document explains one decision or one method, and starts with its status.
- Version numbers of planned features appear in the roadmap only.
- When a plan is finished, move it to `archive/` and add one line to the [release history](release-history.md).
- A change to the public API updates the guide in the same pull request.
