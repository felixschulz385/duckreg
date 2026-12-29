import numpy as np
import pandas as pd
import pytest

from omnireg import ols


def _dummy_resid(codes, X):
    D = np.column_stack([c == i for c in codes for i in np.unique(c)]).astype(float)
    return X - D @ np.linalg.lstsq(D, X, rcond=None)[0]


def _graph(shape):
    """FE ids of small panels that are difficult to solve."""
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(80), 5)
    year = (rng.integers(0, 16, 80)[:, None] + np.arange(5)).ravel()
    crop = rng.integers(0, 6, len(unit))
    if shape == "staggered":
        codes = [unit, year]
    elif shape == "separate_blocks":  # two blocks that never share a level
        a = np.repeat(np.arange(40), 6)
        codes = [a, rng.integers(0, 10, len(a)) + 10 * (a >= 20)]
    elif shape == "three_movers":  # two blocks joined by three rows
        a = np.repeat(np.arange(60), 5)
        b = (a // 30) * 10 + rng.integers(0, 10, len(a))
        b[:3] = 19 - b[:3]
        codes = [a, b]
    elif shape == "three_fe":
        codes = [unit, year, crop]
    elif shape == "repeated_fe":
        codes = [unit, year, crop, crop[:]]
    else:  # level_nested: a level of `crop` sits inside one unit
        codes = [unit, year, np.where(unit == 0, 99, crop)]
    return [np.unique(c, return_inverse=True)[1] for c in codes]


def _staggered_df(seed=0, n_units=400, T=30, W=5):
    import pandas as pd

    rng = np.random.default_rng(seed)
    start = rng.integers(0, T - W + 1, n_units)
    unit = np.repeat(np.arange(n_units), W)
    year = (start[:, None] + np.arange(W)).ravel()
    x1, x2 = rng.standard_normal((2, len(unit)))
    y = 1.5 * x1 - 0.7 * x2 + 0.05 * unit + 0.2 * year + rng.standard_normal(len(unit))
    return pd.DataFrame({"y": y, "x1": x1 + 0.01 * unit, "x2": x2, "unit": unit, "year": year})


@pytest.mark.parametrize("backend", ["duckdb", "memory"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "unit"}])
def test_staggered_panel_matches_pyfixest(backend, vcov):
    pf = pytest.importorskip("pyfixest")
    from omnireg import ols

    df = _staggered_df()
    ref = pf.feols("y ~ x1 + x2 | unit + year", data=df, vcov=vcov)
    fit = ols("y ~ x1 + x2 | unit + year", data=df, se_method=vcov, engine=backend)
    assert fit.demean_method == "direct"
    np.testing.assert_allclose(fit.point_estimate, np.asarray(ref.coef()), rtol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), np.asarray(ref.se()), rtol=1e-8)


@pytest.mark.parametrize("backend", ["duckdb", "memory"])
def test_regressor_absorbed_by_two_way_fe_drops_with_warning(backend):
    from omnireg import ols

    df = _staggered_df()
    df["z"] = 0.3 * df["unit"] + 2.0 * df["year"]  # a_i + b_t
    with pytest.warns(UserWarning, match="z"):
        fit = ols("y ~ x1 + z | unit + year", data=df, engine=backend)
    ref = ols("y ~ x1 | unit + year", data=df, engine=backend)
    assert list(fit.coef_names_) == ["x1"]
    assert fit.results.dropped_collinear == ["z"]
    np.testing.assert_allclose(fit.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(fit.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


def test_three_fe_numpy_matches_pyfixest():
    pf = pytest.importorskip("pyfixest")
    from omnireg import ols

    df = _staggered_df(n_units=300)
    df["crop"] = np.random.default_rng(4).integers(0, 8, len(df))
    ref = pf.feols("y ~ x1 + x2 | unit + year + crop", data=df, vcov="HC1")
    fit = ols("y ~ x1 + x2 | unit + year + crop", data=df, se_method="HC1", engine="memory")
    assert fit.demean_method == "direct"
    np.testing.assert_allclose(fit.point_estimate, np.asarray(ref.coef()), rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), np.asarray(ref.se()), rtol=1e-7)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e9])
def test_weakly_connected_graph_exact_at_any_scale(scale):
    """The F1 graph (3 cross-block movers) returned a wrong beta from MAP; the exact path must not."""
    import pandas as pd
    from omnireg import ols

    rng = np.random.default_rng(0)
    w = np.repeat(np.arange(600), 5)
    f = (w // 300) * 30 + rng.integers(0, 30, len(w))
    f[:3] = 59 - f[:3] % 30  # three cross-block movers
    x = rng.standard_normal(len(w)) + 0.5 * (w % 7) + 0.3 * (f % 5)
    y = 1.0 * x + 0.01 * w + 0.02 * f + rng.standard_normal(len(w))
    df = pd.DataFrame({"y": y * scale, "x": x * scale, "w": w, "f": f})
    D = np.column_stack([(w == i) for i in range(600)] + [(f == j) for j in range(1, 60)]).astype(float)
    Z = np.column_stack([x, y]) - D @ np.linalg.lstsq(D, np.column_stack([x, y]), rcond=None)[0]
    beta = (Z[:, 0] @ Z[:, 1]) / (Z[:, 0] @ Z[:, 0])
    for backend in ("memory", "duckdb"):
        fit = ols("y ~ x | w + f", data=df, engine=backend, remove_singletons=False)
        np.testing.assert_allclose(float(fit.point_estimate[0]), beta, rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize(
    "shape", ["staggered", "separate_blocks", "three_movers", "three_fe", "repeated_fe", "level_nested"]
)
def test_matches_dummy_regression(shape, engine):
    codes = _graph(shape)
    X = np.random.default_rng(2).standard_normal((len(codes[0]), 3)) + 0.3 * codes[0][:, None]
    X[:, 2] += 1e7  # mean >> SD must not cost precision
    df = pd.DataFrame({"y": X[:, 0], "x": X[:, 1], "z": X[:, 2], **{f"f{i}": c for i, c in enumerate(codes)}})
    effects = " + ".join(f"f{i}" for i in range(len(codes)))
    fit = ols(f"y ~ x + z | {effects}", df, engine=engine, remove_singletons=False)
    r = _dummy_resid(codes, X)
    np.testing.assert_allclose(fit.point_estimate, np.linalg.lstsq(r[:, 1:], r[:, 0], rcond=None)[0], atol=1e-6)
