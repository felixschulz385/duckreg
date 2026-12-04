import numpy as np
import pytest

from duckreg.core.transformers.two_way_solve import demean_two_way


def _dummy_resid(a, b, X):
    D = np.column_stack([(a == i) for i in np.unique(a)] + [(b == j) for j in np.unique(b)[1:]]).astype(float)
    return X - D @ np.linalg.lstsq(D, X, rcond=None)[0]


@pytest.mark.parametrize("shape", ["staggered", "disconnected", "random"])
def test_matches_dummy_regression(shape):
    rng = np.random.default_rng(0)
    if shape == "staggered":
        start = rng.integers(0, 16, 80)
        a = np.repeat(np.arange(80), 5)
        b = (start[:, None] + np.arange(5)).ravel()
    elif shape == "disconnected":  # two blocks that never share a level
        a = np.repeat(np.arange(40), 6)
        b = rng.integers(0, 10, len(a)) + 10 * (a >= 20)
    else:
        a = rng.integers(0, 30, 600)
        b = rng.integers(0, 12, 600)
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    X = rng.standard_normal((len(a), 3)) + 1e6 * 0 + 0.5 * a[:, None]
    X[:, 2] += 1e7  # mean >> SD must not cost precision
    np.testing.assert_allclose(demean_two_way(a, b, X), _dummy_resid(a, b, X), atol=1e-6)


def test_absorbed_column_does_not_trip_guard():
    a = np.repeat(np.arange(10), 4)
    b = np.tile(np.arange(4), 10)
    X = np.column_stack([a * 1.0 + b, np.random.default_rng(1).standard_normal(40)])
    out = demean_two_way(a, b, X)
    assert np.abs(out[:, 0]).max() < 1e-10


def _staggered_df(seed=0, n_units=400, T=30, W=5):
    import pandas as pd

    rng = np.random.default_rng(seed)
    start = rng.integers(0, T - W + 1, n_units)
    unit = np.repeat(np.arange(n_units), W)
    year = (start[:, None] + np.arange(W)).ravel()
    x1, x2 = rng.standard_normal((2, len(unit)))
    y = 1.5 * x1 - 0.7 * x2 + 0.05 * unit + 0.2 * year + rng.standard_normal(len(unit))
    return pd.DataFrame({"y": y, "x1": x1 + 0.01 * unit, "x2": x2, "unit": unit, "year": year})


@pytest.mark.parametrize("backend", ["duckdb", "numpy"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "unit"}])
def test_staggered_panel_matches_pyfixest(backend, vcov):
    pf = pytest.importorskip("pyfixest")
    from duckreg import duckreg

    df = _staggered_df()
    ref = pf.feols("y ~ x1 + x2 | unit + year", data=df, vcov=vcov)
    fit = duckreg("y ~ x1 + x2 | unit + year", data=df, se_method=vcov, demean_backend=backend)
    assert fit._transformer.demean_method == "direct"
    np.testing.assert_allclose(fit.point_estimate, np.asarray(ref.coef()), rtol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), np.asarray(ref.se()), rtol=1e-8)


@pytest.mark.parametrize("backend", ["duckdb", "numpy"])
def test_regressor_absorbed_by_two_way_fe_raises(backend):
    from duckreg import duckreg

    df = _staggered_df()
    df["z"] = 0.3 * df["unit"] + 2.0 * df["year"]  # a_i + b_t
    with pytest.raises(ValueError, match="collinear"):
        duckreg("y ~ x1 + z | unit + year", data=df, demean_backend=backend)


def _run_both_ways(monkeypatch, fit):
    """Run ``fit()`` on the direct path and with the solve disabled (MAP); return both."""
    import duckreg.core.transformers.iterative_demean as idm
    import duckreg.core.transformers.numpy_demean as nd

    out = {}
    for name, limit in (("direct", 10_000), ("map", 0)):
        monkeypatch.setattr(idm, "MAX_DENSE_LEVELS", limit)
        monkeypatch.setattr(nd, "MAX_DENSE_LEVELS", limit)
        out[name] = fit()
    return out


def test_2sls_two_way_fe_direct_matches_map(monkeypatch):
    from duckreg import duckreg

    df = _staggered_df()
    rng = np.random.default_rng(5)
    df["z"] = rng.standard_normal(len(df)) + 0.5 * df["x2"]
    df["x2"] = df["x2"] + 0.5 * df["z"]

    methods = []

    def fit():
        m = duckreg("y ~ x1 | unit + year | (x2 ~ z)", data=df, se_method="HC1")
        methods.append(m._demean_transformer.demean_method)
        return np.asarray(m.point_estimate), np.sqrt(np.diag(m.vcov))

    r = _run_both_ways(monkeypatch, fit)
    assert methods == ["direct", "map"]
    for a, b in zip(r["direct"], r["map"]):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_mediation_two_way_fe_direct_matches_map(monkeypatch):
    from duckreg import DuckMediation

    df = _staggered_df()
    df["m1"] = 0.5 * df["x1"] + np.random.default_rng(6).standard_normal(len(df))
    df["y"] = df["y"] + df["m1"]

    methods = []

    def fit():
        med = DuckMediation(
            db_name=":memory:", table_name="data", outcome="y", exposures=["x1"],
            mediators=["m1"], controls=[], fe_cols=["unit", "year"], fe_method="demean",
            cluster_col=None, fitter="numpy", seed=1,
        )
        med.conn.register("data", df)
        med.fit(se_method="HC1")
        methods.append(med._demean_transformer.demean_method)
        e = med.mediation_results.effects
        return np.ravel(e.total_indirect), np.ravel(e.total_indirect_se)

    r = _run_both_ways(monkeypatch, fit)
    for a, b in zip(r["direct"], r["map"]):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    assert methods == ["direct", "map"]
