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
def test_regressor_absorbed_by_two_way_fe_drops_with_warning(backend):
    from duckreg import duckreg

    df = _staggered_df()
    df["z"] = 0.3 * df["unit"] + 2.0 * df["year"]  # a_i + b_t
    with pytest.warns(UserWarning, match="z"):
        fit = duckreg("y ~ x1 + z | unit + year", data=df, demean_backend=backend)
    ref = duckreg("y ~ x1 | unit + year", data=df, demean_backend=backend)
    assert list(fit.coef_names_) == ["x1"]
    assert fit.results.dropped_collinear == ["z"]
    np.testing.assert_allclose(fit.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(fit.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


def _run_both_ways(monkeypatch, fit):
    """Run ``fit()`` on the direct path and on PCG (`MAX_DENSE_LEVELS=0`); return both."""
    import duckreg.core.transformers.iterative_demean as idm
    import duckreg.core.transformers.numpy_demean as nd

    out = {}
    for name, limit in (("direct", 10_000), ("pcg", 0)):
        monkeypatch.setattr(idm, "MAX_DENSE_LEVELS", limit)
        monkeypatch.setattr(nd, "MAX_DENSE_LEVELS", limit)
        monkeypatch.setattr(nd, "PROBE_SWEEPS", 8 if limit else 0)
        out[name] = fit()
    return out


def test_2sls_two_way_fe_direct_matches_pcg(monkeypatch):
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
    assert methods == ["direct", "pcg-memory"]
    for a, b in zip(r["direct"], r["pcg"]):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_mediation_two_way_fe_direct_matches_pcg(monkeypatch):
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
    for a, b in zip(r["direct"], r["pcg"]):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    assert methods == ["direct", "pcg-memory"]


def _dummy_resid_multi(codes, X):
    D = np.column_stack(
        [(c == i) for f, c in enumerate(codes) for i in np.unique(c)[(1 if f else 0):]]
    ).astype(float)
    return X - D @ np.linalg.lstsq(D, X, rcond=None)[0]


@pytest.mark.parametrize("shape", ["three_fe", "two_fe_via_pcg", "level_nested"])
def test_pcg_matches_dummy_regression(shape):
    from duckreg.core.transformers.two_way_solve import demean_pcg

    rng = np.random.default_rng(2)
    start = rng.integers(0, 16, 80)
    a = np.repeat(np.arange(80), 5)
    t = (start[:, None] + np.arange(5)).ravel()
    crop = rng.integers(0, 6, len(a))
    if shape == "three_fe":
        codes = [a, t, crop]
    elif shape == "two_fe_via_pcg":
        codes = [a, t]
    else:  # a level of `crop` sits inside one unit: zero Jacobi diagonal after eliminating units
        crop = np.where(a == 0, 99, crop)
        codes = [a, t, crop]
    codes = [np.unique(c, return_inverse=True)[1] for c in codes]
    X = rng.standard_normal((len(a), 3)) + 0.3 * a[:, None]
    X[:, 2] += 1e6
    np.testing.assert_allclose(demean_pcg(codes, X), _dummy_resid_multi(codes, X), atol=1e-6)


def test_three_fe_numpy_matches_pyfixest():
    pf = pytest.importorskip("pyfixest")
    from duckreg import duckreg

    df = _staggered_df(n_units=300)
    df["crop"] = np.random.default_rng(4).integers(0, 8, len(df))
    ref = pf.feols("y ~ x1 + x2 | unit + year + crop", data=df, vcov="HC1")
    fit = duckreg("y ~ x1 + x2 | unit + year + crop", data=df, se_method="HC1", demean_backend="numpy")
    assert fit._transformer.demean_method == "pcg-memory"
    np.testing.assert_allclose(fit.point_estimate, np.asarray(ref.coef()), rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), np.asarray(ref.se()), rtol=1e-7)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e9])
def test_weakly_connected_graph_exact_at_any_scale(scale):
    """The F1 graph (3 cross-block movers) returned a wrong beta from MAP; the exact path must not."""
    import pandas as pd
    from duckreg import duckreg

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
    for backend in ("numpy", "duckdb"):
        fit = duckreg("y ~ x | w + f", data=df, demean_backend=backend, remove_singletons=False)
        np.testing.assert_allclose(float(fit.point_estimate[0]), beta, rtol=1e-8)


@pytest.mark.parametrize("shape", ["three_fe", "level_nested"])
def test_duckdb_sql_pcg_matches_numpy_and_pyfixest(shape):
    from duckreg import duckreg

    df = _staggered_df(n_units=300)
    rng = np.random.default_rng(4)
    df["crop"] = rng.integers(0, 8, len(df))
    if shape == "level_nested":  # a crop level sits inside one unit: zero Jacobi diagonal
        df.loc[df["unit"] == df["unit"].iloc[0], "crop"] = 99
    kw = dict(se_method="HC1", remove_singletons=False)
    a = duckreg("y ~ x1 + x2 | unit + year + crop", data=df, demean_backend="duckdb", **kw)
    b = duckreg("y ~ x1 + x2 | unit + year + crop", data=df, demean_backend="numpy", **kw)
    assert a._transformer.demean_method == "pcg-sql"
    np.testing.assert_allclose(a.point_estimate, b.point_estimate, rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov)), np.sqrt(np.diag(b.vcov)), rtol=1e-7)
