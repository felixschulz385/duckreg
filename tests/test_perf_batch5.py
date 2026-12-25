"""Regression tests for Performance Audit Batch 5 (S7: 2SLS single-pass & virtual views)."""

import gc
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.fitters import DuckDBFitter
from duckreg.core.residual_aggregates import compute_residual_aggregates_sql
from duckreg.estimators.Duck2SLS import Duck2SLS
from duckreg.utils.formula_parser import FormulaParser


def _manual_2sls(X_actual: np.ndarray, Z: np.ndarray, y: np.ndarray, se_method: str, clusters=None):
    """Exact closed-form 2SLS point estimates, SEs, and actual-X RSS."""
    n, k = X_actual.shape
    ZZ_inv = np.linalg.inv(Z.T @ Z)
    X_hat = Z @ (ZZ_inv @ (Z.T @ X_actual))
    bread = np.linalg.inv(X_hat.T @ X_hat)
    beta = bread @ (X_hat.T @ y)
    u = y - X_actual @ beta
    rss = float(u @ u)
    if se_method == "none":
        return beta, None, rss
    tXZ = X_hat.T @ Z
    tZX = tXZ.T
    if se_method == "iid":
        sigma2 = rss / (n - 1)
        ssc = (n - 1) / (n - k)
        vcov = ssc * bread * sigma2
    elif se_method in ("HC1", "HC2", "HC3"):
        ssc = n / (n - k)
        if se_method == "HC1":
            scale = np.ones(n)
        else:
            h = np.sum((X_hat @ bread) * X_hat, axis=1)
            denom = np.maximum(1.0 - h, 1e-10)
            scale = 1.0 / (denom if se_method == "HC2" else denom ** 2)
        Zw = Z * (u * np.sqrt(scale))[:, None]
        omega = Zw.T @ Zw
        vcov = ssc * (bread @ tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX @ bread)
    elif isinstance(se_method, dict) and "CRV1" in se_method:
        scores_z = Z * u[:, None]
        if len(clusters) == 1:
            S = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            G = len(S)
            ssc = ((n - 1) / (n - k)) * (G / (G - 1))
            omega = S.T @ S
        else:
            S1 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            S2 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[1]), sort=False).sum().to_numpy()
            S12 = pd.DataFrame(scores_z).groupby(
                pd.Series(list(zip(clusters[0], clusters[1]))), sort=False
            ).sum().to_numpy()
            G_min = min(len(S1), len(S2))
            ssc = ((n - 1) / (n - k)) * (G_min / (G_min - 1))
            omega = S1.T @ S1 + S2.T @ S2 - S12.T @ S12
        vcov = ssc * (bread @ tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX @ bread)
        eigvals, eigvecs = np.linalg.eigh(vcov)
        vcov = eigvecs @ np.diag(np.maximum(eigvals, 0.0)) @ eigvecs.T
    else:
        raise ValueError(f"Unsupported se_method: {se_method}")
    return beta, np.sqrt(np.diag(vcov)), rss


def _make_iv_df(n: int = 400, seed: int = 501) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fe1 = np.repeat(np.arange(20), n // 20)
    fe2 = np.tile(np.arange(10), n // 10)
    c1 = rng.integers(0, 25, size=n)
    c2 = rng.integers(0, 15, size=n)
    x = rng.normal(size=n) + 0.15 * (fe1 % 5)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    u = rng.normal(size=n)
    d1 = 0.8 * z1 + 0.3 * z2 + 0.4 * x + 0.5 * u + 0.1 * (fe2 % 3) + rng.normal(0, 0.25, size=n)
    d2 = -0.5 * z1 + 0.9 * z2 + 0.2 * x + 0.3 * u + rng.normal(0, 0.25, size=n)
    y = 1.2 + 1.8 * d1 - 0.7 * d2 + 0.9 * x + 0.2 * (fe1 % 4) - 0.1 * (fe2 % 3) + u
    return pd.DataFrame({
        "y": y, "x": x, "d1": d1, "d2": d2, "z1": z1, "z2": z2,
        "fe1": fe1, "fe2": fe2, "c1": c1, "c2": c2,
    })


# ---------------------------------------------------------------------------
# 1. Virtual views (no ALTER TABLE / UPDATE / iv_compressed table / _numpy_iv_demeaned)
# ---------------------------------------------------------------------------

def test_virtual_views_no_fe_and_fe_paths(monkeypatch, tmp_path):
    df = _make_iv_df(n=240, seed=502)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)
    table_sql = f"read_parquet('{pq_path}')"
    parser = FormulaParser()

    # Spy on DuckDB connection execute via Duck2SLS._init_connection
    executed_sql = []
    orig_init = Duck2SLS._init_connection

    def spy_init(self):
        orig_init(self)
        raw_conn = self.conn

        class _Proxy:
            def execute(self, sql, *args, **kwargs):
                executed_sql.append(sql)
                return raw_conn.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(raw_conn, name)

        self.conn = _Proxy()

    monkeypatch.setattr(Duck2SLS, "_init_connection", spy_init)

    # No-FE DuckDB path: staging base, staging, and iv_compressed are all VIEWs
    m_nofe = Duck2SLS(
        db_name=":memory:", table_name=table_sql,
        formula=parser.parse("y ~ x | 0 | (d1 ~ z1)"),
        fitter="duckdb", keep_connection_open=True,
    )
    m_nofe.fit(se_method="HC1")
    try:
        views = set(m_nofe.conn.execute("SELECT view_name FROM duckdb_views()").fetchdf()["view_name"])
        tables = set(m_nofe.conn.execute("SELECT table_name FROM duckdb_tables()").fetchdf()["table_name"])
        assert "_iv_staging_base" in views
        assert "_iv_staging" in views
        assert "_duckreg_iv_compressed" in views
        assert "_duckreg_iv_compressed" not in tables
        assert "_iv_staging" not in tables
        assert not any("ALTER TABLE" in q or "UPDATE " in q for q in executed_sql)
    finally:
        m_nofe.close()

    # FE path (remove_singletons=False, demean_backend="numpy", fitter="duckdb")
    executed_sql.clear()
    m_fe = Duck2SLS(
        db_name=":memory:", table_name=table_sql,
        formula=parser.parse("y ~ x | fe1 | (d1 ~ z1)"),
        fitter="duckdb", demean_backend="numpy", remove_singletons=False,
        keep_connection_open=True,
    )
    m_fe.fit(se_method="HC1")
    try:
        views = set(m_fe.conn.execute("SELECT view_name FROM duckdb_views()").fetchdf()["view_name"])
        tables = set(m_fe.conn.execute("SELECT table_name FROM duckdb_tables()").fetchdf()["table_name"])
        assert "_iv_staging_base" in views
        assert "_iv_staging" in views
        assert "_demeaned_staging" in views
        assert "_demeaned_staging_fit" in views
        assert "_numpy_iv_demeaned" not in tables
        assert not any("ALTER TABLE" in q or "UPDATE " in q for q in executed_sql)
    finally:
        m_fe.close()

    # FE path with remove_singletons=True: _iv_staging_base is a TABLE, _iv_staging is a VIEW
    executed_sql.clear()
    m_fe_s = Duck2SLS(
        db_name=":memory:", table_name=table_sql,
        formula=parser.parse("y ~ x | fe1 | (d1 ~ z1)"),
        fitter="duckdb", demean_backend="numpy", remove_singletons=True,
        keep_connection_open=True,
    )
    m_fe_s.fit(se_method="HC1")
    try:
        views = set(m_fe_s.conn.execute("SELECT view_name FROM duckdb_views()").fetchdf()["view_name"])
        tables = set(m_fe_s.conn.execute("SELECT table_name FROM duckdb_tables()").fetchdf()["table_name"])
        assert "_iv_staging_base" in tables
        assert "_iv_staging" in views
        assert "_demeaned_staging" in views
        assert "_numpy_iv_demeaned" not in tables
        assert not any("ALTER TABLE" in q or "UPDATE " in q for q in executed_sql)
    finally:
        m_fe_s.close()


# ---------------------------------------------------------------------------
# 2. Exact parity: no-FE (with/without intercept, intercept-only exog, multi-endog, over-id)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("formula,has_intercept,exog_cols,endog_cols,inst_cols", [
    ("y ~ x | 0 | (d1 ~ z1)", True, ["x"], ["d1"], ["z1"]),
    ("y ~ 0 + x | 0 | (d1 ~ z1)", False, ["x"], ["d1"], ["z1"]),
    ("y ~ 0 | 0 | (d1 ~ z1)", False, [], ["d1"], ["z1"]),
    ("y ~ 1 | 0 | (d1 ~ z1)", True, [], ["d1"], ["z1"]),
    ("y ~ x | 0 | (d1 ~ z1 + z2)", True, ["x"], ["d1"], ["z1", "z2"]),
    ("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", True, ["x"], ["d1", "d2"], ["z1", "z2"]),
])
@pytest.mark.parametrize("se_method", ["none", "iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
def test_nofe_parity_all_specs_and_vcov(formula, has_intercept, exog_cols, endog_cols, inst_cols, se_method):
    df = _make_iv_df(n=300, seed=503)
    m_duck = duckreg(formula, data=df, se_method=se_method, fitter="duckdb")
    m_np = duckreg(formula, data=df, se_method=se_method, fitter="numpy")

    n = len(df)
    ones = [np.ones(n)] if has_intercept else []
    X_actual = np.column_stack(ones + [df[c].to_numpy() for c in exog_cols + endog_cols])
    Z = np.column_stack(ones + [df[c].to_numpy() for c in exog_cols + inst_cols])
    y = df["y"].to_numpy()
    clusters = None
    if isinstance(se_method, dict):
        clusters = [df["c1"].to_numpy()] if se_method["CRV1"] == "c1" else [df["c1"].to_numpy(), df["c2"].to_numpy()]
    ref_beta, ref_se, ref_rss = _manual_2sls(X_actual, Z, y, se_method, clusters=clusters)

    np.testing.assert_allclose(m_duck.point_estimate.flatten(), ref_beta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_np.point_estimate.flatten(), ref_beta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_duck._fitter_result.rss, ref_rss, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_np._fitter_result.rss, ref_rss, rtol=1e-10, atol=1e-12)

    if se_method == "none":
        assert m_duck.vcov is None and m_np.vcov is None
    else:
        np.testing.assert_allclose(m_duck.se().to_numpy(), ref_se, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m_np.se().to_numpy(), ref_se, rtol=1e-10, atol=1e-12)
        for e in endog_cols:
            np.testing.assert_allclose(
                m_duck.first_stage[e].f_statistic,
                m_np.first_stage[e].f_statistic,
                rtol=1e-10,
            )


# ---------------------------------------------------------------------------
# 3. 1-FE and 2-FE parity (with and without singletons, both demean backends)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fe_formula", ["fe1", "fe1 + fe2"])
@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("remove_singletons", [True, False])
@pytest.mark.parametrize("se_method", ["none", "iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
def test_fe_parity_duckdb_vs_numpy(fe_formula, demean_backend, remove_singletons, se_method):
    df = _make_iv_df(n=300, seed=504)
    if remove_singletons:
        # Inject one singleton observation in fe1 (and fe2)
        extra = df.iloc[[0]].copy()
        extra["fe1"] = 9999
        extra["fe2"] = 9999
        df = pd.concat([df, extra], ignore_index=True)

    formula = f"y ~ x | {fe_formula} | (d1 ~ z1 + z2)"
    m_duck = duckreg(
        formula, data=df, se_method=se_method, fitter="duckdb",
        demean_backend=demean_backend, remove_singletons=remove_singletons,
    )
    m_np = duckreg(
        formula, data=df, se_method=se_method, fitter="numpy",
        demean_backend=demean_backend, remove_singletons=remove_singletons,
    )

    assert m_duck.n_obs == m_np.n_obs
    np.testing.assert_allclose(m_duck.point_estimate.flatten(), m_np.point_estimate.flatten(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_duck._fitter_result.rss, m_np._fitter_result.rss, rtol=1e-10, atol=1e-12)
    if se_method != "none":
        np.testing.assert_allclose(m_duck.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            m_duck.first_stage["d1"].f_statistic,
            m_np.first_stage["d1"].f_statistic,
            rtol=1e-10,
        )


# ---------------------------------------------------------------------------
# 4. Large-offset shifted x, z, d, y and near-noiseless rss cancellation fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fitter", ["duckdb", "numpy"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}])
def test_large_offset_all_variables_shifted(fitter, se_method):
    df_ref = _make_iv_df(n=300, seed=505)
    df_sh = df_ref.copy()
    for col in ("y", "x", "d1", "z1", "z2"):
        df_sh[col] = 1e8 + df_ref[col]

    m_ref = duckreg("y ~ x | 0 | (d1 ~ z1 + z2)", data=df_ref, se_method=se_method, fitter="numpy")
    m_sh = duckreg("y ~ x | 0 | (d1 ~ z1 + z2)", data=df_sh, se_method=se_method, fitter=fitter)

    np.testing.assert_allclose(m_sh.coef()[["x", "d1"]], m_ref.coef()[["x", "d1"]], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()[["x", "d1"]], m_ref.se()[["x", "d1"]], rtol=1e-5)
    np.testing.assert_allclose(m_sh._fitter_result.rss, m_ref._fitter_result.rss, rtol=1e-6)
    np.testing.assert_allclose(
        m_sh.first_stage["d1"].f_statistic, m_ref.first_stage["d1"].f_statistic, rtol=1e-5
    )


def test_noiseless_and_shifted_no_intercept_rss_cancellation_fallback():
    rng = np.random.default_rng(506)
    n = 300
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x
    # Exact noiseless structural equation (eps = 0)
    y_exact = 2.5 + 1.7 * d - 0.9 * x
    df_exact = pd.DataFrame({"y": y_exact, "x": x, "d": d, "z": z})

    m_exact_duck = duckreg("y ~ x | 0 | (d ~ z)", data=df_exact, se_method="iid", fitter="duckdb")
    m_exact_np = duckreg("y ~ x | 0 | (d ~ z)", data=df_exact, se_method="iid", fitter="numpy")
    assert m_exact_duck._fitter_result.rss == pytest.approx(0.0, abs=1e-12)
    assert m_exact_np._fitter_result.rss == pytest.approx(0.0, abs=1e-12)
    assert m_exact_duck._fitter_result.r_squared == pytest.approx(1.0, abs=1e-12)

    # Shifted outcome without intercept, with constant regressor so X@theta absorbs shift
    df_sh = pd.DataFrame({
        "y": 1e8 + 1.5 * d + 0.5 * x + rng.normal(0, 0.1, size=n),
        "const": np.ones(n),
        "x": x,
        "d": d,
        "z": z,
    })
    m_sh_duck = duckreg("y ~ 0 + const + x | 0 | (d ~ z)", data=df_sh, se_method="iid", fitter="duckdb")
    m_sh_np = duckreg("y ~ 0 + const + x | 0 | (d ~ z)", data=df_sh, se_method="iid", fitter="numpy")
    np.testing.assert_allclose(m_sh_duck._fitter_result.rss, m_sh_np._fitter_result.rss, rtol=1e-7)
    np.testing.assert_allclose(m_sh_duck.point_estimate.flatten(), m_sh_np.point_estimate.flatten(), rtol=1e-6)


# ---------------------------------------------------------------------------
# 5. Collinearity, overlapping exog/inst, underidentified, absorbed, singular SS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fitter", ["duckdb", "numpy"])
def test_overlapping_and_collinear_exog_inst_and_error_cases(fitter):
    df = _make_iv_df(n=200, seed=507)
    df["x_dup"] = 2.0 * df["x"]
    df["z_dup"] = 3.0 * df["z1"]

    # Overlapping column across exog and inst (both dropped properly)
    with pytest.warns(UserWarning):
        m_ov = duckreg("y ~ x | 0 | (d1 ~ x + z1)", data=df, se_method="HC1", fitter=fitter)
    m_ref = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="HC1", fitter=fitter)
    np.testing.assert_allclose(m_ov.point_estimate.flatten(), m_ref.point_estimate.flatten(), rtol=1e-10)
    np.testing.assert_allclose(m_ov.se().to_numpy(), m_ref.se().to_numpy(), rtol=1e-10)

    # Collinear exog and collinear inst
    with pytest.warns(UserWarning):
        m_col = duckreg("y ~ x + x_dup | 0 | (d1 ~ z1 + z_dup)", data=df, se_method="HC1", fitter=fitter)
    np.testing.assert_allclose(m_col.point_estimate.flatten(), m_ref.point_estimate.flatten(), rtol=1e-10)

    # Underidentified after dropping collinear instrument
    with pytest.raises(ValueError, match="underidentified"):
        duckreg("y ~ x | 0 | (d1 + d2 ~ z1 + z_dup)", data=df, se_method="HC1", fitter=fitter)

    # FE-absorbed instrument
    df["fe_abs"] = df["fe1"].astype(float)
    with pytest.raises(ValueError, match="underidentified"):
        duckreg("y ~ x | fe1 | (d1 ~ fe_abs)", data=df, se_method="HC1", fitter=fitter)

    # Singular second stage (d2 = d1 identically)
    df["d_copy"] = df["d1"]
    with pytest.raises(ValueError, match="collinear"):
        duckreg("y ~ x | 0 | (d1 + d_copy ~ z1 + z2)", data=df, se_method="HC1", fitter=fitter)


# ---------------------------------------------------------------------------
# 6. Zero-rescan first-stage IID VCOV
# ---------------------------------------------------------------------------

def test_iid_first_stage_skips_residual_aggregate_sql(monkeypatch):
    df = _make_iv_df(n=240, seed=508)
    calls = []
    orig_res = compute_residual_aggregates_sql

    def spy_res(*args, **kwargs):
        calls.append(kwargs.get("is_iv", False))
        return orig_res(*args, **kwargs)

    monkeypatch.setattr("duckreg.core.fitters.duckdb_fitter.compute_residual_aggregates_sql", spy_res)

    m_iid = duckreg("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", data=df, se_method="iid", fitter="duckdb")
    # Only the single second-stage IV residual scan should occur; both first stages skip SQL!
    assert calls == [True]
    assert np.all(np.isfinite(m_iid.se().to_numpy()))

    # Compare against numpy fitter
    m_np = duckreg("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", data=df, se_method="iid", fitter="numpy")
    np.testing.assert_allclose(m_iid.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-10)
    for e in ("d1", "d2"):
        np.testing.assert_allclose(
            m_iid.first_stage[e].f_statistic, m_np.first_stage[e].f_statistic, rtol=1e-10
        )


# ---------------------------------------------------------------------------
# 7. Lazy df_compressed + gc.collect() and retain_compressed=True
# ---------------------------------------------------------------------------

def test_lazy_df_compressed_after_gc_and_retain_compressed(tmp_path):
    df = _make_iv_df(n=200, seed=509)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)

    m_lazy = Duck2SLS(
        db_name=":memory:",
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | fe1 | (d1 ~ z1)"),
        fitter="duckdb",
        demean_backend="numpy",
        keep_connection_open=True,
    )
    m_lazy.fit(se_method="HC1")
    try:
        assert m_lazy._df_compressed is None
        assert not m_lazy._data_fetched
        gc.collect()
        dfc = m_lazy.df_compressed
        assert len(dfc) == m_lazy.n_obs
        assert "sum_y" in dfc.columns
        assert "fitted_d1" in dfc.columns
    finally:
        m_lazy.close()

    m_ret = duckreg(
        "y ~ x | fe1 | (d1 ~ z1)",
        data=df,
        se_method="HC1",
        fitter="duckdb",
        demean_backend="numpy",
        retain_compressed=True,
    )
    assert m_ret.df_compressed is not None
    assert len(m_ret.df_compressed) == m_ret.n_obs


# ---------------------------------------------------------------------------
# 8. MemoryError fallback (numpy -> duckdb) and fitter="auto" routing
# ---------------------------------------------------------------------------

def test_memory_error_fallback_numpy_to_duckdb(monkeypatch):
    df = _make_iv_df(n=200, seed=510)
    ref = duckreg("y ~ x | fe1 | (d1 ~ z1)", data=df, se_method="HC1", fitter="duckdb")

    # Case A: MemoryError during compress_data() (no-FE and FE)
    with patch.object(Duck2SLS, "_build_numpy_arrays_demean", side_effect=MemoryError("oom")):
        m_comp_fb = duckreg(
            "y ~ x | fe1 | (d1 ~ z1)", data=df, se_method="HC1",
            fitter="auto", demean_backend="duckdb",
        )
    assert m_comp_fb.resolved_fitter == "duckdb"
    assert m_comp_fb.metadata.get("numpy_memory_fallback") is True
    np.testing.assert_allclose(m_comp_fb.point_estimate, ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(m_comp_fb.vcov, ref.vcov, rtol=1e-10)

    # Case B: MemoryError during estimate() (exercises _prepare_duckdb_fallback + DuckDBFitter.fit fallback)
    with patch.object(Duck2SLS, "_estimate_numpy", side_effect=MemoryError("oom")):
        m_est_fb = duckreg("y ~ x | fe1 | (d1 ~ z1)", data=df, se_method="HC1", fitter="auto")
    assert m_est_fb.resolved_fitter == "duckdb"
    assert m_est_fb.metadata.get("numpy_memory_fallback") is True
    np.testing.assert_allclose(m_est_fb.point_estimate, ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(m_est_fb.vcov, ref.vcov, rtol=1e-10)

    # Also test no-FE MemoryError during estimate()
    ref_nofe = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="HC1", fitter="duckdb")
    with patch.object(Duck2SLS, "_estimate_numpy", side_effect=MemoryError("oom")):
        m_nofe_fb = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="HC1", fitter="auto")
    assert m_nofe_fb.resolved_fitter == "duckdb"
    assert m_nofe_fb.metadata.get("numpy_memory_fallback") is True
    np.testing.assert_allclose(m_nofe_fb.point_estimate, ref_nofe.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(m_nofe_fb.vcov, ref_nofe.vcov, rtol=1e-10)


    # Check _release_numpy_state frees all working arrays on estimate() MemoryError
    with patch.object(Duck2SLS, "_estimate_numpy", side_effect=MemoryError("oom")):
        m_est_nofe_rel = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="none", fitter="auto")
    for attr in ("_y", "_X_fitted", "_X_actual", "_Z", "_weights", "_cluster_ids"):
        assert getattr(m_est_nofe_rel, attr) is None


def test_auto_fitter_routes_large_2sls_to_duckdb(tmp_path):
    rng = np.random.default_rng(511)
    n = 55_000
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x + rng.normal(0, 0.3, size=n)
    y = 1.0 + 1.5 * d + 0.5 * x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z})

    m_large = duckreg("y ~ x | 0 | (d ~ z)", data=df, se_method="HC1", fitter="auto")
    assert m_large.resolved_fitter == "duckdb"

    # Also works when compression=None or Duck2SLS is instantiated directly
    m_comp_none = duckreg(
        "y ~ x | 0 | (d ~ z)", data=df, se_method="none", fitter="auto", compression=None
    )
    assert m_comp_none.resolved_fitter == "duckdb"

    pq_path = tmp_path / "large.parquet"
    df.to_parquet(pq_path, index=False)
    m_direct = Duck2SLS(
        db_name=":memory:",
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | 0 | (d ~ z)"),
        fitter="auto",
    )
    m_direct.fit(se_method="none")
    assert m_direct.resolved_fitter == "duckdb"

    m_small = duckreg("y ~ x | 0 | (d ~ z)", data=df.iloc[:1_000], se_method="HC1", fitter="auto")
    assert m_small.resolved_fitter == "numpy"


def test_file_backed_db_and_repeated_fit_vcov_and_fs_iid_fallback(tmp_path):
    df = _make_iv_df(n=200, seed=512)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)
    db_file = str(tmp_path / "iv_scratch.duckdb")

    # File-backed DuckDB with registered DataFrame (no-FE)
    m_df = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="HC1", fitter="duckdb", db_name=db_file)
    m_df_ref = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df, se_method="HC1", fitter="numpy")
    np.testing.assert_allclose(m_df.point_estimate, m_df_ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(m_df.vcov, m_df_ref.vcov, rtol=1e-10)

    # File-backed DuckDB with Parquet + FE + numpy demean_backend + repeated fit_vcov()
    m_fe = Duck2SLS(
        db_name=db_file,
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | fe1 | (d1 ~ z1)"),
        fitter="duckdb",
        demean_backend="numpy",
        keep_connection_open=True,
    )
    try:
        m_fe.fit(se_method="HC1")
        v_hc1 = m_fe.vcov.copy()
        assert m_fe._ss_iv_matrices is None  # consumed on first fit_vcov
        # Second fit_vcov computes via DuckDBFitter without cached iv_matrices
        m_fe.vcov_spec = None
        m_fe.fit_vcov("iid")
        v_iid = m_fe.vcov.copy()
        m_fe_np = duckreg("y ~ x | fe1 | (d1 ~ z1)", data=df, se_method="iid", fitter="numpy")
        np.testing.assert_allclose(v_iid, m_fe_np.vcov, rtol=1e-10)
        assert not np.allclose(v_hc1, v_iid)
    finally:
        m_fe.close()

    # Exact-fit (noiseless) first stage triggers fs_rss=None -> SQL fallback
    df_exact = df.copy()
    df_exact["d1"] = 2.0 * df_exact["z1"] + 0.5 * df_exact["x"] + 1.0
    m_ex = duckreg("y ~ x | 0 | (d1 ~ z1)", data=df_exact, se_method="iid", fitter="duckdb")
    assert m_ex.first_stage["d1"].results.vcov is not None
    assert np.allclose(m_ex.first_stage["d1"].results.vcov, 0.0, atol=1e-24)
