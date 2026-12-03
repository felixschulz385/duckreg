"""Regression tests for v0.5.0 audit fixes."""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pytest

import duckreg as duckreg_pkg
import duckreg.core as duckreg_core
import duckreg.core.transformers as duckreg_transformers
import duckreg.estimators as duckreg_estimators
from duckreg import duckreg
from duckreg.core.fitters import DuckDBFitter, NumpyFitter
from duckreg.core.transformers import IterativeDemeanTransformer, NumpyDemeanTransformer
from duckreg.core.vcov import SSCConfig, VcovSpec, VcovTypeNotSupportedError, compute_hetero_vcov
from duckreg.utils.api import _resolve_db_path
from duckreg.utils.formula_parser import FormulaParser


def test_compressed_numpy_se_matches_duckdb_and_uncompressed():
    """Finding 1: default NumPy path must preserve exact SEs on compressed strata."""
    rng = np.random.default_rng(7)
    n = 1000
    treated = rng.integers(0, 2, size=n).astype(float)
    y = 1.0 + 2.0 * treated + rng.normal(0.0, 1.5, size=n)
    df = pd.DataFrame({"y": y, "treated": treated})

    for se_method in ("HC1", "iid"):
        m_auto = duckreg("y ~ treated", data=df, se_method=se_method)
        m_duckdb = duckreg("y ~ treated", data=df, se_method=se_method, fitter="duckdb")
        m_uncompressed = duckreg(
            "y ~ treated", data=df, se_method=se_method, fitter="numpy", compression=-1
        )
        assert m_auto.resolved_compression is None
        assert m_auto.resolved_fitter == "numpy"
        assert np.all(m_auto.se().to_numpy() > 0.01)
        np.testing.assert_allclose(m_auto.se().to_numpy(), m_duckdb.se().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(
            m_auto.se().to_numpy(), m_uncompressed.se().to_numpy(), rtol=1e-6
        )


def test_duckdb_fitter_hc2_hc3_match_numpy():
    """Finding 4: DuckDBFitter must apply HC2/HC3 leverage scaling, not return HC1."""
    rng = np.random.default_rng(11)
    n = 80
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    # Add high-leverage points so HC1, HC2, HC3 clearly separate.
    x1[:3] *= 5.0
    y = 0.5 + 1.5 * x1 - 0.7 * x2 + rng.normal(0.0, 1.0 + np.abs(x1), size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "sum_y": y, "sum_y_sq": y ** 2, "count": np.ones(n)})

    conn = duckdb.connect(":memory:")
    conn.register("t", df)
    try:
        X = np.column_stack([np.ones(n), x1, x2])
        w = np.ones(n)
        np_fitter = NumpyFitter(alpha=0.0)
        db_fitter = DuckDBFitter(conn=conn, alpha=0.0)
        np_fit = np_fitter.fit(X=X, y=y, weights=w)
        db_fit = db_fitter.fit(table_name="t", x_cols=["x1", "x2"], y_col="sum_y")

        vcovs = {}
        for hc in ("HC1", "HC2", "HC3"):
            np_v, _, _ = np_fitter.fit_vcov(
                X=X, y=y, weights=w, vcov_type=hc, existing_result=np_fit
            )
            db_v, _, _ = db_fitter.fit_vcov(
                table_name="t", x_cols=["x1", "x2"], y_col="sum_y",
                vcov_type=hc, existing_result=db_fit,
            )
            np.testing.assert_allclose(db_v, np_v, rtol=1e-6, atol=1e-9)
            vcovs[hc] = np.sqrt(np.diag(db_v))

        assert np.all(vcovs["HC2"] > vcovs["HC1"])
        assert np.all(vcovs["HC3"] > vcovs["HC2"])
    finally:
        conn.close()


def test_compute_hetero_vcov_iv_scores_not_double_transformed():
    """Finding 5: compute_hetero_vcov(scores=..., is_iv=True) must match meat=Omega."""
    rng = np.random.default_rng(13)
    n, k, m = 120, 2, 3  # overidentified: previously crashed on shape mismatch
    X = rng.standard_normal((n, k))
    Z = rng.standard_normal((n, m))
    u = rng.standard_normal(n)
    tXZ = X.T @ Z
    tZZinv = np.linalg.inv(Z.T @ Z)
    tZX = tXZ.T
    bread = np.linalg.inv(tXZ @ tZZinv @ tZX)
    scores = Z * u[:, None]
    omega = scores.T @ scores
    cfg = SSCConfig.default()

    v_from_scores, _ = compute_hetero_vcov(
        bread=bread, scores=scores, vcov_type_detail="HC1", ssc_config=cfg,
        N=n, k=k, is_iv=True, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
    )
    v_from_meat, _ = compute_hetero_vcov(
        bread=bread, meat=omega, vcov_type_detail="HC1", ssc_config=cfg,
        N=n, k=k, is_iv=True, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
    )
    np.testing.assert_allclose(v_from_scores, v_from_meat, rtol=1e-12)


def test_interactions_kept_in_fe_and_duckdb_fitter():
    """Finding 6: x1 * x2 must not be dropped in DuckFE or DuckDB fitter."""
    rng = np.random.default_rng(19)
    n_units, n_t = 30, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    fe = rng.standard_normal(n_units)[unit]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + 2.0 * (x1 * x2) + fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit})

    for formula in ("y ~ x1 * x2", "y ~ x1 * x2 | unit"):
        m_np = duckreg(formula, data=df, se_method="HC1", fitter="numpy")
        m_db = duckreg(formula, data=df, se_method="HC1", fitter="duckdb")
        assert "x1_x_x2" in m_np.coef_names_
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-5)
        assert abs(m_np.coef()["x1_x_x2"] - 2.0) < 0.15


def test_mediation_se_none_transforms_booleans_and_nested_fe():
    """Findings 7 & 8: mediation supports se_method='none', transforms, bools, and nested FE DOF."""
    rng = np.random.default_rng(23)
    n_units, n_t = 40, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    year = np.tile(np.arange(n_t), n_units)
    x_pos = rng.uniform(0.5, 5.0, size=n)
    flag = rng.integers(0, 2, size=n).astype(bool)
    u_fe = rng.standard_normal(n_units)[unit]
    t_fe = rng.standard_normal(n_t)[year]
    m = 0.8 * np.log(x_pos) + u_fe + t_fe + rng.normal(0.0, 0.2, size=n)
    y = 0.4 * np.log(x_pos) + 1.5 * m + u_fe + t_fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x_pos, "m": m, "flag": flag, "unit": unit, "year": year})

    # se_method="none" must not crash and must populate point-estimate mediation_results
    m_none = duckreg("y ~ x + via(m)", data=df, se_method="none")
    assert m_none.mediation_results is not None
    assert m_none.mediation_results.effects is not None
    assert m_none.mediation_results.effects.direct_se is None

    # Transforms like log(x) must be applied rather than silently using raw x
    m_log = duckreg("y ~ log(x) + via(m) | unit + year", data=df, se_method="HC1")
    eff = m_log.mediation_results.effects
    assert eff.exposure_names == ["log(x)"]
    assert abs(eff.direct[0] - 0.4) < 0.15
    assert abs(eff.indirect[0, 0] - 1.2) < 0.2

    # Boolean exposure must work without SQL errors
    m_bool = duckreg("y ~ flag + via(m)", data=df, se_method="HC1")
    assert m_bool.mediation_results is not None

    # Clustered SE with FE nested in cluster must match DuckFE outcome equation SE
    m_crv = duckreg("y ~ x + via(m) | unit + year", data=df, se_method={"CRV1": "unit"})
    m_fe = duckreg("y ~ x + m | unit + year", data=df, se_method={"CRV1": "unit"})
    med_out_se = m_crv.mediation_results.outcome_result.se().to_numpy()
    np.testing.assert_allclose(med_out_se, m_fe.se().to_numpy(), rtol=1e-6)


def test_malformed_power_expression_raises_instead_of_hanging():
    """Finding 9: empty operand around '^' must raise ValueError immediately."""
    parser = FormulaParser()
    for bad in ("y ~ (x^)", "y ~ (^2)"):
        parsed = parser.parse(bad)
        with pytest.raises(ValueError, match="Invalid power expression"):
            parsed.get_covariates_select_sql()


def test_resolve_db_path_defaults_to_memory_and_unique_cache_paths(tmp_path):
    """Finding 10: file inputs default to ':memory:' and cache_dir paths are unique per run."""
    assert _resolve_db_path("panel.parquet", None, None) == ":memory:"
    p1 = _resolve_db_path("panel.parquet", str(tmp_path), None)
    p2 = _resolve_db_path("panel.parquet", str(tmp_path), None)
    assert p1 != p2
    assert Path(p1).parent == tmp_path


def test_all_exports_exist():
    """Finding 11: every symbol in __all__ must exist on its module."""
    for mod in (duckreg_pkg, duckreg_core, duckreg_estimators, duckreg_transformers):
        for name in mod.__all__:
            assert hasattr(mod, name), f"{mod.__name__}.__all__ lists missing symbol {name!r}"


def test_numpy_demean_validates_nesting_and_handles_nulls():
    """Findings 12 & 20: NumpyDemeanTransformer validates fe_nesting and filters NULLs."""
    bad_df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "unit": [1, 1, 2, 2, 3, 3, 4, 4],
        "region": [10, 20, 10, 20, 10, 20, 10, 20],  # units map to two regions -> not nested
        "year": [2020, 2021, 2020, 2021, 2020, 2021, 2020, 2021],
    })
    with pytest.raises(ValueError, match="not nested"):
        duckreg("y ~ x | unit %in% region + region^year", data=bad_df, demean_backend="numpy")

    null_df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "fe1": [0.0, 0.0, 1.0, 1.0, np.nan],
    })
    conn = duckdb.connect(":memory:")
    conn.register("null_tbl", null_df)
    try:
        np_t = NumpyDemeanTransformer(conn, "null_tbl", ["fe1"])
        db_t = IterativeDemeanTransformer(conn, "null_tbl", ["fe1"])
        np_t.fit_transform(["y", "x"])
        db_t.fit_transform(["y", "x"])
        assert np_t.n_obs == db_t.n_obs == 4
        assert np_t.n_iterations == 1
    finally:
        conn.close()


def test_apostrophe_file_path_and_bool_compression_rejected(tmp_path):
    """Finding 13: apostrophe paths work and boolean compression is rejected."""
    rng = np.random.default_rng(29)
    df = pd.DataFrame({"x": rng.standard_normal(100), "y": rng.standard_normal(100)})
    weird_dir = tmp_path / "O'Brien"
    weird_dir.mkdir()
    parquet_path = weird_dir / "data's.parquet"
    df.to_parquet(parquet_path, index=False)

    model = duckreg("y ~ x", data=parquet_path, se_method="HC1")
    assert model.n_obs == 100

    for bad_comp in (True, False):
        with pytest.raises(TypeError, match="compression"):
            duckreg("y ~ x", data=df, compression=bad_comp)


def test_results_to_string_stars_and_first_stage_none():
    """Finding 14: significance stars render and FirstStageResults.to_string handles se_method='none'."""
    rng = np.random.default_rng(31)
    n = 300
    z = rng.standard_normal(n)
    x = rng.standard_normal(n)
    endog = 0.9 * z + rng.normal(0.0, 0.2, size=n)
    y = 1.0 + 2.5 * endog + 1.5 * x + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x, "endog": endog, "z": z})

    m_ols = duckreg("y ~ x + endog", data=df, se_method="HC1")
    assert "***" in m_ols.results.to_string()

    m_iv_none = duckreg("y ~ x | 0 | (endog ~ z)", data=df, se_method="none")
    fs_text = m_iv_none.first_stage["endog"].to_string()
    assert "F-statistic: N/A" in fs_text
    assert "P-value: N/A" in fs_text


def test_2sls_first_stage_honors_se_method_and_reserved_fe_name():
    """Findings 15 & 20: 2SLS first stage honors se_method and quotes reserved FE names."""
    rng = np.random.default_rng(37)
    n_groups, n_t = 30, 8
    n = n_groups * n_t
    grp = np.repeat(np.arange(n_groups), n_t)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    fe = rng.standard_normal(n_groups)[grp]
    endog = 0.8 * z + 0.3 * x + fe + rng.normal(0.0, 0.3, size=n)
    y = 2.0 * endog + 1.0 * x + fe + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "endog": endog, "z": z, "group": grp})

    m_iid = duckreg("y ~ x | group | (endog ~ z)", data=df, se_method="iid")
    m_hc1 = duckreg("y ~ x | group | (endog ~ z)", data=df, se_method="HC1")
    assert m_iid.first_stage["endog"].results.se_type == "iid"
    assert m_hc1.first_stage["endog"].results.se_type == "HC1"
    assert m_iid.first_stage["endog"].f_statistic != m_hc1.first_stage["endog"].f_statistic


# ============================================================================
# Pass-2 (v0.5.1) regression tests
# ============================================================================


def test_twoway_and_unsupported_vcov_raise():
    """Items 1 & 2: two-way clustering and unsupported SE types must raise explicitly."""
    rng = np.random.default_rng(41)
    df = pd.DataFrame({
        "y": rng.standard_normal(40),
        "x": rng.standard_normal(40),
        "c1": np.repeat(np.arange(4), 10),
        "c2": np.tile(np.arange(5), 8),
    })
    with pytest.raises(VcovTypeNotSupportedError):
        duckreg("y ~ x", data=df, se_method={"CRV1": "c1 + c2"})
    for bad in ({"CRV3": "c1"}, "CRV3", "NW", "DK", "nid"):
        with pytest.raises(VcovTypeNotSupportedError):
            duckreg("y ~ x", data=df, se_method=bad)


def test_intercept_only_model_matches_mean_and_se():
    """Item 3: y ~ 1 must not duplicate intercept or halve estimate."""
    rng = np.random.default_rng(43)
    y = 3.5 + rng.normal(0.0, 2.0, size=200)
    df = pd.DataFrame({"y": y})
    expected_mean = float(np.mean(y))
    expected_se = float(np.std(y, ddof=1) / np.sqrt(len(y)))

    for fitter in ("numpy", "duckdb"):
        for compression in (None, -1):
            m = duckreg("y ~ 1", data=df, se_method="iid", fitter=fitter, compression=compression)
            assert m.coef_names_ == ["Intercept"]
            assert len(m.point_estimate.flatten()) == 1
            np.testing.assert_allclose(m.coef()["Intercept"], expected_mean, rtol=1e-6)
            np.testing.assert_allclose(m.se()["Intercept"], expected_se, rtol=1e-5)


def test_null_in_external_cluster_col_consistent_across_fitters():
    """Item 4: NULL in se_method cluster column must be excluded consistently."""
    rng = np.random.default_rng(47)
    n = 120
    c = np.repeat(np.arange(12), 10).astype(float)
    c[:5] = np.nan
    fe = np.repeat(np.arange(6), 20)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0.0, 0.3, size=n)
    m_var = 0.6 * x + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 1.5 * x + 0.7 * endog + 0.5 * m_var + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "m": m_var, "fe": fe, "c": c})

    for formula in ("y ~ x", "y ~ x | fe", "y ~ x | | (endog ~ z)"):
        m_np = duckreg(formula, data=df, se_method={"CRV1": "c"}, fitter="numpy")
        m_db = duckreg(formula, data=df, se_method={"CRV1": "c"}, fitter="duckdb")
        assert m_np.n_obs == m_db.n_obs == n - 5
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-5)

    m_med = duckreg("y ~ x + via(m)", data=df, se_method={"CRV1": "c"})
    assert m_med.n_obs == n - 5


def test_duckdb_fitter_recomputed_iid_rss_and_vcov_spec_override():
    """Items 5 & 6: DuckDBFitter IID RSS preserves within-stratum variance & honors vcov_spec."""
    rng = np.random.default_rng(53)
    n = 400
    x = rng.integers(0, 2, size=n).astype(float)
    c = np.repeat(np.arange(20), n // 20)
    y = 1.0 + 2.0 * x + rng.normal(0.0, 1.5, size=n)
    df_raw = pd.DataFrame({"x": x, "c": c, "y": y})
    df_comp = (
        df_raw.groupby(["x", "c"], as_index=False)
        .agg(count=("y", "size"), sum_y=("y", "sum"), sum_y_sq=("y", lambda s: float(np.sum(s ** 2))))
    )

    conn = duckdb.connect(":memory:")
    conn.register("comp", df_comp)
    try:
        fitter = DuckDBFitter(conn=conn, alpha=0.0)
        res = fitter.fit(table_name="comp", x_cols=["x"], y_col="sum_y")
        # Item 5: force RSS recomputation via existing_result=None and compare to exact fit.rss
        vcov_recomp, _, agg_recomp = fitter.fit_vcov(
            table_name="comp", x_cols=["x"], y_col="sum_y",
            vcov_spec=VcovSpec.build("iid"), existing_result=None,
        )
        vcov_cached, _, agg_cached = fitter.fit_vcov(
            table_name="comp", x_cols=["x"], y_col="sum_y",
            vcov_spec=VcovSpec.build("iid"), existing_result=res,
        )
        np.testing.assert_allclose(agg_recomp["rss"], agg_cached["rss"], rtol=1e-8)
        np.testing.assert_allclose(vcov_recomp, vcov_cached, rtol=1e-8)

        # Item 6: passing cluster_col must not override explicit non-CRV vcov_spec
        vcov_iid_with_cluster, meta_iid, _ = fitter.fit_vcov(
            table_name="comp", x_cols=["x"], y_col="sum_y",
            cluster_col="c", vcov_spec=VcovSpec.build("iid"), existing_result=res,
        )
        assert meta_iid["vcov_type"] == "iid"
        np.testing.assert_allclose(vcov_iid_with_cluster, vcov_cached, rtol=1e-10)
    finally:
        conn.close()


def test_sql_reserved_keywords_work_across_estimators_and_compression():
    """Items 7 & 17: SQL reserved keywords ('order', 'group') work across OLS, FE, 2SLS, auto-compression."""
    rng = np.random.default_rng(59)
    n_groups, n_t = 20, 10
    n = n_groups * n_t
    grp = np.repeat(np.arange(n_groups), n_t)
    ord_col = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.3 * ord_col + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 2.0 * ord_col + 1.5 * endog + rng.standard_normal(n_groups)[grp] + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "order": ord_col, "group": grp, "endog": endog, "z": z})

    for formula in ("y ~ order", "y ~ order | group", "y ~ order | group | (endog ~ z)"):
        for se in ("HC1", {"CRV1": "group"}):
            m_np = duckreg(formula, data=df, se_method=se, fitter="numpy", compression="auto")
            m_db = duckreg(formula, data=df, se_method=se, fitter="duckdb", compression="auto")
            np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-5)
            np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-4)


def test_2sls_preserves_exogenous_interactions():
    """Item 8: Duck2SLS must include exogenous interactions (x1 * x2, x1:x2) in all paths."""
    rng = np.random.default_rng(61)
    n_units, n_t = 30, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    z = rng.standard_normal(n)
    fe = rng.standard_normal(n_units)[unit]
    endog = 0.9 * z + 0.2 * x1 + 0.3 * (x1 * x2) + fe + rng.normal(0.0, 0.2, size=n)
    y = 1.0 + 0.5 * x1 - 0.4 * x2 + 2.5 * (x1 * x2) + 1.8 * endog + fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "z": z, "endog": endog, "unit": unit})

    for formula in ("y ~ x1 * x2 | | (endog ~ z)", "y ~ x1 * x2 | unit | (endog ~ z)"):
        m_np = duckreg(formula, data=df, se_method="HC1", fitter="numpy")
        m_db = duckreg(formula, data=df, se_method="HC1", fitter="duckdb")
        assert "x1_x_x2" in m_np.coef_names_
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-5)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-4)
        assert abs(m_np.coef()["x1_x_x2"] - 2.5) < 0.2
        assert abs(m_np.coef()["endog"] - 1.8) < 0.2


def test_empty_sample_raises_value_error_for_2sls_and_mediation():
    """Item 9: empty sample after subset/NULL filtering raises ValueError, not ZeroDivisionError."""
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0],
        "x": [1.0, 2.0, 3.0, 4.0],
        "m": [0.5, 1.0, 1.5, 2.0],
        "endog": [1.0, 1.5, 2.0, 2.5],
        "z": [0.1, 0.2, 0.3, 0.4],
        "fe": [1, 1, 2, 2],
    })
    for formula in (
        "y ~ x",
        "y ~ x | fe",
        "y ~ x | | (endog ~ z)",
        "y ~ x | fe | (endog ~ z)",
        "y ~ x + via(m)",
        "y ~ x + via(m) | fe",
    ):
        with pytest.raises(ValueError, match="No observations remain"):
            duckreg(formula, data=df, subset="x > 100")


def test_direct_duckdb_estimator_closes_connection_and_respects_autofetch_cap(tmp_path):
    """Items 11 & 12: direct DuckRegression/DuckFE(fitter='duckdb') closes conn & respects row cap."""
    from duckreg.estimators import DuckFE, DuckRegression

    rng = np.random.default_rng(67)
    df = pd.DataFrame({
        "y": rng.standard_normal(40),
        "x": rng.standard_normal(40),
        "fe": np.repeat(np.arange(4), 10),
    })
    p = tmp_path / "data.parquet"
    df.to_parquet(p, index=False)
    table = f"read_parquet('{p}')"

    # Item 12: direct instantiation with fitter="duckdb" must close connection after fit()
    fe_model = DuckFE(
        db_name=":memory:", table_name=table, seed=42,
        formula=FormulaParser().parse("y ~ x | fe"), fitter="duckdb",
    )
    fe_model.fit(se_method="HC1")
    assert fe_model.conn is None and fe_model._closed

    # Item 11: DuckRegression._ensure_data_fetched() respects auto-fetch cap
    reg_model = DuckRegression(
        db_name=":memory:", table_name=table, seed=42,
        formula=FormulaParser().parse("y ~ x"), fitter="duckdb",
        keep_connection_open=True,
    )
    try:
        reg_model._DUCKDB_AUTO_FETCH_MAX_ROWS = 5
        reg_model.fit(se_method="HC1")
        reg_model._ensure_data_fetched(force=False)
        assert reg_model._df_compressed is None
        assert not reg_model._data_fetched
    finally:
        reg_model.close()


# ============================================================================
# Pass-3 audit regression tests (findings 1-18)
# ============================================================================


def test_nested_fe_dof_subtracts_coarser_parent_and_handles_one_to_one():
    """Finding 1: nested FE DOF equals finer FE levels, not coarser parent."""
    rng = np.random.default_rng(101)
    n_states, firms_per_state, obs_per_firm = 5, 10, 4
    n = n_states * firms_per_state * obs_per_firm
    state = np.repeat(np.arange(n_states), firms_per_state * obs_per_firm)
    firm = np.repeat(np.arange(n_states * firms_per_state), obs_per_firm)
    x = rng.standard_normal(n)
    y = 2.0 * x + rng.standard_normal(n_states * firms_per_state)[firm] + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "x": x, "state": state, "firm": firm, "firm_copy": firm})

    m_nested = duckreg("y ~ x | state + firm", data=df, se_method="HC1")
    m_fine_only = duckreg("y ~ x | firm", data=df, se_method="HC1")
    assert m_nested.vcov_meta["dfk"] == 1 + n_states * firms_per_state
    np.testing.assert_allclose(m_nested.se().to_numpy(), m_fine_only.se().to_numpy(), rtol=1e-7)

    # 1-to-1 duplicate FE must subtract only one copy, not both
    m_dup = duckreg("y ~ x | firm + firm_copy", data=df, se_method="HC1")
    assert m_dup.vcov_meta["dfk"] == 1 + n_states * firms_per_state
    np.testing.assert_allclose(m_dup.se().to_numpy(), m_fine_only.se().to_numpy(), rtol=1e-7)


def test_duckdb_2sls_discrete_instrument_se_matches_numpy():
    """Finding 2: DuckDB 2SLS without FE must preserve within-stratum residual variance."""
    rng = np.random.default_rng(103)
    n = 2000
    z = rng.integers(0, 2, size=n).astype(float)
    u = rng.normal(0.0, 1.0, size=n)
    d = (0.4 * z + 0.5 * u + rng.normal(0.0, 0.5, size=n) > 0.2).astype(float)
    y = 1.0 + 2.5 * d + u
    df = pd.DataFrame({"y": y, "d": d, "z": z})

    for se in ("iid", "HC1"):
        m_np = duckreg("y ~ 1 | 0 | (d ~ z)", data=df, se_method=se, fitter="numpy")
        m_db = duckreg("y ~ 1 | 0 | (d ~ z)", data=df, se_method=se, fitter="duckdb")
        assert np.all(m_db.se().to_numpy() > 0.05)
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-6)


def test_numeric_merged_fe_rejects_negative_second_component_and_quotes_reserved():
    """Finding 3: negative b cannot collide via a*1e9+b, and reserved names work."""
    conn = duckdb.connect(":memory:")
    try:
        df_neg = pd.DataFrame({"a": [1, 0, 1, 0], "b": [-1, 999_999_999, -1, 999_999_999]})
        conn.register("neg_t", df_neg)
        f_neg = FormulaParser().parse("y ~ x | a^b")
        resolved_neg = FormulaParser.resolve_numeric_merge(f_neg, conn, "neg_t")
        assert not resolved_neg.merged_fes[0].use_numeric_merge

        df_kw = pd.DataFrame({"group": [1, 1, 2, 2], "year": [2020, 2021, 2020, 2021]})
        conn.register("kw_t", df_kw)
        f_kw = FormulaParser().parse("y ~ x | group^year")
        resolved_kw = FormulaParser.resolve_numeric_merge(f_kw, conn, "kw_t")
        assert resolved_kw.merged_fes[0].use_numeric_merge
    finally:
        conn.close()


def test_auto_compression_samples_post_demeaning_for_fe():
    """Finding 4: discrete raw treatment becomes continuous after unbalanced TWFE demeaning."""
    rng = np.random.default_rng(107)
    n_u, n_t = 80, 30
    n = n_u * n_t
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    keep = rng.random(n) > 0.25  # unbalanced panel -> distinct demeaned values
    unit, year = unit[keep], year[keep]
    n_kept = len(unit)
    treated = rng.integers(0, 2, size=n_kept).astype(float)
    y = 1.5 * treated + rng.standard_normal(n_u)[unit] + rng.standard_normal(n_t)[year] + rng.normal(0, 0.3, n_kept)
    df = pd.DataFrame({"y": y, "treated": treated, "unit": unit, "year": year})

    m = duckreg("y ~ treated | unit + year", data=df, se_method="HC1", compression="auto")
    assert m.resolved_compression == -1
    assert m.metadata["compression_sample_ratio"] > 0.75


def test_2sls_memory_error_fallback_recovers_on_duckdb(monkeypatch):
    """Finding 5: MemoryError in Duck2SLS.estimate() and compress_data() falls back cleanly."""
    from duckreg.estimators.Duck2SLS import Duck2SLS

    rng = np.random.default_rng(109)
    n = 300
    unit = np.repeat(np.arange(30), 10)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, n)
    y = 1.0 + 2.0 * endog + 0.5 * x + rng.standard_normal(30)[unit] + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "unit": unit})

    for formula in ("y ~ x | 0 | (endog ~ z)", "y ~ x | unit | (endog ~ z)"):
        expected = duckreg(formula, data=df, se_method="HC1", fitter="duckdb")

        def boom_estimate(self):
            raise MemoryError

        monkeypatch.setattr(Duck2SLS, "_estimate_numpy", boom_estimate)
        actual = duckreg(formula, data=df, se_method="HC1", fitter="auto")
        assert actual.resolved_fitter == "duckdb"
        assert actual.metadata.get("numpy_memory_fallback") is True
        np.testing.assert_allclose(actual.coef().to_numpy(), expected.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(actual.se().to_numpy(), expected.se().to_numpy(), rtol=1e-5)


def test_formula_parser_rejects_unknown_funcs_3way_interactions_and_lags():
    """Findings 6 & 15: reject unknown functions, 3-way interactions, lags; allow I(x*2) and log/log."""
    parser = FormulaParser()
    with pytest.raises(ValueError, match="Unsupported transform function"):
        parser.parse("y ~ abs(x)")
    with pytest.raises(ValueError, match="Unsupported transform function"):
        parser.parse("y ~ log10(x)")
    with pytest.raises(ValueError, match="2-way interactions"):
        parser.parse("y ~ x1 * x2 * x3")
    with pytest.raises(NotImplementedError, match="Lag/lead"):
        parser.parse("y ~ L.x")

    rng = np.random.default_rng(113)
    n = 200
    x1 = rng.uniform(1.0, 5.0, n)
    x2 = rng.uniform(1.0, 5.0, n)
    y = 1.0 + 2.0 * (x1 * 2.0) + 3.0 * (np.log(x1) / np.log(x2 + 1.0)) + rng.normal(0, 0.05, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    m = duckreg("y ~ I(x1 * 2) + (log(x1) / log(x2 + 1))", data=df, se_method="HC1")
    assert abs(m.coef().iloc[1] - 2.0) < 0.05
    assert abs(m.coef().iloc[2] - 3.0) < 0.05


def test_multi_outcome_raises_not_implemented():
    """Finding 7: multi-outcome formulas raise explicitly instead of corrupting output."""
    df = pd.DataFrame({"y1": [1.0, 2.0, 3.0, 4.0], "y2": [2.0, 3.0, 4.0, 5.0], "x": [1.0, 2.0, 1.5, 2.5]})
    with pytest.raises(NotImplementedError, match="Multiple outcome"):
        duckreg("y1 + y2 ~ x", data=df, se_method="HC1")


def test_count_column_and_cluster_on_regressor():
    """Finding 8: regressor named 'count' and clustering on a covariate work cleanly."""
    rng = np.random.default_rng(127)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    cnt = rng.integers(1, 10, size=n).astype(float)
    x1 = rng.standard_normal(n)
    y = 1.0 + 2.0 * cnt + 0.5 * x1 + rng.standard_normal(15)[fe] + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "count": cnt, "x1": x1, "fe": fe})
    df_renamed = df.rename(columns={"count": "cnt_renamed"})

    for formula_c, formula_r in [("y ~ count + x1", "y ~ cnt_renamed + x1"),
                                 ("y ~ count + x1 | fe", "y ~ cnt_renamed + x1 | fe")]:
        for fitter in ("numpy", "duckdb"):
            mc = duckreg(formula_c, data=df, se_method="HC1", fitter=fitter)
            mr = duckreg(formula_r, data=df_renamed, se_method="HC1", fitter=fitter)
            assert mc.n_obs == n
            np.testing.assert_allclose(mc.coef().to_numpy(), mr.coef().to_numpy(), rtol=1e-6)
            np.testing.assert_allclose(mc.se().to_numpy(), mr.se().to_numpy(), rtol=1e-6)

    # Clustering on a covariate (both pooled and FE)
    for formula in ("y ~ x1 + count", "y ~ x1 + count | fe"):
        m_np = duckreg(formula, data=df, se_method={"CRV1": "count"}, fitter="numpy")
        m_db = duckreg(formula, data=df, se_method={"CRV1": "count"}, fitter="duckdb")
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-5)


def test_mediation_cluster_on_covariate_forwards_fe_args_and_unified_api():
    """Findings 9, 14 & 18: mediation clusters on covariate, forwards max_iterations/tolerance, unified API."""
    rng = np.random.default_rng(131)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    c = np.repeat(np.arange(10), 30).astype(float)
    x = rng.standard_normal(n)
    m1 = 0.7 * x + 0.2 * c + rng.normal(0, 0.3, n)
    m2 = -0.4 * x + 0.1 * c + rng.normal(0, 0.3, n)
    y = 1.0 + 0.5 * x + 1.2 * m1 - 0.8 * m2 + 0.3 * c + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x": x, "c": c, "m1": m1, "m2": m2, "fe": fe})

    for formula in ("y ~ x + c + via(m1, m2)", "y ~ x + c + via(m1, m2) | fe"):
        med = duckreg(
            formula, data=df, se_method={"CRV1": "c"},
            max_iterations=250, tolerance=1e-7,
        )
        assert med.max_iterations == 250
        assert med.tolerance == 1e-7
        assert isinstance(med.summary(), str)
        d = med.as_dict()
        assert "equations" in d and "effects" in d
        assert isinstance(med.tidy(), pd.DataFrame)
        assert med._eq_raw["m1"][1].XtX_inv is med._eq_raw["m2"][1].XtX_inv


def test_student_t_pvalues_and_confint_use_dft():
    """Finding 10: p-values and 95% CIs use t(df_t), not hardcoded Normal 1.96."""
    from scipy import stats

    rng = np.random.default_rng(137)
    G = 8
    n = G * 20
    cl = np.repeat(np.arange(G), 20)
    x = rng.standard_normal(n)
    y = 1.0 + 0.3 * x + rng.standard_normal(G)[cl] * 0.5 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "x": x, "cl": cl})

    m = duckreg("y ~ x", data=df, se_method={"CRV1": "cl"})
    assert m.results.df_t == G - 1
    expected_p = 2 * stats.t.sf(np.abs(m.tstat().to_numpy()), G - 1)
    expected_crit = stats.t.ppf(0.975, G - 1)
    np.testing.assert_allclose(m.pvalue().to_numpy(), expected_p, rtol=1e-12)
    ci = m.confint()
    np.testing.assert_allclose(
        ci["ci_upper"].to_numpy() - m.coef().to_numpy(),
        expected_crit * m.se().to_numpy(),
        rtol=1e-12,
    )


def test_small_scale_regressor_not_shrunk_by_default_alpha():
    """Finding 11: small-scale regressors (1e-6) must not be biased by 1e-8 ridge penalty."""
    rng = np.random.default_rng(139)
    n = 1000
    x = rng.normal(0.0, 1e-6, size=n)
    y = 2.0 + 3.0e6 * x + rng.normal(0.0, 1e-4, size=n)
    df = pd.DataFrame({"y": y, "x": x})

    for fitter in ("numpy", "duckdb"):
        m = duckreg("y ~ x", data=df, se_method="HC1", fitter=fitter)
        np.testing.assert_allclose(m.coef()["x"], 3.0e6, rtol=1e-2)


def test_2sls_no_none_column_and_merged_fe_cluster_and_xtx_reuse():
    """Findings 12 & 17: no stray 'None' column, merged-FE clustering works, XtX reused."""
    from unittest.mock import patch

    rng = np.random.default_rng(149)
    n_a, n_b, rep = 6, 4, 10
    n = n_a * n_b * rep
    a = np.repeat(np.arange(n_a), n_b * rep)
    b = np.tile(np.repeat(np.arange(n_b), rep), n_a)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, n)
    y = 1.5 * endog + 0.5 * x + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "a": a, "b": b})

    # Merged FE clustering in 2SLS must not fail in raw-table WHERE clause
    m_crv = duckreg("y ~ x | a^b | (endog ~ z)", data=df, se_method={"CRV1": "a^b"}, fitter="duckdb")
    assert m_crv.vcov is not None

    # No stray 'None' column when unclustered, and fit_vcov reuses cached XtX
    from duckreg.estimators import Duck2SLS
    m = Duck2SLS(
        db_name=":memory:", table_name="_t",
        formula=FormulaParser().parse("y ~ x | a | (endog ~ z)"),
        fitter="duckdb", keep_connection_open=True,
    )
    m.conn.register("_t", df)
    try:
        m.prepare_data()
        cols = m._get_table_columns(m._STAGING_TABLE)
        assert "None" not in cols and "none" not in {c.lower() for c in cols}
        m.compress_data()
        m.point_estimate = m.estimate()
        with patch("duckreg.core.fitters.duckdb_fitter.compute_sufficient_stats_sql") as spy:
            m.fit_vcov("HC1")
        spy.assert_not_called()
    finally:
        m.close()


def test_numpy_demean_float_validation_and_converged_flag():
    """Finding 13: NumpyDemeanTransformer validates FLOAT tolerance and reports converged accurately."""
    rng = np.random.default_rng(151)
    n = 100
    df = pd.DataFrame({
        "y": rng.standard_normal(n),
        "x": rng.standard_normal(n),
        "const_x": np.full(n, 5.0),
        "fe": np.repeat(np.arange(10), 10),
    })

    with pytest.raises(ValueError, match="tolerance >= 1e-7"):
        duckreg("y ~ x | fe", data=df, demean_backend="numpy", residual_type="FLOAT", tolerance=1e-8)

    m = duckreg(
        "y ~ x | fe", data=df, demean_backend="numpy",
        max_iterations=1, se_method="HC1",
    )
    assert m.as_dict()["estimation_info"]["converged"] is True


# ============================================================================
# Ponytail review regression tests (Findings 1-18)
# ============================================================================


def test_large_mean_y_no_catastrophic_cancellation_duckdb():
    """Finding 1: large-mean y must produce accurate positive SEs on DuckDB (iid and HC1)."""
    rng = np.random.default_rng(201)
    n = 300
    x = rng.normal(size=n)
    x_bin = rng.integers(0, 3, size=n).astype(float)
    y_cont = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    y_comp = 1e8 + 2.0 * x_bin + rng.normal(0.0, 0.2, size=n)
    df_cont = pd.DataFrame({"y": y_cont, "x": x})
    df_comp = pd.DataFrame({"y": y_comp, "x": x_bin})

    for df_case, comp in ((df_cont, -1), (df_comp, None)):
        for se in ("iid", "HC1"):
            m_np = duckreg("y ~ x", data=df_case, fitter="numpy", compression=comp, se_method=se)
            m_db = duckreg("y ~ x", data=df_case, fitter="duckdb", compression=comp, se_method=se)
            se_np = m_np.se().to_numpy()
            se_db = m_db.se().to_numpy()
            assert np.all(np.isfinite(se_db)) and np.all(se_db > 0)
            np.testing.assert_allclose(se_db, se_np, rtol=1e-5)


def test_int32_large_values_no_overflow():
    """Finding 2: INT32 outcome/regressors >= 50_000 must not overflow in SQL multiplication."""
    rng = np.random.default_rng(202)
    n = 200
    x = (50_000 + rng.integers(0, 5_000, size=n)).astype(np.int32)
    z = (60_000 + rng.integers(0, 5_000, size=n)).astype(np.int32)
    endog = (55_000 + (z - 60_000) + rng.integers(-200, 200, size=n)).astype(np.int32)
    y = (70_000 + 2 * (endog - 55_000) + (x - 50_000) + rng.integers(-200, 200, size=n)).astype(np.int32)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog})

    for formula in ("y ~ x", "y ~ x | | (endog ~ z)"):
        m_np = duckreg(formula, data=df, fitter="numpy", se_method="HC1")
        m_db = duckreg(formula, data=df, fitter="duckdb", se_method="HC1")
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-5)


def test_coef_names_parity_duckdb_vs_numpy():
    """Finding 3: fitter='duckdb' and fitter='numpy' produce identical coef_names_."""
    rng = np.random.default_rng(203)
    n = 200
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "x1": rng.uniform(0.5, 5.0, size=n),
        "x2": rng.normal(size=n),
        "fe": np.repeat(np.arange(10), 20),
    })

    for formula in ("y ~ log(x1) + I(x2^2)", "y ~ log(x1) + I(x2^2) | fe"):
        m_np = duckreg(formula, data=df, fitter="numpy")
        m_db = duckreg(formula, data=df, fitter="duckdb")
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-8)


def test_sql_reserved_words_across_roles():
    """Finding 4: SQL reserved words ('order', 'group') work as outcome, endog, inst, mediator."""
    rng = np.random.default_rng(204)
    n = 200
    group = rng.normal(size=n)
    x = rng.normal(size=n)
    endog = 0.7 * group + 0.2 * x + rng.normal(0, 0.3, size=n)
    order = 1.5 * endog + 0.5 * x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"order": order, "group": group, "x": x, "endog": endog})

    m_ols = duckreg("order ~ x + group", data=df, fitter="duckdb", se_method="HC1")
    assert "group" in m_ols.coef_names_

    m_iv = duckreg("order ~ x | | (endog ~ group)", data=df, fitter="duckdb", se_method="HC1")
    assert "endog" in m_iv.coef_names_

    m_iv2 = duckreg("y ~ x | | (order ~ group)", data=df.rename(columns={"endog": "y"}), fitter="duckdb")
    assert "order" in m_iv2.coef_names_

    for med_fitter in ("numpy", "duckdb"):
        m_med = duckreg("group ~ x + via(order)", data=df, fitter=med_fitter, se_method="HC1")
        assert "order" in m_med.mediation_results.mediator_results


def test_formula_parser_literals_scinotation_compound_collisions_and_merged_fe():
    """Findings 5, 6, 7, 8: string literals, sci notation, compound transforms, sql_name collisions, JSON merged FE."""
    rng = np.random.default_rng(205)
    n = 120
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.uniform(0.5, 5.0, size=n),
        "x1": rng.uniform(0.5, 3.0, size=n),
        "x2": rng.uniform(0.5, 3.0, size=n),
        "state": rng.choice(["CA", "NY", "TX"], size=n),
        "a": np.where(np.arange(n) < 60, "new_york", "new"),
        "b": np.where(np.arange(n) < 60, "tech", "york_tech"),
    })
    df["y"] = 2.0 * (df["state"] == "CA").astype(float) + 0.5 * np.log(df["x"] + 1e-6) + rng.normal(0, 0.1, size=n)

    # Finding 5: string literal 'CA' must not appear as a source column
    f_lit = FormulaParser().parse("y ~ (state == 'CA') + log(x + 1e-6) + log(x1 + x2)")
    null_cols = set(f_lit.get_source_columns_for_null_check())
    assert "CA" not in null_cols
    assert {"y", "state", "x", "x1", "x2"}.issubset(null_cols)
    m_lit = duckreg("y ~ (state == 'CA') + log(x + 1e-6) + log(x1 + x2)", data=df)
    assert np.all(np.isfinite(m_lit.coef().to_numpy()))

    # Finding 7: colliding expressions must receive distinct sql_names
    f_col = FormulaParser().parse("y ~ I(x + 1) + I(x - 1) + I(x * 2) + I(x / 2)")
    sql_names = f_col.get_covariate_sql_names()
    assert len(sql_names) == len(set(sql_names)) == 4
    m_col = duckreg("y ~ I(x + 1) + I(x - 1)", data=df)
    assert len(m_col.coef()) == 3

    # Finding 8: ("new_york", "tech") and ("new", "york_tech") must remain 2 distinct FE groups
    df_fe = df.copy()
    df_fe["y"] = np.where(df_fe["a"] == "new_york", 100.0, -100.0) + 2.0 * df_fe["x"] + rng.normal(0, 0.1, size=n)
    m_mfe = duckreg("y ~ x | a^b", data=df_fe, demean_backend="duckdb")
    np.testing.assert_allclose(m_mfe.coef()["x"], 2.0, atol=0.1)


def test_first_stage_to_string_prints_estimates():
    """Finding 9: FirstStageResults.to_string() must print regressor/instrument estimates, not just header."""
    rng = np.random.default_rng(206)
    n = 200
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    endog = 1.5 * z - 0.5 * x + rng.normal(0, 0.3, size=n)
    y = 2.0 * endog + x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog})

    m = duckreg("y ~ x | | (endog ~ z)", data=df)
    text = m.first_stage["endog"].to_string()
    assert "REGRESSION RESULTS" not in text
    assert "Variable" in text
    assert "z" in text
    assert "x" in text
    assert "1.5" in text or f"{m.first_stage['endog'].coefficients.flatten()[2]:.4f}" in text


def test_combined_via_and_iv_raises_not_implemented():
    """Finding 10: combining via(...) with IV must raise NotImplementedError."""
    df = pd.DataFrame({
        "y": np.ones(20), "x": np.arange(20, dtype=float),
        "m": np.arange(20, dtype=float), "endog": np.arange(20, dtype=float),
        "z": np.arange(20, dtype=float),
    })
    with pytest.raises(NotImplementedError, match="mediation"):
        duckreg("y ~ x + via(m) | | (endog ~ z)", data=df)


def test_crv1_duckdb_out_of_core_and_mediation_duckdb_parity():
    """Finding 11: DuckDB CRV1 and DuckMediation(fitter='duckdb') match NumPy."""
    rng = np.random.default_rng(207)
    G, rep = 20, 15
    n = G * rep
    cl = np.repeat(np.arange(G), rep)
    fe = np.tile(np.arange(5), n // 5)
    x = rng.normal(size=n)
    c = rng.normal(size=n)
    m1 = 0.8 * x + 0.3 * c + rng.normal(0, 0.4, size=n)
    y = 0.5 * x + 1.2 * m1 + 0.4 * c + rng.normal(0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "c": c, "m1": m1, "cl": cl, "fe": fe})

    # CRV1 DuckDB vs NumPy (OLS and FE)
    for formula in ("y ~ x + c", "y ~ x + c | fe"):
        m_np = duckreg(formula, data=df, fitter="numpy", se_method={"CRV1": "cl"})
        m_db = duckreg(formula, data=df, fitter="duckdb", se_method={"CRV1": "cl"})
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-7)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-6)

    # DuckMediation(fitter='duckdb') vs NumPy (no FE and with FE, HC1 and CRV1)
    for formula, se in (
        ("y ~ x + c + via(m1)", "HC1"),
        ("y ~ x + c + via(m1) | fe", {"CRV1": "cl"}),
    ):
        med_np = duckreg(formula, data=df, fitter="numpy", se_method=se)
        med_db = duckreg(formula, data=df, fitter="duckdb", se_method=se)
        np.testing.assert_allclose(
            med_db.mediation_results.outcome_result.coefficients.flatten(),
            med_np.mediation_results.outcome_result.coefficients.flatten(),
            rtol=1e-7,
        )
        np.testing.assert_allclose(
            med_db.mediation_results.outcome_result.std_errors,
            med_np.mediation_results.outcome_result.std_errors,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            med_db.mediation_results.effects.total_indirect,
            med_np.mediation_results.effects.total_indirect,
            rtol=1e-7,
        )
        np.testing.assert_allclose(
            med_db.mediation_results.effects.total_indirect_se,
            med_np.mediation_results.effects.total_indirect_se,
            rtol=1e-6,
        )


def test_post_fit_ram_release_temp_db_cleanup_and_fe_param_forwarding(tmp_path):
    """Findings 13 & 14: post-fit release, cache_dir cleanup, explicit db_name preserved, FE kwargs forwarded."""
    rng = np.random.default_rng(208)
    n = 150
    fe = np.repeat(np.arange(10), 15)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, size=n)
    m1 = 0.6 * x + rng.normal(0, 0.3, size=n)
    y = 1.2 * endog + 0.5 * x + 0.4 * m1 + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "m1": m1, "fe": fe})
    pq_path = tmp_path / "panel.parquet"
    df.to_parquet(pq_path)

    # Temp cache_dir DB file is cleaned up on close()
    cache_dir = tmp_path / "cache"
    m_cache = duckreg("y ~ x | fe", data=pq_path, cache_dir=str(cache_dir))
    assert m_cache._closed is True
    assert list(cache_dir.glob("*.db*")) == []

    # Explicit user db_name is NOT deleted on close()
    explicit_db = tmp_path / "keep_me.db"
    m_explicit = duckreg("y ~ x | fe", data=pq_path, db_name=str(explicit_db))
    assert m_explicit._closed is True
    assert explicit_db.exists()

    # Post-fit release of _frame and _eq_data arrays (keeping eq_spec & XtX_inv intact)
    m_fe = duckreg("y ~ x | fe", data=df, demean_backend="numpy")
    assert m_fe._transformer._frame is None

    m_med = duckreg(
        "y ~ x + via(m1) | fe", data=df, demean_backend="duckdb",
        check_interval=7, convergence_sample=0.8, min_iterations_before_check=2,
        check_interval_growth=False, max_check_interval=15,
        singleton_pruning="one_pass", fe_order="descending_groups",
        drop_constant_variables=True, residual_type="FLOAT", tolerance=1e-6,
    )
    assert m_med._eq_data["m1"]["X"] is None
    assert m_med._eq_data["m1"]["y"] is None
    assert m_med._eq_data["m1"]["eq_spec"] is not None
    assert m_med._demean_transformer.check_interval == 7
    assert m_med._demean_transformer.convergence_sample == 0.8
    assert m_med._demean_transformer.min_iterations_before_check == 2
    assert m_med._demean_transformer.check_interval_growth is False
    assert m_med._demean_transformer.max_check_interval == 15
    assert m_med._demean_transformer.singleton_pruning == "one_pass"
    assert m_med._demean_transformer.fe_order == "descending_groups"
    assert m_med._demean_transformer.drop_constant_variables is True
    assert m_med._demean_transformer.residual_type == "FLOAT"

    # FE params forwarded to Duck2SLS as well
    m_iv = duckreg(
        "y ~ x | fe | (endog ~ z)", data=df, demean_backend="duckdb",
        check_interval=6, convergence_sample=0.9, min_iterations_before_check=3,
        check_interval_growth=False, max_check_interval=12,
        singleton_pruning="one_pass", fe_order="ascending_groups",
        drop_constant_variables=True, residual_type="FLOAT", tolerance=1e-6,
    )
    assert m_iv._demean_transformer.check_interval == 6
    assert m_iv._demean_transformer.convergence_sample == 0.9
    assert m_iv._demean_transformer.min_iterations_before_check == 3
    assert m_iv._demean_transformer.check_interval_growth is False
    assert m_iv._demean_transformer.max_check_interval == 12
    assert m_iv._demean_transformer.singleton_pruning == "one_pass"
    assert m_iv._demean_transformer.fe_order == "ascending_groups"
    assert m_iv._demean_transformer.drop_constant_variables is True
    assert m_iv._demean_transformer.residual_type == "FLOAT"


