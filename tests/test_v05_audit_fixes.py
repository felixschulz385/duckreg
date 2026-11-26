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
