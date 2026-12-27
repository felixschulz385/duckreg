"""Tests for perf-batch-3 optimizations (S5-S8)."""

from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import DuckMediation, duckreg
from duckreg.core.residual_aggregates import (
    compute_residual_aggregates_numpy,
    compute_residual_aggregates_sql,
)
from duckreg.core.engines.array import ArrayEngine
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.core.transformers import IterativeDemeanTransformer, NumpyDemeanTransformer
from duckreg.core.transformers.fe_prep import compute_fe_nesting_for_table
from duckreg.core.vcov import SSCConfig, VcovContext, compute_cluster_scores, compute_twoway_cluster_vcov


class _SQLRecorder:
    """Thin DuckDB connection proxy that records executed SQL strings."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self._conn = conn
        self.queries = []

    def execute(self, query: str, *args, **kwargs):
        self.queries.append(query)
        return self._conn.execute(query, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


# ---------------------------------------------------------------------------
# S5: Early probe abort + skip failed-probe join + reuse _dict_fe_*
# ---------------------------------------------------------------------------

@pytest.fixture
def solve_in_sql(monkeypatch):
    """No memory for the solver: DuckDB tries sweeps first, then PCG in SQL."""
    monkeypatch.setattr(IterativeDemeanTransformer, "_memory_limit_bytes", lambda self: 0)


def _make_staggered_panel(n_units: int = 300, window: int = 3, n_periods: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_periods - window + 1, size=n_units)
    unit = np.repeat(np.arange(n_units), window)
    year = (starts[:, None] + np.arange(window)).ravel()
    u_fe = np.repeat(rng.standard_normal(n_units), window)
    t_fe = rng.standard_normal(n_periods)[year]
    x = rng.standard_normal(len(unit)) + 0.5 * u_fe + 0.5 * t_fe
    y = 1.5 * x + u_fe + t_fe + rng.standard_normal(len(unit)) * 0.2
    return pd.DataFrame({"unit": unit, "year": year, "x": x, "y": y})


def _make_near_balanced_panel(n_units: int = 80, n_periods: int = 10, seed: int = 7):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_periods)
    year = np.tile(np.arange(n_periods), n_units)
    df = pd.DataFrame({
        "unit": unit,
        "year": year,
        "x": rng.standard_normal(len(unit)) + 0.2 * (unit % 5),
        "y": rng.standard_normal(len(unit)) + 0.3 * year,
    })
    keep = rng.random(len(df)) > 0.05
    return df.loc[keep].reset_index(drop=True)


@pytest.mark.parametrize("backend", ["duckdb", "numpy"])
@pytest.mark.parametrize("panel", ["staggered", "near_balanced"])
def test_s5_solve_in_memory_runs_without_sweeps(backend, panel):
    df = _make_staggered_panel() if panel == "staggered" else _make_near_balanced_panel()
    cls = IterativeDemeanTransformer if backend == "duckdb" else NumpyDemeanTransformer
    with duckdb.connect() as conn:
        conn.register("d", df)
        t = cls(conn=conn, table_name="d", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-8)
        t.fit_transform(["x", "y"])
    assert (t.demean_method, t.n_iterations) == ("direct", 1)


def test_s5_early_probe_abort_on_staggered_panel(solve_in_sql):
    df = _make_staggered_panel()
    conn = duckdb.connect()
    conn.register("staggered", df)
    t = IterativeDemeanTransformer(conn=conn, table_name="staggered", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-8)
    t.fit_transform(["x", "y"])
    assert t.demean_method == "pcg-sql"
    # 3 sweeps before contraction abort + 1 solve = 4
    assert t.n_iterations == 4
    conn.close()


def test_s5_near_balanced_still_converges_in_probe(solve_in_sql):
    df = _make_near_balanced_panel()
    conn = duckdb.connect()
    conn.register("near_bal", df)
    t = IterativeDemeanTransformer(conn=conn, table_name="near_bal", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-8)
    t.fit_transform(["x", "y"])
    assert t.demean_method == "probe"
    assert 2 <= t.n_iterations <= 8
    conn.close()


def test_s5_easy_panel_converges_early_at_sweep_2(solve_in_sql):
    rng = np.random.default_rng(11)
    n_u, n_t = 60, 8
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    df = pd.DataFrame({
        "unit": unit,
        "year": year,
        "x": rng.standard_normal(len(unit)) + 0.1 * (unit % 4),
    })
    # Drop a single cell so complete-Cartesian shortcut doesn't fire, leaving rho ~ 1/n_u
    df = df.iloc[1:].reset_index(drop=True)
    conn = duckdb.connect()
    conn.register("easy", df)
    t = IterativeDemeanTransformer(conn=conn, table_name="easy", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-2)
    t.fit_transform(["x"])
    assert t.demean_method == "probe"
    assert t.n_iterations == 2
    conn.close()


def test_s5_skip_failed_probe_join_and_reuse_dicts(solve_in_sql):
    df = _make_staggered_panel()
    raw_conn = duckdb.connect()
    raw_conn.register("staggered", df)
    rec = _SQLRecorder(raw_conn)

    t = IterativeDemeanTransformer(
        conn=rec, table_name="staggered", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-8
    )
    t.fit_transform(["x", "y"])

    assert t.demean_method == "pcg-sql"
    # Failed probe must not rebuild demeaned_data from _fe_store JOIN _resid_store
    assert not any('JOIN "_resid_store"' in q for q in rec.queries)
    # The solve must reuse the _dict_fe_* tables of the probe
    assert sum('CREATE OR REPLACE TABLE "_dict_fe_' in q for q in rec.queries) == 2
    # _dict_fe_* tables must be dropped after fit_transform finishes
    tables = set(raw_conn.execute("SELECT table_name FROM information_schema.tables").fetchdf()["table_name"])
    assert "_dict_fe_0" not in tables and "_dict_fe_1" not in tables
    assert t._fe_dicts_ready is False
    raw_conn.close()


def test_s5_stale_dict_fe_not_reused_when_probe_skipped(monkeypatch):
    import duckreg.core.transformers.iterative_demean as idm

    monkeypatch.setattr(idm, "PROBE_SWEEPS", 0)
    df = _make_staggered_panel(n_units=30, window=4, n_periods=10)
    raw_conn = duckdb.connect()
    raw_conn.register("staggered", df)
    # Plant a bogus stale _dict_fe_0 table on the same connection
    raw_conn.execute('CREATE TABLE "_dict_fe_0" AS SELECT 999999 AS unit, 0::UINTEGER AS "_code_fe_0"')

    t = IterativeDemeanTransformer(
        conn=raw_conn, table_name="staggered", fe_cols=["unit", "year"], remove_singletons=False, tolerance=1e-8
    )
    t.fit_transform(["x"])
    assert t.demean_method == "direct"
    assert t.n_obs == len(df)
    res = raw_conn.execute(f"SELECT {t.transform_query(['x'])} FROM {t._RESULT_TABLE}").fetchdf()
    assert len(res) == len(df)
    assert np.all(np.isfinite(res["x"].to_numpy()))

    # Also with 3 FEs and the SQL solver
    monkeypatch.setattr(IterativeDemeanTransformer, "_memory_limit_bytes", lambda self: 0)
    df3 = df.assign(s=(df["unit"] + df["year"]) % 5)
    raw_conn.register("stag3", df3)
    rec = _SQLRecorder(raw_conn)
    t3 = IterativeDemeanTransformer(
        conn=rec, table_name="stag3", fe_cols=["unit", "year", "s"], remove_singletons=False, tolerance=1e-8
    )
    t3.fit_transform(["x"])
    assert t3.demean_method == "pcg-sql"
    tables = set(raw_conn.execute("SELECT table_name FROM information_schema.tables").fetchdf()["table_name"])
    assert not tables & {"_dict_fe_0", "_dict_fe_1", "_dict_fe_2", "_cells", "_level_effects", "_pcg_s"}
    raw_conn.close()


# ---------------------------------------------------------------------------
# S6: SQL-PCG GROUPING SETS matvec + two-way CRV1 SQL + pd.factorize
# ---------------------------------------------------------------------------

def test_s6_sql_pcg_grouping_sets_3fe_and_4fe_with_level_nested(monkeypatch):
    monkeypatch.setattr(IterativeDemeanTransformer, "_memory_limit_bytes", lambda self: 0)
    rng = np.random.default_rng(101)
    # 3-FE staggered panel with some levels appearing in only one level of fe0 (zero-diag level_nested)
    n_u = 180
    u = np.repeat(np.arange(n_u), 5)
    starts = rng.integers(0, 12, size=n_u)
    t = (starts[:, None] + np.arange(5)).ravel()
    s = (u * 3 + t) % 25
    # Force one level of s (s == 24) to appear in only one level of u
    s[s == 24] = 0
    s[:3] = 24
    u[:3] = 0
    f4 = (u + 2 * t + s) % 11
    x = rng.standard_normal(len(u)) + 0.3 * (u % 7) + 0.2 * t - 0.1 * s + 0.15 * f4
    y = 2.0 * x + 0.4 * (u % 5) - 0.3 * t + rng.standard_normal(len(u)) * 0.2
    df = pd.DataFrame({"u": u, "t": t, "s": s, "f4": f4, "x": x, "y": y})

    for fe_cols in (["u", "t", "s"], ["u", "t", "s", "f4"]):
        conn_sql = duckdb.connect()
        conn_np = duckdb.connect()
        conn_sql.register("p", df)
        conn_np.register("p", df)
        rec = _SQLRecorder(conn_sql)

        t_sql = IterativeDemeanTransformer(
            conn=rec, table_name="p", fe_cols=fe_cols, remove_singletons=False, tolerance=1e-9
        )
        t_np = NumpyDemeanTransformer(
            conn=conn_np, table_name="p", fe_cols=fe_cols, remove_singletons=False, tolerance=1e-9
        )
        t_sql.fit_transform(["x", "y"])
        t_np.fit_transform(["x", "y"])

        assert t_sql.demean_method == "pcg-sql"
        assert t_np.demean_method == "direct"
        # Verify single-scan GROUPING SETS matvec was used and the probe's dicts were reused
        assert any("GROUP BY GROUPING SETS" in q and '"_cells"' in q for q in rec.queries)
        assert sum('CREATE OR REPLACE TABLE "_dict_fe_' in q for q in rec.queries) == len(fe_cols)

        out_sql = conn_sql.execute(
            f"SELECT {t_sql.transform_query(['x', 'y'])} FROM {t_sql._RESULT_TABLE} ORDER BY u, t, s, f4"
        ).fetchdf() if "f4" in fe_cols else conn_sql.execute(
            f"SELECT {t_sql.transform_query(['x', 'y'])} FROM {t_sql._RESULT_TABLE} ORDER BY u, t, s"
        ).fetchdf()
        out_np = conn_np.execute(
            f"SELECT {t_np.transform_query(['x', 'y'])} FROM {t_np._RESULT_TABLE} ORDER BY u, t, s, f4"
        ).fetchdf() if "f4" in fe_cols else conn_np.execute(
            f"SELECT {t_np.transform_query(['x', 'y'])} FROM {t_np._RESULT_TABLE} ORDER BY u, t, s"
        ).fetchdf()
        np.testing.assert_allclose(out_sql[["x", "y"]].to_numpy(), out_np[["x", "y"]].to_numpy(), atol=1e-8)
        conn_sql.close()
        conn_np.close()


def test_s6_twoway_crv1_sql_single_scan_matches_numpy():
    rng = np.random.default_rng(77)
    n = 1500
    c1_int = rng.integers(0, 25, size=n)
    c2_str = np.array([f"grp_{i}" for i in rng.integers(0, 18, size=n)])
    fe1 = rng.integers(0, 30, size=n)
    fe2 = rng.integers(0, 12, size=n)
    x1 = rng.standard_normal(n) + 0.2 * fe1
    x2 = rng.integers(0, 4, size=n).astype(float)
    z = rng.standard_normal(n)
    endog = 0.7 * z + 0.3 * x1 + rng.standard_normal(n) * 0.5
    y = 1.5 * x1 - 0.8 * x2 + 2.0 * endog + 0.1 * fe1 + 0.2 * fe2 + rng.standard_normal(n)
    df = pd.DataFrame({
        "y": y, "x1": x1, "x2": x2, "z": z, "endog": endog,
        "fe1": fe1, "fe2": fe2, "c1": c1_int, "c2": c2_str,
    })

    # Verify _sql_cluster_meat_for_group is NOT called for two-way CRV1
    with patch(
        "duckreg.core.residual_aggregates._sql_cluster_meat_for_group",
        side_effect=AssertionError("Two-way CRV1 should use single-scan _sql_twoway_cluster_meat"),
    ):
        for formula, compression in (
            ("y ~ x1 + x2", -1),
            ("y ~ x2", None),  # compressed strata
            ("y ~ x1 + x2 | fe1 + fe2", -1),
            ("y ~ x1 | fe1 + fe2 | (endog ~ z)", -1),
        ):
            m_sql = duckreg(formula, data=df, se_method={"CRV1": "c1 + c2"}, fitter="duckdb", compression=compression)
            m_np = duckreg(formula, data=df, se_method={"CRV1": "c1 + c2"}, fitter="numpy", compression=compression)
            np.testing.assert_allclose(m_sql.point_estimate, m_np.point_estimate, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(m_sql.vcov, m_np.vcov, rtol=1e-10, atol=1e-10)

    # Check both Gdf='min' and Gdf='conventional' directly via compute_residual_aggregates_sql / numpy
    conn = duckdb.connect()
    conn.register("tbl", df.assign(w=1.0))
    theta = np.array([0.5, 1.2, -0.3])
    X = np.column_stack([np.ones(n), x1, x2])
    agg_sql = compute_residual_aggregates_sql(
        theta=theta, conn=conn, table_name="tbl", x_cols=["x1", "x2"], y_col="y",
        weight_col="w", cluster_col=["c1", "c2"], add_intercept=True,
        compute_rss=False, compute_cluster_meat=True,
    )
    agg_np = compute_residual_aggregates_numpy(
        theta=theta, X=X, y=y, weights=np.ones(n), cluster_ids=[c1_int, c2_str],
        compute_rss=False, compute_cluster_scores=True,
    )
    (m1_s, g1_s), (m2_s, g2_s), (m12_s, g12_s) = agg_sql["meat_twoway"]
    (cs1, g1_n), (cs2, g2_n), (cs12, g12_n) = agg_np["cluster_scores_twoway"]
    assert (g1_s, g2_s, g12_s) == (g1_n, g2_n, g12_n)
    np.testing.assert_allclose(m1_s, cs1.T @ cs1, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m2_s, cs2.T @ cs2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m12_s, cs12.T @ cs12, rtol=1e-10, atol=1e-10)

    bread = np.linalg.inv(X.T @ X)
    ctx = VcovContext(N=n, k=3)
    for gdf in ("min", "conventional"):
        cfg = SSCConfig(kadj=True, kfixef="full", Gadj=True, Gdf=gdf)
        v_sql, _ = compute_twoway_cluster_vcov(bread, ctx, m1_s, g1_s, m2_s, g2_s, m12_s, g12_s, cfg)
        v_np, _ = compute_twoway_cluster_vcov(bread, ctx, cs1.T @ cs1, g1_n, cs2.T @ cs2, g2_n, cs12.T @ cs12, g12_n, cfg)
        np.testing.assert_allclose(v_sql, v_np, rtol=1e-10, atol=1e-10)

    # Edge cases: c1 == c2, case-insensitive duplicate ['c1', 'C1'], and empty table
    for dup_cols in (["c1", "c1"], ["c1", "C1"]):
        agg_dup = compute_residual_aggregates_sql(
            theta=theta, conn=conn, table_name="tbl", x_cols=["x1", "x2"], y_col="y",
            weight_col="w", cluster_col=dup_cols, add_intercept=True,
            compute_rss=False, compute_cluster_meat=True,
        )
        assert all(g == g1_s for _, g in agg_dup["meat_twoway"])
        np.testing.assert_allclose(agg_dup["meat_twoway"][0][0], m1_s, rtol=1e-12)
    agg_empty = compute_residual_aggregates_sql(
        theta=theta, conn=conn, table_name="tbl", x_cols=["x1", "x2"], y_col="y",
        weight_col="w", cluster_col=["c1", "c2"], add_intercept=True,
        where_clause="WHERE 1 = 0", compute_rss=False, compute_cluster_meat=True,
    )
    assert all(g == 0 and np.all(m == 0) for m, g in agg_empty["meat_twoway"])
    conn.close()


def test_s6_compute_cluster_scores_sort_and_edge_cases():
    rng = np.random.default_rng(12)
    scores = rng.standard_normal((200, 4))
    ids = np.array([f"c_{i}" for i in rng.integers(0, 15, size=200)])

    cs_sorted, g_sorted = compute_cluster_scores(scores, ids, sort=True)
    cs_unsorted, g_unsorted = compute_cluster_scores(scores, ids, sort=False)
    assert g_sorted == g_unsorted
    expected = np.vstack([scores[ids == k].sum(axis=0) for k in sorted(set(ids))])
    np.testing.assert_allclose(cs_sorted, expected, atol=1e-12)
    np.testing.assert_allclose(cs_unsorted.T @ cs_unsorted, cs_sorted.T @ cs_sorted, rtol=1e-12, atol=1e-12)

    # Empty and zero-column edge cases
    cs_empty, g_empty = compute_cluster_scores(np.empty((0, 3)), np.empty(0, dtype=int))
    assert cs_empty.shape == (0, 3) and g_empty == 0
    cs_zero, g_zero = compute_cluster_scores(np.empty((10, 0)), np.arange(10) % 3, sort=False)
    assert cs_zero.shape == (3, 0) and g_zero == 3


# ---------------------------------------------------------------------------
# S7: Reuse FE-in-FE nesting results + _fe_level_counts on NumpyDemeanTransformer
# ---------------------------------------------------------------------------

def test_s7_fe_nesting_reused_across_backends_and_estimators():
    rng = np.random.default_rng(55)
    n_firms, n_years = 60, 6
    firm = np.repeat(np.arange(n_firms), n_years)
    industry = firm // 10  # firm nested in industry
    year = np.tile(np.arange(n_years), n_firms)
    cluster = firm // 15   # firm & industry also nested in cluster
    x = rng.standard_normal(len(firm))
    z = rng.standard_normal(len(firm))
    endog = 0.8 * z + 0.2 * x + rng.standard_normal(len(firm)) * 0.4
    med = 0.6 * x + rng.standard_normal(len(firm)) * 0.4
    y = 1.2 * x + 1.5 * endog + 0.5 * med + 0.1 * firm + 0.2 * year + rng.standard_normal(len(firm))
    df = pd.DataFrame({
        "firm": firm, "industry": industry, "year": year, "cluster": cluster,
        "x": x, "z": z, "endog": endog, "med": med, "y": y,
    })

    # Direct check: compute_fe_nesting_for_table runs 0 FE-in-FE queries when precomputed_fe_nested is given
    raw_conn = duckdb.connect()
    raw_conn.register("nest_tbl", df)
    rec = _SQLRecorder(raw_conn)
    levels = {"firm": n_firms, "industry": 6, "year": n_years}
    base_res = compute_fe_nesting_for_table(raw_conn, "nest_tbl", ["firm", "industry", "year"], cluster_col=None, level_counts=levels)
    pre_res = compute_fe_nesting_for_table(rec, "nest_tbl", ["firm", "industry", "year"], cluster_col=None, level_counts=levels, precomputed_fe_nested={"industry"})
    assert pre_res == base_res == (6, 1)
    assert len(rec.queries) == 0

    # With cluster_col where industry is nested in both firm and cluster: must NOT double-count!
    res_clust_base = compute_fe_nesting_for_table(raw_conn, "nest_tbl", ["firm", "industry", "year"], cluster_col=["cluster"], level_counts=levels)
    res_clust_pre = compute_fe_nesting_for_table(rec, "nest_tbl", ["firm", "industry", "year"], cluster_col=["cluster"], level_counts=levels, precomputed_fe_nested={"industry"})
    assert res_clust_pre == res_clust_base
    # Only FE-in-cluster queries ran (year and firm; industry skipped via already_nested)
    assert len(rec.queries) == 2
    raw_conn.close()

    # End-to-end DuckFE (both FE orders, both demean backends, clustered and non-clustered)
    for fe_formula in ("firm + industry + year", "year + industry + firm"):
        for se in ("HC1", {"CRV1": "cluster"}):
            m_duck = duckreg(f"y ~ x | {fe_formula}", data=df, se_method=se, demean_backend="duckdb", fitter="duckdb")
            m_np = duckreg(f"y ~ x | {fe_formula}", data=df, se_method=se, demean_backend="numpy", fitter="numpy")
            assert m_np.get_vcov_fe_params() == m_duck.get_vcov_fe_params()
            np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # Duck2SLS and DuckMediation count nesting as OLS does (without extra table scans)
    calls = []
    orig = compute_fe_nesting_for_table

    def spy(*args, **kwargs):
        calls.append(kwargs.get("precomputed_fe_nested"))
        return orig(*args, **kwargs)

    with patch("duckreg.estimators.base.compute_fe_nesting_for_table", side_effect=spy):
        iv_m = duckreg("y ~ x | firm + industry + year | (endog ~ z)", data=df, se_method="HC1", demean_backend="numpy")
        med_m = DuckMediation(
            db_name=":memory:",
            table_name="med_tbl",
            outcome="y",
            exposures=["x"],
            mediators=["med"],
            fe_cols=["firm", "industry", "year"],
            demean_backend="numpy",
            seed=42,
        )
        med_m.conn.register("med_tbl", df)
        med_m.fit(se_method="HC1")
    assert iv_m.point_estimate is not None and med_m.point_estimate is not None
    assert calls == []
    ols = duckreg("y ~ x | firm + industry + year", data=df, se_method="HC1", demean_backend="numpy")
    assert iv_m.get_vcov_fe_params()[1:] == ols.get_vcov_fe_params()[1:]
    assert med_m.get_vcov_fe_params()[1:] == ols.get_vcov_fe_params()[1:]


def test_s7_numpy_transformer_populates_nested_when_all_vars_constant():
    conn = duckdb.connect()
    df = pd.DataFrame({
        "firm": [0, 0, 1, 1],
        "industry": [0, 0, 0, 0],
        "x": [3.0, 3.0, 3.0, 3.0],
    })
    conn.register("const_nest", df)
    t = NumpyDemeanTransformer(
        conn=conn, table_name="const_nest", fe_cols=["firm", "industry"],
        remove_singletons=False, drop_constant_variables=True,
    )
    t.fit_transform(["x"])
    assert t._fe_level_counts == {"firm": 2, "industry": 1}
    assert t._nested_fe_parents == {"industry"}
    conn.close()


def test_s7_bijective_and_3fe_chain_and_stale_levels_guard():
    rng = np.random.default_rng(61)
    n = 120
    firm = np.repeat(np.arange(30), 4)
    firm_bij = firm + 100
    state = firm // 5
    country = state // 2
    df = pd.DataFrame({
        "firm": firm, "firm_bij": firm_bij, "state": state, "country": country,
        "x": rng.standard_normal(n),
        "y": rng.standard_normal(n) + 0.2 * firm,
    })
    for backend in ("duckdb", "numpy"):
        m_bij = duckreg("y ~ x | firm + firm_bij", data=df, se_method="HC1", demean_backend=backend, fitter=backend)
        assert m_bij.get_vcov_fe_params() == (60, 2, 30, 1)

        m_chain = duckreg("y ~ x | country + state + firm", data=df, se_method="HC1", demean_backend=backend, fitter=backend)
        assert m_chain.get_vcov_fe_params() == (39, 3, 9, 2)

    # same_sample=False must not pass stale level_counts to compute_fe_nesting_for_table
    m = duckreg("y ~ x | country + state + firm", data=df, se_method="HC1", demean_backend="numpy", fitter="numpy")
    with patch("duckreg.estimators.base.compute_fe_nesting_for_table") as mock_fn:
        mock_fn.return_value = (0, 0)
        m._compute_fe_nesting_for_table("other_tbl", ["country", "state", "firm"])
    assert mock_fn.call_args.kwargs["level_counts"] == {}
    assert mock_fn.call_args.kwargs["precomputed_fe_nested"] is None


# ---------------------------------------------------------------------------
# S8: NumpyDemeanTransformer fast path + DuckFE._estimate_numpy bypass
# ---------------------------------------------------------------------------

def test_s8_numpy_transformer_bincount_singletons():
    conn = duckdb.connect()
    df = pd.DataFrame([
        {"fe1": "a", "fe2": "x", "x": 1.0},
        {"fe1": "a", "fe2": "y", "x": 2.0},
        {"fe1": "b", "fe2": "y", "x": 3.0},
        {"fe1": "c", "fe2": "z", "x": 4.0},
        {"fe1": "c", "fe2": "z", "x": 5.0},
    ])
    conn.register("casc", df)
    t_iter = NumpyDemeanTransformer(conn=conn, table_name="casc", fe_cols=["fe1", "fe2"], singleton_pruning="iterative")
    t_iter.fit_transform(["x"])
    assert t_iter.n_rows_dropped_singletons == 3
    assert t_iter.n_obs == 2
    assert t_iter._fe_level_counts == {"fe1": 1, "fe2": 1}

    t_one = NumpyDemeanTransformer(conn=conn, table_name="casc", fe_cols=["fe1", "fe2"], singleton_pruning="one_pass")
    t_one.fit_transform(["x"])
    assert t_one.n_rows_dropped_singletons == 2
    assert t_one.n_obs == 3
    assert t_one._fe_level_counts == {"fe1": 2, "fe2": 2}
    conn.close()


@pytest.mark.parametrize("se_method", ["HC1", {"CRV1": "unit"}, {"CRV1": "unit + year"}])
def test_s8_duckfe_numpy_uncompressed_bypasses_compressed_view_fetch(se_method):
    rng = np.random.default_rng(33)
    n_u, n_t = 40, 8
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    x1 = rng.standard_normal(len(unit))
    x2 = rng.standard_normal(len(unit))
    y = 1.4 * x1 - 0.7 * x2 + 0.2 * unit + 0.3 * year + rng.standard_normal(len(unit))
    df = pd.DataFrame({"unit": unit, "year": year, "x1": x1, "x2": x2, "y": y})

    with patch.object(
        ArrayEngine, "patterns",
        side_effect=AssertionError("DuckFE(numpy, compression=-1) must not call patterns when retain_compressed=False"),
    ):
        m_np = duckreg(
            "y ~ x1 + x2 | unit + year",
            data=df,
            se_method=se_method,
            demean_backend="numpy",
            fitter="numpy",
            compression=-1,
        )

    m_duck = duckreg(
        "y ~ x1 + x2 | unit + year",
        data=df,
        se_method=se_method,
        demean_backend="duckdb",
        fitter="duckdb",
        compression=-1,
    )
    assert m_np._data_fetched is False
    np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)


def test_s8_duckfe_numpy_bypass_edge_cases():
    rng = np.random.default_rng(44)
    n = 200
    df = pd.DataFrame({
        "unit": np.repeat(np.arange(20), 10),
        "year": np.tile(np.arange(10), 20),
        "x": rng.standard_normal(n),
        "x_dup": 0.0,
        "y": rng.standard_normal(n),
    })
    df["x_dup"] = 2.0 * df["x"]

    # 1-way & 2-way cluster collision (2nd cluster is a regressor), iid, compression="auto", collinear drop
    for formula, se, comp in (
        ("y ~ x | unit", {"CRV1": "x"}, -1),
        ("y ~ x | unit", {"CRV1": "unit + x"}, -1),
        ("y ~ x | unit + year", "iid", "auto"),
        ("y ~ x + x_dup | unit", "HC1", -1),
    ):
        with patch.object(
            ArrayEngine, "patterns",
            side_effect=AssertionError("Must not call patterns when retain_compressed=False"),
        ), patch.object(
            DuckDBEngine, "patterns",
            side_effect=AssertionError("Must not call DuckDBEngine.patterns when retain_compressed=False"),
        ):
            m_np = duckreg(
                formula, data=df, se_method=se,
                demean_backend="numpy", fitter="numpy", compression=comp,
            )
        m_duck = duckreg(
            formula, data=df, se_method=se,
            demean_backend="duckdb", fitter="duckdb", compression=comp,
        )
        np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # retain_compressed=True must NOT bypass df_compressed
    m_ret = duckreg(
        "y ~ x | unit", data=df, se_method="HC1",
        demean_backend="numpy", fitter="numpy", compression=-1, retain_compressed=True,
    )
    assert m_ret.df_compressed is not None
    assert len(m_ret.df_compressed) == n
