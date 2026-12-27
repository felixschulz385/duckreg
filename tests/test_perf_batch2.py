"""Regression tests for Performance Audit Batch 2 (S1-S5)."""

import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.fitters import DuckDBFitter
from duckreg.core.session import sample_distinct_ratio
from duckreg.core.transformers.two_way_solve import MAX_DENSE_LEVELS


# --------------------------------------------------------------------------- S1
def test_2sls_does_not_import_scipy_stats_when_debug_disabled():
    code = """
import sys
import numpy as np
import pandas as pd
from duckreg import duckreg

rng = np.random.default_rng(7)
n = 300
x = rng.normal(size=n)
z = rng.normal(size=n)
d = 0.7 * z + 0.3 * x + rng.normal(size=n)
y = 1.0 + 1.5 * d + 0.5 * x + rng.normal(size=n)
df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z})

m = duckreg("y ~ x | 0 | (d ~ z)", data=df, se_method="HC1", fitter="duckdb")
assert "scipy.stats" not in sys.modules, f"scipy.stats imported: {sys.modules.get('scipy.stats')}"
fstat = m.first_stage["d"].f_statistic
assert fstat is not None and fstat > 10.0
assert "scipy.stats" in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# --------------------------------------------------------------------------- S2
def test_max_dense_levels_and_pcg_routing():
    assert MAX_DENSE_LEVELS == 2_000

    # Staggered 2-way panel with R = 2_050 > MAX_DENSE_LEVELS routes to PCG.
    rng = np.random.default_rng(11)
    n_u, n_t = 2_200, 2_050
    rows = []
    for u in range(n_u):
        start = u % (n_t - 3)
        for dt in range(3):
            rows.append((u, start + dt))
    df = pd.DataFrame(rows, columns=["u", "t"])
    df["x"] = rng.normal(size=len(df))
    df["y"] = 1.5 * df["x"] + 0.01 * df["u"] + 0.02 * df["t"] + rng.normal(0, 0.2, size=len(df))

    m_duck = duckreg(
        "y ~ x | u + t", data=df, se_method="HC1",
        demean_backend="duckdb",
    )
    m_np = duckreg(
        "y ~ x | u + t", data=df, se_method="HC1",
        demean_backend="numpy",
    )
    assert m_duck.demean_method == "pcg-memory"
    assert m_np.demean_method == "pcg-memory"
    np.testing.assert_allclose(m_duck.point_estimate, m_np.point_estimate, rtol=1e-7)
    np.testing.assert_allclose(m_duck.vcov, m_np.vcov, rtol=1e-6)


def test_iterative_demean_memory_guard_accounts_for_dense_matrix():
    # R = 1_500 <= 2_000, so R^2 * 16 = 36 MB; under memory_limit='64MB',
    # 0.45 * 64MB (~28.8MB) < 36MB -> must fall back to pcg-sql instead of a solve in memory.
    rng = np.random.default_rng(12)
    n_u, n_t = 1_600, 1_500
    rows = []
    for u in range(n_u):
        start = u % (n_t - 3)
        for dt in range(3):
            rows.append((u, start + dt))
    df = pd.DataFrame(rows, columns=["u", "t"])
    df["x"] = rng.normal(size=len(df))
    df["y"] = 2.0 * df["x"] + 0.01 * df["u"] + 0.02 * df["t"] + rng.normal(0, 0.2, size=len(df))

    m = duckreg(
        "y ~ x | u + t",
        data=df,
        se_method="HC1",
        demean_backend="duckdb",
        memory_limit="64MB",
        resources="off",
    )
    assert m.demean_method == "pcg-sql"


# --------------------------------------------------------------------------- S3
def test_duckdb_fitter_compute_fit_stats_flag():
    rng = np.random.default_rng(13)
    n = 400
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(0, 0.5, size=n)
    df = pd.DataFrame({"x": x, "sum_y": y, "sum_y_sq": y**2, "count": np.ones(n)})

    conn = duckdb.connect(":memory:")
    conn.register("t", df)
    fitter = DuckDBFitter(conn=conn)

    res_no_stats = fitter.fit("t", ["x"], "sum_y", compute_fit_stats=False)
    assert res_no_stats.rss is None
    assert res_no_stats.r_squared is None

    res_with_stats = fitter.fit("t", ["x"], "sum_y", compute_fit_stats=True)
    assert res_with_stats.rss is not None and res_with_stats.rss > 0
    assert res_with_stats.r_squared is not None and 0.0 < res_with_stats.r_squared < 1.0
    np.testing.assert_allclose(res_no_stats.coefficients, res_with_stats.coefficients, rtol=1e-12)
    conn.close()


def test_non_iid_duckdb_skips_ss_scan_and_matches_numpy(monkeypatch):
    from duckreg.core.engines.duckdb_engine import DuckDBEngine

    meat_calls = []
    orig_meat = DuckDBEngine.meat

    def spy_meat(self, frame, left, right=None, by=((),)):
        meat_calls.append((left.cols, by, left.leverage is not None))
        return orig_meat(self, frame, left, right=right, by=by)

    monkeypatch.setattr(DuckDBEngine, "meat", spy_meat)

    rng = np.random.default_rng(14)
    n = 600
    fe = np.repeat(np.arange(30), 20)
    x = rng.normal(size=n)
    y = 1.0 + 1.5 * x + 0.3 * (fe % 5) + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "fe": fe})

    for formula, se in (
        ("y ~ x", "HC1"),
        ("y ~ x", {"CRV1": "fe"}),
        ("y ~ x | fe", "HC1"),
        ("y ~ x | fe", {"CRV1": "fe"}),
    ):
        meat_calls.clear()
        m_duck = duckreg(formula, data=df, se_method=se, fitter="duckdb", compression=-1)
        m_np = duckreg(formula, data=df, se_method=se, fitter="numpy", compression=-1)
        assert len(meat_calls) == 1
        assert meat_calls[0][2] is False
        np.testing.assert_allclose(m_duck.point_estimate, m_np.point_estimate, rtol=1e-10)
        np.testing.assert_allclose(m_duck.vcov, m_np.vcov, rtol=1e-10)

    # se_method="none" skips meat entirely; iid computes meat once on intercept score
    meat_calls.clear()
    duckreg("y ~ x", data=df, se_method="none", fitter="duckdb", compression=-1)
    assert meat_calls == []
    m_iid = duckreg("y ~ x", data=df, se_method="iid", fitter="duckdb", compression=-1)
    assert len(meat_calls) == 1
    assert m_iid.vcov_meta["sigma2"] > 0


def test_2sls_and_mediation_compute_fit_stats_wiring(monkeypatch):
    fit_flags = []
    orig_fit = DuckDBFitter.fit

    def spy_fit(self, *args, **kwargs):
        fit_flags.append(kwargs.get("compute_fit_stats", True))
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(DuckDBFitter, "fit", spy_fit)

    rng = np.random.default_rng(17)
    n = 300
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    d = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, size=n)
    m_var = 0.6 * x + rng.normal(0, 0.3, size=n)
    y = 1.0 + 1.5 * d + 0.7 * m_var + 0.5 * x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z, "m": m_var})

    # 2SLS runs on the engine core, not on DuckDBFitter
    fit_flags.clear()
    iv_hc1 = duckreg("y ~ x | 0 | (d ~ z)", data=df, se_method="HC1", fitter="duckdb")
    assert fit_flags == []
    assert iv_hc1.vcov is not None

    fit_flags.clear()
    iv_iid = duckreg("y ~ x | 0 | (d ~ z)", data=df, se_method="iid", fitter="duckdb")
    assert fit_flags == []
    assert iv_iid.vcov_meta["sigma2"] > 0

    # Mediation also runs on the engine core, not on DuckDBFitter
    fit_flags.clear()
    med_hc1 = duckreg("y ~ x + via(m)", data=df, se_method="HC1", fitter="duckdb")
    assert fit_flags == []
    assert med_hc1.results.vcov is not None

    fit_flags.clear()
    med_iid = duckreg("y ~ x + via(m)", data=df, se_method="iid", fitter="duckdb")
    assert fit_flags == []
    assert med_iid.vcov_meta["sigma2"] > 0


# --------------------------------------------------------------------------- S4
def test_uncompressed_creates_view_and_retain_compressed(monkeypatch):
    from duckreg.core.engines.duckdb_engine import DuckDBEngine

    observed_frames = []
    orig_prepare = DuckDBEngine.prepare
    orig_compress = DuckDBEngine.compress

    def spy_prepare(self, relation, terms, sample, effects=(), keys=()):
        frame = orig_prepare(self, relation, terms, sample, effects=effects, keys=keys)
        observed_frames.append(("prepare", frame.is_view, frame.keys is not None))
        return frame

    def spy_compress(self, frame, keys, cols, by=(), digits=None):
        out = orig_compress(self, frame, keys, cols, by=by, digits=digits)
        observed_frames.append(("compress", out.is_view, out.keys is not None))
        return out

    monkeypatch.setattr(DuckDBEngine, "prepare", spy_prepare)
    monkeypatch.setattr(DuckDBEngine, "compress", spy_compress)

    rng = np.random.default_rng(15)
    n = 400
    fe = np.repeat(np.arange(20), 20)
    x = rng.normal(size=n)
    g = rng.integers(0, 4, size=n)
    y = 1.0 + 2.0 * x + 0.5 * g + 0.2 * fe + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g, "fe": fe})

    m_ols = duckreg("y ~ x", data=df, se_method="HC1", fitter="duckdb", compression=-1, retain_compressed=True)
    m_fe = duckreg("y ~ x | fe", data=df, se_method="HC1", fitter="duckdb", compression=-1, retain_compressed=True)
    m_cmp = duckreg("y ~ g", data=df, se_method="HC1", fitter="duckdb", compression=None)

    assert observed_frames == [
        ("prepare", True, False),   # pooled OLS uncompressed -> TEMP VIEW, no compress
        ("prepare", False, False),  # FE uncompressed -> TEMP TABLE (singletons), no compress
        ("prepare", True, False),   # pooled OLS compressed -> TEMP VIEW
        ("compress", False, True),  # -> compressed TEMP TABLE
    ]
    assert len(m_ols.df_compressed) == n
    assert len(m_fe.df_compressed) == n
    assert m_ols.n_obs == m_ols.n_compressed_rows == n
    assert m_fe.n_obs == m_fe.n_compressed_rows == n
    assert m_cmp.n_compressed_rows == 4


def test_auto_fitter_routes_large_uncompressed_to_duckdb():
    rng = np.random.default_rng(16)
    n = 55_000
    x = rng.normal(size=n)
    g = rng.integers(0, 5, size=n)
    y = 1.0 + 2.0 * x + 0.5 * g + rng.normal(0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g})

    m_uncomp = duckreg("y ~ x", data=df, se_method="HC1", fitter="auto", compression=-1)
    assert m_uncomp.resolved_fitter == "duckdb"
    assert m_uncomp.metadata["estimated_memory"] is not None

    m_comp = duckreg("y ~ g", data=df, se_method="HC1", fitter="auto", compression=None)
    assert m_comp.resolved_fitter == "duckdb"

    m_small = duckreg("y ~ x", data=df.iloc[:1_000], se_method="HC1", fitter="auto", compression=-1)
    assert m_small.resolved_fitter == "numpy"


# --------------------------------------------------------------------------- S5
def test_sample_distinct_ratio_large_table_and_selective_where_fallback():
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE big AS "
        "SELECT range AS id, (range % 50)::INTEGER AS disc, sin(range) AS cont "
        "FROM range(250000)"
    )

    ratio_disc = sample_distinct_ratio(conn, "big", ["disc"], "", seed=42, n_rows=250_000)
    ratio_cont = sample_distinct_ratio(conn, "big", ["cont"], "", seed=42, n_rows=250_000)
    assert ratio_disc < 0.05
    assert ratio_cont > 0.9

    # Selective WHERE hits < 1000 rows (or 0 in system blocks) -> falls back to reservoir(20000 ROWS)
    ratio_sel_disc = sample_distinct_ratio(
        conn, "big", ["disc"], "WHERE id >= 249800", seed=42, n_rows=250_000
    )
    ratio_sel_cont = sample_distinct_ratio(
        conn, "big", ["cont"], "WHERE id >= 249800", seed=42, n_rows=250_000
    )
    assert ratio_sel_disc <= 0.25
    assert ratio_sel_cont == pytest.approx(1.0)
    assert sample_distinct_ratio(conn, "big", ["disc"], "", seed=42, n_rows=0) == 0.0
    conn.close()
