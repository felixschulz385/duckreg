"""Regression tests for Performance Audit Batch 2 (S1-S5)."""

import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.core.session import sample_distinct_ratio
from omnireg.core.transformers.two_way_solve import MAX_DENSE_LEVELS


# --------------------------------------------------------------------------- S1
def test_2sls_does_not_import_scipy_stats_when_debug_disabled():
    code = """
import sys
import numpy as np
import pandas as pd
from omnireg import ols

rng = np.random.default_rng(7)
n = 300
x = rng.normal(size=n)
z = rng.normal(size=n)
d = 0.7 * z + 0.3 * x + rng.normal(size=n)
y = 1.0 + 1.5 * d + 0.5 * x + rng.normal(size=n)
df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z})

m = ols("y ~ x | 0 | (d ~ z)", data=df, se_method="HC1", engine="duckdb")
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

    m_duck = ols(
        "y ~ x | u + t", data=df, se_method="HC1",
        engine="duckdb",
    )
    m_np = ols(
        "y ~ x | u + t", data=df, se_method="HC1",
        engine="numpy",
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

    m = ols(
        "y ~ x | u + t",
        data=df,
        se_method="HC1",
        engine="duckdb",
        memory_limit="64MB",
        resources="off",
    )
    assert m.demean_method == "pcg-sql"


# --------------------------------------------------------------------------- S3
def test_errors_match_between_engines():
    rng = np.random.default_rng(14)
    n = 600
    fe = np.repeat(np.arange(30), 20)
    x = rng.normal(size=n)
    y = 1.0 + 1.5 * x + 0.3 * (fe % 5) + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "fe": fe})

    for formula in ("y ~ x", "y ~ x | fe"):
        for se in ("iid", "HC1", {"CRV1": "fe"}):
            m_duck = ols(formula, data=df, se_method=se, engine="duckdb", compression=-1)
            m_np = ols(formula, data=df, se_method=se, engine="numpy", compression=-1)
            np.testing.assert_allclose(m_duck.point_estimate, m_np.point_estimate, rtol=1e-10)
            np.testing.assert_allclose(m_duck.vcov, m_np.vcov, rtol=1e-10)


# --------------------------------------------------------------------------- S4
@pytest.mark.parametrize("formula", ["y ~ x", "y ~ x | f"])
@pytest.mark.parametrize("cluster", ["number", "text", "flag"])
def test_retained_rows_match_between_engines(formula, cluster):
    rng = np.random.default_rng(3)
    k = rng.integers(0, 4, size=200)
    df = pd.DataFrame({
        "y": rng.normal(size=200), "x": rng.integers(0, 3, size=200).astype(float), "f": np.arange(200) % 5,
        "number": k, "text": np.array(["a", "b", "c", "d"])[k], "flag": k > 1,
    })
    rows = []
    for engine in ("numpy", "duckdb"):
        fit = ols(formula, df, se_method={"CRV1": cluster}, engine=engine, compression=8, retain_compressed=True)
        rows.append(fit.df_compressed.round(8).sort_values(["x", cluster], ignore_index=True))
    assert set(rows[0][cluster]) == set(df[cluster])
    pd.testing.assert_frame_equal(*rows, check_dtype=False)


def test_retain_compressed():
    rng = np.random.default_rng(15)
    n = 400
    fe = np.repeat(np.arange(20), 20)
    x = rng.normal(size=n)
    g = rng.integers(0, 4, size=n)
    y = 1.0 + 2.0 * x + 0.5 * g + 0.2 * fe + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g, "fe": fe})

    m_ols = ols("y ~ x", data=df, se_method="HC1", engine="duckdb", compression=-1, retain_compressed=True)
    m_fe = ols("y ~ x | fe", data=df, se_method="HC1", engine="duckdb", compression=-1, retain_compressed=True)
    m_cmp = ols("y ~ g", data=df, se_method="HC1", engine="duckdb", compression=None)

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

    m_uncomp = ols("y ~ x", data=df, se_method="HC1", engine="auto", compression=-1)
    assert m_uncomp.resolved_engine == "duckdb"
    assert m_uncomp.metadata["estimated_memory"] is not None

    m_comp = ols("y ~ g", data=df, se_method="HC1", engine="auto", compression=None)
    assert m_comp.resolved_engine == "duckdb"

    m_small = ols("y ~ x", data=df.iloc[:1_000], se_method="HC1", engine="auto", compression=-1)
    assert m_small.resolved_engine == "numpy"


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
