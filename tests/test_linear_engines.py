"""Tests for the engine-backed OLS/FE pipeline (linear.py)."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.engines.array import ArrayEngine
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.estimators import DuckFE, DuckRegression
from duckreg.utils.formula_parser import FormulaParser


def _sample_df(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f1 = np.repeat(np.arange(30), n // 30)
    f2 = np.tile(np.arange(n // 30), 30)
    g = rng.integers(0, 10, size=n)
    x1 = rng.normal(size=n) + 0.2 * f1
    x2 = rng.integers(0, 4, size=n).astype(float)
    y = 1.0 + 1.5 * x1 - 0.7 * x2 + 0.1 * f1 - 0.2 * f2 + rng.normal(0, 0.3, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "f1": f1, "f2": f2, "g": g})


# ---------------------------------------------------------------------------
# 1. Engine choice table (Point 3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fitter", ["auto", "numpy", "duckdb"])
@pytest.mark.parametrize("demean_backend", ["auto", "numpy", "duckdb"])
def test_engine_choice_table_point3(fitter, demean_backend):
    df = _sample_df(240)
    expected = (
        "duckdb"
        if (fitter == "duckdb" or demean_backend == "duckdb")
        else "numpy"
        if (fitter == "numpy" or demean_backend == "numpy")
        else "numpy"
    )
    expected_pooled_demean = None if demean_backend == "auto" else demean_backend

    m_ols = duckreg("y ~ x1 + x2", data=df, se_method="HC1", fitter=fitter, demean_backend=demean_backend)
    assert m_ols.resolved_fitter == expected
    assert m_ols.resolved_demean_backend == expected_pooled_demean

    m_fe = duckreg("y ~ x1 + x2 | f1 + f2", data=df, se_method="HC1", fitter=fitter, demean_backend=demean_backend)
    assert m_fe.resolved_fitter == expected
    assert m_fe.resolved_demean_backend == expected


def test_auto_pooled_threshold_and_memory_budget():
    rng = np.random.default_rng(19)
    n_large = 50_000
    df_large = pd.DataFrame({
        "y": rng.normal(size=n_large),
        "x": rng.normal(size=n_large),
        "g": rng.integers(0, 5, size=n_large).astype(float),
    })

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(DuckDBEngine, "fetch", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not fetch")))
        mp.setattr(ArrayEngine, "prepare", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not use ArrayEngine")))
        m_large_comp = duckreg("y ~ g", data=df_large, se_method="HC1", compression=None)
        m_large_auto = duckreg("y ~ g", data=df_large, se_method="HC1", compression="auto")
        m_large_round = duckreg("y ~ x", data=df_large, se_method="HC1", compression=2)
    assert m_large_comp.resolved_fitter == "duckdb"
    assert m_large_auto.resolved_fitter == "duckdb"
    assert m_large_round.resolved_fitter == "duckdb"

    # Below 50k rows fits in memory -> numpy; if memory_limit is tiny -> duckdb
    df_small = df_large.iloc[:49_999].copy()
    m_small = duckreg("y ~ x", data=df_small, se_method="none", compression=-1)
    assert m_small.resolved_fitter == "numpy"

    m_tight = duckreg(
        "y ~ x", data=df_small, se_method="none", compression=-1,
        memory_limit="1MB", resources="off",
    )
    assert m_tight.resolved_fitter == "duckdb"


def test_auto_fe_falls_back_to_duckdb_under_tight_memory(monkeypatch):
    df = _sample_df(240)
    monkeypatch.setattr("duckreg.estimators.linear.duckdb_memory_budget", lambda conn: 1000)
    m_tight = duckreg("y ~ x1 + x2 | f1 + f2", data=df, se_method="HC1")
    assert m_tight.resolved_fitter == "duckdb"
    assert m_tight.resolved_demean_backend == "duckdb"


# ---------------------------------------------------------------------------
# 2. MemoryError fallback at every stage (and explicit numpy does NOT fall back)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage_target,is_fe,expected_flag", [
    ((DuckDBEngine, "fetch"), False, "numpy_memory_fallback"),
    ((ArrayEngine, "prepare"), False, "numpy_memory_fallback"),
    ((ArrayEngine, "compress"), False, "numpy_memory_fallback"),
    ((ArrayEngine, "gram"), False, "numpy_memory_fallback"),
    ((ArrayEngine, "meat"), False, "numpy_memory_fallback"),
    ((DuckDBEngine, "fetch"), True, "numpy_demean_memory_fallback"),
    ((ArrayEngine, "prepare"), True, "numpy_demean_memory_fallback"),
    ((ArrayEngine, "absorb"), True, "numpy_demean_memory_fallback"),
    ((ArrayEngine, "compress"), True, "numpy_memory_fallback"),
    ((ArrayEngine, "gram"), True, "numpy_memory_fallback"),
    ((ArrayEngine, "meat"), True, "numpy_memory_fallback"),
])
def test_memory_error_fallback_at_every_stage(monkeypatch, stage_target, is_fe, expected_flag):
    df = _sample_df(240)
    formula = "y ~ x2 | f1 + f2" if is_fe else "y ~ x2"
    ref = duckreg(formula, data=df, se_method="HC1", fitter="duckdb", compression=None)

    cls, method = stage_target

    def oom(*args, **kwargs):
        raise MemoryError("simulated OOM")

    monkeypatch.setattr(cls, method, oom)
    got = duckreg(formula, data=df, se_method="HC1", fitter="auto", demean_backend="auto", compression=None)
    assert got.resolved_fitter == "duckdb"
    if is_fe:
        assert got.resolved_demean_backend == "duckdb"
    assert got.metadata.get(expected_flag) is True
    np.testing.assert_allclose(got.point_estimate, ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(got.vcov, ref.vcov, rtol=1e-10)


def test_mundlak_memory_error_fallback(monkeypatch):
    df = _sample_df(240)
    ref = duckreg("y ~ x1 + x2 | f1 + f2", data=df, se_method="HC1", fe_method="mundlak", fitter="duckdb")
    monkeypatch.setattr(ArrayEngine, "gram", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("oom")))
    got = duckreg("y ~ x1 + x2 | f1 + f2", data=df, se_method="HC1", fe_method="mundlak", fitter="auto")
    assert got.resolved_fitter == "duckdb"
    assert got.metadata.get("numpy_memory_fallback") is True
    np.testing.assert_allclose(got.point_estimate, ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(got.vcov, ref.vcov, rtol=1e-10)


@pytest.mark.parametrize("kw", [{"fitter": "numpy"}, {"demean_backend": "numpy"}])
def test_explicit_numpy_does_not_fall_back(monkeypatch, kw):
    df = _sample_df(120)
    monkeypatch.setattr(ArrayEngine, "gram", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("oom")))
    with pytest.raises(MemoryError):
        duckreg("y ~ x1 | f1", data=df, se_method="HC1", **kw)


# ---------------------------------------------------------------------------
# 3. Cleanup: no _duckreg_ / _mundlak_ objects left after success, error, close
# ---------------------------------------------------------------------------

def _leftover_objects(conn) -> list[str]:
    rows = conn.execute(
        "SELECT table_name FROM duckdb_tables() "
        "UNION ALL SELECT view_name FROM duckdb_views() WHERE NOT internal"
    ).fetchall()
    return [r[0] for r in rows if r[0].startswith(("_duckreg_", "_mundlak_"))]


@pytest.mark.parametrize("formula,fe_method,comp", [
    ("y ~ x1 + x2", "auto", -1),
    ("y ~ x2", "auto", None),
    ("y ~ x1 + x2 | f1 + f2", "demean", -1),
    ("y ~ x2 | f1 + f2", "demean", None),
    ("y ~ x1 + x2 | f1 + f2", "mundlak", None),
])
@pytest.mark.parametrize("retain", [False, True])
def test_no_scratch_objects_left_in_user_db_on_success(tmp_path, formula, fe_method, comp, retain):
    db_path = tmp_path / "user.db"
    df = _sample_df(240)
    with duckdb.connect(str(db_path)) as con:
        con.register("src_df", df)
        con.execute("CREATE TABLE src AS SELECT * FROM src_df")

    parsed = FormulaParser().parse(formula)
    cls = DuckFE if parsed.get_fe_names() else DuckRegression
    extra = {"method": "mundlak"} if fe_method == "mundlak" else {}
    est = cls(
        db_name=str(db_path),
        table_name="src",
        seed=42,
        formula=parsed,
        fitter="duckdb",
        compression=comp,
        retain_compressed=retain,
        keep_connection_open=True,
        **extra,
    )
    est.fit(se_method="HC1")
    if retain:
        assert _leftover_objects(est.conn) == []
        assert est.df_compressed is not None
    else:
        assert est.df_compressed is not None  # lazy fetch while open
    est.close()

    with duckdb.connect(str(db_path)) as con:
        assert _leftover_objects(con) == []


@pytest.mark.parametrize("stage", ["prepare", "nested", "absorb", "compress", "gram", "meat", "mundlak"])
def test_no_scratch_objects_left_after_error_at_each_stage(tmp_path, monkeypatch, stage):
    db_path = tmp_path / "err_user.db"
    df = _sample_df(240)
    df["state"] = df["f1"] // 5
    with duckdb.connect(str(db_path)) as con:
        con.register("src_df", df)
        con.execute("CREATE TABLE src AS SELECT * FROM src_df")

    formula = "y ~ x1 + x2 | f1 + f2"
    subset = None
    extra = {}
    if stage == "prepare":
        subset = "no_such_col > 0"
    elif stage == "nested":
        formula = "y ~ x1 + x2 | state %in% f1"
    elif stage == "absorb":
        monkeypatch.setattr(DuckDBEngine, "absorb", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    elif stage == "compress":
        monkeypatch.setattr(DuckDBEngine, "compress", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    elif stage == "gram":
        monkeypatch.setattr(DuckDBEngine, "gram", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    elif stage == "meat":
        monkeypatch.setattr(DuckDBEngine, "meat", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    elif stage == "mundlak":
        extra["method"] = "mundlak"
        with duckdb.connect(str(db_path)) as con:
            con.execute("DELETE FROM src WHERE rowid = 0")

    parsed = FormulaParser().parse(formula)
    est = DuckFE(
        db_name=str(db_path),
        table_name="src",
        seed=42,
        formula=parsed,
        subset=subset,
        fitter="duckdb",
        compression=None,
        keep_connection_open=True,
        **extra,
    )
    with pytest.raises(Exception):
        est.fit(se_method="HC1")
    assert _leftover_objects(est.conn) == []
    est.close()
    with duckdb.connect(str(db_path)) as con:
        assert _leftover_objects(con) == []


# ---------------------------------------------------------------------------
# 4. Source scans per fit
# ---------------------------------------------------------------------------

def test_parquet_source_scans_per_fit(tmp_path):
    df = _sample_df(480)
    pq_path = tmp_path / "src.parquet"
    df.to_parquet(pq_path, index=False)

    scan_counts = []

    class _ScanCounter:
        def __init__(self, inner):
            self._inner = inner
            self.scans = 0

        def execute(self, sql, *args, **kwargs):
            upper = sql.strip().upper()
            if "READ_PARQUET" in upper and not upper.startswith(("DESCRIBE ", "CREATE TEMP VIEW ")):
                self.scans += 1
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    for formula, se, comp, max_scans in [
        ("y ~ x1 + x2", "HC1", -1, 2),
        ("y ~ x1 + x2", {"CRV1": "g + f2"}, -1, 2),
        ("y ~ x2", "HC1", None, 1),
        ("y ~ x1 + x2 | f1 + f2", "HC1", -1, 1),
    ]:
        parsed = FormulaParser().parse(formula)
        cls = DuckFE if parsed.get_fe_names() else DuckRegression
        est = cls(
            db_name=":memory:",
            table_name=f"read_parquet('{pq_path}')",
            seed=42,
            formula=parsed,
            fitter="duckdb",
            compression=comp,
            keep_connection_open=True,
        )
        counter = _ScanCounter(est.conn)
        est.conn = counter
        try:
            est.fit(se_method=se)
            scan_counts.append((formula, comp, counter.scans, max_scans))
            assert counter.scans <= max_scans
        finally:
            est.conn = counter._inner
            est.close()
    assert len(scan_counts) == 4
