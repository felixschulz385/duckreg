"""Tests for the engine-backed OLS/FE pipeline (linear.py)."""

import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.engines.array import ArrayEngine, _combine, _round
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.core.transformers.iterative_demean import IterativeDemeanTransformer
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
    # NumPy fetches from DuckDB only when DuckDB has to read the source, as for this subset
    subset = "x2 BETWEEN 0 AND 3" if method == "fetch" else None
    got = duckreg(
        formula, data=df, se_method="HC1", fitter="auto", demean_backend="auto", compression=None, subset=subset
    )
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


@pytest.mark.parametrize("stage", ["prepare", "nested", "absorb", "absorb_inner", "compress", "gram", "meat", "mundlak"])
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
    elif stage == "absorb_inner":
        monkeypatch.setattr(
            IterativeDemeanTransformer,
            "_configure_map_fe_order",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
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
            self.full_scans = 0
            self.parquet_views = set()

        def execute(self, sql, *args, **kwargs):
            upper = sql.strip().upper()
            if upper.startswith("CREATE TEMP VIEW "):
                m = re.match(r'CREATE\s+TEMP\s+VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?"?([^"\s(]+)"?', upper)
                if m and ("READ_PARQUET" in upper or any(v in upper for v in self.parquet_views)):
                    self.parquet_views.add(m.group(1))
            elif not upper.startswith("DROP ") and "DESCRIBE " not in upper:
                if "READ_PARQUET" in upper or any(v in upper for v in self.parquet_views):
                    self.scans += 1
                    if "LIMIT 2048" not in upper and "USING SAMPLE" not in upper:
                        self.full_scans += 1
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    for formula, se, comp, max_full, max_total in [
        ("y ~ x1 + x2", "HC1", -1, 2, 2),
        ("y ~ x1 + x2", {"CRV1": "g + f2"}, -1, 2, 2),
        ("y ~ x2", "HC1", None, 1, 2),
        ("y ~ x2", "HC1", "auto", 1, 3),
        ("y ~ x1 + x2 | f1 + f2", "HC1", -1, 1, 1),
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
            scan_counts.append((formula, comp, counter.full_scans, counter.scans))
            assert 1 <= counter.full_scans <= max_full, (
                f"{formula} (comp={comp}): expected 1..{max_full} full scans, got {counter.full_scans}"
            )
            assert counter.scans <= max_total, (
                f"{formula} (comp={comp}): expected <= {max_total} total scans, got {counter.scans}"
            )
        finally:
            est.conn = counter._inner
            est.close()
    assert len(scan_counts) == 5


# ---------------------------------------------------------------------------
# 5. Survivors from deliberate mistakes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ x + z | f"])
def test_cluster_on_regressor_with_digits_compression_keeps_unrounded_clusters(fitter, formula):
    rng = np.random.default_rng(88)
    n = 200
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    f = rng.integers(0, 8, size=n)
    y = 1.0 + 1.5 * x - 0.8 * z + 0.2 * f + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "f": f})

    m_comp = duckreg(formula, data=df, se_method={"CRV1": "x"}, fitter=fitter, compression=1)
    m_raw = duckreg(formula, data=df, se_method={"CRV1": "x"}, fitter=fitter, compression=-1)
    assert m_comp.vcov_meta["n_clusters"] == n
    assert m_comp.vcov_meta["dft"] == n - 1
    assert m_raw.vcov_meta["n_clusters"] == n


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_fe_nested_in_both_finer_fe_and_cluster_is_not_double_counted(fitter):
    rng = np.random.default_rng(99)
    n_firms, n_t = 40, 6
    firm = np.repeat(np.arange(n_firms), n_t)
    industry = firm // 4  # 10 levels, nested in firm
    cluster = industry // 2  # 5 levels, industry is nested in BOTH firm and cluster
    year = np.tile(np.arange(n_t), n_firms)
    x = rng.normal(size=len(firm))
    y = 2.0 * x + 0.1 * firm + 0.2 * year + rng.normal(0, 0.3, size=len(firm))
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "industry": industry, "year": year, "cluster": cluster})

    m = duckreg("y ~ x | firm + industry + year", data=df, se_method={"CRV1": "cluster"}, fitter=fitter)
    m_no_ind = duckreg("y ~ x | firm + year", data=df, se_method={"CRV1": "cluster"}, fitter=fitter)
    assert m.get_vcov_fe_params() == (40 + 10 + 6, 3, 40 + 10, 2)
    assert m.vcov_meta["dfk"] == m_no_ind.vcov_meta["dfk"]
    np.testing.assert_allclose(m.se().to_numpy(), m_no_ind.se().to_numpy(), rtol=1e-10)


def test_numpy_rounds_ties_like_duckdb():
    rng = np.random.default_rng(1)
    v = np.concatenate([
        np.arange(-400, 401) / 8,  # ties that binary floats hold exactly
        rng.normal(size=2000), [-0.004, 1e17, 1e300],
    ])
    con = duckdb.connect()
    con.register("t", pd.DataFrame({"i": np.arange(len(v)), "v": v}))
    for digits in range(4):
        expected = con.execute(f"SELECT ROUND(v, {digits}) AS r FROM t ORDER BY i").fetchnumpy()["r"]
        np.testing.assert_array_equal(_round(v, digits), expected)


@pytest.mark.parametrize("fe", ["d^b", "d^b + t"])
def test_mundlak_merged_effect_with_a_comma_in_its_type(tmp_path, fe):
    """DECIMAL(10,2) inside a merged effect must not be read as two fields."""
    path = str(tmp_path / "dec.parquet")
    duckdb.execute(f"""COPY (SELECT t, (u % 4)::DECIMAL(10,2) AS d, u // 4 AS b,
        sin(u * 7.1 + t * 3.3) AS x, 2 * x + 0.3 * u + cos(u * t * 1.7) AS y
        FROM range(16) a(u), range(10) c(t)) TO '{path}' (FORMAT PARQUET)""")
    a, b = (duckreg(f"y ~ x | {fe}", path, se_method="HC1", fe_method="mundlak", fitter=f)
            for f in ("numpy", "duckdb"))
    np.testing.assert_allclose(a.point_estimate, b.point_estimate, rtol=1e-9)
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-8)


def test_array_combine_large_product_no_int32_overflow():
    """Combining two int32 code arrays whose level product > 2^31 must not collide."""
    a = np.array([0, 1, 50_000], dtype=np.int32)
    b = np.array([0, 50_000, 1], dtype=np.int32)
    # 50_000 * 50_001 + 1 = 2_500_050_001 > 2^31 - 1; must stay distinct from (1, 0) / (0, 50_000)
    c = _combine([a, b])
    assert len(set(c.tolist())) == 3
    a2 = np.array([0, 50_000, 0, 50_000], dtype=np.int32)
    b2 = np.array([0, 0, 50_000, 50_000], dtype=np.int32)
    c2 = _combine([a2, b2])
    assert len(set(c2.tolist())) == 4


def test_duckreg_twoway_cluster_large_product_no_int32_overflow():
    """Public duckreg(fitter='numpy', CRV1='a + b') with level product > 2^32 matches duckdb."""
    rng = np.random.default_rng(12)
    n = 65_537
    # Factorize preserves first-seen order -> code 0 and code 65536 on `a`, stride 65536 on `b`.
    # With int32 wraparound, (code_a=65536, code_b=1) collides with (code_a=0, code_b=1).
    a = np.arange(n, dtype=np.int64)
    b = np.concatenate([[1, 1], np.arange(n - 2, dtype=np.int64)])
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "a": a, "b": b})

    m_np = duckreg("y ~ x", data=df, se_method={"CRV1": "a + b"}, fitter="numpy", compression=-1)
    m_db = duckreg("y ~ x", data=df, se_method={"CRV1": "a + b"}, fitter="duckdb", compression=-1)
    np.testing.assert_allclose(m_np.vcov, m_db.vcov, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-10, atol=1e-12)


def test_duckreg_fe_nesting_large_product_no_int32_overflow():
    """Large-product int32 wraparound in _combine must not corrupt count_groups or duckreg FE/CRV1."""
    from duckreg.core.spec import SampleSpec, Term

    rng = np.random.default_rng(13)
    # 65536 levels of f1 (0..65535) and 65538 levels of f2 (0..65537).
    # (f1=65534, f2=4) -> 65534 * 65538 + 4 = 2^32, colliding with (0, 0) in int32.
    f1_base = np.concatenate([np.arange(65_536, dtype=np.int64), [0, 1, 65_534]])
    f2_base = np.concatenate([np.arange(65_536, dtype=np.int64), [65_536, 65_537, 4]])
    f1 = np.repeat(f1_base, 2)
    f2 = np.repeat(f2_base, 2)
    x = rng.normal(size=len(f1))
    y = 1.5 * x + 0.01 * (f1 % 10) + 0.01 * (f2 % 7) + rng.normal(0, 0.2, size=len(f1))
    df = pd.DataFrame({"y": y, "x": x, "f1": f1, "f2": f2})

    arr_eng = ArrayEngine()
    af = arr_eng.prepare(
        df, [Term("y", ("col", "y")), Term("f1", ("col", "f1")), Term("f2", ("col", "f2"))],
        SampleSpec(), effects=["f1", "f2"],
    )
    assert arr_eng.count_groups(af, ["f1", "f2"]) == 65_539

    m_np = duckreg("y ~ x | f1 + f2", data=df, se_method={"CRV1": "f2"}, fitter="numpy")
    m_db = duckreg("y ~ x | f1 + f2", data=df, se_method={"CRV1": "f2"}, fitter="duckdb")
    assert m_np.get_vcov_fe_params() == m_db.get_vcov_fe_params()
    np.testing.assert_allclose(m_np.vcov, m_db.vcov, rtol=1e-7, atol=1e-9)


def test_array_count_groups_matches_duckdb_in_both_branches():
    """ArrayEngine.count_groups matches DuckDBEngine for both small-product (bool) and large-product (factorize)."""
    from duckreg.core.spec import SampleSpec, Term

    # Case 1: product <= 4 * rows (20 * 10 = 200 <= 4 * 120) -> boolean array path (with gaps after filter)
    # Case 2: product > 4 * rows (60 * 60 = 3600 > 4 * 120) -> _combine + factorize fallback
    rng = np.random.default_rng(9)
    n = 150
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "small_a": np.repeat(np.arange(20), 8)[:n],
        "small_b": np.tile(np.arange(10), 15),
        "big_a": rng.integers(0, 60, size=n),
        "big_b": rng.integers(0, 60, size=n),
        "flag": np.where(np.arange(n) < 120, 1, 0),
    })
    arr_eng, db_eng = ArrayEngine(), DuckDBEngine(duckdb.connect(":memory:"))
    try:
        db_eng.conn.register("t", df)
        t_list = [Term(c, ("col", c)) for c in ("y", "small_a", "small_b", "big_a", "big_b", "flag")]
        sample = SampleSpec(where=("==", ("col", "flag"), ("num", 1)))
        af = arr_eng.prepare(df, t_list, sample, keys=["small_a", "small_b", "big_a", "big_b"])
        df_f = db_eng.prepare("t", t_list, sample, keys=["small_a", "small_b", "big_a", "big_b"])
        for keys in [("small_a",), ("small_a", "small_b"), ("big_a",), ("big_a", "big_b")]:
            assert arr_eng.count_groups(af, keys) == db_eng.count_groups(df_f, keys)
    finally:
        db_eng.conn.close()
