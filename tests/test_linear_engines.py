"""Tests for the engine-backed OLS/FE pipeline (linear.py)."""

import json
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import _core, ols
from omnireg.core.spec import from_formula, to_json
from omnireg.estimators import DuckFE, DuckRegression
from omnireg.utils.formula_parser import FormulaParser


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
# 1. Engine choice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["auto", "memory", "duckdb"])
@pytest.mark.parametrize("formula", ["y ~ x1 + x2", "y ~ x1 + x2 | f1 + f2"])
def test_engine_choice(engine, formula):
    model = ols(formula, data=_sample_df(240), vcov="HC1", engine=engine)
    expected = "memory" if engine == "auto" else engine
    assert model.resolved_engine == model.metadata["resolved_engine"] == expected


def test_auto_pooled_memory_budget():
    df = _sample_df(50_010)
    tight = dict(memory_limit="10MB", resources="off")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_core, "fit_arrays", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not fit in memory")))
        for compression in (None, "auto", 2):
            assert ols("y ~ x1", df, vcov="HC1", compression=compression, **tight).resolved_engine == "duckdb"
    for compression in (None, "auto", 2, -1):
        assert ols("y ~ x1", df, vcov="HC1", compression=compression).resolved_engine == "memory"


def test_auto_pooled_row_limit():
    spec = to_json(from_formula(FormulaParser().parse("y ~ x1"), vcov="HC1"))
    for n, small in [(9_999_999, True), (10_000_000, False)]:
        assert _core.fits_in_memory(spec, n, "100GB") == (small, 3 * 8 * 4 * n)


def test_auto_fe_uses_duckdb_under_tight_memory():
    df = pd.concat([_sample_df(30_000, seed) for seed in range(8)])
    kw = dict(data=df, vcov="HC1", resources="off")
    tight = ols("y ~ x1 + x2 | f1 + f2", memory_limit="64MB", **kw)
    assert tight.resolved_engine == "duckdb" and tight.estimated_memory == 3 * len(df) * 8 * 5
    # the filter decides, not the size of the source
    assert ols("y ~ x1 + x2 | f1 + f2", memory_limit="64MB", subset="f1 < 5", **kw).resolved_engine == "memory"


# ---------------------------------------------------------------------------
# 2. MemoryError fallback at every stage (and explicit numpy does NOT fall back)
# ---------------------------------------------------------------------------

def _oom(*args, **kwargs):
    raise MemoryError("simulated OOM")


@pytest.mark.parametrize("formula,fe_method", [
    ("y ~ x2", "auto"), ("y ~ x2 | f1 + f2", "demean"), ("y ~ x1 + x2 | f1 + f2", "mundlak"),
])
@pytest.mark.parametrize("subset", [None, "x2 BETWEEN -9 AND 9"])  # with SQL text, DuckDB reads the source
def test_memory_error_fallback(monkeypatch, subset, formula, fe_method):
    kw = dict(data=_sample_df(240), vcov="HC1", fe_method=fe_method, subset=subset)
    ref = ols(formula, engine="duckdb", **kw)
    fit = _core.fit
    monkeypatch.setattr(_core, "fit_arrays", _oom)
    monkeypatch.setattr(_core, "fit", lambda *a: fit(*a) if json.loads(a[3])["engine"] == "duckdb" else _oom())
    got = ols(formula, engine="auto", **kw)
    assert got.resolved_engine == "duckdb"
    assert got.metadata["memory_fallback"] is True
    np.testing.assert_allclose(got.point_estimate, ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(got.vcov, ref.vcov, rtol=1e-10)


def test_explicit_numpy_does_not_fall_back(monkeypatch):
    df = _sample_df(120)
    monkeypatch.setattr(_core, "fit_arrays", _oom)
    with pytest.raises(MemoryError):
        ols("y ~ x1 | f1", data=df, vcov="HC1", engine="memory")


# ---------------------------------------------------------------------------
# 3. Cleanup: no _omnireg_ / _mundlak_ objects left after success, error, close
# ---------------------------------------------------------------------------

def _leftover_objects(conn) -> list[str]:
    rows = conn.execute(
        "SELECT table_name FROM duckdb_tables() "
        "UNION ALL SELECT view_name FROM duckdb_views() WHERE NOT internal"
    ).fetchall()
    return [r[0] for r in rows if r[0].startswith(("_omnireg_", "_mundlak_"))]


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
        engine="duckdb",
        compression=comp,
        retain_compressed=retain,
        keep_connection_open=True,
        **extra,
    )
    est.fit(vcov="HC1")
    if retain:
        assert _leftover_objects(est.conn) == []
        assert est.df_compressed is not None
    else:
        assert est.df_compressed is not None  # lazy fetch while open
    est.close()

    with duckdb.connect(str(db_path)) as con:
        assert _leftover_objects(con) == []


class _FailingConnection:
    """Raises at statement number ``fail_at``."""

    def __init__(self, inner, fail_at):
        self._inner, self.left, self.failed = inner, fail_at, ""

    def execute(self, sql, *args, **kwargs):
        self.left -= 1
        if self.left == 0:
            self.failed = sql
            raise RuntimeError("boom")
        return self._inner.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.mark.parametrize("formula,method", [
    ("y ~ x2", None), ("y ~ x2 | f1 + f2", "iterative_demean"), ("y ~ x2 | f1 + f2", "mundlak"),
    ("y ~ x2 | state %in% f1", "iterative_demean"),  # fails by itself
])
def test_no_scratch_objects_left_after_error_at_any_statement(tmp_path, formula, method):
    db_path = tmp_path / "err_user.db"
    df = _sample_df(240)
    df["state"] = df["f1"] // 5
    with duckdb.connect(str(db_path)) as con:
        con.register("src_df", df)
        con.execute("CREATE TABLE src AS SELECT * FROM src_df")

    cls, extra = (DuckFE, {"method": method}) if method else (DuckRegression, {})
    failed = 0
    for fail_at in range(1, 100):
        est = cls(
            db_name=str(db_path), table_name="src", seed=42, formula=FormulaParser().parse(formula),
            engine="duckdb", compression=None, keep_connection_open=True, **extra,
        )
        connection = _FailingConnection(est.conn, fail_at)
        est.conn = connection
        try:
            est.fit(vcov={"CRV1": "g"})
        except (RuntimeError, ValueError):
            failed += 1
            # a failing DROP cannot remove its object
            if not connection.failed.startswith("DROP"):
                assert _leftover_objects(connection._inner) == [], fail_at
        finally:
            est.conn = connection._inner
            est.close()
        if connection.left > 0:
            break
    assert failed >= 5 and connection.left > 0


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
            elif upper.startswith("SELECT CAST(COUNT(*) AS DOUBLE) FROM READ_PARQUET"):
                pass  # Parquet files store their number of rows
            elif not upper.startswith("DROP ") and "DESCRIBE " not in upper:
                if "READ_PARQUET" in upper or any(v in upper for v in self.parquet_views):
                    self.scans += 1
                    if "LIMIT 2048" not in upper and "USING SAMPLE" not in upper:
                        self.full_scans += 1
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    for formula, se, comp, max_full, max_total in [
        ("y ~ x1 + x2", "none", -1, 1, 1),
        ("y ~ x1 + x2", "iid", -1, 2, 2),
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
            engine="duckdb",
            compression=comp,
        )
        counter = _ScanCounter(est.conn)
        est.conn = counter
        try:
            est.fit(vcov=se)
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
    assert len(scan_counts) == 7


# ---------------------------------------------------------------------------
# 5. Survivors from deliberate mistakes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ x + z | f"])
def test_cluster_on_regressor_with_digits_compression_keeps_unrounded_clusters(engine, formula):
    rng = np.random.default_rng(88)
    n = 200
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    f = rng.integers(0, 8, size=n)
    y = 1.0 + 1.5 * x - 0.8 * z + 0.2 * f + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "f": f})

    m_comp = ols(formula, data=df, vcov={"CRV1": "x"}, engine=engine, compression=1)
    m_raw = ols(formula, data=df, vcov={"CRV1": "x"}, engine=engine, compression=-1)
    assert m_comp.vcov_meta["n_clusters"] == n
    assert m_comp.vcov_meta["dft"] == n - 1
    assert m_raw.vcov_meta["n_clusters"] == n


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_fe_nested_in_both_finer_fe_and_cluster_is_not_double_counted(engine):
    rng = np.random.default_rng(99)
    n_firms, n_t = 40, 6
    firm = np.repeat(np.arange(n_firms), n_t)
    industry = firm // 4  # 10 levels, nested in firm
    cluster = industry // 2  # 5 levels, industry is nested in BOTH firm and cluster
    year = np.tile(np.arange(n_t), n_firms)
    x = rng.normal(size=len(firm))
    y = 2.0 * x + 0.1 * firm + 0.2 * year + rng.normal(0, 0.3, size=len(firm))
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "industry": industry, "year": year, "cluster": cluster})

    m = ols("y ~ x | firm + industry + year", data=df, vcov={"CRV1": "cluster"}, engine=engine)
    m_no_ind = ols("y ~ x | firm + year", data=df, vcov={"CRV1": "cluster"}, engine=engine)
    assert m.get_vcov_fe_params() == (40 + 10 + 6, 3, 40 + 10, 2)
    assert m.vcov_meta["dfk"] == m_no_ind.vcov_meta["dfk"]
    np.testing.assert_allclose(m.se().to_numpy(), m_no_ind.se().to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("fe", ["d^b", "d^b + t"])
def test_mundlak_merged_effect_with_a_comma_in_its_type(tmp_path, fe):
    """DECIMAL(10,2) inside a merged effect must not be read as two fields."""
    path = str(tmp_path / "dec.parquet")
    duckdb.execute(f"""COPY (SELECT t, (u % 4)::DECIMAL(10,2) AS d, u // 4 AS b,
        sin(u * 7.1 + t * 3.3) AS x, 2 * x + 0.3 * u + cos(u * t * 1.7) AS y
        FROM range(16) a(u), range(10) c(t)) TO '{path}' (FORMAT PARQUET)""")
    a, b = (ols(f"y ~ x | {fe}", path, vcov="HC1", fe_method="mundlak", engine=f)
            for f in ("memory", "duckdb"))
    np.testing.assert_allclose(a.point_estimate, b.point_estimate, rtol=1e-9)
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-8)


def test_omnireg_twoway_cluster_large_product_no_int32_overflow():
    """Public ols(engine='memory', CRV1='a + b') with level product > 2^32 matches duckdb."""
    rng = np.random.default_rng(12)
    n = 65_537
    # Factorize preserves first-seen order -> code 0 and code 65536 on `a`, stride 65536 on `b`.
    # With int32 wraparound, (code_a=65536, code_b=1) collides with (code_a=0, code_b=1).
    a = np.arange(n, dtype=np.int64)
    b = np.concatenate([[1, 1], np.arange(n - 2, dtype=np.int64)])
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "a": a, "b": b})

    m_np = ols("y ~ x", data=df, vcov={"CRV1": "a + b"}, engine="memory", compression=-1)
    m_db = ols("y ~ x", data=df, vcov={"CRV1": "a + b"}, engine="duckdb", compression=-1)
    np.testing.assert_allclose(m_np.vcov, m_db.vcov, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-10, atol=1e-12)


def test_omnireg_fe_nesting_large_product_no_int32_overflow():
    """Large-product int32 wraparound must not corrupt nested effects or clusters."""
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

    m_np = ols("y ~ x | f1 + f2", data=df, vcov={"CRV1": "f2"}, engine="memory")
    m_db = ols("y ~ x | f1 + f2", data=df, vcov={"CRV1": "f2"}, engine="duckdb")
    assert m_np.get_vcov_fe_params() == m_db.get_vcov_fe_params()
    np.testing.assert_allclose(m_np.vcov, m_db.vcov, rtol=1e-7, atol=1e-9)


def test_rounding_of_ties_is_the_same_in_both_engines():
    rng = np.random.default_rng(1)
    x = np.concatenate([np.arange(-400, 401) / 8, rng.normal(size=2000), [-0.004, 1e5]])  # exact ties at .125
    df = pd.DataFrame({"y": x + rng.normal(size=len(x)), "x": x})
    for digits in range(4):
        a, b = (ols("y ~ x", df, engine=e, compression=digits) for e in ("memory", "duckdb"))
        assert a.n_compressed_rows == b.n_compressed_rows
        np.testing.assert_allclose(a.point_estimate, b.point_estimate, rtol=1e-10)


def test_intercept_only_model_matches_mean_and_se():
    """y ~ 1 must not duplicate intercept or halve estimate."""
    rng = np.random.default_rng(43)
    y = 3.5 + rng.normal(0.0, 2.0, size=200)
    df = pd.DataFrame({"y": y})
    expected_mean = float(np.mean(y))
    expected_se = float(np.std(y, ddof=1) / np.sqrt(len(y)))

    for engine in ("memory", "duckdb"):
        for compression in (None, -1):
            m = ols("y ~ 1", data=df, vcov="iid", engine=engine, compression=compression)
            assert m.coef_names_ == ["Intercept"]
            assert len(m.point_estimate.flatten()) == 1
            np.testing.assert_allclose(m.coef()["Intercept"], expected_mean, rtol=1e-6)
            np.testing.assert_allclose(m.se()["Intercept"], expected_se, rtol=1e-5)


def test_errors_match_between_engines():
    rng = np.random.default_rng(14)
    n = 600
    fe = np.repeat(np.arange(30), 20)
    x = rng.normal(size=n)
    y = 1.0 + 1.5 * x + 0.3 * (fe % 5) + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "fe": fe})

    for formula in ("y ~ x", "y ~ x | fe"):
        for se in ("iid", "HC1", {"CRV1": "fe"}):
            m_duck = ols(formula, data=df, vcov=se, engine="duckdb", compression=-1)
            m_np = ols(formula, data=df, vcov=se, engine="memory", compression=-1)
            np.testing.assert_allclose(m_duck.point_estimate, m_np.point_estimate, rtol=1e-10)
            np.testing.assert_allclose(m_duck.vcov, m_np.vcov, rtol=1e-10)


def test_edge_cases_agree():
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
        m_np = ols(formula, data=df, vcov=se, engine="memory", compression=comp)
        m_duck = ols(
            formula, data=df, vcov=se,
            engine="duckdb", compression=comp,
        )
        np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # retain_compressed=True must NOT bypass df_compressed
    m_ret = ols(
        "y ~ x | unit", data=df, vcov="HC1",
        engine="memory", compression=-1, retain_compressed=True,
    )
    assert m_ret.df_compressed is not None
    assert len(m_ret.df_compressed) == n


def test_auto_engine_uses_duckdb_when_a_pooled_fit_exceeds_the_budget():
    rng = np.random.default_rng(16)
    n = 55_000
    x = rng.normal(size=n)
    g = rng.integers(0, 5, size=n)
    y = 1.0 + 2.0 * x + 0.5 * g + rng.normal(0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g})

    m_uncomp = ols("y ~ x", data=df, vcov="HC1", engine="auto", compression=-1, memory_limit="10MB", resources="off")
    assert m_uncomp.resolved_engine == "duckdb"
    assert m_uncomp.metadata["estimated_memory"] is not None

    m_comp = ols("y ~ g", data=df, vcov="HC1", engine="auto", compression=None, memory_limit="10MB", resources="off")
    assert m_comp.resolved_engine == "duckdb"

    m_small = ols("y ~ x", data=df, vcov="HC1", engine="auto", compression=-1)
    assert m_small.resolved_engine == "memory"
