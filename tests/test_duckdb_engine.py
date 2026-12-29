"""DuckDB as the reader for fits in memory."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.core.duckdb_engine import DuckDBEngine
from omnireg.core.spec import Term


def col(name):
    return ("col", name)


def read(conn, relation, terms, where=None, keys=()):
    engine = DuckDBEngine(conn)
    frame = engine.prepare(relation, [Term(n, e) for n, e in terms.items()], where, keys)
    data, plain = engine.fetch(frame)
    n = engine.count(frame)
    engine.drop(frame)
    engine.drop(frame)
    assert conn.execute("SELECT count(*) FROM duckdb_views() WHERE NOT internal AND temporary "
                        "AND view_name LIKE '_omnireg_%'").fetchone() == (0,)
    return data, plain, n, frame.n_nonfinite


def test_nan_in_a_parquet_view_is_missing(tmp_path):
    conn = duckdb.connect()
    path = tmp_path / "nan.parquet"
    conn.execute(f"COPY (SELECT * FROM (VALUES (1.0::DOUBLE), ('nan'::DOUBLE), (NULL)) t(x)) TO '{path}'")
    conn.execute(f"CREATE VIEW v AS SELECT * FROM read_parquet('{path}')")
    where = (">", col("x"), ("num", 0))  # DuckDB itself ranks NaN above every number
    assert read(conn, "v", {"one": ("num", 1)}, where)[2] == 1


def test_types_and_merged_keys_survive():
    conn = duckdb.connect()
    data = pd.DataFrame({"a": [2**53, 2**53 + 1, 2**53], "b": ["u", "v", "u"], "y": [1, 2, 4],
                         "d": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"])})
    conn.register("t", data)
    merged = ("cell", col("a"), col("b"))
    got, plain, n, _ = read(conn, "t", {"a": col("a"), "d": col("d"), "y": col("y"), "ab": merged}, keys=["a", "d", "ab"])
    assert n == 3 and got["a"].tolist() == data.a.tolist() and got["y"].dtype == np.float64
    assert np.issubdtype(got["d"].dtype, np.datetime64)
    op, *parts = plain[3].expr
    assert op == "cell" and [list(got[c]) for _, c in parts] == [data.a.tolist(), data.b.tolist()]
    # a STRUCT that the source already has
    conn.execute("CREATE TABLE s AS SELECT struct_pack(p := a, q := b) AS ab FROM t")
    got, plain, *_ = read(conn, "s", {"ab": col("ab")}, keys=["ab"])
    assert [list(got[c]) for _, c in plain[0].expr[1:]] == [data.a.tolist(), data.b.tolist()]


def test_undefined_values_and_awkward_names():
    conn = duckdb.connect()
    conn.register("t", pd.DataFrame({'x "1"': [1.0, 0.0, -1.0, np.inf, np.nan], "X": [1, 2, 3, 4, 5]}))
    got, plain, n, nonfinite = read(conn, "t", {"l": ("log", col('x "1"')), 'x "1"': col('x "1"'), "x": col("X"), "X": col("X")})
    assert (n, nonfinite) == (1, 2)
    assert [got[t.expr[1]].tolist() for t in plain] == [[0.0], [1.0], [1.0], [1.0]]
    for terms in ([Term("a", col("X")), Term("a", col('x "1"'))], [Term("t", ("sql", "no_such_function(X)"))]):
        with pytest.raises(Exception):
            DuckDBEngine(conn).prepare("t", terms, None)
    assert conn.execute("SELECT count(*) FROM duckdb_views() WHERE view_name LIKE '_omnireg_%'").fetchone() == (0,)


@pytest.mark.parametrize("effects", ["", " | g", " | g^h"])
def test_memory_fit_of_a_source_that_duckdb_reads(effects):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "g": rng.integers(0, 20, 300), "h": rng.choice(["a", "b"], 300)})
    df["y"] = df.x + rng.normal(size=300)
    df.loc[3, "x"], df.loc[4, "h"] = np.nan, None
    # BETWEEN is SQL text, which only DuckDB evaluates
    a, b = (ols(f"y ~ x{effects}", df, engine=e, se_method={"CRV1": "g"}, subset="x BETWEEN -1 AND 2")
            for e in ("numpy", "duckdb"))
    assert a.n_obs == b.n_obs
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-9)
