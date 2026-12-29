"""DuckDB as the reader for fits in memory."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols


BIG = 2**53
KEYS = {  # SQL for a key with nine levels, some of which a DOUBLE cannot tell apart
    "bigint": f"{BIG} + i % 9",
    "negative bigint": "-9223372036854775807 + i % 9",
    "ubigint": "18446744073709551606::UBIGINT + (i % 9)::UBIGINT",
    "decimal": "9007199254740993.01::DECIMAL(20, 2) + (i % 9)::DECIMAL(2, 0) * 0.01::DECIMAL(3, 2)",
    "date": "DATE '2020-01-01' + (i % 9)::INTEGER",
    "timestamp": "TIMESTAMP '2020-01-01 00:00:00.000001' + to_microseconds(i % 9)",
    "text": "'s' || (i % 9)",
    "enum": "(['a', 'b', 'c'][1 + i % 3])::ENUM ('c', 'b', 'a')",
    "bool": "i % 2 = 0",
    "float": "((i % 9) / 10)::FLOAT",
    "struct": f"{{'p': {BIG} + i % 9, 'q': i % 2}}",
}


@pytest.mark.parametrize("kind", KEYS)
def test_every_type_of_key(tmp_path, kind):
    path = tmp_path / "keys.parquet"
    duckdb.execute(
        f"COPY (SELECT sin(i) + (i % 9) AS y, cos(i * i) AS x, CASE WHEN i % 50 <> 7 THEN {KEYS[kind]} END AS k, "
        f"i % 11 AS g FROM range(400) t(i)) TO '{path}'"
    )
    for formula, se in [("y ~ x", {"CRV1": "k"}), ("y ~ x | k", {"CRV1": "g"}), ("y ~ x | k^g", {"CRV1": "k + g"})]:
        # BETWEEN is SQL text, so DuckDB reads the source
        a, b = (ols(formula, path, engine=e, se_method=se, subset="x BETWEEN -1 AND 0.9", retain_compressed=True)
                for e in ("memory", "duckdb"))
        assert (a.resolved_engine, b.resolved_engine) == ("memory", "duckdb")
        assert (a.n_obs, a.n_rows_dropped_singletons) == (b.n_obs, b.n_rows_dropped_singletons)
        np.testing.assert_allclose(a.point_estimate, b.point_estimate, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-8, atol=1e-14)
        one, two = a.df_compressed, b.df_compressed
        assert [t.kind for t in one.dtypes] == [t.kind for t in two.dtypes] and len(one) == len(two)
        for c in one.columns.difference(["x"]):
            if one[c].dtype == object or one[c].dtype.kind in "biuM":
                assert sorted(map(str, one[c])) == sorted(map(str, two[c]))


def test_nan_in_a_parquet_file_is_missing(tmp_path):
    path = tmp_path / "nan.parquet"
    duckdb.execute(f"COPY (SELECT i % 7 AS y, CASE WHEN i < 10 THEN 'nan'::DOUBLE WHEN i < 20 THEN NULL ELSE i % 5 END "
                   f"AS x FROM range(100) t(i)) TO '{path}'")
    # DuckDB itself ranks NaN above every number
    for engine in ("memory", "duckdb"):
        assert ols("y ~ 1", path, engine=engine, subset="x > 0 AND x BETWEEN 0 AND 'inf'::DOUBLE").n_obs == 64


@pytest.mark.parametrize("effects", ["", " | g", " | g^h"])
def test_memory_fit_of_a_source_that_duckdb_reads(effects):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "g": rng.integers(0, 20, 300), "h": rng.choice(["a", "b"], 300)})
    df["y"] = df.x + rng.normal(size=300)
    df.loc[3, "x"], df.loc[4, "h"] = np.nan, None
    # BETWEEN is SQL text, which only DuckDB evaluates
    a, b = (ols(f"y ~ x{effects}", df, engine=e, se_method={"CRV1": "g"}, subset="x BETWEEN -1 AND 2")
            for e in ("memory", "duckdb"))
    assert a.n_obs == b.n_obs
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-9)
