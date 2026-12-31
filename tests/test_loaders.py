"""Loaders: NumPy fits that read their source without DuckDB."""

import datetime
import decimal
import warnings
import sys

import numpy as np
import pandas as pd
import pytest
import duckdb

import omnireg.core.session as session
from omnireg import ols
from omnireg.core import loaders
from omnireg.estimators.linear import _LinearEstimator
from tests.helpers import transform_frame

pa = pytest.importorskip("pyarrow")
N = 240
MODELS = ["y ~ x + i", "y ~ x + i | f + t", "y ~ i | f + t | (x ~ z)", "y ~ x + via(z)"]
SOURCES = ["pandas", "polars", "arrow", "batch", "parquet", "directory"]


def _frame():
    r = np.random.default_rng(4)
    k = np.arange(N)
    d = pd.DataFrame({"x": r.normal(size=N), "z": r.normal(size=N), "i": k % 4, "f": k // 6, "t": k % 6})
    d["x"] += d.z
    d["y"] = d.x - d.i + 0.1 * d.f + r.normal(size=N)
    d.loc[[3, 50], "x"] = np.nan
    return d


def _as(kind, d, tmp_path):
    if kind == "pandas":
        return d
    if kind == "polars":
        return pytest.importorskip("polars").from_pandas(d)
    table = pa.Table.from_pandas(d, preserve_index=False)
    if kind == "arrow":
        return table
    if kind == "batch":
        return table.combine_chunks().to_batches()[0]
    if kind == "parquet":
        d.to_parquet(tmp_path / "d.parquet", index=False)
        return tmp_path / "d.parquet"
    (tmp_path / "parts").mkdir(exist_ok=True)
    d.iloc[:100].to_parquet(tmp_path / "parts" / "a.parquet", index=False)
    d.iloc[100:].to_parquet(tmp_path / "parts" / "b.parquet", index=False)
    return tmp_path / "parts"


def _fit(data, formula, direct=True, **kw):
    """(model, whether DuckDB was opened, warnings)"""
    opened = []
    kw = {"engine": "memory", "retain_compressed": True, **kw}
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        real = session.duckdb.connect
        mp.setattr(session.duckdb, "connect", lambda *a, **k: opened.append(1) or real(*a, **k))
        if not direct:
            mp.setattr(_LinearEstimator, "_can_read_directly", lambda *a: False)
        model = ols(formula, data, **kw)
    return model, bool(opened), sorted(str(w.message) for w in caught)


def _same(data, formula, **kw):
    """Fit both ways, compare everything, and return whether DuckDB was opened."""
    new, opened, warned = _fit(data, formula, **kw)
    old, old_opened, old_warned = _fit(data, formula, direct=False, **kw)
    assert old_opened
    assert warned == old_warned
    assert (new.n_obs, new.n_rows_dropped_singletons, new.coef_names_, new.resolved_compression, new.n_compressed_rows,
            new.estimated_memory) == (old.n_obs, old.n_rows_dropped_singletons, old.coef_names_,
                                      old.resolved_compression, old.n_compressed_rows, old.estimated_memory)
    np.testing.assert_allclose(new.point_estimate, old.point_estimate, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(new.vcov, old.vcov, rtol=1e-9, atol=1e-14)
    a, b = new.df_compressed, old.df_compressed
    assert list(a.columns) == list(b.columns) and list(a.dtypes) == list(b.dtypes)
    return opened


@pytest.mark.parametrize("kind", SOURCES)
@pytest.mark.parametrize("formula", MODELS)
@pytest.mark.parametrize("engine", ["memory", "auto"])
def test_fits_without_duckdb(tmp_path, kind, formula, engine):
    data = _as(kind, _frame(), tmp_path)
    assert not _same(data, formula, engine=engine, vcov={"CRV1": "f"})


def test_subset_and_transformations():
    d = _frame()
    d.loc[7, "z"] = -1.0
    assert not _same(d, "y ~ log(z) + I(x^2) + x:i | f + i^t", subset="i > 0 and not x > 1.5")
    assert not _same(d, "y ~ x | f", subset="i == 1 or t == 2")


BIG = 2**53
TYPES = {  # name: (values of a key, read without DuckDB?)
    "int8": (np.arange(N, dtype="int8") % 9, True),
    "uint32": (np.arange(N, dtype="uint32") % 9, True),
    "uint64": (np.arange(N, dtype="uint64") % 9, False),
    "float32": ((np.arange(N) % 9).astype("float32") / 10, True),
    "bool": (np.arange(N) % 2 == 0, True),
    "big int, missing": (pd.array([None if k % 7 == 0 else BIG + k % 9 for k in range(N)], dtype="Int64"), True),
    "bool, missing": (pd.array([None if k % 7 == 0 else k % 2 == 0 for k in range(N)], dtype="boolean"), True),
    "float, missing": (pd.array([None if k % 7 == 0 else k % 5 / 2 for k in range(N)], dtype="Float64"), True),
    "text": (["s%d" % (k % 9) for k in range(N)], True),
    "text, None": ([None if k % 7 == 0 else "s%d" % (k % 9) for k in range(N)], True),
    "text, nan": ([np.nan if k % 7 == 0 else "s%d" % (k % 9) for k in range(N)], True),
    "string dtype": (pd.array([None if k % 7 == 0 else "s%d" % (k % 9) for k in range(N)], dtype="string"), True),
    "category": (pd.Categorical([None if k % 7 == 0 else "s%d" % (k % 9) for k in range(N)]), True),
    "category of numbers": (pd.Categorical(np.arange(N) % 9), False),
    "timestamp": (pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(N) % 9, "D"), False),
    "time zone": (pd.date_range("2020-01-01", periods=9, tz="Europe/Zurich").take(np.arange(N) % 9), False),
    "date": ([datetime.date(2020, 1, 1 + k % 9) for k in range(N)], False),
    "decimal": ([decimal.Decimal(k % 9) for k in range(N)], False),
}


@pytest.mark.parametrize("kind", ["pandas", "polars", "arrow", "parquet"])
@pytest.mark.parametrize("name", TYPES)
def test_key_types(tmp_path, kind, name):
    values, direct = TYPES[name]
    d = _frame().assign(k=values)
    try:
        data = _as(kind, d, tmp_path)
    except Exception as exc:
        pytest.skip(f"no such column: {exc}")
    opened = _same(data, "y ~ x | k", vcov={"CRV1": "k"})
    if kind == "pandas" or not direct:
        assert opened != direct or name.startswith("category of")


def _missing(d): return d, {"formula": "y ~ x | f", "subset": "i = 1"}
def _case(d): return d, {"formula": "y ~ X | f"}
def _twins(d): return d.assign(X=0.0), {"formula": "y ~ x | f"}
def _text_number(d): return d, {"formula": "y ~ x | f", "subset": "i > '1'"}


@pytest.mark.parametrize("case", [_missing, _case, _twins, _text_number])
def test_duckdb_reads_the_rest(case):
    data, kw = case(_frame())
    assert _same(data, **kw)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_columns_that_differ_in_case_are_not_mixed_up(engine):
    data = _frame().assign(X=0.0)
    ols("y ~ x", data, engine=engine)
    with pytest.raises(ValueError, match="upper and lower case"):
        ols("y ~ X", data, engine=engine)


def test_requested_database_is_used(tmp_path):
    assert _fit(_frame(), "y ~ x", db_name=str(tmp_path / "keep.db"))[1]
    assert (tmp_path / "keep.db").exists()
    assert _fit(_frame(), "y ~ x", cache_dir=str(tmp_path / "cache"))[1]


def test_partitioned_or_uneven_directory(tmp_path):
    d = _frame()
    for t, part in d.groupby("t"):
        (tmp_path / "hive" / f"t={t}").mkdir(parents=True)
        part.drop(columns="t").to_parquet(tmp_path / "hive" / f"t={t}" / "p.parquet", index=False)
    assert _same(tmp_path / "hive", "y ~ x | f + t")
    (tmp_path / "uneven").mkdir()
    d.iloc[:100].to_parquet(tmp_path / "uneven" / "a.parquet", index=False)
    d.iloc[100:].astype({"i": float}).to_parquet(tmp_path / "uneven" / "b.parquet", index=False)
    assert _same(tmp_path / "uneven", "y ~ x + i | f")


def test_csv_goes_through_duckdb(tmp_path):
    _frame().to_csv(tmp_path / "d.csv", index=False)
    assert _same(tmp_path / "d.csv", "y ~ x | f")


@pytest.mark.parametrize("formula", MODELS)
def test_user_table_is_not_changed(formula):
    d = _frame().dropna().reset_index(drop=True)  # no missing rows, so arrays may be shared
    before = d.copy(deep=True)
    for compression in (-1, None, 1):
        assert not _fit(d, formula, compression=compression, vcov="HC1")[1]
    pd.testing.assert_frame_equal(d, before)


def test_error_messages_stay(tmp_path):
    for kw in ({"formula": "y ~ nope"}, {"formula": "y ~ x", "subset": "x > 1e9"}, {"formula": "y ~ s"}):
        messages = []
        for direct in (True, False):
            with pytest.raises(Exception) as err:
                _fit(_frame().assign(s="a"), direct=direct, **kw)
            messages.append((type(err.value), str(err.value)))
        assert messages[0] == messages[1]


@pytest.mark.parametrize("setting", ["memory_limit", "max_temp_directory_size"])
def test_wrong_duckdb_setting_is_reported(setting):
    with pytest.raises(session.duckdb.Error):
        ols("y ~ x", _frame(), engine="memory", resources="off", **{setting: "much"})
    assert not _fit(_frame(), "y ~ x", **{setting: "2GB"})[1]


def test_close_opens_nothing_and_releases_the_table():
    model, opened, _ = _fit(_frame(), "y ~ x")
    assert not opened and model.conn is None and model._source is None
    assert "threads" not in model.metadata


def test_route_through_arrow(monkeypatch):
    class Lists:  # an engine that only takes Arrow
        pass

    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))
    source = loaders.FrameSource(_frame())
    with pytest.raises(NotImplementedError, match="FrameSource to Lists"):
        loaders.load(source, Lists(), ["i"])
    loaders.register_loader(loaders.ArrowSource, Lists)(lambda s, engine, cols: s.data.to_pydict())
    assert loaders.load(source, Lists(), ["i"]) == {"i": list(_frame()["i"])}


def test_big_integer_keys_stay_apart():
    d = _frame().assign(k=pd.array([None, *[BIG + k % 2 for k in range(N - 1)]], dtype="Int64"))
    fit = ols("i ~ 1 + x | k", pa.Table.from_pandas(d), engine="memory", remove_singletons=False)
    assert fit.get_vcov_fe_params()[0] == 2


def _write_arrow(df, path, kind):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import feather
    table = pa.Table.from_pandas(df, preserve_index=False)
    if kind == "feather":
        feather.write_feather(table, path)
    else:
        writer = pa.ipc.new_file if kind == "file" else pa.ipc.new_stream
        with writer(str(path), table.schema) as sink:
            sink.write_table(table)


@pytest.mark.parametrize("kind", ["feather", "file", "stream", "relation"])
def test_arrow_files_and_foreign_relations(kind, tmp_path):
    df = transform_frame()
    if kind == "relation":
        con = duckdb.connect()
        con.register("src", df)
        data = con.sql("SELECT * FROM src")
    else:
        data = tmp_path / ("d.feather" if kind == "feather" else "d.arrow")
        _write_arrow(df, data, kind)
    model = ols("y ~ x | g", data)
    expected = ols("y ~ x | g", df)
    np.testing.assert_allclose(model.results.coefficients, expected.results.coefficients)
    assert model.n_obs == len(df)
    assert model._source_n_rows == expected._source_n_rows == len(df)  # sizes the resource plan


def test_arrow_file_without_pyarrow_names_the_package(tmp_path, monkeypatch):
    path = tmp_path / "d.arrow"
    path.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match="'pyarrow'"):
        ols("y ~ x", path)


def test_apostrophe_file_path_and_bool_compression_rejected(tmp_path):
    """Apostrophe paths work and boolean compression is rejected."""
    rng = np.random.default_rng(29)
    df = pd.DataFrame({"x": rng.standard_normal(100), "y": rng.standard_normal(100)})
    weird_dir = tmp_path / "O'Brien"
    weird_dir.mkdir()
    parquet_path = weird_dir / "data's.parquet"
    df.to_parquet(parquet_path, index=False)

    model = ols("y ~ x", data=parquet_path, vcov="HC1")
    assert model.n_obs == 100

    for bad_comp in (True, False):
        with pytest.raises(TypeError, match="compression"):
            ols("y ~ x", data=df, compression=bad_comp)
