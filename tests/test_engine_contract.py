"""Every engine must pass these. Expected values come from the definitions, not from another engine."""

import datetime
import math
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core import loaders
from duckreg.core.engines.array import ArrayEngine
from duckreg.core.engines.contract import LevelTable, Scores
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.core.spec import SampleSpec, Term, from_formula
from duckreg.core.vcov import (SSCConfig, VcovContext, compute_cluster_vcov, compute_hetero_vcov,
                               compute_iid_vcov, compute_twoway_cluster_vcov)
from duckreg.utils.formula_parser import FormulaParser

from tests.sqlite_engine import SQLiteConnection, SQLiteEngine


def _array():
    return SimpleNamespace(engine=ArrayEngine(), load=lambda df: df.copy(), close=lambda: None)


def _duckdb():
    conn = duckdb.connect()

    def load(df):
        name = f"data_{len(conn.execute('SELECT * FROM duckdb_tables()').fetchall())}"
        conn.register("source_frame", df)
        conn.execute(f"CREATE TABLE {name} AS SELECT * FROM source_frame")
        conn.unregister("source_frame")
        return name

    return SimpleNamespace(engine=DuckDBEngine(conn), load=load, close=conn.close, conn=conn)


def _sqlite():
    pytest.importorskip("pyarrow")
    conn = SQLiteConnection()
    engine = SQLiteEngine(conn)
    return SimpleNamespace(engine=engine, load=lambda df: loaders.load(loaders.FrameSource(df), engine),
                           close=conn.close, conn=conn)


# one entry per engine: how to build it and how to hand it a DataFrame
ENGINES = {"array": _array, "duckdb": _duckdb, "sqlite": _sqlite}


@pytest.fixture(params=list(ENGINES))
def engine(request):
    built = ENGINES[request.param]()
    yield built
    built.close()


# -- helpers ----------------------------------------------------------------------

def col(name):
    return ("col", name)


def terms(*names, **exprs):
    return [Term(n, col(n)) for n in names] + [Term(n, e) for n, e in exprs.items()]


def prepare(engine, data, term_list, where=None, singletons="iterative", effects=(), keys=()):
    relation = engine.load(pd.DataFrame(data))
    return engine.engine.prepare(relation, term_list, SampleSpec(where, singletons), effects, keys)


def assert_gram(gram, data):
    """``data``: array (n, k) of the values the frame should hold."""
    data = np.asarray(data, float)
    n, k = data.shape
    assert gram.n == n
    means = np.array([math.fsum(data[:, j]) / n for j in range(k)])
    np.testing.assert_allclose(gram.means, means, rtol=1e-14, atol=1e-14)
    d = data - means
    cross = np.array([[math.fsum(d[:, i] * d[:, j]) for j in range(k)] for i in range(k)])
    scale = np.sqrt(np.outer(np.diag(cross), np.diag(cross)))
    assert np.all(np.abs(gram.cross - cross) <= 1e-10 * scale + 1e-20), (gram.cross - cross) / scale


def table_dict(table):
    """Level identifiers are free, so compare the rows as a sorted multiset."""
    rows = np.column_stack([table.n, table.values])
    return rows[np.lexsort(rows.T[::-1])]


def expected_sums(data, keys, cols):
    grouped = data.groupby(list(keys))[list(cols)] if keys else data[list(cols)].groupby(np.zeros(len(data)))
    rows = np.column_stack([grouped.size(), grouped.sum()])
    return rows[np.lexsort(rows.T[::-1])]


def expected_meat(data, left, right=None, by=()):
    def scores(s):
        def centred(c):
            values = np.ones(len(data)) if c == "_intercept" else data[c].to_numpy(float)
            return values - s.centers.get(c, 0.0)

        S = np.column_stack([centred(c) for c in s.cols])
        e = sum((b * centred(c) for c, b in s.resid.items()), np.zeros(len(data)))
        if s.leverage is not None:
            h = np.array([row @ s.leverage @ row for row in S])
            e = e * np.maximum(1 - h, 1e-10) ** -s.power
        out = pd.DataFrame(S * e[:, None])
        if by:
            out = out.groupby([data[k].to_numpy() for k in by]).sum()
        return out.to_numpy()

    a, b = scores(left), scores(left if right is None else right)
    return a.T @ b, len(a)


def assert_meat(meat, expected, rtol=1e-9):
    matrix, groups = expected
    assert meat.n_groups == groups
    assert meat.matrix.shape == matrix.shape
    np.testing.assert_allclose(meat.matrix, matrix, rtol=rtol, atol=rtol * np.abs(matrix).max(initial=0))


def sample_data(n=300, seed=1):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.integers(0, 4, n).astype(float), rng.integers(0, 3, n).astype(float)
    return pd.DataFrame({
        "x1": x1, "x2": x2,
        "y": 1 + x1 - x2 + rng.normal(size=n),
        "m": x1 + rng.normal(size=n),
        "g": rng.integers(0, 12, n),
        "h": rng.choice(["a", "b", "c", "d", "e"], n),
    })


def meat_cases(data):
    X = np.column_stack([np.ones(len(data)), data.x1 - 1.5, data.x2])
    B = np.linalg.inv(X.T @ X)
    centers = {"x1": 1.5, "y": 2.0, "m": 0.5}
    score = ("_intercept", "x1", "x2")
    eq1 = dict(cols=score, resid={"y": 1.0, "x1": -0.9, "x2": 1.1, "_intercept": -0.3}, centers=centers)
    eq2 = dict(cols=("x2", "x1"), resid={"m": 1.0, "x1": -1.05}, centers=centers)
    first, second = Scores(**eq1), Scores(**eq2)
    return {
        "hc1": (first, None, ((),)),
        "hc2": (Scores(**eq1, leverage=B, power=0.5), None, ((),)),
        "hc3": (Scores(**eq1, leverage=B, power=1.0), None, ((),)),
        "two_equations": (first, second, ((),)),
        "cluster": (first, None, (("g",),)),
        "two_way": (first, None, (("g",), ("h",), ("g", "h"))),
        "two_equations_cluster": (first, second, (("h",),)),
        "rss": (Scores(("_intercept",), eq1["resid"], centers), None, ((),)),
    }


# -- prepare ----------------------------------------------------------------------

def test_values_and_arithmetic(engine):
    data = {"i": [2**62, 3, -5], "j": [4, 2, 2], "flag": [True, False, True]}
    exprs = dict(
        division=("/", col("j"), ("num", 8)),
        product=("*", col("i"), col("j")),  # would overflow int64
        power=("^", col("j"), ("num", 2)),
        booleans=("+", col("flag"), col("flag")),
        comparison=(">", col("j"), ("num", 3)),
        functions=("+", ("log", col("j")), ("+", ("log1p", col("j")), ("+", ("sqrt", col("j")),
                   ("exp", ("neg", col("j")))))),
        tenth=("*", col("j"), ("num", 0.1)),
    )
    frame = prepare(engine, data, terms(**exprs), singletons="keep")
    assert frame.cols == tuple(exprs) and frame.n_obs == 3
    j = np.array([4.0, 2.0, 2.0])
    expected = np.column_stack([
        j / 8, np.array([2.0**62, 3, -5]) * j, j**2, [2, 0, 2], [1, 0, 0],
        np.log(j) + np.log1p(j) + np.sqrt(j) + np.exp(-j), j * 0.1,
    ])
    assert_gram(engine.engine.gram(frame, list(exprs)), expected)


@pytest.mark.parametrize("expr, x, kept", [
    (("log", col("x")), [-1.0, 0.0, 1.0, 2.0], [1.0, 2.0]),
    (("log1p", col("x")), [-2.0, -1.0, 0.0, 2.0], [0.0, 2.0]),
    (("sqrt", col("x")), [-1.0, 0.0, 1.0, 4.0], [0.0, 1.0, 4.0]),
    (("/", ("num", 1.0), col("x")), [0.0, 1.0, 2.0], [1.0, 2.0]),
    (("/", ("num", 0), col("x")), [0, 1, 2], [1, 2]),
    (("exp", col("x")), [1000.0, 1.0, 0.0], [1.0, 0.0]),
    (("^", col("x"), ("num", 0.5)), [-8.0, 4.0, 9.0], [4.0, 9.0]),
    (("^", col("x"), ("num", -1)), [0.0, 2.0, 4.0], [2.0, 4.0]),
    (col("x"), [np.inf, -np.inf, np.nan, 1.0, 2.0], [1.0, 2.0]),
])
def test_undefined_and_infinite_values_drop_the_row(engine, expr, x, kept):
    frame = prepare(engine, {"x": x, "id": np.arange(len(x))}, terms("id", t=expr), singletons="keep")
    assert frame.n_obs == len(kept)
    total = engine.engine.group_sum(frame, (), ["id"]).values[0, 0]
    assert total == sum(i for i, value in enumerate(x) if value in kept)


def test_source_float_columns_must_be_finite_even_for_comparisons(engine):
    data = {"x": [np.inf, -np.inf, np.nan, -1.0, 1.0, 2.0], "id": np.arange(6.0)}
    frame = prepare(engine, data, terms("id", pos=(">", col("x"), ("num", 0))), singletons="keep")
    assert frame.n_obs == 3
    assert engine.engine.group_sum(frame, (), ["id"]).values[0, 0] == 3 + 4 + 5
    assert frame.dropped == {"nonfinite": 0, "singletons": 0}


def test_dropped_counts_nonfinite_and_singletons(engine):
    # Plain columns: nonfinite is 0 without scanning; singletons counted accurately
    plain = prepare(engine, {"x": [np.nan, np.inf, 1.0, 2.0, 3.0], "f": [1, 1, 1, 1, 2]},
                    terms("x", "f"), effects=["f"])
    assert plain.n_obs == 2 and plain.dropped == {"nonfinite": 0, "singletons": 1}

    # Expressions: nonfinite counts rows passing where + source checks where term is not finite
    data = {"x": [-1.0, 0.0, 1.0, 2.0, np.nan, np.inf, 3.0],
            "f": [1, 1, 1, 1, 1, 1, 2],
            "w": [1, 1, 1, 1, 1, 1, 0]}
    frame = prepare(engine, data, terms("f", lx=("log", col("x"))),
                    where=(">", col("w"), ("num", 0)), effects=["f"])
    # w > 0 + finite x keeps [-1, 0, 1, 2]; log(x) drops [-1, 0] -> nonfinite=2; [1, 2] share f=1 -> singletons=0
    assert frame.n_obs == 2
    assert frame.dropped == {"nonfinite": 2, "singletons": 0}

    # Both nonfinite and singletons together
    data2 = {"x": [-1.0, 1.0, 2.0, 3.0], "f": [1, 1, 2, 2]}
    both = prepare(engine, data2, terms("f", lx=("log", col("x"))), effects=["f"])
    assert both.n_obs == 2
    assert both.dropped == {"nonfinite": 1, "singletons": 1}
    totals = engine.engine.group_sum(both, (), both.cols[:1])
    assert engine.engine.subtract(both, both.cols[:1], [totals]).dropped == both.dropped
    assert engine.engine.compress(both, both.cols[:1], ()).dropped == both.dropped


MISSING = {
    "float": [1.0, np.nan, 3.0],
    "none": [1.0, None, 3.0],
    "int": pd.array([1, None, 3], dtype="Int64"),
    "bool": pd.array([True, None, False], dtype="boolean"),
    "text": ["a", None, "c"],
    "date": pd.to_datetime(["2020-01-01", None, "2020-01-03"]),
}


@pytest.mark.parametrize("kind", list(MISSING))
def test_missing_values_of_each_type(engine, kind):
    data = {"v": MISSING[kind], "one": [1.0, 1.0, 1.0]}
    assert prepare(engine, data, terms("v", "one"), singletons="keep").n_obs == 2
    cell = terms("one", c=("cell", col("v"), col("one")))
    assert prepare(engine, data, cell, singletons="keep").n_obs == 2


def test_where_uses_three_valued_logic(engine):
    data = {"a": [1.0, -1.0, np.nan, np.nan, -1.0, 1.0], "b": [np.nan, np.nan, 1.0, -1.0, -1.0, 1.0],
            "id": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]}
    a, b = (">", col("a"), ("num", 0)), (">", col("b"), ("num", 0))
    cases = {
        ("or", a, b): 1 + 4 + 32,  # true or unknown is true
        ("and", a, b): 32,
        ("not", a): 2 + 16,  # not unknown stays unknown
        ("not", ("or", a, b)): 16,
        ("not", ("and", a, b)): 2 + 8 + 16,  # false settles "and"
    }
    for where, total in cases.items():
        frame = prepare(engine, data, terms("id"), where=where, singletons="keep")
        assert engine.engine.group_sum(frame, (), ["id"]).values[0, 0] == total, where


def test_every_column_of_a_term_must_be_present(engine):
    data = {"a": [1.0, 1.0, np.nan], "b": [np.nan, 1.0, 1.0]}
    either = ("or", (">", col("a"), ("num", 0)), (">", col("b"), ("num", 0)))
    assert prepare(engine, data, terms(t=either), singletons="keep").n_obs == 1


def test_where_on_text_and_dates(engine):
    data = {"c": ["a", "b", "it", None], "d": pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01", None]),
            "id": [1.0, 2.0, 4.0, 8.0]}
    for where, total in ((("==", col("c"), ("str", "b")), 2), ((">", col("d"), ("str", "2020-06-01")), 6)):
        frame = prepare(engine, data, terms("id"), where=where, singletons="keep")
        assert engine.engine.group_sum(frame, (), ["id"]).values[0, 0] == total


# a path: removing one singleton creates the next one
CHAIN = {"a": [1, 2, 2, 3, 3, 4, 9, 9], "b": [1, 1, 2, 2, 3, 3, 9, 9]}


def surviving(data, effects, mode):
    keep = data
    while mode != "keep":
        before = len(keep)
        mask = np.ones(len(keep), dtype=bool)
        for effect in effects:
            mask &= keep.groupby(effect)[effect].transform("size").to_numpy() >= 2
        keep = keep.loc[mask]
        if mode == "one_pass" or len(keep) == before:
            break
    return keep


@pytest.mark.parametrize("mode", ["iterative", "one_pass", "keep"])
@pytest.mark.parametrize("effects", [("a", "b"), ("b", "a"), ("a",)])
def test_singletons(engine, mode, effects):
    data = pd.DataFrame(CHAIN).assign(id=2.0 ** np.arange(8))
    frame = prepare(engine, data, terms("a", "b", "id"), singletons=mode, effects=effects)
    expected = surviving(data, effects, mode)
    assert frame.n_obs == len(expected)
    assert frame.dropped["singletons"] == len(data) - len(expected)
    assert engine.engine.group_sum(frame, (), ["id"]).values[0, 0] == expected.id.sum()


def test_prepare_rejects_bad_term_names_and_undeclared_keys(engine):
    for bad in ([Term("x", col("x")), Term("x", col("y"))], [Term("_intercept", col("x"))]):
        with pytest.raises(ValueError):
            prepare(engine, {"x": [1.0], "y": [2.0]}, bad)
    with pytest.raises(ValueError):
        prepare(engine, {"x": [1.0]}, terms("x"), effects=["nope"], singletons="keep")
    with pytest.raises(ValueError):
        prepare(engine, {"x": [1.0]}, terms("x"), keys=["nope"])
    assert prepare(engine, {"x": [1.0]}, terms("x") * 2).cols == ("x",)


def test_sql_needs_the_capability_and_checks_listed_columns(engine):
    build = lambda: prepare(engine, {"x": [1.0, 2.0, 3.0, np.nan, np.inf]},
                            terms("x", t=("sql", "x * 2", "x")),
                            where=("sql", "x % 2 = 1"), singletons="keep")
    if "sql" in engine.engine.capabilities:
        assert_gram(engine.engine.gram(build(), ["x", "t"]), [[1, 2], [3, 6]])
        # Missing/nonfinite in a listed source column of a sql term drops the row even if sql ignores it
        f2 = prepare(engine, {"x": [1.0, np.nan, np.inf], "y": [10.0, 20.0, 30.0]},
                     terms("y", t=("sql", "1.0", "x")), singletons="keep")
        assert f2.n_obs == 1 and engine.engine.group_sum(f2, (), ["y"]).values[0, 0] == 10.0
    else:
        with pytest.raises(NotImplementedError, match="x % 2 = 1"):
            build()
    assert engine.engine.capabilities <= {"compress", "sql", "absorb"}


# -- keys -------------------------------------------------------------------------

KEYS = {
    "text": ["a", "b", "a", "c", "b", "a"],
    "quoted": ["a'b", 'a"b', "a'b", "", 'a"b', "a'b"],
    "date": [datetime.date(2020, 1, d) for d in (1, 2, 1, 3, 2, 1)],
    "timestamp": pd.to_datetime([f"2020-01-01 00:00:0{d}" for d in (1, 2, 1, 3, 2, 1)]),
    "timestamptz": pd.to_datetime([f"2020-01-01 00:00:0{d}" for d in (1, 2, 1, 3, 2, 1)]).tz_localize("Europe/Zurich"),
    "int64": [2**53, 2**53 + 1, 2**53, 2**53 + 2, 2**53 + 1, 2**53],
    "nullable_int64": pd.array([2**53, 2**53 + 1, 2**53, 2**53 + 2, 2**53 + 1, 2**53], dtype="Int64"),
    "float": [0.5, 0.1 + 0.2, 0.5, 0.3, 0.1 + 0.2, 0.5],
    "bool_and_text": ["x", "y", "x", "z", "y", "x"],
}
V = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])  # groups: {1, 4, 32}, {2, 16}, {8}


@pytest.mark.parametrize("kind", list(KEYS))
@pytest.mark.parametrize("cell", [False, True])
def test_keys_of_any_type(engine, kind, cell):
    key = ("cell", col("k"), col("one")) if cell else col("k")
    frame = prepare(engine, {"k": KEYS[kind], "v": V, "one": np.ones(6)}, terms("v", key=key),
                    effects=["key"])
    assert frame.n_obs == 5  # the single observation is a singleton
    assert engine.engine.count_groups(frame, ["key"]) == 2
    table = engine.engine.group_sum(frame, ["key"], ["v"])
    np.testing.assert_array_equal(table_dict(table), [[2, 18], [3, 37]])
    means = LevelTable(table.keys, table.levels, table.n, table.values / table.n[:, None])
    within = engine.engine.subtract(frame, ["v"], [means])
    expected = [1 - 37 / 3, 2 - 9, 4 - 37 / 3, 16 - 9, 32 - 37 / 3]
    assert_gram(engine.engine.gram(within, ["v"]), np.array(expected)[:, None])
    meat = engine.engine.meat(within, Scores(("_intercept",), {"v": 1.0}), by=(("key",),))[0]
    assert meat.n_groups == 2 and meat.matrix[0, 0] == pytest.approx(0, abs=1e-20)


def test_cell_combines_both_parts(engine):
    data = {"a": [1, 1, 1, 2, 2], "b": ["u", "u", "v", "u", "u"], "v": V[:5]}
    frame = prepare(engine, data, terms("v", c=("cell", col("a"), col("b"))), singletons="keep", keys=["c"])
    assert engine.engine.count_groups(frame, ["c"]) == 3
    np.testing.assert_array_equal(table_dict(engine.engine.group_sum(frame, ["c"], ["v"])),
                                  [[1, 4], [2, 3], [2, 24]])


def test_one_column_as_regressor_and_cluster(engine):
    data = sample_data(60)
    frame = prepare(engine, data, terms("x1", "x2", "y"), singletons="keep", keys=["x1", "x2"])
    scores = Scores(("x1",), {"y": 1.0})
    assert_meat(engine.engine.meat(frame, scores, by=(("x1",),))[0], expected_meat(data, scores, by=("x1",)))
    # subtract changes the value but never which group a row belongs to
    shifted = engine.engine.subtract(frame, ["x1"], [engine.engine.group_sum(frame, ["x2"], ["x1"])])
    changed = data.assign(x1=data.x1 - data.groupby("x2").x1.transform("sum"), group=data.x1)
    assert_meat(engine.engine.meat(shifted, scores, by=(("x1",),))[0], expected_meat(changed, scores, by=("group",)))
    np.testing.assert_allclose(table_dict(engine.engine.group_sum(shifted, ["x1"], ["y"])),
                               expected_sums(data, ["x1"], ["y"]), rtol=1e-12)
    # compress after subtract: keep x1 in both keys and by
    small = engine.engine.compress(shifted, ["x1"], ["y"], by=["x1"])
    assert_meat(engine.engine.meat(small, scores, by=(("x1",),))[0], expected_meat(changed, scores, by=("group",)))
    assert_gram(engine.engine.gram(small, ["x1", "y"]), changed[["x1", "y"]])


def test_undeclared_column_cannot_group(engine):
    data = sample_data(20)
    frame = prepare(engine, data, terms("x1", "x2", "y", "g"), singletons="keep", keys=["g"])
    table_g = engine.engine.group_sum(frame, ["g"], ["y"])
    fake_table = LevelTable(("x1",), (np.arange(4),), np.ones(4, dtype=int), np.ones((4, 1)))
    for wrong in (
        lambda: engine.engine.group_sum(frame, ["x1"], ["y"]),
        lambda: engine.engine.count_groups(frame, ["x1"]),
        lambda: engine.engine.subtract(frame, ["y"], [fake_table]),
        lambda: engine.engine.meat(frame, Scores(("x1",), {"y": 1.0}), by=(("x1",),)),
        lambda: engine.engine.compress(frame, ["x1"], ["y"], by=["x2"]),
    ):
        with pytest.raises(ValueError):
            wrong()
    assert table_g.n.sum() == len(data)


def test_awkward_names(engine):
    names = ["x", "X", "log(x)", 'a "quoted" name', "it's", "select", "k0", "v0", "n", "w0_0", "l0", "s0", "é ü"]
    data = {f"c{i}": np.arange(8.0) ** (i % 3) + i for i in range(len(names))}
    data["g"] = [1, 1, 2, 2, 3, 3, 4, 4]
    frame = prepare(engine, data, [Term(n, col(f"c{i}")) for i, n in enumerate(names)] + terms("g"),
                    effects=["g"])
    assert frame.cols == (*names, "g")
    values = np.column_stack([data[f"c{i}"] for i in range(len(names))])
    assert_gram(engine.engine.gram(frame, names), values)
    table = engine.engine.group_sum(frame, ["g"], names)
    within = engine.engine.subtract(frame, names, [table])
    assert within.cols == frame.cols
    sums = pd.DataFrame(values).groupby(np.array(data["g"])).transform("sum").to_numpy()
    assert_gram(engine.engine.gram(within, names), values - sums)
    if "compress" in engine.engine.capabilities:
        assert_gram(engine.engine.gram(engine.engine.compress(frame, names[:2], names[2:]), names), values)


def test_awkward_source_column_names(engine):
    data = {'"a"': [1.0, 2.0], "b c": [3.0, 5.0], "select": [1.0, 7.0]}
    frame = prepare(engine, data, terms(*data), where=(">", col("b c"), ("num", 0)), singletons="keep")
    assert_gram(engine.engine.gram(frame, list(data)), np.column_stack(list(data.values())))


# -- gram, count_groups, group_sum, subtract, meat --------------------------------

@pytest.mark.parametrize("patterns", [1, 2, 50])
def test_gram_and_meat_under_a_large_offset(engine, patterns):
    rng = np.random.default_rng(3)
    n = 20_000
    data = pd.DataFrame({"a": 1e8 + rng.normal(size=n), "b": 1e8 + rng.normal(size=n),
                         "k": rng.integers(0, patterns, n).astype(float)})
    data["b"] += data.a - 1e8
    frame = prepare(engine, data, terms("a", "b", "k"), singletons="keep")
    frames = [frame]
    if "compress" in engine.engine.capabilities:
        frames.append(engine.engine.compress(frame, ["k"], ["a", "b"]))
    centers = {"a": data.a.mean(), "b": data.b.mean()}
    scores = Scores(("_intercept", "k"), {"a": 1.0, "b": -0.5}, centers)
    for f in frames:
        assert_gram(engine.engine.gram(f, ["a", "b", "k"]), data)
        assert_meat(engine.engine.meat(f, scores)[0], expected_meat(data, scores))


def test_gram_constant_column_gives_exact_zero_cross(engine):
    data = {"c1": [0.3] * 10, "c2": [1e8 + 0.1] * 10, "x": np.arange(10.0)}
    frame = prepare(engine, data, terms("c1", "c2", "x"), singletons="keep")
    g = engine.engine.gram(frame, ["c1", "c2", "x"])
    np.testing.assert_array_equal(g.cross[0, :], 0.0)
    np.testing.assert_array_equal(g.cross[:, 0], 0.0)
    np.testing.assert_array_equal(g.cross[1, :], 0.0)
    np.testing.assert_array_equal(g.cross[:, 1], 0.0)
    assert g.cross[2, 2] == pytest.approx(82.5, rel=1e-12)


def test_count_groups_and_group_sum(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "x2", "y", "g", "h"), singletons="keep", keys=["x1", "g", "h"])
    assert engine.engine.count_groups(frame, ()) == 1
    for keys in ((), ("g",), ("g", "h"), ("h", "x1", "g")):
        table = engine.engine.group_sum(frame, keys, ["y", "x1"])
        assert table.keys == keys and len(table.levels) == len(keys)
        assert table.values.shape == (len(table.n), 2)
        assert engine.engine.count_groups(frame, keys) == len(table.n)
        np.testing.assert_allclose(table_dict(table), expected_sums(data, keys, ["y", "x1"]), rtol=1e-12)
    only_counts = engine.engine.group_sum(frame, ["g"], [])
    assert only_counts.values.shape == (12, 0) and only_counts.n.sum() == len(data)


def test_level_identifiers_match_between_calls(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "y", "g", "h"), singletons="keep", keys=["g", "h"])
    calls = [engine.engine.group_sum(frame, ["h"], ["y"]), engine.engine.group_sum(frame, ["g", "h"], [])]
    changed = engine.engine.subtract(frame, ["y"], [calls[0]])
    calls.append(engine.engine.group_sum(changed, ["h"], []))
    if "compress" in engine.engine.capabilities:
        calls.append(engine.engine.group_sum(engine.engine.compress(frame, ["x1"], ["y"], by=["h"]), ["h"], []))
    first = dict(zip(calls[0].levels[0], calls[0].n))
    for table in calls[2:]:
        assert dict(zip(table.levels[0], table.n)) == first
    pairs = pd.Series(calls[1].n, index=calls[1].levels[1]).groupby(level=0).sum()
    assert pairs.to_dict() == first


def test_subtract_several_tables(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "y", "m", "g", "h"), singletons="keep", keys=["g", "h"])
    one = engine.engine.group_sum(frame, ["g"], ["y", "m"])
    two = engine.engine.group_sum(frame, ["g", "h"], ["y", "m"])
    constant = LevelTable((), (), np.array([1]), np.array([[10.0, -1.0]]))
    out = engine.engine.subtract(frame, ["y", "m"], [one, two, constant])
    expected = data[["y", "m"]] - data.groupby("g")[["y", "m"]].transform("sum")
    expected -= data.groupby(["g", "h"])[["y", "m"]].transform("sum")
    expected -= [10.0, -1.0]
    assert out.cols == frame.cols and out.n_obs == frame.n_obs
    assert_gram(engine.engine.gram(out, ["y", "m", "x1"]), expected.assign(x1=data.x1))


def test_subtract_errors(engine):
    frame = prepare(engine, sample_data(40), terms("y", "g", "h"), singletons="keep", keys=["g", "h"])
    table = engine.engine.group_sum(frame, ["g"], ["y"])
    partial = LevelTable(table.keys, (table.levels[0][1:],), table.n[1:], table.values[1:])
    doubled = LevelTable(table.keys, (np.repeat(table.levels[0], 2),), np.repeat(table.n, 2),
                         np.repeat(table.values, 2, axis=0))
    for bad in (partial, doubled, LevelTable((), (), table.n[:0], table.values[:0])):
        with pytest.raises(ValueError):
            engine.engine.subtract(frame, ["y"], [table, bad])
    with pytest.raises(ValueError):
        engine.engine.subtract(frame, ["h"], [table])  # not numeric


@pytest.mark.parametrize("case", list(meat_cases(sample_data())))
@pytest.mark.parametrize("compressed", [False, True])
def test_meat(engine, case, compressed):
    data = sample_data()
    left, right, by = meat_cases(data)[case]
    frame = prepare(engine, data, terms("x1", "x2", "y", "m", "g", "h"), singletons="keep", keys=["g", "h"])
    if compressed:
        if "compress" not in engine.engine.capabilities:
            pytest.skip("no compression")
        frame = engine.engine.compress(frame, ["x1", "x2"], ["y", "m"], by=["g", "h"])
    got = engine.engine.meat(frame, left, right, by)
    assert len(got) == len(by)
    for m, g in zip(got, by):
        assert_meat(m, expected_meat(data, left, right, g))


def test_leverage_is_floored(engine):
    data = {"x": [1.0, 2.0], "y": [1.0, 1.0]}
    frame = prepare(engine, data, terms("x", "y"), singletons="keep")
    meat = engine.engine.meat(frame, Scores(("x",), {"y": 1.0}, leverage=np.array([[1.0]]), power=1.0))[0]
    assert meat.matrix[0, 0] == pytest.approx((1 + 4) * 1e20)


@pytest.mark.parametrize("keys", [["x1", "x2"], ["x2", "x1"]])
def test_compressed_gives_the_same_answers(engine, keys):
    if "compress" not in engine.engine.capabilities:
        pytest.skip("no compression")
    data = sample_data().assign(y=lambda d: d.y + 1e8)
    frame = prepare(engine, data, terms("x1", "x2", "y", "m", "g", "h"), singletons="keep", keys=["x1", "g", "h"])
    small = engine.engine.compress(frame, keys, ["y", "m"], by=["g", "h"])
    assert small.n_obs == len(data) and set(small.cols) == {*keys, "y", "m", "g", "h"}
    for cols in (["y", "x1", "m", "x2"], ["m"]):
        assert_gram(engine.engine.gram(small, cols), data[cols])
    for by in ((), ("g",), ("g", "h")):
        table = engine.engine.group_sum(small, by, ["y"])
        assert engine.engine.count_groups(small, by) == len(table.n)
        np.testing.assert_allclose(table_dict(table), expected_sums(data, by, ["y"]), rtol=1e-12)
    one_pattern = engine.engine.compress(frame, [], ["y", "m"])
    assert_gram(engine.engine.gram(one_pattern, ["y", "m"]), data[["y", "m"]])
    scores = Scores(("_intercept",), {"y": 1.0, "m": -1.0}, {"y": 1e8})
    assert_meat(engine.engine.meat(one_pattern, scores)[0], expected_meat(data, scores))


def test_compress_digits_and_by_identity(engine):
    if "compress" not in engine.engine.capabilities:
        pytest.skip("no compression")
    # x has distinct raw values 1.01, 1.02, 2.01, 2.02 that round to 1.0, 2.0 at digits=1
    data = pd.DataFrame({
        "x": [1.01, 1.02, 2.01, 2.02],
        "y": [10.0, 20.0, 30.0, 40.0],
        "g": [1, 1, 2, 2],
    })
    frame = prepare(engine, data, terms("x", "y", "g"), singletons="keep", keys=["x", "g"])
    # x in keys ONLY with digits=1: 2 patterns (1.0 and 2.0), x's value becomes rounded
    s_key = engine.engine.compress(frame, ["x"], ["y"], by=["g"], digits=1)
    assert_gram(engine.engine.gram(s_key, ["x", "y"]), np.column_stack([[1.0, 1.0, 2.0, 2.0], data.y]))
    with pytest.raises(ValueError):
        engine.engine.group_sum(s_key, ["x"], ["y"])  # x is not in by

    # x in BOTH keys and by with digits=1: grouped by (round(x, 1), identity(x)) -> 4 rows,
    # gram uses rounded x, group_sum/meat use unrounded identity of x (4 groups)
    s_both = engine.engine.compress(frame, ["x"], ["y"], by=["x"], digits=1)
    assert_gram(engine.engine.gram(s_both, ["x", "y"]), np.column_stack([[1.0, 1.0, 2.0, 2.0], data.y]))
    assert engine.engine.count_groups(s_both, ["x"]) == 4
    gs = engine.engine.group_sum(s_both, ["x"], ["y"])
    np.testing.assert_allclose(table_dict(gs), [[1, 10.0], [1, 20.0], [1, 30.0], [1, 40.0]])
    rounded_data = data.assign(x_r=[1.0, 1.0, 2.0, 2.0], x_id=data.x)
    sc = Scores(("x",), {"y": 1.0})
    m = engine.engine.meat(s_both, sc, by=(("x",),))[0]
    exp = pd.DataFrame({"s": rounded_data.x_r * rounded_data.y, "id": rounded_data.x_id}).groupby("id").sum()["s"].to_numpy()
    assert m.n_groups == 4 and m.matrix[0, 0] == pytest.approx(float(np.sum(exp ** 2)), rel=1e-12)


def test_compress_one_row_per_pattern(engine):
    if "compress" not in engine.engine.capabilities:
        pytest.skip("no compression")
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "x2", "y", "g"), singletons="keep", keys=["x1", "x2", "g"])
    small = engine.engine.compress(frame, ["x1", "x2"], ["y"], by=["x1", "x2"])
    # one `by` group per pattern: the number of groups is the number of patterns
    assert engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), by=(("x1", "x2"),))[0].n_groups == 12
    for wrong in (
        lambda: engine.engine.compress(small, ["x1"], ["y"]),
        lambda: engine.engine.subtract(small, ["y"], []),
        lambda: engine.engine.group_sum(small, ["y"], []),
        lambda: engine.engine.group_sum(small, ["g"], []),
        lambda: engine.engine.count_groups(small, ["g"]),
        lambda: engine.engine.gram(small, ["g"]),
        lambda: engine.engine.meat(small, Scores(("y",), {"y": 1.0})),
        lambda: engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), by=(("y",),)),
        lambda: engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), by=(("g",),)),
        lambda: engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), Scores(("y",), {"y": 1.0})),
    ):
        with pytest.raises(ValueError):
            wrong()


def test_unknown_and_non_numeric_columns(engine):
    frame = prepare(engine, sample_data(20), terms("y", "h"), singletons="keep", keys=["h"])
    for wrong in (
        lambda: engine.engine.gram(frame, ["nope"]),
        lambda: engine.engine.gram(frame, ["h"]),
        lambda: engine.engine.group_sum(frame, ["nope"], []),
        lambda: engine.engine.meat(frame, Scores(("h",), {"y": 1.0})),
        lambda: engine.engine.meat(frame, Scores(("y",), {"y": 1.0}), by=(("y", "h", "y"),)),
    ):
        with pytest.raises(ValueError):
            wrong()


@pytest.mark.parametrize("data", [
    {"x": [], "y": [], "g": []},
    {"x": [np.nan, 1.0], "y": [1.0, np.nan], "g": [1, 2]},  # nothing survives
    {"x": [1.0, 2.0], "y": [1.0, 2.0], "g": [1, 2]},  # only singletons
    {"x": [2.0], "y": [3.0], "g": [1]},  # one row
    {"x": [2.0, 4.0, 9.0], "y": [3.0, 1.0, 1.0], "g": [1, 1, 1]},  # one level
])
def test_empty_one_row_one_level(engine, data):
    data = pd.DataFrame(data, dtype=float)
    kept = data.dropna()
    mode, effects = ("keep", ()) if len(kept) == 1 else ("iterative", ["g"])
    if effects:
        kept = surviving(kept, effects, mode)
    frame = prepare(engine, data, terms("x", "y", "g"), singletons=mode, effects=effects, keys=["x", "g"])
    assert frame.n_obs == len(kept)
    assert engine.engine.count_groups(frame, ()) == (1 if len(kept) else 0)
    assert engine.engine.count_groups(frame, ["g"]) == kept.g.nunique()
    scores = Scores(("x",), {"y": 1.0})
    frames = [frame]
    if "compress" in engine.engine.capabilities:
        frames += [
            engine.engine.compress(frame, ["x"], ["y"], by=["g"]),
            engine.engine.compress(frame, [], ["x", "y"]),
        ]
    for i, f in enumerate(frames):
        gram = engine.engine.gram(f, ["x", "y"])
        if len(kept):
            assert_gram(gram, kept[["x", "y"]])
        else:
            assert gram.n == 0 and np.isnan(gram.means).all() and not gram.cross.any()
        total = engine.engine.group_sum(f, (), ["y"])
        assert total.n.tolist() == [len(kept)] and total.values[0, 0] == kept.y.sum()
        if i == 2:
            continue  # x is not a key there
        assert_meat(engine.engine.meat(f, scores)[0], (expected_meat(kept, scores)[0], len(kept)))
        groups = kept.g.nunique()
        assert_meat(engine.engine.meat(f, scores, by=(("g",),))[0],
                    (expected_meat(kept, scores, by=("g",))[0], groups))
        assert engine.engine.count_groups(f, ["g"]) == groups
        assert len(engine.engine.group_sum(f, ["g"], ["y"]).n) == groups
    means = engine.engine.group_sum(frame, ["g"], ["y"])
    assert engine.engine.subtract(frame, ["y"], [means]).n_obs == len(kept)


def test_inputs_are_unchanged_and_drop_is_idempotent(engine):
    data = sample_data()
    original = data.copy()
    relation = engine.load(data)
    names = ["x1", "x2", "y", "m", "g", "h"]
    frame = engine.engine.prepare(relation, terms(*names), SampleSpec(), ["g"])
    table = engine.engine.group_sum(frame, ["g"], ["y", "x1"])
    values = table.values.copy()
    child = engine.engine.subtract(frame, ["y", "x1"], [table])
    if "compress" in engine.engine.capabilities:
        engine.engine.compress(frame, ["x1"], ["y"], by=["g"])
    engine.engine.meat(frame, *meat_cases(data)["hc2"])
    pd.testing.assert_frame_equal(data, original)
    np.testing.assert_array_equal(table.values, values)
    assert frame.cols == tuple(names) and frame.n_obs == len(data)
    assert_gram(engine.engine.gram(frame, ["y", "x1"]), data[["y", "x1"]])
    again = engine.engine.prepare(relation, terms(*names), SampleSpec())
    assert_gram(engine.engine.gram(again, ["y", "x1"]), data[["y", "x1"]])
    engine.engine.drop(frame)
    engine.engine.drop(frame)
    assert engine.engine.gram(child, ["y"]).n == len(data)  # a derived frame outlives its parent


# -- sufficiency: the contract reproduces duckreg() ---------------------------------

def absorb_via_contract(engine, frame, effects, cols):
    """Exact one- or two-way absorption through group_sum and subtract."""
    def demean(f, key):
        table = engine.group_sum(f, [key], cols)
        means = LevelTable(table.keys, table.levels, table.n, table.values / table.n[:, None])
        return engine.subtract(f, cols, [means]), len(table.n)

    if len(effects) == 1:
        frame, levels = demean(frame, effects[0])
        return frame, [levels]
    a, b = effects
    ta, tb, ab = (engine.group_sum(frame, keys, cols if len(keys) == 1 else []) for keys in ([a], [b], [a, b]))
    N = np.zeros((len(ta.n), len(tb.n)))
    N[pd.Index(ta.levels[0]).get_indexer(ab.levels[0]), pd.Index(tb.levels[0]).get_indexer(ab.levels[1])] = ab.n
    A = np.diag(tb.n.astype(float)) - N.T @ (N / ta.n[:, None])
    g = np.linalg.pinv(A, rcond=1e-10) @ (tb.values - N.T @ (ta.values / ta.n[:, None]))
    frame = engine.subtract(frame, cols, [LevelTable(tb.keys, tb.levels, tb.n, g)])
    return demean(frame, a)[0], [len(ta.n), len(tb.n)]


def fit(engine, data, spec, use_absorb=False):
    """OLS is 2SLS with the regressors as their own instruments. Returns coefficients and SEs by name."""
    E, names = engine.engine, lambda ts: [t.name for t in ts]
    y, exog, endog, inst = (names(ts) for ts in (spec.outcomes, spec.exogenous, spec.endogenous, spec.instruments))
    fe, clusters = names(spec.effects), names(spec.clusters)
    all_terms = [*spec.outcomes, *spec.exogenous, *spec.endogenous, *spec.instruments, *spec.effects, *spec.clusters]
    all_terms += [parent for _, parent in spec.nested]
    all_keys = tuple(dict.fromkeys([*fe, *clusters]))
    frame = E.prepare(engine.load(data), all_terms, spec.sample, fe, all_keys)
    cols = [*y, *endog, *exog, *inst]
    if fe and use_absorb:
        absorbed = E.absorb(frame, fe, cols)
        frame = absorbed.frame
        levels_map = absorbed.levels
        nested_fes = set(absorbed.redundant)
        for name in fe:
            if name not in nested_fes and any(
                E.count_groups(frame, [name, c]) == levels_map[name] for c in clusters
            ):
                nested_fes.add(name)
    elif fe:
        frame, levels = absorb_via_contract(E, frame, fe, cols)
        levels_map = dict(zip(fe, levels))
        nested_fes = {name for name in fe if name in clusters}
    else:
        levels_map, nested_fes = {}, set()
    constant = [] if fe else ["_intercept"]
    X, W = constant + endog + exog, constant + inst + exog
    gram = E.gram(frame, cols)
    mean = np.r_[gram.means, 1.0]
    cross = np.pad(gram.cross, (0, 1))
    M = pd.DataFrame(cross + gram.n * np.outer(mean, mean), [*cols, "_intercept"], [*cols, "_intercept"])
    P = np.linalg.solve(M.loc[W, W], M.loc[W, X])
    bread = np.linalg.inv(M.loc[X, W].to_numpy() @ P)
    beta = bread @ (P.T @ M.loc[W, y[0]].to_numpy())
    resid = {y[0]: 1.0, **dict(zip(X, -beta))}

    context = VcovContext(
        N=gram.n, k=len(X), k_fe=sum(levels_map.values()), n_fe=len(fe),
        k_fe_nested=sum(levels_map[name] for name in nested_fes),
        n_fe_fully_nested=len(nested_fes),
    )
    ssc = SSCConfig.for_formula(has_fixef=bool(fe), is_clustered=bool(clusters))

    def meat(by=((),), **kwargs):
        result = E.meat(frame, Scores(tuple(W), resid, **kwargs), by=by)
        return [(P.T @ m.matrix @ P, m.n_groups) for m in result]

    if spec.vcov == "iid":
        rss = E.meat(frame, Scores(("_intercept",), resid))[0].matrix[0, 0]
        V = compute_iid_vcov(bread, rss, context, ssc)[0]
    elif spec.vcov.startswith("HC"):
        power = {"HC1": 0.0, "HC2": 0.5, "HC3": 1.0}[spec.vcov]
        leverage = {"leverage": np.linalg.inv(M.loc[X, X]), "power": power} if power else {}
        V = compute_hetero_vcov(bread, meat(**leverage)[0][0], gram.n, vcov_type_detail=spec.vcov, ssc_config=ssc,
                                k_fe=context.k_fe, n_fe=context.n_fe, k_fe_nested=context.k_fe_nested,
                                n_fe_fully_nested=context.n_fe_fully_nested)[0]
    elif len(clusters) == 1:
        matrix, G = meat(by=((clusters[0],),))[0]
        V = compute_cluster_vcov(bread, matrix, context, G, ssc)[0]
    else:
        parts = meat(by=((clusters[0],), (clusters[1],), tuple(clusters)))
        V = compute_twoway_cluster_vcov(bread, context, *(x for part in parts for x in part), ssc_config=ssc)[0]
    return pd.DataFrame({"b": beta, "se": np.sqrt(np.diag(V))}, ["Intercept" if x == "_intercept" else x for x in X])


def regression_data():
    rng = np.random.default_rng(7)
    n = 600
    f1, f2 = rng.integers(0, 25, n), rng.integers(0, 8, n)
    g, h = rng.integers(0, 30, n), rng.integers(0, 15, n)
    z1, z2, u = rng.normal(size=(3, n))
    x1, x2, x3 = rng.lognormal(size=n), rng.normal(size=n), rng.normal(size=n)
    d = 0.8 * z1 - 0.5 * z2 + u + rng.normal(size=n)
    y = 1 + np.log(x1) + 0.5 * x2 + 0.3 * x2 * x3 + 0.7 * d + f1 / 10 - f2 / 5 + rng.normal(size=30)[g] + u
    df = pd.DataFrame(dict(y=y, x1=x1, x2=x2, x3=x3, d=d, z1=z1, z2=z2, f1=f1, f2=f2, g=g, h=h))
    df.loc[::41, "x2"] = np.nan
    df.loc[::53, "y"] = np.nan
    df.loc[5, "x1"] = np.nan  # not -1: duckreg() itself raises on log of a negative with DuckDB 1.1
    df.loc[[1, 2], "f1"] = [1000, 1001]  # singletons
    df.loc[3, "f2"] = 1000
    return df


OLS = "y ~ log(x1) + x2 + x2:x3"
IV = "y ~ log(x1) + x2 | {} | (d ~ z1 + z2)"
CASES = [
    *((OLS, v, []) for v in ("iid", "HC1", "HC2", "HC3")),
    (OLS, "CRV1", ["g"]), (OLS, "CRV1", ["g", "h"]),
    *((f"{OLS} | {fe}", v, c) for fe in ("f1", "f1 + f2")
      for v, c in (("HC1", []), ("CRV1", ["g"]), ("CRV1", ["f1"]))),
    (f"{OLS} | f1 + f2", "CRV1", ["g", "h"]),
    *((IV.format(fe), v, c) for fe in ("0", "f1", "f1 + f2") for v, c in (("HC1", []), ("CRV1", ["g"]))),
]


@pytest.mark.parametrize("formula, vcov, clusters", CASES)
def test_reproduces_duckreg(engine, formula, vcov, clusters):
    data = regression_data()
    spec = from_formula(FormulaParser().parse(formula), vcov=vcov, clusters=clusters)
    got = fit(engine, data, spec)
    reference = duckreg(formula, data=data, se_method={"CRV1": " + ".join(clusters)} if clusters else vcov).results
    assert sorted(got.index) == sorted(reference.coef_names)
    got = got.loc[reference.coef_names]
    np.testing.assert_allclose(got.b, np.ravel(reference.coefficients), rtol=1e-8)
    np.testing.assert_allclose(got.se, np.sqrt(np.diag(reference.vcov)), rtol=1e-8)


def _staggered_panel(seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    # Diagonal band of unit x period creates slow MAP convergence, hitting direct solve
    for u in range(40):
        for t in range(u % 10, u % 10 + 4):
            for _ in range(2):
                x1 = rng.normal() + 0.3 * u - 0.2 * t
                x2 = rng.normal()
                rows.append((u, t % 15, u % 5, x1, x2, 1.5 * x1 - 0.8 * x2 + 0.4 * u - 0.3 * (t % 15) + rng.normal(), u % 8))
    return pd.DataFrame(rows, columns=["u", "t", "s", "x1", "x2", "y", "g"])


def _mobility_graph(seed=13):
    rng = np.random.default_rng(seed)
    rows = []
    # Bipartite worker-firm graph + year effect that fails 8-sweep probe, hitting PCG
    for w in range(120):
        firms = [w % 30, (w + 1) % 30, (w + 3) % 30]
        for idx, yr in enumerate(range(4)):
            f = firms[idx % len(firms)]
            x1 = rng.normal() + 0.1 * w - 0.2 * f
            x2 = rng.normal()
            rows.append((w, f, yr, 0.7 * x1 + 1.2 * x2 + 0.1 * w - 0.15 * f + 0.3 * yr + rng.normal(), x1, x2, w % 15))
    return pd.DataFrame(rows, columns=["w", "f", "yr", "y", "x1", "x2", "g"])


def test_reproduces_duckreg_with_absorb(engine):
    if "absorb" not in engine.engine.capabilities:
        pytest.skip("no absorption of its own")
    reg_df = regression_data()
    reg_df["state"] = reg_df["f1"] // 5
    staggered = _staggered_panel()
    mobility = _mobility_graph()

    cases = [
        (reg_df, f"{OLS} | f1", "HC1", []),
        (reg_df, f"{OLS} | f1 + f2", "CRV1", ["g"]),
        (reg_df, f"{OLS} | f1 + f2 + g", "CRV1", ["h"]),
        (reg_df, f"{OLS} | f1 %in% state + f2", "CRV1", ["g"]),
        (reg_df, f"{OLS} | f1 + state + f2", "HC1", []),
        (reg_df, IV.format("f1 + f2"), "CRV1", ["g"]),
        (staggered, "y ~ x1 + x2 | u + t", "CRV1", ["g"]),
        (mobility, "y ~ x1 + x2 | w + f + yr", "CRV1", ["g"]),
    ]
    for data, formula, vcov, clusters in cases:
        spec = from_formula(FormulaParser().parse(formula), vcov=vcov, clusters=clusters)
        got = fit(engine, data, spec, use_absorb=True)
        reference = duckreg(formula, data=data, se_method={"CRV1": " + ".join(clusters)} if clusters else vcov).results
        assert sorted(got.index) == sorted(reference.coef_names)
        got = got.loc[reference.coef_names]
        np.testing.assert_allclose(got.b, np.ravel(reference.coefficients), rtol=1e-8)
        np.testing.assert_allclose(got.se, np.sqrt(np.diag(reference.vcov)), rtol=1e-8)


def test_absorb_metadata_methods_and_error_takeover(engine, monkeypatch):
    if "absorb" not in engine.engine.capabilities:
        pytest.skip("no absorption of its own")
    staggered = _staggered_panel()
    frame = prepare(engine, staggered, terms("y", "x1", "x2", "u", "t", "s", "g"),
                    effects=["u", "t", "s"], keys=["x1", "g"])
    ss_x1 = float(((staggered["x1"] - staggered["x1"].mean()) ** 2).sum())
    # Staggered panel hits direct two-way solve when u and t are absorbed
    res_direct = engine.engine.absorb(frame, ["u", "t"], ["y", "x1", "x2"])
    assert res_direct.method == "direct"
    assert res_direct.converged is True
    assert res_direct.levels == {"u": 40, "t": 13}
    assert res_direct.redundant == frozenset()
    assert res_direct.ss_before["x1"] == pytest.approx(ss_x1, rel=1e-10)
    # Numeric key x1 in cols: demeaned for gram, original identity kept for by
    assert engine.engine.count_groups(res_direct.frame, ["x1"]) == staggered["x1"].nunique()
    engine.engine.drop(res_direct.frame)

    # 3 effects with s spanned by u (s = u % 5): s is reported redundant
    f2 = prepare(engine, staggered, terms("y", "x1", "u", "t", "s"), effects=["u", "t", "s"])
    res_nested = engine.engine.absorb(f2, ["u", "t", "s"], ["y", "x1"])
    assert res_nested.converged is True
    assert res_nested.levels == {"u": 40, "t": 13, "s": 5}
    assert "s" in res_nested.redundant
    engine.engine.drop(res_nested.frame)

    # Mobility graph with 3 effects; without the exact solve it needs PCG, which max_iterations caps
    monkeypatch.setattr("duckreg.core.transformers.numpy_demean.MAX_DENSE_LEVELS", 0)
    monkeypatch.setattr("duckreg.core.transformers.iterative_demean.MAX_DENSE_LEVELS", 0)
    mobility = _mobility_graph()
    f3 = prepare(engine, mobility, terms("y", "x1", "w", "f", "yr"), effects=["w", "f", "yr"])
    res_pcg = engine.engine.absorb(f3, ["w", "f", "yr"], ["y", "x1"])
    assert res_pcg.method == "pcg-memory"
    assert res_pcg.levels == {"w": 120, "f": 30, "yr": 4}
    engine.engine.drop(res_pcg.frame)

    # On error, input frame is dropped too
    f_err = prepare(engine, mobility, terms("y", "x1", "w", "f", "yr"), effects=["w", "f", "yr"])
    with pytest.raises(Exception):
        engine.engine.absorb(f_err, ["w", "f", "yr"], ["y", "x1"], max_iterations=1)
    if isinstance(engine.engine, DuckDBEngine):
        assert engine.conn.execute(
            "SELECT table_name FROM duckdb_tables() WHERE table_name LIKE '_duckreg_%'"
        ).fetchall() == []
    else:
        assert f_err.x == {}



# -- specific engines ---------------------------------------------------------------

def test_duckdb_leaves_nothing_behind_and_never_touches_user_tables():
    built = _duckdb()
    conn, E = built.conn, built.engine
    catalog = ("SELECT table_name FROM duckdb_tables() UNION ALL "
               "SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY 1")
    data = sample_data(50)
    relation = built.load(data)
    conn.execute(f"CREATE VIEW user_view AS SELECT * FROM {relation}")
    before = conn.execute(catalog).fetchall()

    # Without effects (or singletons="keep"): TEMP VIEW only, no tables written
    tables_before = conn.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall()
    lazy_frame = E.prepare("user_view", terms("x1", "y", "g"), SampleSpec(), keys=["g"])
    assert conn.execute("SELECT table_name FROM duckdb_tables() ORDER BY 1").fetchall() == tables_before
    E.drop(lazy_frame)
    assert conn.execute(catalog).fetchall() == before

    frame = E.prepare("user_view", terms("x1", "y", "g"), SampleSpec(), ["g"])
    created = conn.execute(catalog).fetchall()
    assert len(created) == len(before) + 1
    assert all(name.startswith("_duckreg_") for (name,) in set(created) - set(before))
    table = E.group_sum(frame, ["g"], ["y"])
    partial = LevelTable(table.keys, (table.levels[0][1:],), table.n[1:], table.values[1:])
    for wrong in (
        lambda: E.subtract(frame, ["y"], [table, partial]),
        lambda: E.prepare(relation, terms("y"), SampleSpec(), ["nope"]),  # fails after validation
        lambda: E.prepare(relation, terms(t=("sql", "no_such_function(y)")), SampleSpec()),
    ):
        with pytest.raises(Exception):
            wrong()
        assert conn.execute(catalog).fetchall() == created
    child = E.subtract(frame, ["y"], [table])
    small = E.compress(frame, ["x1"], ["y"], by=["g"])
    for f in (frame, child, small):
        E.drop(f)
    assert conn.execute(catalog).fetchall() == before
    pd.testing.assert_frame_equal(conn.execute(f"SELECT * FROM {relation}").df(), data, check_dtype=False)
    conn.close()


def test_duckdb_pooled_fit_scan_budget_and_no_table(tmp_path):
    class _CountingConn:
        def __init__(self, inner):
            self._inner = inner
            self.data_queries = []

        def execute(self, sql, *args, **kwargs):
            upper = sql.strip().upper()
            if not upper.startswith(("DESCRIBE ", "CREATE TEMP VIEW ", "DROP ")):
                self.data_queries.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    raw_conn = duckdb.connect()
    data = sample_data(100)
    path = tmp_path / "src.parquet"
    raw_conn.register("src_df", data)
    raw_conn.execute(f"COPY src_df TO '{path}' (FORMAT PARQUET)")
    raw_conn.unregister("src_df")

    for mode, by in (("HC1", ((),)), ("twoway", (("g",), ("h",), ("g", "h")))):
        proxy = _CountingConn(raw_conn)
        E = DuckDBEngine(proxy)
        assert raw_conn.execute("SELECT table_name FROM duckdb_tables()").fetchall() == []
        frame = E.prepare(f"read_parquet('{path}')", terms("x1", "x2", "y", "g", "h"), SampleSpec(), keys=["g", "h"])
        assert raw_conn.execute("SELECT table_name FROM duckdb_tables()").fetchall() == []
        g = E.gram(frame, ["x1", "x2", "y"])
        assert frame.n_obs == len(data) and g.n == len(data)
        sc = Scores(("_intercept", "x1", "x2"), {"y": 1.0, "x1": -0.5})
        res = E.meat(frame, sc, by=by)
        assert len(res) == len(by)
        assert len(proxy.data_queries) <= 2, f"{mode} ran {len(proxy.data_queries)} data queries: {proxy.data_queries}"
        E.drop(frame)
        assert raw_conn.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall() == []
    raw_conn.close()


def test_duckdb_reads_nan_in_a_parquet_view_as_missing(tmp_path):
    built = _duckdb()
    path = tmp_path / "nan.parquet"
    built.conn.execute(f"COPY (SELECT * FROM (VALUES (1.0::DOUBLE), ('nan'::DOUBLE), (NULL)) t(x)) TO '{path}'")
    built.conn.execute(f"CREATE VIEW v AS SELECT * FROM read_parquet('{path}')")
    where = (">", col("x"), ("num", 0))  # DuckDB itself ranks NaN above every number
    frame = built.engine.prepare("v", terms(one=("num", 1)), SampleSpec(where, "keep"))
    assert frame.n_obs == 1
    built.close()


def test_duckdb_fetch_to_numpy():
    built = _duckdb()
    data = pd.DataFrame({
        "a": [2**53, 2**53 + 1, 2**53, 2**53 + 2, 2**53 + 1],
        "b": ["u", "v", "u", "w", "v"],
        "d": [datetime.date(2020, 1, i) for i in (1, 2, 1, 3, 2)],
        "y": [1.0, 2.0, 4.0, 8.0, 16.0],
    })
    rel = built.load(data)
    d_frame = built.engine.prepare(
        rel,
        terms("a", "b", "d", "y", ab=("cell", col("a"), col("b"))),
        SampleSpec(singletons="keep"),
        effects=["ab"],
        keys=["a", "b", "d"],
    )
    fetched_rel, plain_terms = built.engine.fetch(d_frame)
    assert fetched_rel["a"].dtype == np.int64
    assert 2**53 + 1 in fetched_rel["a"]
    assert fetched_rel["b"].dtype == object
    assert np.issubdtype(fetched_rel["d"].dtype, np.datetime64)

    arr = ArrayEngine()
    a_frame = arr.prepare(fetched_rel, plain_terms, SampleSpec(), effects=["ab"], keys=["a", "b", "d"])
    assert a_frame.n_obs == 4  # singletons dropped in ArrayEngine
    assert_gram(arr.gram(a_frame, ["y"]), [[1.0], [2.0], [4.0], [16.0]])
    np.testing.assert_array_equal(
        table_dict(arr.group_sum(a_frame, ["ab"], ["y"])),
        [[2, 5.0], [2, 18.0]],
    )
    np.testing.assert_array_equal(
        table_dict(arr.group_sum(a_frame, ["a"], ["y"])),
        [[2, 5.0], [2, 18.0]],
    )
    built.engine.drop(d_frame)
    built.close()


def test_patterns_compressed_uncompressed_and_empty(engine):
    data = pd.DataFrame({
        "x": [1.01, 1.02, 2.01, 2.02],
        "y": [10.0, 20.0, 30.0, 40.0],
        "h": ["u", "u", "v", "v"],
    })
    frame = prepare(engine, data, terms("x", "y", "h"), singletons="keep", keys=["x", "h"])
    raw_p = engine.engine.patterns(frame)
    assert frame.n_patterns == 4
    assert raw_p["n"].tolist() == [1, 1, 1, 1]
    np.testing.assert_allclose(raw_p["values"]["x"], data["x"])
    np.testing.assert_allclose(raw_p["values"]["y"], data["y"])
    assert raw_p["by"]["h"].tolist() == ["u", "u", "v", "v"]
    np.testing.assert_allclose(raw_p["within"]["y"], np.zeros(4))

    if "compress" in engine.engine.capabilities:
        small = engine.engine.compress(frame, ["x"], ["y"], by=["x", "h"], digits=1)
        assert small.n_patterns == 4
        comp_p = engine.engine.patterns(small)
        s_order = np.argsort(comp_p["by"]["x"])
        assert comp_p["n"][s_order].tolist() == [1, 1, 1, 1]
        np.testing.assert_allclose(comp_p["values"]["x"][s_order], [1.0, 1.0, 2.0, 2.0])
        np.testing.assert_allclose(comp_p["by"]["x"][s_order], data["x"])
        assert comp_p["by"]["h"][s_order].tolist() == ["u", "u", "v", "v"]

        agg = engine.engine.compress(frame, ["x"], ["y"], by=["h"], digits=1)
        assert agg.n_patterns == 2
        agg_p = engine.engine.patterns(agg)
        order = np.argsort(agg_p["values"]["x"])
        assert agg_p["n"][order].tolist() == [2, 2]
        np.testing.assert_allclose(agg_p["values"]["x"][order], [1.0, 2.0])
        np.testing.assert_allclose(agg_p["values"]["y"][order], [15.0, 35.0])
        assert agg_p["by"]["h"][order].tolist() == ["u", "v"]
        np.testing.assert_allclose(agg_p["within"]["y"][order], [50.0, 50.0])

    empty = prepare(engine, {"x": [], "y": [], "h": []}, terms("x", "y", "h"), singletons="keep", keys=["h"])
    ep = engine.engine.patterns(empty)
    assert empty.n_patterns == 0 and len(ep["n"]) == 0
    assert len(ep["values"]["y"]) == 0 and len(ep["by"]["h"]) == 0 and len(ep["within"]["y"]) == 0


def test_array_engine_reads_a_dict_of_arrays():
    E = ArrayEngine()
    frame = E.prepare({"x": np.array([1.0, 2.0, np.nan])}, terms("x"), SampleSpec())
    assert_gram(E.gram(frame, ["x"]), [[1.0], [2.0]])


def test_duckdb_fetch_unpacks_struct_without_cells_metadata():
    built = _duckdb()
    data = pd.DataFrame({"a": [1, 2, 1, 2], "b": ["u", "v", "u", "v"], "y": [1.0, 2.0, 4.0, 8.0]})
    rel = built.load(data)
    d1 = built.engine.prepare(rel, terms("a", "b", "y", ab=("cell", col("a"), col("b"))), SampleSpec(singletons="keep"), effects=["ab"])
    built.conn.execute(f"CREATE TEMP TABLE _plain_src AS SELECT {d1.k('ab')} AS ab, {d1.v('y')} AS y FROM {d1.table}")
    built.engine.drop(d1)
    d2 = built.engine.prepare("_plain_src", terms("ab", "y"), SampleSpec(singletons="keep"), effects=["ab"])
    fetched, plain_terms = built.engine.fetch(d2)
    built.engine.drop(d2)
    arr = ArrayEngine()
    a2 = arr.prepare(fetched, plain_terms, SampleSpec(), effects=["ab"])
    assert arr.count_groups(a2, ["ab"]) == 2
    built.close()
