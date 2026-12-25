"""Every engine must pass these. Expected values come from the definitions, not from another engine."""

import datetime
import math
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.engines.array import ArrayEngine
from duckreg.core.engines.contract import LevelTable, Scores
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.core.spec import SampleSpec, Term, from_formula
from duckreg.core.vcov import (SSCConfig, VcovContext, compute_cluster_vcov, compute_hetero_vcov,
                               compute_iid_vcov, compute_twoway_cluster_vcov)
from duckreg.utils.formula_parser import FormulaParser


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


# one entry per engine: how to build it and how to hand it a DataFrame
ENGINES = {"array": _array, "duckdb": _duckdb}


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


def prepare(engine, data, term_list, where=None, singletons="iterative", effects=()):
    relation = engine.load(pd.DataFrame(data))
    return engine.engine.prepare(relation, term_list, SampleSpec(where, singletons), effects)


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
        "hc1": (first, None, ()),
        "hc2": (Scores(**eq1, leverage=B, power=0.5), None, ()),
        "hc3": (Scores(**eq1, leverage=B, power=1.0), None, ()),
        "two_equations": (first, second, ()),
        "cluster": (first, None, ("g",)),
        "two_way": (first, None, ("g", "h")),
        "two_equations_cluster": (first, second, ("h",)),
        "rss": (Scores(("_intercept",), eq1["resid"], centers), None, ()),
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
        for effect in effects:
            keep = keep[keep.groupby(effect)[effect].transform("size") >= 2]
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
    assert engine.engine.group_sum(frame, (), ["id"]).values[0, 0] == expected.id.sum()


def test_prepare_rejects_bad_term_names(engine):
    for bad in ([Term("x", col("x")), Term("x", col("y"))], [Term("_intercept", col("x"))]):
        with pytest.raises(ValueError):
            prepare(engine, {"x": [1.0], "y": [2.0]}, bad)
    assert prepare(engine, {"x": [1.0]}, terms("x") * 2).cols == ("x",)


def test_sql_needs_the_capability(engine):
    build = lambda: prepare(engine, {"x": [1.0, 2.0, 3.0, np.nan]}, terms("x", t=("sql", "x * 2")),
                            where=("sql", "x % 2 = 1"), singletons="keep")
    if "sql" in engine.engine.capabilities:
        assert_gram(engine.engine.gram(build(), ["x", "t"]), [[1, 2], [3, 6]])
    else:
        with pytest.raises(NotImplementedError, match="x % 2 = 1"):
            build()
    assert engine.engine.capabilities <= {"compress", "sql"}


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
    table = engine.engine.group_sum(frame, ["key"], ["v"])
    np.testing.assert_array_equal(table_dict(table), [[2, 18], [3, 37]])
    means = LevelTable(table.keys, table.levels, table.n, table.values / table.n[:, None])
    within = engine.engine.subtract(frame, ["v"], [means])
    expected = [1 - 37 / 3, 2 - 9, 4 - 37 / 3, 16 - 9, 32 - 37 / 3]
    assert_gram(engine.engine.gram(within, ["v"]), np.array(expected)[:, None])
    meat = engine.engine.meat(within, Scores(("_intercept",), {"v": 1.0}), by=("key",))
    assert meat.n_groups == 2 and meat.matrix[0, 0] == pytest.approx(0, abs=1e-20)


def test_cell_combines_both_parts(engine):
    data = {"a": [1, 1, 1, 2, 2], "b": ["u", "u", "v", "u", "u"], "v": V[:5]}
    frame = prepare(engine, data, terms("v", c=("cell", col("a"), col("b"))), singletons="keep")
    np.testing.assert_array_equal(table_dict(engine.engine.group_sum(frame, ["c"], ["v"])),
                                  [[1, 4], [2, 3], [2, 24]])


def test_one_column_as_regressor_and_cluster(engine):
    data = sample_data(60)
    frame = prepare(engine, data, terms("x1", "x2", "y"), singletons="keep")
    scores = Scores(("x1",), {"y": 1.0})
    assert_meat(engine.engine.meat(frame, scores, by=("x1",)), expected_meat(data, scores, by=("x1",)))
    # subtract changes the value but never which group a row belongs to
    shifted = engine.engine.subtract(frame, ["x1"], [engine.engine.group_sum(frame, ["x2"], ["x1"])])
    changed = data.assign(x1=data.x1 - data.groupby("x2").x1.transform("sum"), group=data.x1)
    assert_meat(engine.engine.meat(shifted, scores, by=("x1",)), expected_meat(changed, scores, by=("group",)))
    np.testing.assert_allclose(table_dict(engine.engine.group_sum(shifted, ["x1"], ["y"])),
                               expected_sums(data, ["x1"], ["y"]), rtol=1e-12)
    # compress after subtract: identity and value are both constant within a pattern
    small = engine.engine.compress(shifted, ["x1"], ["y"])
    assert_meat(engine.engine.meat(small, scores, by=("x1",)), expected_meat(changed, scores, by=("group",)))
    assert_gram(engine.engine.gram(small, ["x1", "y"]), changed[["x1", "y"]])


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


# -- gram, group_sum, subtract, meat -----------------------------------------------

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
        assert_meat(engine.engine.meat(f, scores), expected_meat(data, scores))


def test_group_sum(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "x2", "y", "g", "h"), singletons="keep")
    for keys in ((), ("g",), ("g", "h"), ("h", "x1", "g")):
        table = engine.engine.group_sum(frame, keys, ["y", "x1"])
        assert table.keys == keys and len(table.levels) == len(keys)
        assert table.values.shape == (len(table.n), 2)
        np.testing.assert_allclose(table_dict(table), expected_sums(data, keys, ["y", "x1"]), rtol=1e-12)
    only_counts = engine.engine.group_sum(frame, ["g"], [])
    assert only_counts.values.shape == (12, 0) and only_counts.n.sum() == len(data)


def test_level_identifiers_match_between_calls(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "y", "g", "h"), singletons="keep")
    calls = [engine.engine.group_sum(frame, ["h"], ["y"]), engine.engine.group_sum(frame, ["g", "h"], [])]
    changed = engine.engine.subtract(frame, ["y"], [calls[0]])
    calls.append(engine.engine.group_sum(changed, ["h"], []))
    if "compress" in engine.engine.capabilities:
        calls.append(engine.engine.group_sum(engine.engine.compress(frame, ["h", "x1"], ["y"]), ["h"], []))
    first = dict(zip(calls[0].levels[0], calls[0].n))
    for table in calls[2:]:
        assert dict(zip(table.levels[0], table.n)) == first
    pairs = pd.Series(calls[1].n, index=calls[1].levels[1]).groupby(level=0).sum()
    assert pairs.to_dict() == first


def test_subtract_several_tables(engine):
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "y", "m", "g", "h"), singletons="keep")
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
    frame = prepare(engine, sample_data(40), terms("y", "g", "h"), singletons="keep")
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
    frame = prepare(engine, data, terms("x1", "x2", "y", "m", "g", "h"), singletons="keep")
    if compressed:
        if "compress" not in engine.engine.capabilities:
            pytest.skip("no compression")
        frame = engine.engine.compress(frame, ["x1", "x2", "g", "h"], ["y", "m"])
    assert_meat(engine.engine.meat(frame, left, right, by), expected_meat(data, left, right, by))


def test_leverage_is_floored(engine):
    data = {"x": [1.0, 2.0], "y": [1.0, 1.0]}
    frame = prepare(engine, data, terms("x", "y"), singletons="keep")
    meat = engine.engine.meat(frame, Scores(("x",), {"y": 1.0}, leverage=np.array([[1.0]]), power=1.0))
    assert meat.matrix[0, 0] == pytest.approx((1 + 4) * 1e20)


@pytest.mark.parametrize("keys", [["x1", "x2", "g", "h"], ["g", "h", "x2", "x1"]])
def test_compressed_gives_the_same_answers(engine, keys):
    if "compress" not in engine.engine.capabilities:
        pytest.skip("no compression")
    data = sample_data().assign(y=lambda d: d.y + 1e8)
    frame = prepare(engine, data, terms("x1", "x2", "y", "m", "g", "h"), singletons="keep")
    small = engine.engine.compress(frame, keys, ["y", "m"])
    assert small.n_obs == len(data) and set(small.cols) == {*keys, "y", "m"}
    for cols in (["y", "x1", "m", "x2"], ["m"]):
        assert_gram(engine.engine.gram(small, cols), data[cols])
    for by in ((), ("g",), ("x1", "h")):
        table = engine.engine.group_sum(small, by, ["y", "x1"])
        np.testing.assert_allclose(table_dict(table), expected_sums(data, by, ["y", "x1"]), rtol=1e-12)
    one_pattern = engine.engine.compress(frame, [], ["y", "m"])
    assert_gram(engine.engine.gram(one_pattern, ["y", "m"]), data[["y", "m"]])
    scores = Scores(("_intercept",), {"y": 1.0, "m": -1.0}, {"y": 1e8})
    assert_meat(engine.engine.meat(one_pattern, scores), expected_meat(data, scores))


def test_compress_one_row_per_pattern(engine):
    if "compress" not in engine.engine.capabilities:
        pytest.skip("no compression")
    data = sample_data()
    frame = prepare(engine, data, terms("x1", "x2", "y", "g"), singletons="keep")
    small = engine.engine.compress(frame, ["x1", "x2"], ["y"])
    # one `by` group per pattern: the number of groups is the number of patterns
    assert engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), by=("x1", "x2")).n_groups == 12
    for wrong in (
        lambda: engine.engine.compress(small, ["x1"], ["y"]),
        lambda: engine.engine.subtract(small, ["y"], []),
        lambda: engine.engine.group_sum(small, ["y"], []),
        lambda: engine.engine.group_sum(small, ["g"], []),
        lambda: engine.engine.gram(small, ["g"]),
        lambda: engine.engine.meat(small, Scores(("y",), {"y": 1.0})),
        lambda: engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), by=("y",)),
        lambda: engine.engine.meat(small, Scores(("x1",), {"y": 1.0}), Scores(("y",), {"y": 1.0})),
    ):
        with pytest.raises(ValueError):
            wrong()


def test_unknown_and_non_numeric_columns(engine):
    frame = prepare(engine, sample_data(20), terms("y", "h"), singletons="keep")
    for wrong in (
        lambda: engine.engine.gram(frame, ["nope"]),
        lambda: engine.engine.gram(frame, ["h"]),
        lambda: engine.engine.group_sum(frame, ["nope"], []),
        lambda: engine.engine.meat(frame, Scores(("h",), {"y": 1.0})),
        lambda: engine.engine.meat(frame, Scores(("y",), {"y": 1.0}), by=("y", "h", "y")),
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
    frame = prepare(engine, data, terms("x", "y", "g"), singletons=mode, effects=effects)
    assert frame.n_obs == len(kept)
    scores = Scores(("x",), {"y": 1.0})
    frames = [frame]
    if "compress" in engine.engine.capabilities:
        frames += [engine.engine.compress(frame, ["x", "g"], ["y"]), engine.engine.compress(frame, [], ["x", "y"])]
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
        assert_meat(engine.engine.meat(f, scores), (expected_meat(kept, scores)[0], len(kept)))
        groups = kept.g.nunique()
        assert_meat(engine.engine.meat(f, scores, by=("g",)), (expected_meat(kept, scores, by=("g",))[0], groups))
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
        engine.engine.compress(frame, ["g"], ["y"])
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

def absorb(engine, frame, effects, cols):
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


def fit(engine, data, spec):
    """OLS is 2SLS with the regressors as their own instruments. Returns coefficients and SEs by name."""
    E, names = engine.engine, lambda ts: [t.name for t in ts]
    y, exog, endog, inst = (names(ts) for ts in (spec.outcomes, spec.exogenous, spec.endogenous, spec.instruments))
    fe, clusters = names(spec.effects), names(spec.clusters)
    all_terms = [*spec.outcomes, *spec.exogenous, *spec.endogenous, *spec.instruments, *spec.effects, *spec.clusters]
    frame = E.prepare(engine.load(data), all_terms, spec.sample, fe)
    cols = [*y, *endog, *exog, *inst]
    levels = []
    if fe:
        frame, levels = absorb(E, frame, fe, cols)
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

    nested = [i for i, name in enumerate(fe) if name in clusters]
    context = VcovContext(N=gram.n, k=len(X), k_fe=sum(levels), n_fe=len(fe),
                          k_fe_nested=sum(levels[i] for i in nested), n_fe_fully_nested=len(nested))
    ssc = SSCConfig.for_formula(has_fixef=bool(fe), is_clustered=bool(clusters))

    def meat(by=(), **kwargs):
        result = E.meat(frame, Scores(tuple(W), resid, **kwargs), by=by)
        return P.T @ result.matrix @ P, result.n_groups

    if spec.vcov == "iid":
        rss = E.meat(frame, Scores(("_intercept",), resid)).matrix[0, 0]
        V = compute_iid_vcov(bread, rss, context, ssc)[0]
    elif spec.vcov.startswith("HC"):
        power = {"HC1": 0.0, "HC2": 0.5, "HC3": 1.0}[spec.vcov]
        leverage = {"leverage": np.linalg.inv(M.loc[X, X]), "power": power} if power else {}
        V = compute_hetero_vcov(bread, meat(**leverage)[0], gram.n, vcov_type_detail=spec.vcov, ssc_config=ssc,
                                k_fe=context.k_fe, n_fe=context.n_fe, k_fe_nested=context.k_fe_nested,
                                n_fe_fully_nested=context.n_fe_fully_nested)[0]
    elif len(clusters) == 1:
        matrix, G = meat(by=(clusters[0],))
        V = compute_cluster_vcov(bread, None, context, G, ssc, meat=matrix)[0]
    else:
        parts = [meat(by=by) for by in ((clusters[0],), (clusters[1],), tuple(clusters))]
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
    frame = E.prepare("user_view", terms("x1", "y", "g"), SampleSpec(), ["g"])
    created = conn.execute(catalog).fetchall()
    assert len(created) == len(before) + 1
    assert all(name.startswith("_duckreg_") for (name,) in set(created) - set(before))
    table = E.group_sum(frame, ["g"], ["y"])
    partial = LevelTable(table.keys, (table.levels[0][1:],), table.n[1:], table.values[1:])
    for wrong in (
        lambda: E.subtract(frame, ["y"], [table, partial]),
        lambda: E.prepare(relation, terms("y"), SampleSpec(), ["nope"]),  # fails after the table exists
        lambda: E.prepare(relation, terms(t=("sql", "no_such_function(y)")), SampleSpec()),
    ):
        with pytest.raises(Exception):
            wrong()
        assert conn.execute(catalog).fetchall() == created
    child = E.subtract(frame, ["y"], [table])
    small = E.compress(frame, ["x1"], ["y"])
    for f in (frame, child, small):
        E.drop(f)
    assert conn.execute(catalog).fetchall() == before
    pd.testing.assert_frame_equal(conn.execute(f"SELECT * FROM {relation}").df(), data, check_dtype=False)
    conn.close()


def test_duckdb_reads_nan_in_a_parquet_view_as_missing(tmp_path):
    built = _duckdb()
    path = tmp_path / "nan.parquet"
    built.conn.execute(f"COPY (SELECT * FROM (VALUES (1.0::DOUBLE), ('nan'::DOUBLE), (NULL)) t(x)) TO '{path}'")
    built.conn.execute(f"CREATE VIEW v AS SELECT * FROM read_parquet('{path}')")
    where = (">", col("x"), ("num", 0))  # DuckDB itself ranks NaN above every number
    frame = built.engine.prepare("v", terms(one=("num", 1)), SampleSpec(where, "keep"))
    assert frame.n_obs == 1
    built.close()


def test_array_engine_reads_a_dict_of_arrays():
    E = ArrayEngine()
    frame = E.prepare({"x": np.array([1.0, 2.0, np.nan])}, terms("x"), SampleSpec())
    assert_gram(E.gram(frame, ["x"]), [[1.0], [2.0]])
