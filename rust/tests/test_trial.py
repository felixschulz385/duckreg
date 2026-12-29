import json
import os
import signal
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

import omnireg._core as omnireg_core
from omnireg import ols
from omnireg.core.spec import from_formula, to_json
from omnireg.core.vcov import VcovSpec
from omnireg.estimators.compiled import CoreEstimator
from omnireg.estimators.linear import _LinearEstimator
from omnireg.utils.formula_parser import FormulaParser


def build_spec_json(
    formula: str,
    se_method="HC1",
    subset: str | None = None,
    singletons: str = "iterative",
    override_vcov: str | None = None,
) -> str:
    parsed = FormulaParser().parse(formula)
    if override_vcov is not None:
        vcov_label = override_vcov
        clusters = ()
    elif se_method in ("none", None):
        vcov_label = "none"
        clusters = ()
    else:
        vs = VcovSpec.build(
            se_method=se_method,
            has_fixef=bool(parsed.get_fe_names()),
            is_iv=parsed.has_instruments(),
        )
        vcov_label = vs.vcov_detail
        clusters = tuple(vs.cluster_vars or ())
    spec = from_formula(
        parsed,
        vcov=vcov_label,
        clusters=clusters,
        subset=subset,
        singletons=singletons,
    )
    return to_json(spec)


@contextmanager
def python_core():
    """`ols()` with the engines in Python, which 2SLS and mediation still use."""
    names = ("_run_numpy_ols_or_demean", "_run_duckdb_ols_or_demean")
    with pytest.MonkeyPatch.context() as patch:
        for name in names:
            patch.setattr(CoreEstimator, name, getattr(_LinearEstimator, name))
        yield


def temp_objects(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE temporary AND table_name LIKE '_omnireg_%' "
        "UNION ALL "
        "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_omnireg_%'"
    ).fetchall()
    return [r[0] for r in rows]


def compare_cores(
    df: pd.DataFrame,
    formula: str,
    *,
    se_method="HC1",
    subset: str | None = None,
    singletons: str = "iterative",
    rtol: float = 1e-9,
    atol: float = 1e-12,
    parquet_path: Path | None = None,
    mundlak: bool = False,
):
    remove_singletons = singletons != "keep"
    py_data = str(parquet_path) if parquet_path is not None else df
    # on a balanced panel Mundlak gives the numbers of demeaning
    with python_core():
        py_res = ols(
            formula,
            data=py_data,
            se_method=se_method,
            subset=subset,
            remove_singletons=remove_singletons,
            engine="duckdb",
            demean_kwargs={"singleton_pruning": singletons},
        )

    con = duckdb.connect(":memory:")
    try:
        if parquet_path is not None:
            relation = f"read_parquet('{parquet_path}')"
        else:
            con.register("tbl", df)
            relation = "tbl"
        spec_json = build_spec_json(
            formula, se_method=se_method, subset=subset, singletons=singletons
        )
        rust_raw = omnireg_core.fit(con, relation, spec_json, json.dumps({"mundlak": mundlak}))
        rust_res = json.loads(rust_raw)
        assert temp_objects(con) == []
    finally:
        con.close()

    assert rust_res["coef_names"] == list(py_res.coef_names_)
    assert rust_res["n_obs"] == int(py_res.n_obs)
    assert rust_res["dropped_collinear"] == list(py_res.dropped_collinear)

    rust_coef = np.array(
        [np.nan if v is None else float(v) for v in rust_res["coefficients"]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(rust_coef, py_res.point_estimate, rtol=rtol, atol=atol)

    if se_method == "none":
        assert rust_res["vcov"] is None
        assert rust_res["df_t"] is None
        assert rust_res["se_type"] == "none"
    else:
        assert rust_res["df_t"] == int(py_res.results.df_t)
        assert rust_res["se_type"] == str(py_res.se)
        rust_vcov = np.array(
            [[np.nan if x is None else float(x) for x in row] for row in rust_res["vcov"]],
            dtype=np.float64,
        )
        rust_se = np.sqrt(np.maximum(np.diag(rust_vcov), 0.0))
        # Preserve NaN where vcov diagonal is NaN (e.g. N <= K)
        rust_se = np.where(np.isnan(np.diag(rust_vcov)), np.nan, rust_se)
        py_se = py_res.se()
        np.testing.assert_allclose(rust_se, py_se, rtol=rtol, atol=atol, equal_nan=True)
        np.testing.assert_allclose(rust_vcov, py_res.vcov, rtol=rtol, atol=atol, equal_nan=True)
    return rust_res


def test_pooled_with_and_without_intercept():
    rng = np.random.default_rng(1)
    n = 2000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    g = rng.integers(0, 20, size=n)
    y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g": g})

    for formula in ("y ~ x1 + x2", "y ~ 0 + x1 + x2"):
        for se in ("iid", "HC1", "hetero", {"CRV1": "g"}, "none"):
            compare_cores(df, formula, se_method=se, rtol=1e-9)


def test_discrete_compressed_and_continuous_and_large_mean():
    rng = np.random.default_rng(2)
    n = 5000
    x_disc = rng.integers(0, 5, size=n).astype(float)
    z_disc = rng.integers(0, 4, size=n).astype(float)
    g = rng.integers(0, 10, size=n)
    y_disc = 1e8 + 2.0 * x_disc - 3.0 * z_disc + rng.normal(scale=1.0, size=n)
    df_disc = pd.DataFrame({"y": y_disc, "x": x_disc, "z": z_disc, "g": g})
    for se in ("iid", "HC1", {"CRV1": "g"}):
        compare_cores(df_disc, "y ~ x + z", se_method=se, rtol=1e-9)

    x_cont = 1e8 + rng.normal(scale=1.0, size=n)
    z_cont = rng.normal(size=n)
    y_cont = 1e8 + 0.5 * (x_cont - 1e8) + 1.2 * z_cont + rng.normal(scale=1.0, size=n)
    df_cont = pd.DataFrame({"y": y_cont, "x": x_cont, "z": z_cont, "g": g})
    for se in ("iid", "HC1", {"CRV1": "g"}):
        compare_cores(df_cont, "y ~ x + z", se_method=se, rtol=1e-9)


def check_meta(df, formula, se, raw):
    """`vcov_meta` of the Rust core equals the one of the Python core."""
    with python_core():
        expected = ols(formula, df, se_method=se, engine="duckdb").vcov_meta
    for key, value in raw["vcov_meta"].items():
        if value is None:
            assert expected.get(key) is None or np.isnan(expected[key]), key
        elif isinstance(value, float):
            np.testing.assert_allclose(value, expected[key], rtol=1e-9, err_msg=key)
        else:
            assert value == expected[key], key


@pytest.mark.parametrize("se", ["HC2", "HC3"])
def test_leverage_corrected_errors(se):
    rng = np.random.default_rng(20)
    n = 1500
    df = pd.DataFrame({"x": rng.normal(5, 1, n), "d": rng.integers(0, 4, n), "z": rng.integers(0, 3, n)})
    df["y"] = 1 + 0.5 * df.x - df.d + rng.normal(size=n) * (1 + df.d)
    df.loc[0, "x"] = 400.0  # one observation with a leverage near 1
    for formula in ("y ~ x + d", "y ~ 0 + x + d", "y ~ d + z", "y ~ 0 + d + z", "y ~ 1"):
        check_meta(df, formula, se, compare_cores(df, formula, se_method=se, rtol=1e-9))


def test_leverage_with_many_regressors():
    # one flat sum of k^2 terms would exceed DuckDB's limit on the depth of an expression
    rng = np.random.default_rng(21)
    X = rng.normal(size=(600, 40))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(40)])
    df["y"] = X[:, 0] + rng.normal(size=600)
    compare_cores(df, "y ~ " + " + ".join(df.columns[:-1]), se_method="HC3", rtol=1e-8)


def test_two_way_clustering():
    rng = np.random.default_rng(22)
    n = 4000
    a, b = rng.integers(0, 40, n), rng.integers(0, 25, n)
    df = pd.DataFrame({"x": rng.normal(size=n) + 0.1 * a, "d": rng.integers(0, 4, n), "a": a, "b": b,
                       "state": a // 4, "txt": np.char.add("s", (b // 2).astype(str))})
    df["y"] = 0.5 * df.x + df.d + rng.normal(size=40)[a] + rng.normal(size=25)[b] + rng.normal(size=n)
    for formula in ("y ~ x + d", "y ~ 0 + x + d", "y ~ d", "y ~ x + d | a", "y ~ x + d | a + b"):
        for clusters in ("a + b", "state + txt", "a + state", "d + b"):
            se = {"CRV1": clusters}
            raw = compare_cores(df, formula, se_method=se, rtol=1e-7, atol=1e-10)
            check_meta(df, formula, se, raw)


@pytest.mark.parametrize("formula", ["y ~ 0 + x", "y ~ 0 + x + z", "y ~ x + z"])
def test_two_way_clustering_negative_variance(formula):
    negative, lost = 0, 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = 60
        df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                           "a": rng.integers(0, 3, n), "b": rng.integers(0, 3, n)})
        df["y"] = df.x + rng.normal(size=n)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            raw = compare_cores(df, formula, se_method={"CRV1": "a + b"}, rtol=1e-6, atol=1e-9)
        text = "not positive semi-definite"
        warned = any(text in str(w.message) for w in caught)
        assert warned == any(text in w for w in raw["warnings"])
        negative += warned
        lost += raw["vcov"][0][0] is None
    assert negative
    assert lost or formula != "y ~ 0 + x"  # a single negative variance has no estimate


def test_one_effect():
    rng = np.random.default_rng(3)
    n = 3000
    fe = rng.integers(0, 30, size=n)
    x1 = rng.normal(size=n) + 0.3 * fe
    x2 = rng.normal(size=n)
    y = 0.8 * x1 - 1.4 * x2 + 0.5 * fe + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "fe": fe})
    for se in ("iid", "HC1", {"CRV1": "fe"}):
        res = compare_cores(df, "y ~ x1 + x2 | fe", se_method=se, rtol=1e-7)
        assert res["method"] == "one-way"


def test_balanced_panel():
    n_i, n_t = 40, 25
    rng = np.random.default_rng(4)
    unit = np.repeat(np.arange(n_i), n_t)
    year = np.tile(np.arange(n_t), n_i)
    x1 = rng.normal(size=n_i * n_t) + 0.2 * unit
    x2 = rng.normal(size=n_i * n_t) - 0.1 * year
    y = 1.5 * x1 - 0.8 * x2 + 0.3 * unit + 0.2 * year + rng.normal(scale=0.4, size=n_i * n_t)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "year": year})
    for se in ("iid", "HC1", {"CRV1": "unit"}):
        res = compare_cores(df, "y ~ x1 + x2 | unit + year", se_method=se, rtol=1e-7)
        assert res["method"] == "balanced-panel"


def test_staggered_panel():
    rng = np.random.default_rng(5)
    rows = []
    for i in range(60):
        t_start = int(rng.integers(0, 6))
        t_end = int(rng.integers(12, 20))
        for t in range(t_start, t_end):
            if rng.random() < 0.85:
                rows.append((i, t))
    arr = np.array(rows)
    unit, year = arr[:, 0], arr[:, 1]
    n = len(unit)
    x1 = rng.normal(size=n) + 0.2 * unit
    x2 = rng.integers(0, 4, size=n).astype(float)
    y = 1.1 * x1 + 0.6 * x2 + 0.4 * (unit % 7) + 0.3 * (year % 5) + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "year": year})
    for se in ("iid", "HC1", {"CRV1": "unit"}):
        res = compare_cores(df, "y ~ x1 + x2 | unit + year", se_method=se, rtol=1e-7)
        assert res["method"] == "direct"


def test_workers_firms_exact_and_pcg():
    rng = np.random.default_rng(6)

    def make_bipartite(n_workers: int, n_firms: int, obs_per_worker: int):
        w = np.repeat(np.arange(n_workers), obs_per_worker)
        f = (w % n_firms).copy()
        # ~5% movers between firms
        movers = rng.random(len(w)) < 0.05
        f[movers] = rng.integers(0, n_firms, size=int(movers.sum()))
        x1 = rng.normal(size=len(w)) + 0.01 * (f % 50)
        x2 = rng.normal(size=len(w))
        y = 2.0 * x1 - 1.0 * x2 + 0.1 * (w % 17) + 0.2 * (f % 19) + rng.normal(scale=0.5, size=len(w))
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "worker": w, "firm": f})

    df_exact = make_bipartite(500, 180, 5)
    res_exact = compare_cores(
        df_exact, "y ~ x1 + x2 | worker + firm", se_method={"CRV1": "firm"}, rtol=1e-7
    )
    assert res_exact["method"] == "direct"

    # > 2000 levels in the smaller FE to exercise Jacobi-PCG in memory
    df_pcg = make_bipartite(4500, 2200, 4)
    res_pcg = compare_cores(
        df_pcg, "y ~ x1 + x2 | worker + firm", se_method={"CRV1": "firm"}, rtol=1e-7
    )
    assert res_pcg["method"] == "pcg-memory"


def three_way(n=6000, levels=(300, 60, 20), seed=40):
    rng = np.random.default_rng(seed)
    f = [rng.integers(0, l, n) for l in levels]
    df = pd.DataFrame({"x1": rng.normal(size=n) + 0.01 * f[0], "x2": rng.normal(size=n) + 0.1 * f[1],
                       "f1": f[0], "f2": np.char.add("t", f[1].astype(str)), "f3": f[2],
                       "f4": f[0] // 7, "f5": rng.integers(0, 5, n)})
    df["y"] = df.x1 - df.x2 + 0.02 * f[0] + 0.1 * f[1] - 0.2 * f[2] + rng.normal(size=n)
    return df


def test_more_than_two_effects():
    df = three_way()
    for formula, method in [
        ("y ~ x1 + x2 | f1 + f2 + f3", "direct"),
        ("y ~ x1 + x2 | f3 + f5 + f1 + f2", "direct"),
        ("y ~ x1 + x2 | f1 + f4 + f2", "direct"),  # f4 is spanned by f1
        ("y ~ x1 + x2 | f1 + f4", "one-way"),
    ]:
        for se in ("iid", {"CRV1": "f1"}, {"CRV1": "f2 + f3"}):
            assert compare_cores(df, formula, se_method=se, rtol=1e-7, atol=1e-9)["method"] == method
    grid = pd.DataFrame(np.array(np.meshgrid(range(12), range(9), range(5))).reshape(3, -1).T, columns=["a", "b", "c"])
    rng = np.random.default_rng(41)
    grid["x"] = rng.normal(size=len(grid)) + grid.a
    grid["y"] = grid.x + grid.b * grid.c + rng.normal(size=len(grid))
    assert compare_cores(grid, "y ~ x | a + b + c", rtol=1e-8)["method"] == "balanced-panel"


def test_more_than_two_effects_iterative():
    df = three_way(n=20_000, levels=(4000, 2500, 30), seed=42)
    df["f2"] = df.f2.str[1:].astype(int)
    raw = compare_cores(df, "y ~ x1 + x2 | f1 + f2 + f3", se_method={"CRV1": "f1"}, rtol=1e-6, atol=1e-8)
    assert raw["method"] == "pcg-memory"


@pytest.mark.parametrize("formula", ["y ~ x1 + x2 | f1 + f2", "y ~ x1 + x2 | f1 + f2 + f3", "y ~ x1 | f2 + f1"])
def test_solve_in_sql_when_memory_is_short(formula):
    df = three_way(n=20_000, levels=(3000, 1500, 30), seed=43)
    df["y"] += 1e6
    spec = build_spec_json(formula, se_method={"CRV1": "f1"})
    results = []
    for limit in ("4GB", "70MB"):
        con = duckdb.connect(config={"memory_limit": limit})
        con.execute("CREATE TABLE t AS SELECT * FROM df")
        results.append(json.loads(omnireg_core.fit(con, "t", spec)))
        assert temp_objects(con) == []
        con.close()
    exact, sql = results
    assert (exact["method"], sql["method"]) == ("direct", "pcg-sql")
    np.testing.assert_allclose(sql["coefficients"], exact["coefficients"], rtol=1e-7)
    np.testing.assert_allclose(sql["vcov"], exact["vcov"], rtol=1e-6, atol=1e-12)


def test_iteration_cap_raises():
    df = three_way(n=20_000, levels=(4000, 2500, 30), seed=42)
    con = duckdb.connect()
    con.register("t", df)
    with pytest.raises(RuntimeError, match="did not converge after 2"):
        omnireg_core.fit(con, "t", build_spec_json("y ~ x1 | f1 + f2"), '{"max_iterations": 2}')
    assert temp_objects(con) == []


def balanced_panel(n_u=40, n_t=8, seed=17):
    rng = np.random.default_rng(seed)
    u, t = np.repeat(np.arange(n_u), n_t), np.tile(np.arange(n_t), n_u)
    df = pd.DataFrame({"x1": rng.normal(size=len(u)) + 0.4 * (u % 9), "x2": rng.integers(0, 3, len(u)),
                       "of_u": (u % 4).astype(float), "u": np.char.add("u", u.astype(str)), "t": t, "cl": u // 2})
    df["y"] = 1e3 + u + t + 2.2 * df.x1 - 1.3 * df.x2 + rng.normal(size=len(u))
    return df


MUNDLAK_ERRORS = ("iid", "HC1", "none", {"CRV1": "u"}, {"CRV1": "cl"}, {"CRV1": "u + t"})
MUNDLAK_FORMULAS = ("y ~ x1 + x2 | u", "y ~ x2 | u + t", "y ~ of_u + x1 + x2 | u + t", "y ~ x1 | u %in% cl")


@pytest.mark.parametrize("formula", MUNDLAK_FORMULAS)
def test_mundlak(formula):
    for se in MUNDLAK_ERRORS:
        raw = compare_cores(balanced_panel(), formula, se_method=se, mundlak=True, rtol=1e-8, atol=1e-11)
        assert raw["method"] == "mundlak"


def mundlak_fails(fit):
    """`fit(data, formula)` must refuse every panel that is not balanced."""
    df = balanced_panel()
    for data, formula, message in [
        (df.iloc[1:], "y ~ x1 | u", "requires a balanced panel"),
        (df.iloc[1:], "y ~ x1 | u + t", "requires a complete balanced 2-way panel"),
        (df.assign(t=[1] + df.t.tolist()[1:]), "y ~ x1 | u + t", "requires a complete balanced 2-way panel"),
        (df[df.t == 0], "y ~ x1 | u", "requires a balanced panel"),
        (df, "y ~ x1 | u + t + cl", "supports 1 or 2 fixed effects; got 3"),
        (df, "y ~ of_u | u", "absorbed by fixed effects"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit(data, formula)


def test_mundlak_needs_a_balanced_panel():
    def fit(data, formula):
        con = duckdb.connect()
        con.register("t", data)
        try:
            omnireg_core.fit(con, "t", build_spec_json(formula), '{"mundlak": true}')
        finally:
            assert temp_objects(con) == []

    mundlak_fails(fit)


def test_declared_nesting():
    df = three_way()
    compare_cores(df, "y ~ x1 | f1 %in% f4", se_method={"CRV1": "f4"}, rtol=1e-8)
    con = duckdb.connect()
    con.register("t", df)
    with pytest.raises(ValueError, match="f1 is not nested in f3"):
        omnireg_core.fit(con, "t", build_spec_json("y ~ x1 | f1 %in% f3"))


def test_disconnected_graph():
    rng = np.random.default_rng(7)
    # Two completely disconnected bipartite components
    w1 = np.repeat(np.arange(0, 30), 4)
    f1 = rng.integers(0, 10, size=len(w1))
    w2 = np.repeat(np.arange(100, 130), 4)
    f2 = rng.integers(100, 110, size=len(w2))
    w = np.concatenate([w1, w2])
    f = np.concatenate([f1, f2])
    x = rng.normal(size=len(w))
    y = 1.7 * x + 0.3 * (w % 5) - 0.4 * (f % 5) + rng.normal(scale=0.3, size=len(w))
    df = pd.DataFrame({"y": y, "x": x, "w": w, "f": f})
    compare_cores(df, "y ~ x | w + f", se_method="HC1", rtol=1e-7)
    compare_cores(df, "y ~ x | w + f", se_method={"CRV1": "f"}, rtol=1e-7)


def test_nested_fe_in_cluster_and_in_other_fe():
    rng = np.random.default_rng(8)
    n = 1200
    region = rng.integers(0, 6, size=n)
    firm = region * 10 + rng.integers(0, 5, size=n)
    year = rng.integers(0, 8, size=n)
    x = rng.normal(size=n) + 0.2 * firm
    y = 1.3 * x + 0.5 * region + 0.2 * firm + 0.1 * year + rng.normal(scale=0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "region": region, "year": year})

    # Effect nested in cluster
    compare_cores(df, "y ~ x | firm + year", se_method={"CRV1": "region"}, rtol=1e-7)
    # Discrete regressor (compressed after absorption) + CRV1 where cluster != FE
    df_disc = df.copy()
    df_disc["x"] = (df_disc["x"] > 0).astype(float)
    compare_cores(df_disc, "y ~ x | firm + year", se_method={"CRV1": "region"}, rtol=1e-7)
    # Duplicate FE name in spec_json should not panic
    con = duckdb.connect(":memory:")
    try:
        con.register("tbl", df_disc)
        spec_dup = json.loads(build_spec_json("y ~ x | firm", se_method="HC1"))
        spec_dup["effects"].append(spec_dup["effects"][0])
        res_dup = json.loads(omnireg_core.fit(con, "tbl", json.dumps(spec_dup)))
        assert res_dup["coef_names"] == ["x"]
        assert temp_objects(con) == []
    finally:
        con.close()
    # Effect equal to cluster
    compare_cores(df, "y ~ x | firm + year", se_method={"CRV1": "firm"}, rtol=1e-7)
    # Effect nested in the other effect
    compare_cores(df, "y ~ x | firm + region", se_method="HC1", rtol=1e-7)
    compare_cores(df, "y ~ x | firm + region", se_method={"CRV1": "region"}, rtol=1e-7)


def test_cluster_also_regressor():
    rng = np.random.default_rng(9)
    n = 1000
    cl = rng.integers(1, 20, size=n).astype(float)
    fe = rng.integers(0, 10, size=n)
    x = rng.normal(size=n)
    y = 0.5 * cl + 1.2 * x + 0.2 * fe + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x": x, "cl": cl, "fe": fe})

    compare_cores(df, "y ~ cl + x", se_method={"CRV1": "cl"}, rtol=1e-9)
    compare_cores(df, "y ~ cl + x | fe", se_method={"CRV1": "cl"}, rtol=1e-7)


def test_missing_nan_inf_subset_and_log_zero():
    rng = np.random.default_rng(10)
    n = 800
    x = rng.uniform(-0.5, 3.0, size=n)
    z = rng.normal(size=n)
    keep = rng.integers(0, 2, size=n)
    fe = rng.integers(0, 15, size=n)
    y = 1.0 + 2.0 * np.where(x > 0, np.log(np.maximum(x, 1e-6)), 0.0) - 0.5 * z + 0.2 * fe + rng.normal(scale=0.3, size=n)

    # Inject NaN, None, +inf, -inf, and literal 0.0 for log(x)
    y[0] = np.nan
    y[1] = np.inf
    z[2] = -np.inf
    z[3] = np.nan
    x[6] = 0.0
    fe_s = pd.Series(fe, dtype="Int64")
    fe_s.iloc[4] = pd.NA
    keep_f = keep.astype(float)
    keep_f[5] = np.nan

    df = pd.DataFrame({"y": y, "x": x, "z": z, "fe": fe_s, "keep": keep_f})
    compare_cores(df, "y ~ log(x) + z", se_method="HC1", subset="keep == 1", rtol=1e-9)
    compare_cores(df, "y ~ log(x) + z | fe", se_method="HC1", subset="keep == 1", rtol=1e-7)


def test_singletons():
    rng = np.random.default_rng(11)
    # Build cascading singletons: fe1=0 only pairs with fe2=0, and fe2=0 has 1 extra obs with fe1=1 (which is unique in fe1=1)
    rows = [
        (1.0, 1.0, 0, 0),
        (2.0, 2.0, 1, 0),
    ]
    for i in range(2, 50):
        for t in range(4):
            x = float(rng.normal())
            y = 1.2 * x + 0.3 * i + 0.1 * t + float(rng.normal(scale=0.2))
            rows.append((y, x, i, t))
    df = pd.DataFrame(rows, columns=["y", "x", "fe1", "fe2"])

    for mode in ("iterative", "one_pass", "keep"):
        compare_cores(df, "y ~ x | fe1 + fe2", se_method="HC1", singletons=mode, rtol=1e-7)


def test_collinear_and_absorbed_regressors():
    rng = np.random.default_rng(12)
    n = 600
    x1 = rng.normal(size=n)
    x2 = 2.0 * x1
    fe = rng.integers(0, 12, size=n)
    fe_val = fe.astype(float) * 3.0
    y = 1.5 * x1 + 0.5 * fe_val + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "fe": fe, "fe_val": fe_val})

    compare_cores(df, "y ~ x1 + x2", se_method="HC1", rtol=1e-9)
    compare_cores(df, "y ~ x1 + x2 + fe_val | fe", se_method="HC1", rtol=1e-7)


def test_names_with_quotes_spaces_and_cell_and_sql():
    rng = np.random.default_rng(13)
    n = 400
    # 1. String FE and cluster values with quotes and spaces via formula + compare_cores
    vals_fe1 = np.array(["a'b", 'a"b', "space val", "plain", "x'\"y"])
    vals_fe2 = np.array(["p 1", "p'2", 'p"3'])
    vals_cl = np.array(["cl 1", "cl'2", 'cl"3', "cl 4"])
    df_vals = pd.DataFrame({
        "x": rng.normal(size=n),
        "fe1": vals_fe1[rng.integers(0, len(vals_fe1), size=n)],
        "fe2": vals_fe2[rng.integers(0, len(vals_fe2), size=n)],
        "cl": vals_cl[rng.integers(0, len(vals_cl), size=n)],
    })
    df_vals["y"] = 2.0 * df_vals["x"] + rng.normal(scale=0.3, size=n)
    compare_cores(df_vals, "y ~ x | fe1^fe2", se_method={"CRV1": "cl"}, rtol=1e-7)

    # 2. Column names with quotes and spaces via ModelSpec (FormulaParser only parses simple identifiers)
    df_cols = pd.DataFrame({
        'my "y"': np.zeros(n),
        "x one": rng.normal(size=n),
        'fe "a"': vals_fe1[rng.integers(0, len(vals_fe1), size=n)],
        "fe b": vals_fe2[rng.integers(0, len(vals_fe2), size=n)],
        "cl space": vals_cl[rng.integers(0, len(vals_cl), size=n)],
    })
    df_cols['my "y"'] = 2.0 * df_cols["x one"] + 0.3 * (df_cols["fe b"] == "p 1") + rng.normal(scale=0.3, size=n)

    # Rename columns to simple names to get Python oracle via ols()
    df_simple = df_cols.rename(columns={
        'my "y"': "y", "x one": "x", 'fe "a"': "fe_a", "fe b": "fe_b", "cl space": "cl"
    })
    with python_core():
        py_res = ols("y ~ x | fe_a^fe_b", data=df_simple, se_method={"CRV1": "cl"}, engine="duckdb")

    con = duckdb.connect(":memory:")
    try:
        con.register("tbl", df_cols)
        spec_dict = {
            "outcomes": [{"name": 'my "y"', "expr": ["col", 'my "y"']}],
            "exogenous": [{"name": "x one", "expr": ["col", "x one"]}],
            "endogenous": [],
            "instruments": [],
            "mediators": [],
            "effects": [{"name": 'fe "a"^fe b', "expr": ["cell", ["col", 'fe "a"'], ["col", "fe b"]]}],
            "clusters": [{"name": "cl space", "expr": ["col", "cl space"]}],
            "nested": [],
            "intercept": True,
            "vcov": "CRV1",
            "sample": {"where": None, "singletons": "iterative"},
        }
        res = json.loads(omnireg_core.fit(con, "tbl", json.dumps(spec_dict)))
        assert res["coef_names"] == ["x one"]
        assert res["n_obs"] == int(py_res.n_obs)
        assert res["df_t"] == int(py_res.results.df_t)
        np.testing.assert_allclose(res["coefficients"], py_res.point_estimate, rtol=1e-7)
        se = np.sqrt(np.diag(res["vcov"]))
        np.testing.assert_allclose(se, py_res.se(), rtol=1e-7)
        assert temp_objects(con) == []

        # 3. Also test an explicit ["sql", ...] node
        spec_sql = json.loads(build_spec_json("y ~ x", se_method="HC1"))
        spec_sql["exogenous"].append({"name": "x_sq", "expr": ["sql", "x * x", "x"]})
        con.register("tbl_s", df_simple)
        res_sql = json.loads(omnireg_core.fit(con, "tbl_s", json.dumps(spec_sql)))
        assert res_sql["coef_names"] == ["Intercept", "x", "x_sq"]
        assert res_sql["n_obs"] == n
        assert temp_objects(con) == []
    finally:
        con.close()


def test_parquet_path(tmp_path: Path):
    rng = np.random.default_rng(14)
    n = 1000
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "fe": rng.integers(0, 20, size=n),
    })
    df["y"] = 1.4 * df["x"] + 0.2 * df["fe"] + rng.normal(scale=0.4, size=n)
    pq_path = tmp_path / "sample.parquet"
    df.to_parquet(pq_path)

    compare_cores(df, "y ~ x | fe", se_method="HC1", rtol=1e-7, parquet_path=pq_path)


def test_saturated_n_le_k():
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0],
        "x1": [1.0, 0.0, 2.0, 1.0],
        "x2": [0.0, 1.0, 1.0, 3.0],
        "x3": [1.0, 1.0, 0.0, 2.0],
    })
    compare_cores(df, "y ~ x1 + x2 + x3", se_method="HC1", rtol=1e-9)


def test_uncovered_features_raise():
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE t AS SELECT 1.0 AS y, 2.0 AS x, 3.0 AS d, 4.0 AS z, "
            "5.0 AS m, 1 AS f1, 1 AS f2, 1 AS f3, 1 AS c1, 2 AS c2"
        )

        # 1. Instruments & endogenous
        spec_iv = build_spec_json("y ~ x | f1 | (d ~ z)", se_method="HC1")
        with pytest.raises(ValueError, match="endogenous|instruments"):
            omnireg_core.fit(con, "t", spec_iv)

        # 2. Mediators
        spec_med = build_spec_json("y ~ x + via(m)", se_method="HC1")
        with pytest.raises(ValueError, match="mediators"):
            omnireg_core.fit(con, "t", spec_med)

        # 5. Clustering on three variables
        spec_3cl = json.loads(build_spec_json("y ~ x", se_method={"CRV1": "c1 + c2"}))
        spec_3cl["clusters"].append({"name": "f1", "expr": ["col", "f1"]})
        with pytest.raises(ValueError, match="three or more"):
            omnireg_core.fit(con, "t", json.dumps(spec_3cl))

        # 6. HC2 and HC3 with fixed effects
        for se in ("HC2", "HC3"):
            with pytest.raises(ValueError, match=se):
                omnireg_core.fit(con, "t", build_spec_json("y ~ x | f1", override_vcov=se))

        assert temp_objects(con) == []
    finally:
        con.close()


def test_failing_query_leaves_connection_usable_and_clean():
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE t AS SELECT 1.0 AS y, 2.0 AS x")
        spec = build_spec_json("y ~ missing_col", se_method="HC1")
        with pytest.raises(duckdb.BinderException):
            omnireg_core.fit(con, "t", spec)
        assert temp_objects(con) == []
        assert con.execute("SELECT 42").fetchall() == [(42,)]
    finally:
        con.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send SIGINT to one process")
def test_sigint_during_long_query():
    script = """
import duckdb, json, sys, omnireg._core as omnireg_core
from omnireg.core.spec import from_formula, to_json
from omnireg.utils.formula_parser import FormulaParser

con = duckdb.connect(":memory:")
con.execute("CREATE TEMP TABLE t AS SELECT (i % 100)::INT AS f1, (i % 100)::INT AS f2, i::DOUBLE AS x, i::DOUBLE AS y FROM range(10000) r(i)")
parsed = FormulaParser().parse("y ~ x | f1 + f2")
spec = json.loads(to_json(from_formula(parsed, vcov="HC1")))
# Slow SQL expression inside WHERE so query runs long enough for SIGINT
spec["sample"]["where"] = ["sql", "(SELECT COUNT(*) FROM range(5000000000)) > 0"]
print("READY", flush=True)
try:
    omnireg_core.fit(con, "t", json.dumps(spec))
    print("UNEXPECTED_SUCCESS", flush=True)
    sys.exit(2)
except (KeyboardInterrupt, RuntimeError, duckdb.InterruptException) as exc:
    leftover = con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE temporary AND table_name LIKE '_omnireg_%' "
        "UNION ALL SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_omnireg_%'"
    ).fetchall()
    usable = con.execute("SELECT 42").fetchall()
    print(f"OK:{type(exc).__name__}:{len(leftover)}:{usable}", flush=True)
"""
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    ready = proc.stdout.readline().strip()
    assert ready == "READY", f"stderr={proc.stderr.read()}"
    time.sleep(0.25)
    proc.send_signal(signal.SIGINT)
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, f"rc={proc.returncode} out={out!r} err={err!r}"
    assert "OK:" in out and ":0:[(42,)]" in out, f"out={out!r} err={err!r}"

    # Also test pooled OLS SIGINT during sampling/query
    pooled_script = script.replace('FormulaParser().parse("y ~ x | f1 + f2")', 'FormulaParser().parse("y ~ x")')
    proc2 = subprocess.Popen(
        [sys.executable, "-c", pooled_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    ready2 = proc2.stdout.readline().strip()
    assert ready2 == "READY", f"stderr={proc2.stderr.read()}"
    time.sleep(0.25)
    proc2.send_signal(signal.SIGINT)
    out2, err2 = proc2.communicate(timeout=15)
    assert proc2.returncode == 0, f"rc={proc2.returncode} out={out2!r} err={err2!r}"
    assert "OK:" in out2 and ":0:[(42,)]" in out2, f"out={out2!r} err={err2!r}"


@pytest.mark.parametrize("compression", [("never", -1), ("exact", None), ({"digits": 1}, 1), ({"digits": 0}, 0)])
@pytest.mark.parametrize("formula", ["y ~ x + d", "y ~ x + d | f"])
def test_compression_options(compression, formula):
    rust_option, py_option = compression
    rng = np.random.default_rng(30)
    n = 3000
    df = pd.DataFrame({"x": rng.normal(size=n), "d": rng.integers(0, 4, n), "f": rng.integers(0, 6, n)})
    df["y"] = df.x + df.d + rng.normal(size=n)
    with python_core():
        py = ols(formula, df, se_method="HC1", engine="duckdb", compression=py_option)
    con = duckdb.connect()
    con.register("tbl", df)
    raw = json.loads(omnireg_core.fit(
        con, "tbl", build_spec_json(formula), json.dumps({"compression": rust_option})
    ))
    np.testing.assert_allclose(raw["coefficients"], py.point_estimate, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(raw["vcov"], py.vcov, rtol=1e-8, atol=1e-12)
    assert raw["n_patterns"] == py.n_compressed_rows
    assert (raw["k_fe"], raw["k_fe_nested"], raw["n_fe_fully_nested"]) == (py._k_fe, *py._fe_nesting_cache)


def test_bad_options_raise():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT random() AS y, random() AS x FROM range(50)")
    for options in ('{"tol": 1}', '{"tolerance": 0}', '{"compression": "some"}', '{"collin_tol": -1}', "["):
        with pytest.raises(ValueError, match="options|tolerance"):
            omnireg_core.fit(con, "t", build_spec_json("y ~ x"), options)
