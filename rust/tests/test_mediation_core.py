"""Mediation in the Rust core against saved results of the former core in Python."""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from reference import reference, run, same
from test_trial import build_spec_json, temp_objects

import omnireg._core as omnireg_core
from omnireg import DuckMediation, ols

ENGINES = ("numpy", "duckdb")
SE = ["iid", "HC1", "hetero", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}, "none"]


def mediation_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    f1, f2, f3 = rng.integers(0, 25, n), rng.integers(0, 9, n), rng.integers(0, 5, n)
    c1, c2 = rng.integers(0, 20, n), rng.integers(0, 8, n)
    x, v = rng.normal(size=(2, n))
    w = rng.integers(0, 4, n)
    group = rng.normal(size=20)[c1]
    m1 = 0.8 * x + 0.2 * w + v + group + 0.1 * f1
    m2 = -0.4 * x + 0.6 * v - group + rng.normal(size=n)
    m3 = 0.3 * m1 + rng.normal(size=n)
    y = 1 + 0.5 * x - 0.3 * w + m1 + 0.7 * m2 + group + rng.normal(size=n) + 0.1 * f2
    return pd.DataFrame({
        "y": y, "x": x, "w": w, "m1": m1, "m2": m2, "m3": m3, "f1": f1, "f2": f2, "f3": f3, "c1": c1,
        "c2": np.array(list("abcdefgh"))[c2],
    })


def fit_class(formula, df, *, se_method, engine, **kw):
    """`DuckMediation` with controls, which `ols()` does not offer."""
    med = DuckMediation(db_name=":memory:", table_name="data", engine=engine, **kw)
    med.conn.register("data", df)
    med.fit(se_method=se_method)
    return med


def assert_same(df, formula, fit=ols, rtol=1e-7, atol=1e-10, **kw):
    """The fit reports what the reference does; returns the fit, or the text of its error."""
    ref = reference(df, formula, fit, **kw)
    fits = []
    new = run(lambda *a, **k: fits.append(fit(*a, **k)) or fits[0], formula, df, **kw)
    same(new, ref, rtol, atol)
    return ref["error"] if "error" in ref else fits[0]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("effects", ["", " | f1", " | f1 + f2", " | f1 + f2 + f3"])
def test_matches_the_reference(effects, engine):
    df = mediation_data()
    for rhs in ("x + via(m1)", "x + w + via(m1, m2, m3)", "x*w + via(m1, m2)", "0 + x + via(m1, m2)"):
        for se in SE if effects else [*SE, "HC2", "HC3"]:
            if effects and rhs.startswith("0"):
                continue
            assert not isinstance(assert_same(df, f"y ~ {rhs}{effects}", se_method=se, engine=engine), str)


@pytest.mark.parametrize("engine", ENGINES)
def test_controls(engine):
    df = mediation_data(seed=1)
    df["w2"], df["by_f1"], df["on_m"] = 2 * df.w, df.f1 * 0.5, df.m1 + df.x
    base = dict(outcome="y", exposures=["x"], mediators=["m1", "m2"], engine=engine, fit=fit_class, seed=1)
    for se in ("HC1", {"CRV1": "c1 + c2"}):
        for controls in (["w"], ["w", "w2"], ["w", "on_m"]):  # `on_m` goes in the outcome equation only
            fit = assert_same(df, None, controls=controls, se_method=se, **base)
            assert fit.dropped_collinear == controls[1:]
        fit = assert_same(df, None, controls=["w", "by_f1"], fe_cols=["f1"], se_method=se, **base)
        assert fit.dropped_collinear == ["by_f1"]
        # no mediators, and no exposures
        assert_same(df, None, controls=["w"], se_method=se, **{**base, "mediators": []})
        assert_same(df, None, controls=["w"], se_method=se, **{**base, "exposures": []})


@pytest.mark.parametrize("engine", ENGINES)
def test_collinear_exposures_and_large_means(engine):
    df = mediation_data(seed=2)
    df["x2"], df["by_f1"] = 2 * df.x, df.f1 * 0.5
    kw = dict(se_method="HC1", engine=engine)
    assert "['x2']" in assert_same(df, "y ~ x + x2 + via(m1)", **kw)
    assert "['by_f1']" in assert_same(df, "y ~ x + by_f1 + via(m1) | f1", **kw)
    assert "collinear" in assert_same(df, "y ~ x + via(x2)", **kw)
    for name in ("y", "x", "m1"):
        df[name] += 1e6
    for formula in ("y ~ x + via(m1, m2)", "y ~ x + via(m1, m2) | f1"):
        assert_same(df, formula, rtol=1e-5, atol=1e-4, **kw)
    assert_same(df[:4], "y ~ x + w + via(m1)", **kw)  # as many parameters as observations


@pytest.mark.parametrize("engine", ENGINES)
def test_one_sample(engine):
    df = mediation_data(n=300, seed=3)
    for i, name in enumerate(["y", "x", "m1", "m2"]):  # a gap in any column drops the row
        df.loc[i * 7, name] = np.nan
    df.loc[295:, "f1"] = np.arange(900, 905)  # singletons
    df["p"] = np.exp(df.m2)
    df.loc[50, "p"] = 0.0  # the log is not finite
    for formula in ("y ~ x + via(m1, m2)", "y ~ x + via(m1, log(p)) | f1"):
        for kw in ({}, {"remove_singletons": False}, {"subset": "w > 0"}):
            assert_same(df, formula, se_method={"CRV1": "c1"}, engine=engine, **kw)


def test_negative_variance_of_an_effect():
    seen = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(rng.normal(size=(60, 3)), columns=["x", "u", "e"])
        df["m"], df["y"] = 0.1 * df.x + df.u, 0.1 * df.u + df.e
        df["c1"], df["c2"] = rng.integers(0, 3, 60), rng.integers(0, 3, 60)
        fit = assert_same(df, "y ~ x + via(m)", se_method={"CRV1": "c1 + c2"}, engine=ENGINES[seed % 2], atol=1e-9)
        seen += np.isnan(fit.mediation_results.effects.indirect_se).any()
    assert seen


def test_100_random_models():
    rng = np.random.default_rng(2028)
    fitted = 0
    for i in range(100):
        df = mediation_data(n=int(rng.integers(40, 250)), seed=1000 + i)
        if rng.random() < 0.3:
            df["f2"] = df.f1 // 3
        if rng.random() < 0.2:
            df.loc[::9, "m1"] = np.nan
        k = int(rng.integers(0, 4))
        effects = "".join([" | f1", " + f2", " + f3"][:k])
        rhs = ["x", "x + w", "x*w", "w + x"][rng.integers(0, 4)]
        mediators = ["m1", "m2", "m1, m2", "m1, m2, m3"][rng.integers(0, 4)]
        se = [*SE, {"CRV1": "f1"}][rng.integers(0, len(SE) + 1)]
        fit = assert_same(df, f"y ~ {rhs} + via({mediators}){effects}", rtol=1e-5, atol=1e-7, se_method=se,
                          engine=ENGINES[rng.integers(0, 2)], remove_singletons=bool(rng.integers(0, 2)))
        fitted += not isinstance(fit, str)
    assert fitted > 80


def test_rejected_models():
    con = duckdb.connect()
    con.register("t", mediation_data(n=50))
    spec = build_spec_json("y ~ x + via(m1)")
    for options, text in (({"mundlak": True}, "mundlak"), ({"controls": 2}, "number of controls")):
        with pytest.raises(ValueError, match=text):
            omnireg_core.fit(con, "t", spec, json.dumps(options))
    both = json.loads(spec)
    both["endogenous"] = both["instruments"] = both["exogenous"]
    with pytest.raises(ValueError, match="instrumental"):
        omnireg_core.fit(con, "t", json.dumps(both))
    # rows are not compressed, whatever the option says
    raw = json.loads(omnireg_core.fit(con, "t", spec, json.dumps({"compression": "exact"})))
    assert raw["n_patterns"] == raw["n_obs"] == 50
    assert temp_objects(con) == []
