"""2SLS in the Rust core against saved results of the former core in Python."""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from reference import reference, run, same
from test_trial import build_spec_json, temp_objects

import omnireg._core as omnireg_core
from omnireg import ols

ENGINES = ("numpy", "duckdb")


def iv_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    f1, f2, f3 = rng.integers(0, 25, n), rng.integers(0, 9, n), rng.integers(0, 5, n)
    z1, z2, z3, x, v = rng.normal(size=(5, n))
    d1 = z1 + 0.5 * z2 + v + x + 0.1 * (f1 % 3)
    d2 = z2 - 0.3 * z1 + 0.4 * v + z3 + rng.normal(size=n)
    df = pd.DataFrame({
        "d1": d1, "d2": d2, "x": x, "w": rng.integers(0, 4, n), "z1": z1, "z2": z2, "z3": z3,
        "f1": f1, "f2": f2, "f3": f3, "c1": rng.integers(0, 20, n),
        "c2": np.array(list("abcdefgh"))[rng.integers(0, 8, n)],
    })
    df["y"] = 1 + d1 - 0.5 * d2 + x + v + rng.normal(size=n) + 0.2 * (f1 % 7) + 0.1 * f2
    return df


def assert_same(df, formula, rtol=1e-7, atol=1e-10, **kw):
    """The fit reports what the reference does; returns the fit, or the text of its error."""
    ref = reference(df, formula, ols, **kw)
    fits = []
    new = run(lambda *a, **k: fits.append(ols(*a, **k)) or fits[0], formula, df, **kw)
    if "error" in ref:
        assert new == ref
        return ref["error"]
    assert "error" not in new, new
    for name, stage in ref["first_stage"].items():
        f, expected = new["first_stage"][name].pop("f"), stage.pop("f")
        if stage["vcov"] is not None:
            at = [stage["coef_names"].index(z) for z in stage["instruments"]]
            block = np.array(stage["vcov"])[np.ix_(at, at)]
            if not np.isfinite(block).all() or np.linalg.cond(block) > 1e10:
                continue  # clamped or with few clusters: F is rounding error in both cores
        assert (f is None) == (expected is None)
        if f is not None:
            np.testing.assert_allclose(f, expected, rtol=1e-6)
    same(new, ref, rtol, atol)
    assert fits[0].n_compressed_rows == fits[0].n_obs
    return fits[0]


SE = ["iid", "HC1", "hetero", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}, "none"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("effects", ["0", "f1", "f1 + f2", "f1 + f2 + f3"])
def test_matches_the_reference(effects, engine):
    df = iv_data()
    for iv in ("(d1 ~ z1)", "(d1 ~ z1 + z2)", "(d1 + d2 ~ z1 + z2 + z3)"):
        for rhs in ("x + w", "1"):
            for se in SE:
                fit = assert_same(df, f"y ~ {rhs} | {effects} | {iv}", se_method=se, engine=engine)
                assert not isinstance(fit, str)


@pytest.mark.parametrize("engine", ENGINES)
def test_without_intercept_and_with_large_means(engine):
    df = iv_data(seed=1)
    for se in SE:
        assert_same(df, "y ~ 0 + x | 0 | (d1 ~ z1 + z2)", se_method=se, engine=engine)
    for name in ("y", "x", "d1", "z1"):
        df[name] += 1e6
    for effects in ("0", "f1"):
        assert_same(df, f"y ~ x | {effects} | (d1 ~ z1)", se_method="HC1", engine=engine, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("engine", ENGINES)
def test_collinear_columns_and_errors(engine):
    df = iv_data(seed=2)
    df["z4"], df["x2"], df["by_f1"] = 2 * df.z1 + df.x, 3 * df.x, df.f1 * 1.5
    df["d3"] = 2 * df.d1
    kw = dict(se_method="HC1", engine=engine)
    assert assert_same(df, "y ~ x + x2 | 0 | (d1 ~ z1 + z4)", **kw).dropped_collinear == ["x2", "z4"]
    assert assert_same(df, "y ~ x + by_f1 | f1 | (d1 ~ z1)", **kw).dropped_collinear == ["by_f1"]
    assert "underidentified" in assert_same(df, "y ~ x | f1 | (d1 ~ by_f1)", **kw)
    assert "Perfectly collinear regressors: ['d3']" in assert_same(df, "y ~ x | 0 | (d1 + d3 ~ z1 + z2)", **kw)
    # as many parameters as observations
    assert_same(df[:4], "y ~ x + w | 0 | (d1 ~ z1)", **kw)


@pytest.mark.parametrize("engine", ENGINES)
def test_sample_of_both_stages(engine):
    df = iv_data(n=300, seed=3)
    for i, name in enumerate(["y", "x", "d1", "z1", "z2"]):  # a gap in any column drops the row
        df.loc[i * 7, name] = np.nan
    df.loc[295:, "f1"] = np.arange(900, 905)  # singletons
    df["p"] = np.exp(df.z2)
    df.loc[50, "p"] = 0.0  # the log is not finite
    for formula in ("y ~ x | 0 | (d1 ~ z1 + z2)", "y ~ x | f1 | (d1 ~ z1 + log(p))"):
        for kw in ({}, {"remove_singletons": False}, {"subset": "w > 0"}):
            assert_same(df, formula, se_method={"CRV1": "c1"}, engine=engine, **kw)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("effects", ["0", "f1"])
def test_retained_rows(effects, engine):
    df, kw = iv_data(n=200, seed=4), dict(se_method={"CRV1": "c1"}, engine=engine, retain_compressed=True)
    formula = f"y ~ x | {effects} | (d1 ~ z1)"
    a = ols(formula, df, **kw).df_compressed
    b = pd.DataFrame(reference(df, formula, ols, **kw)["retained"])
    assert list(a) == list(b) and "fitted_d1" in a
    by = ["x", "z1"]  # DuckDB does not promise an order of the rows
    a, b = (t.sort_values(by, ignore_index=True) for t in (a, b))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-8, atol=1e-10)


def test_100_random_models():
    rng = np.random.default_rng(2027)
    fitted = 0
    for i in range(100):
        df = iv_data(n=int(rng.integers(30, 250)), seed=1000 + i)
        if rng.random() < 0.3:
            df["f2"] = df.f1 // 3
        k = int(rng.integers(0, 4))
        effects = " + ".join(["f1", "f2", "f3"][:k]) or "0"
        rhs = ["1", "x", "x + w", "x*w"][rng.integers(0, 4)] if k else ["1", "x", "0 + x", "x + w"][rng.integers(0, 4)]
        iv = ["d1 ~ z1", "d1 ~ z1 + z2", "d1 + d2 ~ z1 + z2", "d1 + d2 ~ z1 + z2 + z3"][rng.integers(0, 4)]
        se = [*SE, {"CRV1": "f1"}][rng.integers(0, len(SE) + 1)]
        fit = assert_same(df, f"y ~ {rhs} | {effects} | ({iv})", rtol=1e-5, atol=1e-7, se_method=se,
                          engine=ENGINES[rng.integers(0, 2)], remove_singletons=bool(rng.integers(0, 2)))
        fitted += not isinstance(fit, str)
    assert fitted > 90


def test_rejected_models():
    con = duckdb.connect()
    con.register("t", iv_data(n=50))
    formula = "y ~ x | 0 | (d1 ~ z1)"
    lone = json.loads(build_spec_json(formula))
    lone["instruments"] = []
    for spec, options, text in (
        (build_spec_json(formula, override_vcov="HC3"), {}, "HC3"),
        (json.dumps(lone), {}, "need each other"),
        (build_spec_json("y ~ x | f1 | (d1 ~ z1)"), {"mundlak": True}, "mundlak"),
    ):
        with pytest.raises(ValueError, match=text):
            omnireg_core.fit(con, "t", spec, json.dumps(options))
    # rows are not compressed, whatever the option says
    raw = json.loads(omnireg_core.fit(con, "t", build_spec_json(formula), json.dumps({"compression": "exact"})))
    assert raw["n_patterns"] == raw["n_obs"] == 50
    assert temp_objects(con) == []
