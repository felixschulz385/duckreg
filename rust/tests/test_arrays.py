import json
import warnings

import numpy as np
import pandas as pd
import pytest

import omnireg._core as omnireg_core
from omnireg import ols

try:
    from test_trial import MUNDLAK_ERRORS, MUNDLAK_FORMULAS, balanced_panel, build_spec_json, mundlak_fails, python_core
except ImportError:
    from rust.tests.test_trial import (
        MUNDLAK_ERRORS, MUNDLAK_FORMULAS, balanced_panel, build_spec_json, mundlak_fails,
        python_core,
    )


def df_to_arrays(df: pd.DataFrame) -> dict:
    cols = {}
    for name in df.columns:
        s = df[name]
        if pd.api.types.is_bool_dtype(s.dtype):
            if s.isna().any():
                cols[name] = np.ascontiguousarray(s.astype("float64").to_numpy(), dtype=np.float64)
            else:
                cols[name] = np.ascontiguousarray(s.to_numpy(), dtype=bool)
        elif pd.api.types.is_integer_dtype(s.dtype):
            if s.isna().any():
                cols[name] = np.ascontiguousarray(s.astype("float64").to_numpy(), dtype=np.float64)
            else:
                cols[name] = np.ascontiguousarray(s.to_numpy(), dtype=np.int64)
        elif pd.api.types.is_float_dtype(s.dtype):
            cols[name] = np.ascontiguousarray(s.to_numpy(), dtype=np.float64)
        elif pd.api.types.is_datetime64_any_dtype(s.dtype):
            cols[name] = np.ascontiguousarray(s.to_numpy().astype("datetime64[us]"))
        else:
            codes, levels = pd.factorize(s, sort=False)
            cols[name] = (
                np.ascontiguousarray(codes, dtype=np.int32),
                [str(lv) for lv in levels],
            )
    return cols


def compare_arrays(
    df: pd.DataFrame,
    formula: str,
    *,
    se_method="HC1",
    subset: str | None = None,
    singletons: str = "iterative",
    compression: tuple = ("auto", "auto"),
    rtol: float = 1e-8,
    atol: float = 1e-11,
    mundlak: bool = False,
):
    rust_comp, py_comp = compression
    remove_singletons = singletons != "keep"
    # on a balanced panel Mundlak gives the numbers of demeaning
    with warnings.catch_warnings(record=True) as caught, python_core():
        warnings.simplefilter("always")
        py_res = ols(
            formula,
            data=df,
            se_method=se_method,
            subset=subset,
            remove_singletons=remove_singletons,
            engine="numpy",
            compression=py_comp,
            demean_kwargs={"singleton_pruning": singletons},
        )

    cols = df_to_arrays(df)
    spec_json = build_spec_json(
        formula, se_method=se_method, subset=subset, singletons=singletons
    )
    opts_json = json.dumps({"compression": rust_comp, "mundlak": mundlak})
    rust_res = json.loads(omnireg_core.fit_arrays(cols, spec_json, opts_json))

    assert rust_res["coef_names"] == list(py_res.coef_names_)
    assert rust_res["n_obs"] == int(py_res.n_obs)
    if not mundlak:
        assert rust_res["n_patterns"] == int(py_res.n_compressed_rows)
    assert rust_res["dropped_collinear"] == list(py_res.dropped_collinear)

    rust_coef = np.array(
        [np.nan if v is None else float(v) for v in rust_res["coefficients"]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(rust_coef, py_res.point_estimate, rtol=rtol, atol=atol)

    if se_method in ("none", None):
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
        rust_se = np.where(
            np.isnan(np.diag(rust_vcov)),
            np.nan,
            np.sqrt(np.maximum(np.diag(rust_vcov), 0.0)),
        )
        np.testing.assert_allclose(rust_se, py_res.se(), rtol=rtol, atol=atol, equal_nan=True)
        np.testing.assert_allclose(rust_vcov, py_res.vcov, rtol=rtol, atol=atol, equal_nan=True)

    py_warn_texts = [str(w.message) for w in caught]
    for marker in (
        "non-finite transformed values",
        "collinear variable(s) have been dropped",
        "not positive semi-definite",
        "No residual degrees of freedom",
    ):
        assert any(marker in w for w in rust_res["warnings"]) == any(
            marker in w for w in py_warn_texts
        ), f"warning mismatch for {marker!r}: rust={rust_res['warnings']} py={py_warn_texts}"
    return rust_res


def test_se_types_and_intercept():
    rng = np.random.default_rng(101)
    n = 1500
    a = rng.integers(0, 25, n)
    b = rng.integers(0, 20, n)
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "d": rng.integers(0, 4, n).astype(float),
        "a": a,
        "b": b,
    })
    df["y"] = 1.2 + 0.8 * df.x1 - 0.5 * df.x2 + 0.4 * df.d + 0.2 * (a % 5) + rng.normal(scale=0.5, size=n)

    for formula in ("y ~ x1 + x2 + d", "y ~ 0 + x1 + x2 + d"):
        for se in ("iid", "HC1", "hetero", "HC2", "HC3", {"CRV1": "a"}, {"CRV1": "a + b"}, "none"):
            compare_arrays(df, formula, se_method=se, rtol=1e-7, atol=1e-10)

    # Intercept-only model
    for se in ("iid", "HC1", "HC2", "HC3"):
        compare_arrays(df, "y ~ 1", se_method=se, rtol=1e-8)


def test_compression_options():
    rng = np.random.default_rng(102)
    n = 2500
    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "d": rng.integers(0, 4, n).astype(float),
        "f": rng.integers(0, 8, n),
        "cl": rng.integers(0, 12, n),
    })
    df["y"] = 0.7 * df.x + 1.3 * df.d + 0.2 * df.f + rng.normal(scale=0.5, size=n)
    for comp in (("never", -1), ("exact", None), ({"digits": 1}, 1), ({"digits": 0}, 0)):
        for formula in ("y ~ x + d", "y ~ x + d | f"):
            compare_arrays(df, formula, se_method={"CRV1": "cl"}, compression=comp, rtol=1e-7)


def test_key_types_and_merged_effect():
    rng = np.random.default_rng(103)
    n = 1200
    big_base = 2**53 + 1
    int_keys = big_base + rng.integers(0, 8, n, dtype=np.int64)
    text_vals = np.array(["alpha", "beta", "gamma", "delta", "eps"])
    text_keys = text_vals[rng.integers(0, len(text_vals), n)]
    bool_keys = rng.integers(0, 2, n).astype(bool)
    date_keys = np.array(["2022-01-01", "2022-01-02", "2022-01-03", "2022-01-04"], dtype="datetime64[us]")[
        rng.integers(0, 4, n)
    ]
    float_keys = np.where(rng.integers(0, 2, n) == 0, -0.0, 0.0) + rng.integers(0, 5, n).astype(float)

    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "ki": int_keys,
        "kt": text_keys,
        "kb": bool_keys,
        "kd": date_keys,
        "kf": float_keys,
    })
    df["y"] = 1.5 * df.x + 0.3 * (df.ki - big_base) + 0.4 * df.kb.astype(float) + rng.normal(scale=0.4, size=n)

    for key in ("ki", "kt", "kb", "kd", "kf"):
        compare_arrays(df, f"y ~ x | {key}", se_method={"CRV1": key}, rtol=1e-7)

    # Merged effect a^b across different key types
    compare_arrays(df, "y ~ x | ki^kt", se_method={"CRV1": "kd"}, rtol=1e-7)
    compare_arrays(df, "y ~ x | kb^kd", se_method="HC1", rtol=1e-7)

    # Exact integer keys above 2^53 stay distinct even when float64 rounds them together
    df_exact_i64 = pd.DataFrame({
        "y": [1.0, 2.0, 10.0, 11.0, 100.0, 101.0],
        "x": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        "k": np.array([2**53, 2**53, 2**53 + 1, 2**53 + 1, 2**53 + 2, 2**53 + 2], dtype=np.int64),
    })
    res_i64 = compare_arrays(df_exact_i64, "y ~ x | k", se_method="HC1")
    assert res_i64["k_fe"] == 3


def test_missing_values_every_type_and_three_valued_subset():
    rng = np.random.default_rng(104)
    n = 600
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 1.0 + 2.0 * x - 0.5 * z + rng.normal(scale=0.3, size=n)

    f_col = rng.integers(0, 6, n).astype(float)
    f_col[0] = np.nan
    f_col[1] = np.inf
    f_col[2] = -np.inf

    i_col = pd.Series(rng.integers(0, 6, n), dtype="Int64")
    i_col.iloc[3] = pd.NA

    t_col = pd.Series(np.array(["a", "b", "c", "d"])[rng.integers(0, 4, n)], dtype=object)
    t_col.iloc[4] = None

    b_col = pd.Series(rng.integers(0, 2, n).astype(bool), dtype="boolean")
    b_col.iloc[5] = pd.NA

    d_col = pd.Series(
        np.array(["2023-01-01", "2023-01-02", "2023-01-03"], dtype="datetime64[us]")[rng.integers(0, 3, n)]
    )
    d_col.iloc[6] = pd.NaT

    y[7] = np.nan

    df = pd.DataFrame({
        "y": y,
        "x": x,
        "z": z,
        "kf": f_col,
        "ki": i_col,
        "kt": t_col,
        "kb": b_col,
        "kd": d_col,
        "flag1": rng.integers(0, 2, n).astype(float),
        "flag2": rng.integers(0, 2, n).astype(float),
    })
    df.loc[8:15, "flag1"] = np.nan
    df.loc[10:20, "flag2"] = np.nan

    for key in ("kf", "ki", "kt", "kb", "kd"):
        compare_arrays(df, f"y ~ x + z | {key}", se_method="HC1", rtol=1e-7)

    # Three-valued logic: (flag1 == 1) or (flag2 == 1) keeps rows where one is True and the other is NaN
    compare_arrays(
        df,
        "y ~ x + z",
        subset="(flag1 == 1) or (flag2 == 1)",
        se_method="HC1",
        rtol=1e-8,
    )
    compare_arrays(
        df,
        "y ~ x + z",
        subset="(flag1 == 1) and not (flag2 == 0)",
        se_method="HC1",
        rtol=1e-8,
    )
    compare_arrays(
        df,
        "y ~ x + z",
        subset="(kt == 'a') or (kt > 'b')",
        se_method="HC1",
        rtol=1e-8,
    )


def test_nonfinite_domain_results_and_singletons():
    rng = np.random.default_rng(105)
    n = 400
    x = rng.uniform(-0.5, 3.0, size=n)
    d = rng.uniform(-1.0, 2.0, size=n)
    d[0] = 0.0
    fe1 = rng.integers(0, 20, size=n)
    fe2 = rng.integers(0, 15, size=n)
    # Force cascading singletons
    fe1[1] = 999
    fe2[1] = 999
    fe1[2] = 998
    fe2[2] = 999
    y = 1.0 + 0.5 * np.log(np.maximum(x, 1e-3)) + rng.normal(scale=0.3, size=n)

    df = pd.DataFrame({"y": y, "x": x, "d": d, "fe1": fe1, "fe2": fe2})
    compare_arrays(df, "y ~ log(x) + sqrt(x) + (x / d)", se_method="HC1", rtol=1e-8)
    for mode in ("iterative", "one_pass", "keep"):
        compare_arrays(df, "y ~ log(x) | fe1 + fe2", se_method="HC1", singletons=mode, rtol=1e-7)


def test_fixed_effects_topologies():
    rng = np.random.default_rng(106)

    # 1. One effect
    n1 = 1000
    fe = rng.integers(0, 25, n1)
    x = rng.normal(size=n1) + 0.3 * fe
    df1 = pd.DataFrame({"y": 1.4 * x + 0.2 * fe + rng.normal(scale=0.4, size=n1), "x": x, "fe": fe})
    res1 = compare_arrays(df1, "y ~ x | fe", se_method={"CRV1": "fe"}, rtol=1e-7)
    assert res1["method"] == "one-way"

    # 2. Balanced two-way
    ni, nt = 30, 20
    u = np.repeat(np.arange(ni), nt)
    t = np.tile(np.arange(nt), ni)
    xb = rng.normal(size=ni * nt) + 0.1 * u
    df2 = pd.DataFrame({"y": 2.0 * xb + 0.3 * u - 0.2 * t + rng.normal(scale=0.3, size=ni * nt), "x": xb, "u": u, "t": t})
    res2 = compare_arrays(df2, "y ~ x | u + t", se_method="HC1", rtol=1e-7)
    assert res2["method"] == "balanced-panel"

    # 3. Unbalanced two-way
    keep_mask = rng.random(ni * nt) < 0.7
    df3 = df2.loc[keep_mask].reset_index(drop=True)
    res3 = compare_arrays(df3, "y ~ x | u + t", se_method={"CRV1": "u"}, rtol=1e-7)
    assert res3["method"] == "direct"

    # 4. Nested FE inside another FE and inside cluster
    region = rng.integers(0, 5, n1)
    firm = region * 10 + rng.integers(0, 4, n1)
    year = rng.integers(0, 8, n1)
    xn = rng.normal(size=n1) + 0.1 * firm
    df4 = pd.DataFrame({
        "y": 1.1 * xn + 0.3 * firm + 0.2 * year + rng.normal(scale=0.3, size=n1),
        "x": xn,
        "firm": firm,
        "region": region,
        "year": year,
    })
    compare_arrays(df4, "y ~ x | firm + region", se_method="HC1", rtol=1e-7)
    compare_arrays(df4, "y ~ x | firm + year", se_method={"CRV1": "region"}, rtol=1e-7)

    # 5. Disconnected bipartite graph
    w = np.concatenate([np.repeat(np.arange(0, 20), 4), np.repeat(np.arange(100, 120), 4)])
    f = np.concatenate([rng.integers(0, 8, 80), rng.integers(100, 108, 80)])
    xd = rng.normal(size=len(w))
    df5 = pd.DataFrame({"y": 1.7 * xd + 0.2 * (w % 4) + rng.normal(scale=0.3, size=len(w)), "x": xd, "w": w, "f": f})
    compare_arrays(df5, "y ~ x | w + f", se_method={"CRV1": "f"}, rtol=1e-7)

    # 6. > 2,000 levels in smaller effect (PCG path)
    w_big = np.repeat(np.arange(4200), 4)
    f_big = (w_big % 2100).copy()
    movers = rng.random(len(w_big)) < 0.08
    f_big[movers] = rng.integers(0, 2100, int(movers.sum()))
    xb2 = rng.normal(size=len(w_big)) + 0.02 * (f_big % 40)
    df6 = pd.DataFrame({
        "y": 1.5 * xb2 + 0.1 * (w_big % 13) + 0.2 * (f_big % 17) + rng.normal(scale=0.4, size=len(w_big)),
        "x": xb2,
        "w": w_big,
        "f": f_big,
    })
    res6 = compare_arrays(df6, "y ~ x | w + f", se_method={"CRV1": "f"}, rtol=1e-7)
    assert res6["method"] == "pcg-memory"


def test_three_and_more_effects():
    rng = np.random.default_rng(109)
    for levels, method in (((300, 60, 20), "direct"), ((2500, 1900, 300), "pcg-memory"), ((90, 40, 12, 7), "direct")):
        n = 8 * levels[0] + 3000
        keys = {f"f{i}": rng.integers(0, size, n) for i, size in enumerate(levels)}
        x = rng.normal(size=n) + 0.02 * keys["f0"] - 0.1 * (keys["f1"] % 5)
        y = 1.3 * x + 0.1 * (keys["f0"] % 11) + 0.2 * keys["f2"] + rng.normal(size=n)
        df = pd.DataFrame({"y": y, "x": x, "x2": rng.normal(size=n), **keys})
        fes = " + ".join(keys)
        res = compare_arrays(df, f"y ~ x + x2 | {fes}", se_method={"CRV1": "f0"}, rtol=1e-6, atol=1e-9)
        assert res["method"] == method

    # effects that others already span: f3 in f0, f4 in f1, and the interaction above both f0 and f2
    df["f3"], df["f4"] = df.f0 // 9, df.f1 // 8
    for fes, method in (
        ("f0 + f1 + f3", "direct"),
        ("f4 + f3 + f0 + f1", "direct"),
        ("f0 + f3 + f0^f2", "one-way"),
    ):
        for se in ("iid", {"CRV1": "f1"}):
            res = compare_arrays(df, f"y ~ x + x2 | {fes}", se_method=se, rtol=1e-6, atol=1e-9)
        assert res["method"] == method

    # complete grids, and one with as many rows as cells but a cell missing
    grid = pd.DataFrame(np.argwhere(np.ones((12, 9, 8, 3))), columns=["a", "b", "c", "d"])
    grid["x"] = 1e6 + rng.normal(size=len(grid)) + 0.1 * grid.a
    grid["y"] = 0.8 * grid.x + 0.3 * grid.b - 0.2 * grid.c + rng.normal(size=len(grid))
    res = compare_arrays(grid, "y ~ x | a + b + c + d", se_method="HC1", rtol=1e-6, atol=1e-9)
    assert res["method"] == "balanced-panel"
    grid.loc[0, "a"] = 1
    res = compare_arrays(grid, "y ~ x | a + b + c + d", se_method="HC1", rtol=1e-6, atol=1e-9)
    assert res["method"] == "direct"


@pytest.mark.parametrize("formula", MUNDLAK_FORMULAS)
def test_mundlak_in_memory(formula):
    for se in MUNDLAK_ERRORS:
        res = compare_arrays(balanced_panel(), formula, se_method=se, mundlak=True, rtol=1e-8, atol=1e-11)
        assert res["method"] == "mundlak"
    for compression in (("never", -1), ("exact", None)):
        compare_arrays(balanced_panel(), formula, compression=compression, mundlak=True, rtol=1e-8, atol=1e-11)


def test_mundlak_needs_a_balanced_panel():
    mundlak_fails(lambda data, formula: omnireg_core.fit_arrays(
        df_to_arrays(data), build_spec_json(formula), '{"mundlak": true}'))


def test_large_mean_collinear_constant_and_empty():
    rng = np.random.default_rng(107)
    n = 800
    x1 = 1e8 + rng.normal(scale=1.0, size=n)
    x2 = 2.0 * x1
    c = np.full(n, 42.0)
    fe = rng.integers(0, 10, size=n)
    fe_val = fe.astype(float) * 5.0
    y = 1e8 + 0.7 * (x1 - 1e8) + 0.3 * fe_val + rng.normal(scale=1.0, size=n)

    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c": c, "fe": fe, "fe_val": fe_val})
    compare_arrays(df, "y ~ x1 + x2 + c", se_method="HC1", rtol=1e-7, atol=1e-9)
    compare_arrays(df, "y ~ x1 + x2 + c + fe_val | fe", se_method="HC1", rtol=1e-7, atol=1e-9)

    # No rows left
    cols = df_to_arrays(df)
    for formula, subset in [("y ~ x1", "x1 > 1e20"), ("y ~ x1 | fe", "x1 > 1e20")]:
        with pytest.raises(ValueError, match="No observations remain"):
            omnireg_core.fit_arrays(cols, build_spec_json(formula, subset=subset))


def test_input_arrays_unchanged_and_validation_errors():
    rng = np.random.default_rng(108)
    n = 200
    y = rng.normal(size=n)
    x = rng.normal(size=n)
    fe = rng.integers(0, 10, size=n, dtype=np.int64)
    cl_codes = rng.integers(0, 5, size=n, dtype=np.int32)
    cl_levels = [f"c{i}" for i in range(5)]
    dt = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[us]")[rng.integers(0, 2, size=n)]

    y_orig, x_orig, fe_orig, cl_orig, dt_orig = y.copy(), x.copy(), fe.copy(), cl_codes.copy(), dt.copy()
    cols = {"y": y, "x": x, "fe": fe, "cl": (cl_codes, cl_levels), "dt": dt}
    omnireg_core.fit_arrays(cols, build_spec_json("y ~ x | fe", se_method={"CRV1": "cl"}))
    np.testing.assert_array_equal(y, y_orig)
    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_array_equal(fe, fe_orig)
    np.testing.assert_array_equal(cl_codes, cl_orig)
    np.testing.assert_array_equal(dt, dt_orig)

    # Non-contiguous arrays raise TypeError (including Factor codes)
    non_contig = np.arange(20, dtype=np.float64)[::2]
    with pytest.raises(TypeError):
        omnireg_core.fit_arrays({"y": non_contig, "x": np.ones(10)}, build_spec_json("y ~ x"))
    non_contig_codes = (np.arange(20, dtype=np.int32) % 3)[::2]
    with pytest.raises(TypeError):
        omnireg_core.fit_arrays(
            {"y": y[:10], "x": x[:10], "fe": (non_contig_codes, ["a", "b", "c"])},
            build_spec_json("y ~ x | fe"),
        )

    # Duplicate Factor levels map to the same group
    dup_codes = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    res_dup = json.loads(
        omnireg_core.fit_arrays(
            {"y": y[:6], "x": x[:6], "fe": (dup_codes, ["a", "b", "a"])},
            build_spec_json("y ~ x | fe"),
        )
    )
    assert res_dup["k_fe"] == 2

    # Unsupported sql node raises NotImplementedError
    spec_sql = json.loads(build_spec_json("y ~ x"))
    spec_sql["exogenous"].append({"name": "x2", "expr": ["sql", "x * x", "x"]})
    with pytest.raises(NotImplementedError):
        omnireg_core.fit_arrays(cols, json.dumps(spec_sql))

    # Comparing Time with non-Time raises NotImplementedError, Time vs Time succeeds
    cols["dt2"] = dt.copy()
    with pytest.raises(NotImplementedError):
        omnireg_core.fit_arrays(cols, build_spec_json("y ~ x", subset="dt > '2024-01-01'"))
    res_time = json.loads(
        omnireg_core.fit_arrays(cols, build_spec_json("y ~ x", subset="dt == dt2"))
    )
    assert res_time["n_obs"] == n


def test_200_random_small_models():
    rng = np.random.default_rng(2026)
    for idx in range(200):
        n = int(rng.integers(40, 220))
        x1 = rng.normal(size=n)
        x2 = rng.integers(0, 4, size=n).astype(float)
        x3 = rng.normal(size=n)
        f1 = rng.integers(0, int(rng.integers(3, 12)), size=n)
        f2 = rng.integers(0, int(rng.integers(3, 10)), size=n)
        c1 = rng.integers(0, int(rng.integers(3, 10)), size=n)
        c2 = rng.integers(0, int(rng.integers(3, 8)), size=n)
        flag = rng.integers(0, 2, size=n).astype(bool)
        txt = np.array(["a", "b", "c", "d"])[rng.integers(0, 4, size=n)]
        if rng.random() < 0.25:
            x1[0] = np.nan
        y = 0.5 + 1.2 * x1 - 0.8 * x2 + 0.3 * x3 + 0.1 * f1 + rng.normal(scale=0.5, size=n)
        df = pd.DataFrame({
            "y": y, "x1": x1, "x2": x2, "x3": x3,
            "f1": f1, "f2": f2, "c1": c1, "c2": c2,
            "flag": flag, "txt": txt,
        })

        n_fe = int(rng.choice([0, 1, 2]))
        if n_fe == 0:
            intercept = bool(rng.integers(0, 2))
            rhs = "x1 + x2" if intercept else "0 + x1 + x2"
            formula = f"y ~ {rhs}"
            se_choices = ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}]
        elif n_fe == 1:
            fe_col = "txt" if rng.random() < 0.3 else "f1"
            formula = f"y ~ x1 + x2 + x3 | {fe_col}"
            se_choices = ["iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}]
        else:
            fe_part = "f1^txt + f2" if rng.random() < 0.25 else "f1 + f2"
            formula = f"y ~ x1 + x2 | {fe_part}"
            se_choices = ["iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}]

        se = se_choices[int(rng.integers(0, len(se_choices)))]
        subset = "flag == 1" if rng.random() < 0.2 else None
        singletons = ["iterative", "one_pass", "keep"][int(rng.integers(0, 3))]
        comp = [("auto", "auto"), ("never", -1), ("exact", None)][int(rng.integers(0, 3))]

        try:
            compare_arrays(
                df,
                formula,
                se_method=se,
                subset=subset,
                singletons=singletons,
                compression=comp,
                rtol=1e-6,
                atol=1e-9,
            )
        except Exception as exc:
            pytest.fail(f"random model {idx} failed ({formula}, se={se}, subset={subset}): {exc}")
