"""Regression tests for power precedence and right-associativity in formulas."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.engines.array import ArrayEngine
from duckreg.core.spec import SampleSpec, from_formula
from duckreg.utils.formula_parser import FormulaParser


def _panel_data(n=120, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.5, 1.0, n)
    a = rng.uniform(1.1, 1.6, n)
    b = rng.choice([2.0, 3.0], n)
    c = rng.choice([1.0, 2.0], n)
    f = rng.integers(0, 6, n)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.7 * z + 0.5 * u + rng.normal(0, 0.3, n)
    y = 1.0 + 2.0 * (-(x ** 2)) + 3.0 * (x * (2.0 ** -1)) + 0.5 * (a ** (b ** c)) + 1.5 * d + f / 5.0 + u
    return pd.DataFrame({"y": y, "x": x, "a": a, "b": b, "c": c, "f": f, "d": d, "z": z})


@pytest.mark.parametrize("expr, fn", [
    ("-x^2", lambda d: -(d["x"] ** 2)),
    ("(-x)^2", lambda d: (-d["x"]) ** 2),
    ("2^-1", lambda d: np.full(len(d), 2.0 ** -1)),
    ("a^b^c", lambda d: d["a"] ** (d["b"] ** d["c"])),
    ("2^3^2", lambda d: np.full(len(d), 2.0 ** (3.0 ** 2))),
    ("2^-b^2", lambda d: 2.0 ** (-(d["b"] ** 2))),
])
def test_parser_sql_and_spec_agree_with_pandas(expr, fn):
    df = _panel_data(30)
    parsed = FormulaParser().parse(f"y ~ I({expr})")
    sql_expr = parsed.covariates[0].get_sql_expression()
    conn = duckdb.connect()
    conn.register("tbl", df)
    sql_vals = conn.execute(f"SELECT {sql_expr} FROM tbl").fetchnumpy()
    sql_arr = next(iter(sql_vals.values())).astype(float)
    conn.close()

    spec = from_formula(parsed, vcov="HC1")
    arr_engine = ArrayEngine()
    frame = arr_engine.prepare(df, [*spec.outcomes, *spec.exogenous], SampleSpec())
    # gram means + centred cross matches pandas values
    expected = np.asarray(fn(df), dtype=float)
    np.testing.assert_allclose(sql_arr, expected, rtol=1e-12)
    np.testing.assert_allclose(frame.x[spec.exogenous[0].name], expected, rtol=1e-12)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_power_sign_ols(fitter):
    df = _panel_data()
    formula = "y ~ I(-x^2) + I(x * 2^-1) + I(a^b^c)"
    res = duckreg(formula, data=df, se_method="HC1", fitter=fitter).results

    X = np.column_stack([
        np.ones(len(df)),
        -(df["x"] ** 2),
        df["x"] * (2.0 ** -1),
        df["a"] ** (df["b"] ** df["c"]),
    ])
    beta = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(res.coefficients, beta, rtol=1e-10)

    # Bare 2^-1 without intercept
    res_const = duckreg("y ~ 0 + I(2^-1)", data=df, se_method="none", fitter=fitter).results
    expected_const = np.linalg.lstsq(np.full((len(df), 1), 2.0 ** -1), df["y"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(res_const.coefficients, expected_const, rtol=1e-10)


def test_power_sign_fixed_effects():
    df = _panel_data()
    formula = "y ~ I(-x^2) + I(x * 2^-1) + I(a^b^c) | f"
    res = duckreg(formula, data=df, se_method="HC1").results

    X_raw = pd.DataFrame({
        "c1": -(df["x"] ** 2),
        "c2": df["x"] * (2.0 ** -1),
        "c3": df["a"] ** (df["b"] ** df["c"]),
        "y": df["y"],
    })
    dm = X_raw - X_raw.groupby(df["f"]).transform("mean")
    beta = np.linalg.lstsq(dm[["c1", "c2", "c3"]].to_numpy(), dm["y"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(res.coefficients, beta, rtol=1e-10)


def test_power_sign_2sls():
    df = _panel_data()
    formula = "y ~ I(-x^2) + I(x * 2^-1) + I(a^b^c) | 0 | (d ~ z)"
    res = duckreg(formula, data=df, se_method="HC1").results

    exog = np.column_stack([
        np.ones(len(df)),
        -(df["x"] ** 2),
        df["x"] * (2.0 ** -1),
        df["a"] ** (df["b"] ** df["c"]),
    ])
    X = np.column_stack([exog, df["d"].to_numpy()])
    Z = np.column_stack([exog, df["z"].to_numpy()])
    Pz = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    beta = np.linalg.solve(X.T @ Pz @ X, X.T @ Pz @ df["y"].to_numpy())
    # Duck2SLS orders endogenous before or after exog according to coef_names
    got = dict(zip(res.coef_names, np.ravel(res.coefficients)))
    expected = {
        "Intercept": beta[0],
        "-x^2": beta[1],
        "x * 2^-1": beta[2],
        "a^b^c": beta[3],
        "d": beta[4],
    }
    for k, v in expected.items():
        np.testing.assert_allclose(got[k], v, rtol=1e-10)
