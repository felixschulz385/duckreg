"""Regression tests for audit batch v07-1."""
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg

FITTERS = ["numpy", "duckdb"]


def _frame(n=600, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "g": r.integers(0, 20, n),
        "x": r.uniform(1, 5, n),
        "z": r.normal(size=n),
        "w": r.normal(size=n),
    })
    df["m"] = np.exp(0.2 * df.x + 0.3 * r.normal(size=n))
    df["y"] = 1 + df.x + np.log(df.x) + 0.5 * df.m + df.x * df.z + r.normal(size=n)
    return df


def _ols(y, cols, g=None):
    """lstsq slopes; with groups, within-transformed, else with intercept."""
    X = np.column_stack(cols).astype(float)
    y = np.asarray(y, dtype=float)
    if g is None:
        return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]
    d = pd.DataFrame(np.c_[y, X])
    d = (d - d.groupby(np.asarray(g)).transform("mean")).to_numpy()
    return np.linalg.lstsq(d[:, 1:], d[:, 0], rcond=None)[0]


def _coefs(model):
    return dict(zip(model.results.coef_names, np.ravel(model.results.coefficients)))


# ---------------------------------------------------------------- F1: terms

F1_CASES = {
    "y ~ x + log(x)": lambda d: [d.x, np.log(d.x)],
    "y ~ log(x+1) + log(x+2)": lambda d: [np.log(d.x + 1), np.log(d.x + 2)],
    "y ~ x:z + log(x):z": lambda d: [d.x * d.z, np.log(d.x) * d.z],
    "y ~ log(x):z + x:z": lambda d: [np.log(d.x) * d.z, d.x * d.z],
    "y ~ x*z + log(x)*z": lambda d: [d.x, d.z, np.log(d.x), d.x * d.z, np.log(d.x) * d.z],
    "y ~ x + x": lambda d: [d.x],
    "y ~ x:z + x:z": lambda d: [d.x * d.z],
}


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("fe", [False, True])
@pytest.mark.parametrize("formula", F1_CASES)
def test_terms_differing_by_transform_are_kept(formula, fe, fitter):
    df = _frame()
    model = duckreg(formula + (" | g" if fe else ""), df, fitter=fitter)
    expected = _ols(df.y, F1_CASES[formula](df), df.g if fe else None)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)
    assert len(set(model.results.coef_names)) == len(expected)


def test_existing_coefficient_names_unchanged():
    df = _frame()
    assert list(_coefs(duckreg("y ~ x:z + log(x)", df))) == ["Intercept", "log(x)", "x_x_z"]
    assert list(_coefs(duckreg("y ~ log(x):z", df))) == ["Intercept", "x_x_z"]


@pytest.mark.parametrize("fitter", FITTERS)
def test_transformed_mediator_of_a_covariate(fitter):
    df = _frame()
    model = duckreg("y ~ m + via(log(m))", df, fitter=fitter)
    eff = model.mediation_results.effects
    a = _ols(np.log(df.m), [df.m])
    b = _ols(df.y, [df.m, np.log(df.m)])
    np.testing.assert_allclose(eff.direct, [b[1]], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(eff.indirect), [a[1] * b[2]], rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("role", ["instrument", "endogenous"])
def test_iv_with_level_and_log_of_one_column(role, fitter):
    df = _frame()
    formula = {
        "instrument": "y ~ x | 0 | (m ~ log(x))",
        "endogenous": "y ~ x | 0 | (log(x) ~ w + z)",
    }[role]
    exog, endog, inst = {
        "instrument": ([df.x], df.m, [np.log(df.x)]),
        "endogenous": ([df.x], np.log(df.x), [df.w, df.z]),
    }[role]
    Z = np.column_stack([np.ones(len(df)), *exog, *inst])
    fitted = Z @ np.linalg.lstsq(Z, endog, rcond=None)[0]
    expected = _ols(df.y, [*exog, fitted])
    model = duckreg(formula, df, fitter=fitter)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)
