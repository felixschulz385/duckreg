"""2SLS on both engines against pyfixest, and the collinear cases."""

import warnings

import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg

pf = pytest.importorskip("pyfixest")


def _frame(n=1200, seed=11):
    rng = np.random.default_rng(seed)
    f1, f2, f3 = rng.integers(0, 30, n), rng.integers(0, 12, n), rng.integers(0, 7, n)
    z1, z2, z3, x, v = rng.normal(size=(5, n))
    d1 = z1 + 0.5 * z2 + v + x + 0.1 * (f1 % 3)
    d2 = z2 - 0.3 * z1 + 0.4 * v + z3 + rng.normal(size=n)
    y = 1 + d1 - 0.5 * d2 + x + v + rng.normal(size=n) + 0.2 * (f1 % 7) + 0.1 * f2
    return pd.DataFrame(dict(
        y=y, d1=d1, d2=d2, x=x, z1=z1, z2=z2, z3=z3, f1=f1, f2=f2, f3=f3,
        c1=rng.integers(0, 25, n), c2=rng.integers(0, 18, n),
    ))


def _check(df, fe, iv, se, fitter, endog):
    """``iv`` is ``endog ~ instruments``; pyfixest takes one endogenous variable only,
    so with two the reference is the closed form on absorbed data."""
    model = duckreg(f"y ~ x | {fe or '0'} | ({iv})", data=df, se_method=se, fitter=fitter)
    if len(endog) == 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = pf.feols(f"y ~ x {'| ' + fe if fe else '| 0'} | {iv}", data=df, vcov=se)
        names = model.coef_names_
        np.testing.assert_allclose(model.point_estimate, ref.coef()[names], rtol=1e-7)
        np.testing.assert_allclose(model.se(), ref.se()[names], rtol=1e-6)
    return model


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se", ["iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
@pytest.mark.parametrize("fe", ["", "f1", "f1 + f2", "f1 + f2 + f3"])
@pytest.mark.parametrize("iv", ["d1 ~ z1", "d1 ~ z1 + z2 + z3"])
def test_one_endogenous_matches_pyfixest(fitter, se, fe, iv):
    _check(_frame(), fe, iv, se, fitter, ["d1"])


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("fe", ["", "f1", "f1 + f2", "f1 + f2 + f3"])
def test_two_endogenous_matches_closed_form(fitter, fe):
    df = _frame()
    model = _check(df, fe, "d1 + d2 ~ z1 + z2 + z3", "HC1", fitter, ["d1", "d2"])
    cols = ["y", "x", "d1", "d2", "z1", "z2", "z3"]
    data = df[cols].to_numpy()
    if fe:  # least-squares dummy variables
        dummies = np.column_stack(
            [np.ones(len(df))]
            + [pd.get_dummies(df[f], drop_first=True).to_numpy(float) for f in fe.split(" + ")]
        )
        data = data - dummies @ np.linalg.lstsq(dummies, data, rcond=None)[0]
        const = np.empty((len(df), 0))
    else:
        const = np.ones((len(df), 1))
    y = data[:, 0]
    X = np.column_stack([const, data[:, [1, 2, 3]]])
    Z = np.column_stack([const, data[:, [1, 4, 5, 6]]])
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    bread = np.linalg.inv(Xhat.T @ Xhat)
    beta = bread @ (Xhat.T @ y)
    np.testing.assert_allclose(model.point_estimate, beta, rtol=1e-7)
    scores = Xhat * (y - X @ beta)[:, None]
    absorbed = sum(df[f].nunique() for f in fe.split(" + ")) - fe.count("+") if fe else 0
    ssc = len(df) / (len(df) - X.shape[1] - absorbed)
    np.testing.assert_allclose(model.se(), np.sqrt(ssc * np.diag(bread @ scores.T @ scores @ bread)), rtol=1e-6)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("fe", ["", "f1 + f2"])
def test_large_mean_regressor(fitter, fe):
    df = _frame()
    shifted = df.assign(x=df.x + 1e8)
    a = duckreg(f"y ~ x | {fe or '0'} | (d1 ~ z1)", data=df, se_method={"CRV1": "c1"}, fitter=fitter)
    b = duckreg(f"y ~ x | {fe or '0'} | (d1 ~ z1)", data=shifted, se_method={"CRV1": "c1"}, fitter=fitter)
    np.testing.assert_allclose(b.coef()[["x", "d1"]], a.coef()[["x", "d1"]], rtol=1e-6)
    np.testing.assert_allclose(b.se()[["x", "d1"]], a.se()[["x", "d1"]], rtol=1e-5)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_collinear_and_absorbed_instruments_are_dropped(fitter):
    df = _frame()
    df["copy"] = 2 * df.z1
    df["absorbed"] = df.f1 * 1.0
    for fe, extra in (("", "copy"), ("f1", "absorbed")):
        base = duckreg(f"y ~ x | {fe or '0'} | (d1 ~ z1)", data=df, fitter=fitter)
        with pytest.warns(UserWarning, match=f"dropped: \\['{extra}'\\]"):
            model = duckreg(f"y ~ x | {fe or '0'} | (d1 ~ z1 + {extra})", data=df, fitter=fitter)
        assert model.dropped_collinear == [extra]
        assert model.first_stage["d1"].instrument_names == ["z1"]
        np.testing.assert_allclose(model.point_estimate, base.point_estimate, rtol=1e-10)
        np.testing.assert_allclose(model.se(), base.se(), rtol=1e-10)
