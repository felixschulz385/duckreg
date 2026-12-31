"""Fit statistics against dense regressions with dummies, and the level of confidence intervals."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm as stats_norm, t as stats_t

from omnireg import ols


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 1_500
    f, t = rng.integers(0, 30, n), rng.integers(0, 8, n)
    x, z, u = rng.normal(size=(3, n))
    d = z + 0.5 * u + rng.normal(size=n)
    k = rng.integers(0, 4, n)
    y = 5 + x + 0.5 * d + 0.3 * k + f / 10 + rng.normal(size=8)[t] + u
    return pd.DataFrame(dict(y=y, x=x, z=z, d=d, k=k, m=0.6 * x + rng.normal(size=n), f=f, t=t))


def expected(df, exog, endog=(), instruments=(), effects=(), intercept=True, y="y"):
    n, out = len(df), df[y].to_numpy()
    dummies = [pd.get_dummies(df[e], dtype=float).to_numpy()[:, int(i > 0):] for i, e in enumerate(effects)]
    base = np.hstack(dummies) if effects else np.ones((n, int(intercept)))
    exog, endog, instruments = (df[list(c)].to_numpy(float) for c in (exog, endog, instruments))
    X = np.hstack([base, exog, endog])
    Z = np.hstack([base, exog, instruments])

    def project(W, v):
        return W @ np.linalg.lstsq(W, v, rcond=None)[0]

    fitted = project(Z, X) if endog.shape[1] else X  # R² of 2SLS is that of the second stage
    b = np.linalg.lstsq(fitted, out, rcond=None)[0]
    ssr = np.sum((out - fitted @ b) ** 2)
    tss = np.sum((out - out.mean()) ** 2)
    df_null = n - int(intercept or bool(effects))
    stats = dict(rmse=np.sqrt(np.mean((out - X @ b) ** 2)), r2=1 - ssr / tss,
                 adj_r2=1 - ssr / tss * df_null / (n - X.shape[1]))
    if not endog.shape[1]:
        k = X.shape[1]
        loglik = stats_norm.logpdf(out - X @ b, scale=np.sqrt(ssr / n)).sum()
        stats.update(loglik=loglik, aic=2 * k - 2 * loglik, bic=np.log(n) * k - 2 * loglik)
    if effects:
        within, df_fe = np.sum((out - project(base, out)) ** 2), n - base.shape[1]
        stats.update(within_r2=1 - ssr / within, adj_within_r2=1 - ssr / within * df_fe / (n - X.shape[1]))
    return stats


def check(got, want):
    assert got.keys() == want.keys()
    for name in want:
        assert got[name] == pytest.approx(want[name], rel=1e-7), name


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("formula, args", [
    ("y ~ x + d", dict(exog=["x", "d"])),
    ("y ~ k", dict(exog=["k"])),  # compressed
    ("y ~ 0 + x + d", dict(exog=["x", "d"], intercept=False)),
    ("y ~ x + d | f", dict(exog=["x", "d"], effects=["f"])),
    ("y ~ x + d | f + t", dict(exog=["x", "d"], effects=["f", "t"])),
    ("y ~ x | 0 | (d ~ z)", dict(exog=["x"], endog=["d"], instruments=["z"])),
    ("y ~ 0 + x | 0 | (d ~ z)", dict(exog=["x"], endog=["d"], instruments=["z"], intercept=False)),
    ("y ~ x | f + t | (d ~ z)", dict(exog=["x"], endog=["d"], instruments=["z"], effects=["f", "t"])),
])
def test_matches_dense_regression(data, formula, args, engine):
    want = expected(data, **args)
    for se_method in ("HC1", "none"):
        check(ols(formula, data, se_method=se_method, engine=engine).results.fit_stats, want)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_every_equation_has_them(data, engine):
    iv = ols("y ~ x | f | (d ~ z)", data, engine=engine)
    check(iv.first_stage["d"].results.fit_stats, expected(data, ["x", "z"], effects=["f"], y="d"))
    med = ols("y ~ x + via(m) | f", data, engine=engine).as_dict()["equations"]
    check(med["mediator:m"]["fit_stats"], expected(data, ["x"], effects=["f"], y="m"))
    check(med["outcome"]["fit_stats"], expected(data, ["x", "m"], effects=["f"]))


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_edge_cases(data, engine):
    collinear = data.assign(x2=2 * data.x, flat=3.0, by_f=data.f * 1.5)
    with pytest.warns(UserWarning, match="collinear"):
        got = ols("y ~ x + x2 + d | f", collinear, engine=engine).results.fit_stats
    check(got, expected(data, ["x", "d"], effects=["f"]))
    flat = ols("flat ~ x", collinear, engine=engine).results.fit_stats
    assert flat["rmse"] == pytest.approx(0, abs=1e-12) and np.isnan(flat["r2"])
    absorbed = ols("by_f ~ x | f", collinear, engine=engine).results.fit_stats
    assert absorbed["r2"] == pytest.approx(1) and np.isnan(absorbed["within_r2"])


def test_shown_in_the_summary_and_left_out_for_mundlak(data):
    model = ols("y ~ x | f", data)
    assert "Within R2: " in model.summary() and "Within R2: " in str(model.results.to_string())
    balanced = pd.DataFrame(dict(u=np.repeat(range(50), 4), y=data.y[:200], x=data.x[:200]))
    mundlak = ols("y ~ x | u", balanced, fe_method="mundlak", se_method={"CRV1": "u"})
    assert mundlak.results.fit_stats == {} and "RMSE" not in mundlak.summary()


def test_level_of_confidence_intervals(data):
    model = ols("y ~ x | f", data)
    half = stats_t.ppf(0.95, model.results.df_t) * model.results.se()["x"]
    want = [model.coef()["x"] - half, model.coef()["x"] + half]
    assert model.confint(level=0.9).loc["x"].tolist() == pytest.approx(want)
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.confint(level=95)
