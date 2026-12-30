"""Tests for hypothesis tests written as formulas (`fit.test(...)`)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from omnireg import ols
from omnireg.core.results import RegressionResults


def _deterministic_car_df() -> pd.DataFrame:
    """Same deterministic data used to generate the car/marginaleffects reference numbers."""
    i = np.arange(1, 31, dtype=float)
    x1 = (i % 7) / 3.0 + 1.0
    x2 = (i % 5) / 2.0 + 1.5
    x3 = ((i * 3) % 11) / 4.0 - 1.0
    y = 1.2 + 0.8 * x1 - 0.5 * x2 + 0.3 * x3 + ((i * 7) % 13 - 6) / 10.0 + 0.15 * np.sin(i)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


def _panel_df(seed: int = 123, n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = rng.integers(0, 30, size=n)
    t = rng.integers(1, 5, size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + 0.4 * u + rng.normal(scale=0.5, size=n)
    m = 0.5 * x1 + rng.normal(size=n)
    y = 1.0 + 1.5 * x1 - 0.7 * x2 + 0.4 * x3 + 0.9 * d + 0.6 * m + f / 30.0 + u
    grp = np.array([f"g{v % 4}" for v in f])
    return pd.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "x3": x3, "z": z, "d": d, "m": m, "f": f, "t": t, "grp": grp}
    )


EXPECTED_COLS = [
    "hypothesis", "estimate", "std_error", "statistic", "df1", "df2", "p_value", "ci_lower", "ci_upper"
]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_linear_and_joint_against_numpy(engine):
    df = _panel_df()
    fit = ols("y ~ x1 + x2 + x3", data=df, se_method="HC1", engine=engine)
    b = fit.results.coefficients.flatten()
    v = fit.results.vcov
    df2 = fit.results.df_t
    names = fit.results.coef_names
    idx = {name: i for i, name in enumerate(names)}

    # Single restriction matches tidy() row
    t_row = fit.test("x1 = 0")
    assert list(t_row.columns) == EXPECTED_COLS
    assert len(t_row) == 1
    tidy = fit.tidy()
    x1_row = tidy.loc[tidy["variable"] == "x1"].iloc[0]
    assert t_row.loc[0, "hypothesis"] == "x1 = 0"
    assert t_row.loc[0, "df1"] == 1
    assert t_row.loc[0, "df2"] == df2
    np.testing.assert_allclose(t_row.loc[0, "estimate"], x1_row["estimate"], rtol=1e-12)
    np.testing.assert_allclose(t_row.loc[0, "std_error"], x1_row["std_error"], rtol=1e-12)
    np.testing.assert_allclose(t_row.loc[0, "statistic"], x1_row["t_stat"], rtol=1e-12)
    np.testing.assert_allclose(t_row.loc[0, "p_value"], x1_row["p_value"], rtol=1e-12)
    np.testing.assert_allclose(t_row.loc[0, "ci_lower"], x1_row["ci_lower"], rtol=1e-12)
    np.testing.assert_allclose(t_row.loc[0, "ci_upper"], x1_row["ci_upper"], rtol=1e-12)

    # Custom confidence level
    t90 = fit.test("x1 = 0", level=0.90)
    crit = stats.t.ppf(0.95, df2)
    np.testing.assert_allclose(t90.loc[0, "ci_lower"], x1_row["estimate"] - crit * x1_row["std_error"], rtol=1e-12)
    np.testing.assert_allclose(t90.loc[0, "ci_upper"], x1_row["estimate"] + crit * x1_row["std_error"], rtol=1e-12)

    # Linear combination: 2*x1 + x2 = 1
    r_lin = np.zeros(len(names))
    r_lin[idx["x1"]] = 2.0
    r_lin[idx["x2"]] = 1.0
    est = r_lin @ b - 1.0
    se = np.sqrt(r_lin @ v @ r_lin)
    res_lin = fit.test("2*x1 + x2 = 1")
    np.testing.assert_allclose(res_lin.loc[0, "estimate"], est, rtol=1e-12)
    np.testing.assert_allclose(res_lin.loc[0, "std_error"], se, rtol=1e-12)
    np.testing.assert_allclose(res_lin.loc[0, "statistic"], est / se, rtol=1e-12)

    # Joint test via chain and via comma list against R b, R V R'
    R = np.zeros((2, len(names)))
    R[0, idx["x1"]] = 1.0
    R[0, idx["x2"]] = -1.0
    R[1, idx["x2"]] = 1.0
    R[1, idx["x3"]] = -1.0
    g = R @ b
    f_stat = float(g @ np.linalg.inv(R @ v @ R.T) @ g / 2.0)
    p_val = float(stats.f.sf(f_stat, 2, df2))

    for hyp in ("x1 = x2 = x3", "x1 - x2 = 0, x2 - x3 = 0"):
        j = fit.test(hyp)
        assert j.loc[0, "df1"] == 2
        assert np.isnan(j.loc[0, "estimate"])
        assert np.isnan(j.loc[0, "std_error"])
        assert np.isnan(j.loc[0, "ci_lower"])
        assert np.isnan(j.loc[0, "ci_upper"])
        np.testing.assert_allclose(j.loc[0, "statistic"], f_stat, rtol=1e-11)
        np.testing.assert_allclose(j.loc[0, "p_value"], p_val, rtol=1e-11)

    # No hypothesis: all non-intercept coefficients jointly
    all_res = fit.test()
    assert all_res.loc[0, "hypothesis"] == "all coefficients = 0"
    assert all_res.loc[0, "df1"] == 3
    R_all = np.eye(len(names))[1:]
    g_all = R_all @ b
    f_all = float(g_all @ np.linalg.inv(R_all @ v @ R_all.T) @ g_all / 3.0)
    np.testing.assert_allclose(all_res.loc[0, "statistic"], f_all, rtol=1e-11)


def test_against_car_and_marginaleffects_reference():
    # Reference generated with car 3.1.5 and marginaleffects 1.0.0 on _deterministic_car_df()
    # using lm(y ~ x1 + x2 + x3, data = df) (iid standard errors, df.residual = 26).
    df = _deterministic_car_df()
    fit = ols("y ~ x1 + x2 + x3", data=df, se_method="iid", engine="memory")

    # car::linearHypothesis (v3.1.5)
    r1 = fit.test("x1 = x2")
    np.testing.assert_allclose(r1.loc[0, "statistic"] ** 2, 77.540948816440633, rtol=1e-10)
    np.testing.assert_allclose(r1.loc[0, "p_value"], 2.7938324522213179e-09, rtol=1e-9)

    r2 = fit.test("x1 = 0, x2 = 0")
    np.testing.assert_allclose(r2.loc[0, "statistic"], 39.322147171521493, rtol=1e-10)
    np.testing.assert_allclose(r2.loc[0, "p_value"], 1.3751539647585098e-08, rtol=1e-9)

    r3 = fit.test("2*x1 + x2 = 1, x2 = x3")
    np.testing.assert_allclose(r3.loc[0, "statistic"], 17.997592535368288, rtol=1e-10)
    np.testing.assert_allclose(r3.loc[0, "p_value"], 1.2416524020428782e-05, rtol=1e-9)

    r4 = fit.test()
    np.testing.assert_allclose(r4.loc[0, "statistic"], 27.474992000592568, rtol=1e-10)
    np.testing.assert_allclose(r4.loc[0, "p_value"], 3.1981219049205316e-08, rtol=1e-9)

    # marginaleffects::hypotheses (v1.0.0); numerical delta method agrees to ~1e-6+
    me_cases = [
        ("x1 / x2 = 1", -2.5782214119427911, 0.43724751487976782, -5.8964804240265103, 3.2166418774776072e-06, -3.4769965507515912, -1.679446273133991),
        ("x1 * x2 + x3 = 0.5", -0.5001524276712096, 0.11183051254745183, -4.472414695041171, 0.00013529334824994175, -0.73002333835101796, -0.27028151699140124),
        ("exp(x3) - x1^2 = 0", 0.86549968071573402, 0.1947243428082934, 4.4447431083016706, 0.0001455322880951213, 0.46523806165290038, 1.2657612997785677),
        ("x1 = x2", 1.2250029768576565, 0.13911424011242909, 8.8057338764718533, 2.7938323504371649e-09, 0.93904956097212522, 1.5109563927431877),
    ]
    for hyp, est, se, stat, p, lo, hi in me_cases:
        res = fit.test(hyp).iloc[0]
        np.testing.assert_allclose(res["estimate"], est, rtol=1e-7)
        np.testing.assert_allclose(res["std_error"], se, rtol=1e-5)
        np.testing.assert_allclose(res["statistic"], stat, rtol=1e-5)
        np.testing.assert_allclose(res["p_value"], p, rtol=1e-4)
        np.testing.assert_allclose(res["ci_lower"], lo, rtol=1e-5)
        np.testing.assert_allclose(res["ci_upper"], hi, rtol=1e-5)


def test_nonlinear_delta_method_by_hand():
    df = _panel_df()
    fit = ols("y ~ x1 + x2 + x3", data=df, se_method="HC1")
    b = fit.results.coefficients.flatten()
    v = fit.results.vcov
    idx = {name: i for i, name in enumerate(fit.results.coef_names)}
    b1, b2 = b[idx["x1"]], b[idx["x2"]]

    # x1 / x2 = 1
    grad = np.zeros(len(b))
    grad[idx["x1"]] = 1.0 / b2
    grad[idx["x2"]] = -b1 / (b2 ** 2)
    est = b1 / b2 - 1.0
    se = float(np.sqrt(grad @ v @ grad))
    res = fit.test("x1 / x2 = 1").iloc[0]
    np.testing.assert_allclose(res["estimate"], est, rtol=1e-12)
    np.testing.assert_allclose(res["std_error"], se, rtol=1e-12)
    np.testing.assert_allclose(res["statistic"], est / se, rtol=1e-12)

    # Intercept alias (Intercept) works
    ri = fit.test("(Intercept) = 0").iloc[0]
    ri2 = fit.test("Intercept = 0").iloc[0]
    np.testing.assert_allclose(ri["statistic"], ri2["statistic"], rtol=1e-12)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_factor_terms_fe_clusters_2sls_and_mundlak(engine):
    df = _panel_df()

    # Factor terms: i(t), C(t, ref=1), plain text column name, i(t, x1)
    fit_f = ols("y ~ x1 + i(t, ref=1) + grp", data=df, se_method="HC1", engine=engine)
    assert "i(t)" in fit_f.results.factor_terms
    assert "i(grp)" in fit_f.results.factor_terms
    res_t = fit_f.test("i(t) = 0").iloc[0]
    res_c = fit_f.test("C(t, ref = 1) = 0").iloc[0]
    assert res_t["df1"] == 3
    np.testing.assert_allclose(res_t["statistic"], res_c["statistic"], rtol=1e-12)
    res_grp = fit_f.test("grp = 0").iloc[0]
    assert res_grp["df1"] == 3
    manual_grp = fit_f.test("grp::g1 = 0, grp::g2 = 0, grp::g3 = 0").iloc[0]
    np.testing.assert_allclose(res_grp["statistic"], manual_grp["statistic"], rtol=1e-12)

    fit_int = ols("y ~ i(t, x1)", data=df, se_method="HC1", engine=engine)
    assert fit_int.test("i(t, x1) = 0").iloc[0]["df1"] == 4

    # Fixed effects + clustered SEs
    fit_fe = ols("y ~ x1 + x2 + x3 | f", data=df, se_method={"CRV1": "f"}, engine=engine)
    r_fe = fit_fe.test("x1 = x2, x3 = 0").iloc[0]
    assert r_fe["df1"] == 2
    assert r_fe["df2"] == 29

    # 2SLS second stage and first stage
    fit_iv = ols("y ~ x1 + x2 | f | d ~ z + x3", data=df, se_method={"CRV1": "f"}, engine=engine)
    assert fit_iv.test("d = x1").iloc[0]["df1"] == 1
    fs = fit_iv.first_stage["d"]
    fs_res = fs.test("z = 0, x3 = 0").iloc[0]
    assert fs_res["df1"] == 2
    np.testing.assert_allclose(fs_res["statistic"], fs.f_statistic, rtol=1e-10)

    # Balanced-panel Mundlak: group means are hidden, so hypothesis=None tests slopes only
    rows = []
    rng = np.random.default_rng(7)
    for unit in range(20):
        for period in range(5):
            x1 = rng.normal()
            x2 = rng.normal()
            rows.append({"unit": unit, "period": period, "x1": x1, "x2": x2, "y": unit * 0.2 + x1 - x2 + rng.normal()})
    bal = pd.DataFrame(rows)
    fit_m = ols("y ~ x1 + x2 | unit", data=bal, fe_method="mundlak", se_method={"CRV1": "unit"}, engine=engine)
    m_res = fit_m.test().iloc[0]
    assert m_res["df1"] == 2
    np.testing.assert_allclose(m_res["statistic"], fit_m.test("x1 = 0, x2 = 0").iloc[0]["statistic"], rtol=1e-12)


def test_df_t_none_zero_se_and_errors():
    # df_t=None uses normal (q=1) and chi-squared (q>1)
    rr = RegressionResults(
        coefficients=np.array([[2.0], [3.0]]),
        coef_names=["x1", "x2"],
        vcov=np.diag([1.0, 4.0]),
        df_t=None,
    )
    r1 = rr.test("x1 = 0").iloc[0]
    assert np.isnan(r1["df2"])
    np.testing.assert_allclose(r1["p_value"], 2 * stats.norm.sf(2.0), rtol=1e-12)
    r2 = rr.test().iloc[0]
    assert np.isnan(r2["df2"])
    np.testing.assert_allclose(r2["statistic"], (4.0 + 2.25) / 2.0, rtol=1e-12)
    np.testing.assert_allclose(r2["p_value"], stats.chi2.sf(4.0 + 2.25, 2), rtol=1e-12)

    # df_t <= 0 gives NaN p_value and CI
    rr0 = RegressionResults(
        coefficients=np.array([[2.0], [3.0]]),
        coef_names=["x1", "x2"],
        vcov=np.diag([1.0, 4.0]),
        df_t=0,
    )
    assert np.isnan(rr0.test("x1 = 0").iloc[0]["p_value"])
    assert np.isnan(rr0.test("x1 = 0").iloc[0]["ci_lower"])
    assert np.isnan(rr0.test().iloc[0]["p_value"])

    # Zero SE gives missing statistic and p-value
    rz = RegressionResults(
        coefficients=np.array([[2.0]]), coef_names=["x1"], vcov=np.array([[0.0]]), df_t=10
    ).test("x1 = 0").iloc[0]
    assert np.isnan(rz["statistic"]) and np.isnan(rz["p_value"])

    # Invalid level
    with pytest.raises(ValueError, match="level"):
        rr.test("x1 = 0", level=1.5)

    # No covariance matrix
    df = _panel_df()
    fit_none = ols("y ~ x1 + x2", data=df, se_method="none")
    with pytest.raises(ValueError, match="no covariance matrix"):
        fit_none.test("x1 = 0")

    # Mediation not supported
    fit_med = ols("y ~ x1 + via(m)", data=df, se_method="HC1")
    with pytest.raises(NotImplementedError, match="not supported for mediation models"):
        fit_med.test("x1 = 0")

    # Too few clusters -> singular RVR'
    df_2c = df.copy()
    df_2c["c2"] = df_2c["f"] % 2
    fit_2c = ols("y ~ x1 + x2 + x3", data=df_2c, se_method={"CRV1": "c2"})
    with pytest.raises(ValueError, match="too few clusters"):
        fit_2c.test("x1 = 0, x2 = 0, x3 = 0")

    # Unknown name, dropped collinear, no coef, repeating restrictions, syntax error
    df_col = df.copy()
    df_col["x1_dup"] = 2.0 * df_col["x1"]
    with pytest.warns(UserWarning, match="collinear"):
        fit_col = ols("y ~ x1 + x1_dup + x2", data=df_col, se_method="HC1")
    with pytest.raises(ValueError, match="nope"):
        fit_col.test("nope = 0")
    with pytest.raises(ValueError, match="collinear"):
        fit_col.test("x1_dup = 0")
    with pytest.raises(ValueError, match="no coefficient"):
        fit_col.test("1 = 0")
    with pytest.raises(ValueError, match="repeat|rank"):
        fit_col.test("x1 = 0, 2 * x1 = 0")
    with pytest.raises(ValueError, match="position"):
        fit_col.test("x1 = ")

    # All coefficients of factor dropped -> error
    df_fd = df.copy()
    with pytest.warns(UserWarning, match="collinear"):
        fit_fd = ols("y ~ x1 + i(t) | t", data=df_fd, se_method="HC1")
    with pytest.raises(ValueError, match="collinear"):
        fit_fd.test("i(t) = 0")


def test_joint_against_pyfixest():
    pf = pytest.importorskip("pyfixest")
    df = _panel_df()
    fit = ols("y ~ x1 + x2 + x3 | f", data=df, se_method={"CRV1": "f"})
    pf_fit = pf.feols("y ~ x1 + x2 + x3 | f", data=df, vcov={"CRV1": "f"})
    want, got = pf_fit.wald_test(), fit.test().iloc[0]
    np.testing.assert_allclose([got["statistic"], got["p_value"]], [want.stat, want.pvalue], rtol=1e-6, atol=1e-12)

    # pyfixest reports q * F and a chi-squared p-value for other restrictions
    R = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    want = pf_fit.wald_test(R=R, q=np.zeros(2), distribution="chi2")
    np.testing.assert_allclose(2 * fit.test("x1 = x2, x3 = 0").iloc[0]["statistic"], want.stat, rtol=1e-6)
