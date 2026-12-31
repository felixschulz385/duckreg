"""Models without an intercept, against closed forms."""

import numpy as np
import pandas as pd
import pytest

from omnireg import DuckMediation, ols
from omnireg.utils.formula_parser import FormulaParser


@pytest.mark.parametrize(("formula_str", "expected_covs"), [
    ("y ~ 0 + x", ["x"]),
    ("y ~ x + 0", ["x"]),
    ("y ~ x - 1", ["x"]),
    ("y ~ x1 + x2 - 1", ["x1", "x2"]),
    ("y ~ -1 + x", ["x"]),
    ("y ~ x -1 | fe", ["x"]),
])
def test_no_intercept_formulas_parse_cleanly(formula_str, expected_covs):
    parsed = FormulaParser().parse(formula_str)
    assert parsed.has_intercept is False
    assert parsed.get_covariate_names() == expected_covs


def test_allowed_zero_and_minus_one_inside_parens_or_fe():
    parser = FormulaParser()
    f1 = parser.parse("y ~ (x - 1)")
    assert len(f1.covariates) == 1
    f2 = parser.parse("y ~ I(x - 1)")
    assert len(f2.covariates) == 1
    f3 = parser.parse("y ~ log(x + 1)")
    assert len(f3.covariates) == 1
    f4 = parser.parse("y ~ x | 0 | (d ~ z)")
    assert f4.fixed_effects == ()
    assert [v.name for v in f4.endogenous] == ["d"]
    f5 = parser.parse("y ~ (x == 0)")
    assert len(f5.covariates) == 1

    # End-to-end check on data
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        "x": [1.0, 2.0, 3.0, 0.0, 5.0],
    })
    m = ols("y ~ (x == 0)", data=df, vcov="iid")
    assert np.all(np.isfinite(m.coef().to_numpy()))


@pytest.mark.parametrize(
    ("formula_str", "expected_has_intercept", "expected_covs"),
    [
        ("y ~ 0 + x", False, ["x"]),
        ("y ~ x + 0", False, ["x"]),
        ("y ~ x - 1", False, ["x"]),
        ("y ~ x1 + x2 - 1", False, ["x1", "x2"]),
        ("y ~ -1 + x", False, ["x"]),
        ("y ~ x - 1 + z", False, ["x", "z"]),
        ("y ~ (x - 1) - 1", False, ["(x - 1)"]),
        ("y ~ 1 + x - 1", False, ["x"]),
        ("y ~ 0 + 1 + x", True, ["_intercept", "x"]),
        ("y ~ x - 1.5", True, ["x - 1.5"]),
        ("y ~ x - 10", True, ["x - 10"]),
        ("y ~ 1e-1 + x", True, ["1e-1", "x"]),
        ("y ~ 1.e-1 + x", True, ["1.e-1", "x"]),
        ("y ~ (x - 1)", True, ["(x - 1)"]),
        ("y ~ I(x - 1)", True, ["x - 1"]),
        ("y ~ (x == 0)", True, ["(x == 0)"]),
        ("y ~ x | 0 | (d ~ z)", True, ["x"]),
    ],
)
def test_formula_parsing_edge_cases(formula_str, expected_has_intercept, expected_covs):
    parsed = FormulaParser().parse(formula_str)
    assert parsed.has_intercept is expected_has_intercept
    assert parsed.get_covariate_names() == expected_covs


@pytest.mark.parametrize("empty_formula", ["y ~ 1 - 1", "y ~ 0", "y ~ -1"])
def test_empty_no_intercept_formulas_raise(empty_formula):
    with pytest.raises(ValueError, match="no regressors and no intercept"):
        FormulaParser().parse(empty_formula)


def _manual_ols_no_intercept(X: np.ndarray, y: np.ndarray, vcov, clusters=None):
    """Exact closed-form OLS and SEs without an intercept."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta

    if vcov == "iid":
        sigma2 = float((u @ u) / (n - 1))
        ssc = (n - 1) / (n - k)
        vcov = ssc * XtX_inv * sigma2
    elif vcov in ("HC1", "HC2", "HC3"):
        ssc = n / (n - k)
        if vcov == "HC1":
            scale = np.ones(n)
        else:
            h = np.sum((X @ XtX_inv) * X, axis=1)
            denom = np.maximum(1.0 - h, 1e-10)
            scale = 1.0 / (denom if vcov == "HC2" else denom ** 2)
        Xw = X * (u * np.sqrt(scale))[:, None]
        meat = Xw.T @ Xw
        vcov = ssc * (XtX_inv @ meat @ XtX_inv)
    elif isinstance(vcov, dict) and "CRV1" in vcov:
        scores = X * u[:, None]
        if len(clusters) == 1:
            c = pd.Series(clusters[0])
            S = pd.DataFrame(scores).groupby(c, sort=False).sum().to_numpy()
            G = len(S)
            ssc = ((n - 1) / (n - k)) * (G / (G - 1))
            vcov = ssc * (XtX_inv @ (S.T @ S) @ XtX_inv)
        else:
            c1, c2 = pd.Series(clusters[0]), pd.Series(clusters[1])
            c12 = pd.Series(list(zip(clusters[0], clusters[1])))
            S1 = pd.DataFrame(scores).groupby(c1, sort=False).sum().to_numpy()
            S2 = pd.DataFrame(scores).groupby(c2, sort=False).sum().to_numpy()
            S12 = pd.DataFrame(scores).groupby(c12, sort=False).sum().to_numpy()
            G_min = min(len(S1), len(S2))
            ssc = ((n - 1) / (n - k)) * (G_min / (G_min - 1))
            meat = ssc * (S1.T @ S1 + S2.T @ S2 - S12.T @ S12)
            vcov = XtX_inv @ meat @ XtX_inv
    else:
        raise ValueError(f"Unsupported vcov: {vcov}")
    return beta, np.sqrt(np.diag(vcov))


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
@pytest.mark.parametrize(
    "vcov",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
@pytest.mark.parametrize("formula", ["y ~ 0 + x1 + x2", "y ~ x1 + x2 - 1"])
def test_pooled_ols_no_intercept_matches_closed_form(engine, compression, vcov, formula):
    rng = np.random.default_rng(407)
    n = 300
    x1 = rng.integers(-3, 4, size=n).astype(np.float64)
    x2 = rng.integers(-2, 3, size=n).astype(np.float64)
    c1 = rng.integers(0, 15, size=n)
    c2 = rng.integers(0, 12, size=n)
    y = 2.5 * x1 - 1.3 * x2 + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c1": c1, "c2": c2})

    m = ols(formula, data=df, vcov=vcov, engine=engine, compression=compression)
    assert list(m.coef_names_) == ["x1", "x2"]

    X = np.column_stack([x1, x2])
    clusters = None
    if isinstance(vcov, dict):
        clusters = [c1] if "+" not in vcov["CRV1"] else [c1, c2]
    ref_beta, ref_se = _manual_ols_no_intercept(X, y, vcov, clusters=clusters)

    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_pooled_ols_no_intercept_interactions_and_expressions(engine):
    rng = np.random.default_rng(408)
    n = 250
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.2 * x1 - 0.5 * x2 + 0.8 * (x1 * x2) + 0.6 * (x1 - 1.0) + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    m = ols("y ~ 0 + x1 * x2 + (x1 - 1)", data=df, vcov="HC1", engine=engine)
    assert "Intercept" not in m.coef_names_

    X = np.column_stack([x1, x2, x1 - 1.0, x1 * x2])
    ref_beta, ref_se = _manual_ols_no_intercept(X, y, "HC1")
    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-9)


@pytest.mark.parametrize("fe_method", ["demean", "mundlak"])
@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("no_int_formula", ["y ~ 0 + x | fe", "y ~ x - 1 | fe"])
def test_fe_no_intercept_matches_fe_with_intercept(fe_method, engine, no_int_formula):
    rng = np.random.default_rng(409)
    n_fe, n_per = 15, 10
    fe = np.repeat(np.arange(n_fe), n_per)
    x = rng.normal(size=n_fe * n_per)
    y = 1.0 + 2.2 * x + 0.5 * (fe % 5) + rng.normal(0.0, 0.3, size=n_fe * n_per)
    df = pd.DataFrame({"y": y, "x": x, "fe": fe})

    ref = ols("y ~ x | fe", data=df, fe_method=fe_method, engine=engine, vcov="HC1")
    m = ols(no_int_formula, data=df, fe_method=fe_method, engine=engine, vcov="HC1")

    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("fe_method", ["demean", "mundlak"])
@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_fe_zero_covariates_raises(fe_method, engine):
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "fe": [0, 0, 1, 1]})
    with pytest.raises(ValueError):
        ols("y ~ 0 | fe", data=df, fe_method=fe_method, engine=engine)


def _manual_2sls_no_intercept(
    X_actual: np.ndarray, Z: np.ndarray, y: np.ndarray, vcov, clusters=None
):
    """Exact closed-form 2SLS and SEs without an intercept."""
    n, k = X_actual.shape
    ZZ_inv = np.linalg.inv(Z.T @ Z)
    P_Z = Z @ ZZ_inv @ Z.T
    X_hat = P_Z @ X_actual
    bread = np.linalg.inv(X_hat.T @ X_hat)
    beta = bread @ (X_hat.T @ y)
    u = y - X_actual @ beta
    tXZ = X_hat.T @ Z
    tZX = Z.T @ X_hat

    if vcov == "iid":
        sigma2 = float((u @ u) / (n - 1))
        ssc = (n - 1) / (n - k)
        vcov = ssc * bread * sigma2
    elif vcov == "HC1":
        ssc = n / (n - k)
        Zw = Z * u[:, None]
        omega = Zw.T @ Zw
        meat = tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX
        vcov = ssc * (bread @ meat @ bread)
    elif isinstance(vcov, dict) and "CRV1" in vcov:
        scores_z = Z * u[:, None]
        if len(clusters) == 1:
            S = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            G = len(S)
            ssc = ((n - 1) / (n - k)) * (G / (G - 1))
            omega = S.T @ S
            meat = tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX
            vcov = ssc * (bread @ meat @ bread)
        else:
            S1 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            S2 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[1]), sort=False).sum().to_numpy()
            S12 = pd.DataFrame(scores_z).groupby(
                pd.Series(list(zip(clusters[0], clusters[1]))), sort=False
            ).sum().to_numpy()
            G_min = min(len(S1), len(S2))
            ssc = ((n - 1) / (n - k)) * (G_min / (G_min - 1))
            omega = S1.T @ S1 + S2.T @ S2 - S12.T @ S12
            meat = tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX
            vcov = ssc * (bread @ meat @ bread)
    else:
        raise ValueError(f"Unsupported vcov: {vcov}")
    return beta, np.sqrt(np.diag(vcov))


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
@pytest.mark.parametrize(
    ("formula", "has_exog"),
    [
        ("y ~ 0 + x | 0 | (d ~ z)", True),
        ("y ~ x - 1 | 0 | (d ~ z)", True),
        ("y ~ 0 | 0 | (d ~ z)", False),
    ],
)
def test_2sls_no_intercept_matches_closed_form(engine, vcov, formula, has_exog):
    rng = np.random.default_rng(410)
    n = 300
    c1 = rng.integers(0, 15, size=n)
    c2 = rng.integers(0, 12, size=n)
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.9 * z + (0.4 * x if has_exog else 0.0) + 0.5 * u + rng.normal(0.0, 0.3, size=n)
    y = 1.6 * d + (0.7 * x if has_exog else 0.0) + u
    df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z, "c1": c1, "c2": c2})

    m = ols(formula, data=df, vcov=vcov, engine=engine)
    expected_names = ["x", "d"] if has_exog else ["d"]
    assert list(m.coef_names_) == expected_names
    assert "Intercept" not in m.first_stage["d"].coef_names

    X_actual = np.column_stack([x, d]) if has_exog else d.reshape(-1, 1)
    Z = np.column_stack([x, z]) if has_exog else z.reshape(-1, 1)
    clusters = None
    if isinstance(vcov, dict):
        clusters = [c1] if "+" not in vcov["CRV1"] else [c1, c2]
    ref_beta, ref_se = _manual_2sls_no_intercept(X_actual, Z, y, vcov, clusters=clusters)

    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-9)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_2sls_fe_no_intercept_matches_fe_iv(engine):
    rng = np.random.default_rng(411)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x + 0.5 * u + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 1.5 * d - 0.4 * x + 0.3 * (fe % 5) + u
    df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z, "fe": fe})

    ref = ols("y ~ x | fe | (d ~ z)", data=df, vcov="HC1", engine=engine)
    m = ols("y ~ 0 + x | fe | (d ~ z)", data=df, vcov="HC1", engine=engine)
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}])
@pytest.mark.parametrize("formula", ["y ~ 0 + x + via(m1, m2)", "y ~ x + via(m1, m2) - 1"])
def test_mediation_no_intercept_numpy_and_duckdb_parity(vcov, formula):
    rng = np.random.default_rng(412)
    n = 300
    c1 = rng.integers(0, 15, size=n)
    x = rng.normal(size=n)
    m1 = 0.7 * x + rng.normal(0.0, 0.3, size=n)
    m2 = -0.5 * x + rng.normal(0.0, 0.3, size=n)
    y = 0.4 * x + 1.1 * m1 + 0.7 * m2 + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1})

    m_np = ols(formula, data=df, vcov=vcov, engine="memory")
    m_db = ols(formula, data=df, vcov=vcov, engine="duckdb")

    assert "Intercept" not in m_np.mediation_results.outcome_result.coef_names
    assert "Intercept" not in m_db.mediation_results.outcome_result.coef_names
    assert "Intercept" not in m_np.mediation_results.mediator_results["m1"].coef_names

    eff_np = m_np.mediation_results.effects
    eff_db = m_db.mediation_results.effects
    np.testing.assert_allclose(eff_db.direct, eff_np.direct, rtol=1e-10)
    np.testing.assert_allclose(eff_db.indirect, eff_np.indirect, rtol=1e-10)
    np.testing.assert_allclose(eff_db.total_indirect, eff_np.total_indirect, rtol=1e-10)
    np.testing.assert_allclose(eff_db.total, eff_np.total, rtol=1e-10)
    np.testing.assert_allclose(eff_db.direct_se, eff_np.direct_se, rtol=1e-9)
    np.testing.assert_allclose(eff_db.indirect_se, eff_np.indirect_se, rtol=1e-9)
    np.testing.assert_allclose(eff_db.total_indirect_se, eff_np.total_indirect_se, rtol=1e-9)
    np.testing.assert_allclose(eff_db.total_se, eff_np.total_se, rtol=1e-9)


def test_mediation_no_intercept_without_regressors_raises():
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "m1": [0.5, 1.0, 1.5]})
    with pytest.raises(ValueError, match="No-intercept mediation"):
        DuckMediation(
            db_name=":memory:",
            table_name="data",
            outcome="y",
            exposures=[],
            mediators=["m1"],
            has_intercept=False,
        )
