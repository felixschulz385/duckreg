"""Regression tests for Econometrics Audit Batch 4 (E2-followup, E4-followup, E6)."""

import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from duckreg import DuckMediation, duckreg
from duckreg.core.fitters.duckdb_fitter import DuckDBFitter
from duckreg.core.results import MediationEffects
from duckreg.core.vcov import VcovSpec
from duckreg.utils.formula_parser import FormulaParser


# ---------------------------------------------------------------------------
# Manual reference helpers (no-intercept OLS & 2SLS)
# ---------------------------------------------------------------------------

def _manual_ols_no_intercept(X: np.ndarray, y: np.ndarray, se_method, clusters=None):
    """Exact closed-form OLS and SEs without an intercept."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta

    if se_method == "iid":
        sigma2 = float((u @ u) / (n - 1))
        ssc = (n - 1) / (n - k)
        vcov = ssc * XtX_inv * sigma2
    elif se_method in ("HC1", "HC2", "HC3"):
        ssc = n / (n - k)
        if se_method == "HC1":
            scale = np.ones(n)
        else:
            h = np.sum((X @ XtX_inv) * X, axis=1)
            denom = np.maximum(1.0 - h, 1e-10)
            scale = 1.0 / (denom if se_method == "HC2" else denom ** 2)
        Xw = X * (u * np.sqrt(scale))[:, None]
        meat = Xw.T @ Xw
        vcov = ssc * (XtX_inv @ meat @ XtX_inv)
    elif isinstance(se_method, dict) and "CRV1" in se_method:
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
        raise ValueError(f"Unsupported se_method: {se_method}")
    return beta, np.sqrt(np.diag(vcov))


def _manual_2sls_no_intercept(
    X_actual: np.ndarray, Z: np.ndarray, y: np.ndarray, se_method, clusters=None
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

    if se_method == "iid":
        sigma2 = float((u @ u) / (n - 1))
        ssc = (n - 1) / (n - k)
        vcov = ssc * bread * sigma2
    elif se_method == "HC1":
        ssc = n / (n - k)
        Zw = Z * u[:, None]
        omega = Zw.T @ Zw
        meat = tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX
        vcov = ssc * (bread @ meat @ bread)
    elif isinstance(se_method, dict) and "CRV1" in se_method:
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
        raise ValueError(f"Unsupported se_method: {se_method}")
    return beta, np.sqrt(np.diag(vcov))


# ===========================================================================
# 1. E2-followup: Centered-X large-offset invariance
# ===========================================================================

@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
@pytest.mark.parametrize(
    "se_method",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
@pytest.mark.parametrize("x_shift", [1e8, 1e10])
def test_e2_large_offset_ols_parity_all_se_and_compressions(
    fitter, compression, se_method, x_shift
):
    rng = np.random.default_rng(401)
    n = 400
    # Use discrete integer z so compression=None actually forms multi-row strata.
    z = rng.integers(-5, 6, size=n).astype(np.float64)
    c1 = rng.integers(0, 20, size=n)
    c2 = rng.integers(0, 15, size=n)
    y_base = 2.0 + 1.75 * z + 0.3 * (c1 % 4) + rng.normal(0.0, 0.4, size=n)

    df_ref = pd.DataFrame({"y": y_base, "x": z, "c1": c1, "c2": c2})
    df_shifted = pd.DataFrame({
        "y": 1e8 + y_base,
        "x": x_shift + z,
        "c1": c1,
        "c2": c2,
    })

    m_ref = duckreg(
        "y ~ x", data=df_ref, se_method=se_method, fitter=fitter, compression=compression
    )
    m_sh = duckreg(
        "y ~ x", data=df_shifted, se_method=se_method, fitter=fitter, compression=compression
    )

    np.testing.assert_allclose(m_sh.coef()["x"], m_ref.coef()["x"], rtol=1e-7)
    np.testing.assert_allclose(m_sh.se()["x"], m_ref.se()["x"], rtol=1e-6)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
def test_e2_mixed_shifted_and_unit_scale_plus_constant_dropping(fitter, compression):
    rng = np.random.default_rng(402)
    n = 300
    z1 = rng.integers(-4, 5, size=n).astype(np.float64)
    z2 = rng.normal(size=n) if compression == -1 else rng.integers(-3, 4, size=n).astype(np.float64)
    y_base = 1.5 + 2.2 * z1 - 0.9 * z2 + rng.normal(0.0, 0.3, size=n)

    df_ref = pd.DataFrame({"y": y_base, "x1": z1, "x2": z2})
    df_mix = pd.DataFrame({
        "y": 1e8 + y_base,
        "x_const": np.full(n, 7.0),
        "x1": 1e9 + z1,
        "x2": z2,
    })

    m_ref = duckreg("y ~ x1 + x2", data=df_ref, se_method="HC3", fitter=fitter, compression=compression)
    with pytest.warns(UserWarning, match="x_const"):
        m_mix = duckreg(
            "y ~ x_const + x1 + x2",
            data=df_mix,
            se_method="HC3",
            fitter=fitter,
            compression=compression,
        )

    assert m_mix.results.dropped_collinear == ["x_const"]
    assert list(m_mix.coef_names_) == ["Intercept", "x1", "x2"]
    np.testing.assert_allclose(m_mix.coef()[["x1", "x2"]], m_ref.coef()[["x1", "x2"]], rtol=1e-7)
    np.testing.assert_allclose(m_mix.se()[["x1", "x2"]], m_ref.se()[["x1", "x2"]], rtol=1e-6)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_e2_all_slopes_constant_keeps_only_intercept(fitter):
    rng = np.random.default_rng(403)
    n = 120
    y = 1e8 + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "c1": np.full(n, 1e9), "c2": np.full(n, 1e9)})

    with pytest.warns(UserWarning, match="c1"):
        m = duckreg("y ~ c1 + c2", data=df, se_method="HC1", fitter=fitter, compression=-1)

    assert m._fitter_result.kept_indices == [0]
    assert list(m.coef_names_) == ["Intercept"]
    assert set(m.results.dropped_collinear) == {"c1", "c2"}
    np.testing.assert_allclose(m.coef()["Intercept"], float(np.mean(y)), rtol=1e-12)


@pytest.mark.parametrize("se_method", ["iid", "HC1", "HC2", "HC3"])
def test_e2_duckdb_legacy_sum_y_sq_only_table(se_method):
    rng = np.random.default_rng(404)
    n = 300
    z = rng.integers(-4, 5, size=n).astype(np.float64)
    y_base = 1.0 + 1.5 * z + rng.normal(0.0, 0.3, size=n)
    # Use moderate offset (1e5) where sum_y_sq - n*ybar^2 still retains float64 bits,
    # and match DuckDBFitter on a legacy table lacking sum_y_wss against reference.
    df = pd.DataFrame({"x": 1e9 + z, "y": 1e5 + y_base})

    conn = duckdb.connect()
    conn.register("raw_tbl", df)
    conn.execute(
        "CREATE TABLE legacy_comp AS "
        "SELECT x, COUNT(*) AS count, SUM(y) AS sum_y, SUM(y * y) AS sum_y_sq "
        "FROM raw_tbl GROUP BY x"
    )
    fitter = DuckDBFitter(conn=conn)
    fit_res = fitter.fit("legacy_comp", ["x"], "sum_y", weight_col="count", add_intercept=True)
    vcov, _, _ = fitter.fit_vcov(
        "legacy_comp",
        ["x"],
        "sum_y",
        weight_col="count",
        add_intercept=True,
        coefficients=fit_res.coefficients,
        vcov_spec=VcovSpec.build(se_method),
        existing_result=fit_res,
    )

    df_ref = pd.DataFrame({"x": z, "y": y_base})
    ref = duckreg("y ~ x", data=df_ref, se_method=se_method, fitter="numpy", compression=None)
    np.testing.assert_allclose(fit_res.coefficients[1], ref.coef()["x"], rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(vcov[1, 1]), ref.se()["x"], rtol=1e-4)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}])
def test_e2_2sls_shifted_exog_and_instrument(fitter, se_method):
    rng = np.random.default_rng(405)
    n = 400
    c1 = rng.integers(0, 20, size=n)
    z = rng.normal(size=n)
    w = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + 0.4 * w + 0.5 * u + rng.normal(0.0, 0.3, size=n)
    y = 1.5 + 1.4 * d - 0.6 * w + u

    df_ref = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "c1": c1})
    df_sh = pd.DataFrame({
        "y": 1e8 + y,
        "d": d,
        "w": 1e9 + w,
        "z": 1e9 + z,
        "c1": c1,
    })

    m_ref = duckreg("y ~ w | 0 | (d ~ z)", data=df_ref, se_method=se_method, fitter=fitter)
    m_sh = duckreg("y ~ w | 0 | (d ~ z)", data=df_sh, se_method=se_method, fitter=fitter)

    np.testing.assert_allclose(m_sh.coef()[["w", "d"]], m_ref.coef()[["w", "d"]], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()[["w", "d"]], m_ref.se()[["w", "d"]], rtol=1e-5)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}])
def test_e2_2sls_only_instrument_shifted(fitter, se_method):
    rng = np.random.default_rng(415)
    n = 400
    c1 = rng.integers(0, 20, size=n)
    z = rng.normal(size=n)
    w = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + 0.4 * w + 0.5 * u + rng.normal(0.0, 0.3, size=n)
    y = 1.5 + 1.4 * d - 0.6 * w + u

    df_ref = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "c1": c1})
    df_z_only = pd.DataFrame({"y": y, "d": d, "w": w, "z": 1e10 + z, "c1": c1})

    m_ref = duckreg("y ~ w | 0 | (d ~ z)", data=df_ref, se_method=se_method, fitter=fitter)
    m_z = duckreg("y ~ w | 0 | (d ~ z)", data=df_z_only, se_method=se_method, fitter=fitter)

    np.testing.assert_allclose(m_z.coef()[["w", "d"]], m_ref.coef()[["w", "d"]], rtol=1e-6)
    np.testing.assert_allclose(m_z.se()[["w", "d"]], m_ref.se()[["w", "d"]], rtol=1e-5)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}])
def test_e2_mundlak_shifted_regressor(fitter, se_method):
    rng = np.random.default_rng(416)
    n_u, n_t = 20, 12
    u = np.repeat(np.arange(n_u), n_t)
    t = np.tile(np.arange(n_t), n_u)
    z = rng.normal(size=n_u * n_t)
    y = 1.0 + 0.4 * (u % 5) + 1.8 * z + rng.normal(0.0, 0.3, size=n_u * n_t)

    df_ref = pd.DataFrame({"y": y, "x": z, "u": u, "t": t, "c1": u})
    df_sh = pd.DataFrame({"y": y, "x": 1e9 + z, "u": u, "t": t, "c1": u})

    m_ref = duckreg("y ~ x | u + t", data=df_ref, fe_method="mundlak", se_method=se_method, fitter=fitter)
    m_sh = duckreg("y ~ x | u + t", data=df_sh, fe_method="mundlak", se_method=se_method, fitter=fitter)

    np.testing.assert_allclose(m_sh.coef()["x"], m_ref.coef()["x"], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()["x"], m_ref.se()["x"], rtol=1e-5)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize(
    "se_method",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
def test_e2_mediation_shifted_exposure_multi_mediator(fitter, se_method):
    rng = np.random.default_rng(406)
    n = 400
    c1 = rng.integers(0, 20, size=n)
    c2 = rng.integers(0, 15, size=n)
    x = rng.normal(size=n)
    e1 = rng.normal(0.0, 0.3, size=n)
    e2 = rng.normal(0.0, 0.3, size=n) + 0.4 * e1
    m1 = 0.7 * x + e1
    m2 = -0.4 * x + e2
    y = 0.5 + 0.3 * x + 1.1 * m1 + 0.8 * m2 + rng.normal(0.0, 0.3, size=n)

    df_ref = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1, "c2": c2})
    df_sh = pd.DataFrame({"y": 1e8 + y, "x": 1e9 + x, "m1": m1, "m2": m2, "c1": c1, "c2": c2})

    m_ref = duckreg("y ~ x + via(m1, m2)", data=df_ref, se_method=se_method, fitter=fitter)
    m_sh = duckreg("y ~ x + via(m1, m2)", data=df_sh, se_method=se_method, fitter=fitter)

    eff_ref = m_ref.mediation_results.effects
    eff_sh = m_sh.mediation_results.effects
    np.testing.assert_allclose(eff_sh.direct, eff_ref.direct, rtol=1e-6)
    np.testing.assert_allclose(eff_sh.indirect, eff_ref.indirect, rtol=1e-6)
    np.testing.assert_allclose(eff_sh.total_indirect, eff_ref.total_indirect, rtol=1e-6)
    np.testing.assert_allclose(eff_sh.total, eff_ref.total, rtol=1e-6)
    np.testing.assert_allclose(eff_sh.direct_se, eff_ref.direct_se, rtol=1e-5)
    np.testing.assert_allclose(eff_sh.indirect_se, eff_ref.indirect_se, rtol=1e-5)
    np.testing.assert_allclose(eff_sh.total_indirect_se, eff_ref.total_indirect_se, rtol=1e-5)
    np.testing.assert_allclose(eff_sh.total_se, eff_ref.total_se, rtol=1e-5)


# ===========================================================================
# 2. E4-followup: No-intercept formulas
# ===========================================================================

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
def test_e4_formula_parsing_edge_cases(formula_str, expected_has_intercept, expected_covs):
    parsed = FormulaParser().parse(formula_str)
    assert parsed.has_intercept is expected_has_intercept
    assert parsed.get_covariate_names() == expected_covs


@pytest.mark.parametrize("empty_formula", ["y ~ 1 - 1", "y ~ 0", "y ~ -1"])
def test_e4_empty_no_intercept_formulas_raise(empty_formula):
    with pytest.raises(ValueError, match="no regressors and no intercept"):
        FormulaParser().parse(empty_formula)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
@pytest.mark.parametrize(
    "se_method",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
@pytest.mark.parametrize("formula", ["y ~ 0 + x1 + x2", "y ~ x1 + x2 - 1"])
def test_e4_pooled_ols_no_intercept_matches_closed_form(fitter, compression, se_method, formula):
    rng = np.random.default_rng(407)
    n = 300
    x1 = rng.integers(-3, 4, size=n).astype(np.float64)
    x2 = rng.integers(-2, 3, size=n).astype(np.float64)
    c1 = rng.integers(0, 15, size=n)
    c2 = rng.integers(0, 12, size=n)
    y = 2.5 * x1 - 1.3 * x2 + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c1": c1, "c2": c2})

    m = duckreg(formula, data=df, se_method=se_method, fitter=fitter, compression=compression)
    assert list(m.coef_names_) == ["x1", "x2"]

    X = np.column_stack([x1, x2])
    clusters = None
    if isinstance(se_method, dict):
        clusters = [c1] if "+" not in se_method["CRV1"] else [c1, c2]
    ref_beta, ref_se = _manual_ols_no_intercept(X, y, se_method, clusters=clusters)

    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-8)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_e4_pooled_ols_no_intercept_interactions_and_expressions(fitter):
    rng = np.random.default_rng(408)
    n = 250
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.2 * x1 - 0.5 * x2 + 0.8 * (x1 * x2) + 0.6 * (x1 - 1.0) + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    m = duckreg("y ~ 0 + x1 * x2 + (x1 - 1)", data=df, se_method="HC1", fitter=fitter)
    assert "Intercept" not in m.coef_names_

    X = np.column_stack([x1, x2, x1 - 1.0, x1 * x2])
    ref_beta, ref_se = _manual_ols_no_intercept(X, y, "HC1")
    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-9)


@pytest.mark.parametrize("fe_method", ["demean", "mundlak"])
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("no_int_formula", ["y ~ 0 + x | fe", "y ~ x - 1 | fe"])
def test_e4_fe_no_intercept_matches_fe_with_intercept(fe_method, fitter, no_int_formula):
    rng = np.random.default_rng(409)
    n_fe, n_per = 15, 10
    fe = np.repeat(np.arange(n_fe), n_per)
    x = rng.normal(size=n_fe * n_per)
    y = 1.0 + 2.2 * x + 0.5 * (fe % 5) + rng.normal(0.0, 0.3, size=n_fe * n_per)
    df = pd.DataFrame({"y": y, "x": x, "fe": fe})

    ref = duckreg("y ~ x | fe", data=df, fe_method=fe_method, fitter=fitter, se_method="HC1")
    m = duckreg(no_int_formula, data=df, fe_method=fe_method, fitter=fitter, se_method="HC1")

    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("fe_method", ["demean", "mundlak"])
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_e4_fe_zero_covariates_raises(fe_method, fitter):
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "fe": [0, 0, 1, 1]})
    with pytest.raises(ValueError):
        duckreg("y ~ 0 | fe", data=df, fe_method=fe_method, fitter=fitter)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
@pytest.mark.parametrize(
    ("formula", "has_exog"),
    [
        ("y ~ 0 + x | 0 | (d ~ z)", True),
        ("y ~ x - 1 | 0 | (d ~ z)", True),
        ("y ~ 0 | 0 | (d ~ z)", False),
    ],
)
def test_e4_2sls_no_intercept_matches_closed_form(fitter, se_method, formula, has_exog):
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

    m = duckreg(formula, data=df, se_method=se_method, fitter=fitter)
    expected_names = ["x", "d"] if has_exog else ["d"]
    assert list(m.coef_names_) == expected_names
    assert "Intercept" not in m.first_stage["d"].coef_names

    X_actual = np.column_stack([x, d]) if has_exog else d.reshape(-1, 1)
    Z = np.column_stack([x, z]) if has_exog else z.reshape(-1, 1)
    clusters = None
    if isinstance(se_method, dict):
        clusters = [c1] if "+" not in se_method["CRV1"] else [c1, c2]
    ref_beta, ref_se = _manual_2sls_no_intercept(X_actual, Z, y, se_method, clusters=clusters)

    np.testing.assert_allclose(m.coef().to_numpy(), ref_beta, rtol=1e-9)
    np.testing.assert_allclose(m.se().to_numpy(), ref_se, rtol=1e-8)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_e4_2sls_fe_no_intercept_matches_fe_iv(fitter):
    rng = np.random.default_rng(411)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x + 0.5 * u + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 1.5 * d - 0.4 * x + 0.3 * (fe % 5) + u
    df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z, "fe": fe})

    ref = duckreg("y ~ x | fe | (d ~ z)", data=df, se_method="HC1", fitter=fitter)
    m = duckreg("y ~ 0 + x | fe | (d ~ z)", data=df, se_method="HC1", fitter=fitter)
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "c1"}])
@pytest.mark.parametrize("formula", ["y ~ 0 + x + via(m1, m2)", "y ~ x + via(m1, m2) - 1"])
def test_e4_mediation_no_intercept_numpy_and_duckdb_parity(se_method, formula):
    rng = np.random.default_rng(412)
    n = 300
    c1 = rng.integers(0, 15, size=n)
    x = rng.normal(size=n)
    m1 = 0.7 * x + rng.normal(0.0, 0.3, size=n)
    m2 = -0.5 * x + rng.normal(0.0, 0.3, size=n)
    y = 0.4 * x + 1.1 * m1 + 0.7 * m2 + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1})

    m_np = duckreg(formula, data=df, se_method=se_method, fitter="numpy")
    m_db = duckreg(formula, data=df, se_method=se_method, fitter="duckdb")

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


def test_e4_mediation_no_intercept_without_regressors_raises():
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


# ===========================================================================
# 3. E6: Mediation polish & exact normal quantiles / survival function
# ===========================================================================

def test_e6_mediation_effects_tidy_uses_exact_norm_ppf_and_sf():
    eff = MediationEffects(
        exposure_names=["x"],
        mediator_names=["m1"],
        direct=np.array([10.0]),
        direct_se=np.array([1.0]),
        indirect=np.array([[2.0]]),
        indirect_se=np.array([[1.0]]),
        total_indirect=np.array([2.0]),
        total_indirect_se=np.array([1.0]),
        total=np.array([12.0]),
        total_se=np.array([1.0]),
    )
    tidy = eff.to_tidy_df()
    row_direct = tidy[tidy["effect_type"] == "direct"].iloc[0]

    crit = float(stats.norm.ppf(0.975))
    assert row_direct["ci_lower"] == pytest.approx(10.0 - crit, rel=0, abs=1e-12)
    assert row_direct["ci_upper"] == pytest.approx(10.0 + crit, rel=0, abs=1e-12)
    assert abs(row_direct["ci_upper"] - (10.0 + 1.96)) > 1e-5

    # At |z| = 10, 1 - norm.cdf(10) underflows to 0.0, whereas norm.sf(10) stays finite > 0.
    assert np.isfinite(row_direct["p_value"]) and row_direct["p_value"] > 0.0
    assert row_direct["p_value"] == pytest.approx(float(2 * stats.norm.sf(10.0)), rel=1e-12)


class _NoFetchdfCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def fetchdf(self, *args, **kwargs):
        raise AssertionError(".fetchdf() must not be called in _cross_meat_sql")

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class _NoFetchdfConn:
    def __init__(self, conn):
        self._conn = conn

    def execute(self, *args, **kwargs):
        return _NoFetchdfCursor(self._conn.execute(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._conn, name)


@pytest.mark.parametrize(
    ("cluster_spec", "gdf"),
    [
        ({"CRV1": "c1"}, "min"),
        ({"CRV1": "c1 + c2"}, "min"),
        ({"CRV1": "c1 + c2"}, "conventional"),
        ({"CRV1": "c1 + C1"}, "min"),
    ],
)
def test_e6_mediation_cross_meat_sql_matches_numpy_without_fetchdf(cluster_spec, gdf):
    rng = np.random.default_rng(413)
    n = 400
    c1 = rng.integers(0, 10, size=n)
    c2 = rng.integers(0, 10, size=n)
    x = rng.normal(size=n)
    u1 = rng.normal(0.0, 0.5, size=10)[c1]
    u2 = rng.normal(0.0, 0.5, size=10)[c2]
    e1 = u1 + u2 + rng.normal(0.0, 0.3, size=n)
    e2 = 0.5 * u1 - 0.5 * u2 + rng.normal(0.0, 0.3, size=n) + 0.5 * e1
    m1 = 0.8 * x + e1
    m2 = -0.4 * x + e2
    y = 0.5 + 0.3 * x + 1.2 * m1 + 0.9 * m2 + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1, "c2": c2})

    parsed = FormulaParser().parse("y ~ x + via(m1, m2)")
    vcov_spec = VcovSpec.build(cluster_spec, ssc_config={"Gdf": gdf})

    def _fit_med(fitter_name: str, guard_cross_sql: bool = False) -> DuckMediation:
        med = DuckMediation(
            db_name=":memory:",
            table_name="data",
            outcome="y",
            exposures=["x"],
            mediators=["m1", "m2"],
            vcov_spec=vcov_spec,
            fitter=fitter_name,
            formula=parsed,
            seed=42,
        )
        med.conn.register("data", df)
        if guard_cross_sql:
            orig_cross = med._cross_meat_sql

            def _guarded_cross(*args, **kwargs):
                real_conn = med.conn
                med.conn = _NoFetchdfConn(real_conn)
                try:
                    return orig_cross(*args, **kwargs)
                finally:
                    med.conn = real_conn

            med._cross_meat_sql = _guarded_cross
        med.fit(se_method="CRV1")
        return med

    med_np = _fit_med("numpy")
    med_db = _fit_med("duckdb", guard_cross_sql=True)

    eff_np = med_np.mediation_results.effects
    eff_db = med_db.mediation_results.effects
    np.testing.assert_allclose(eff_db.total_indirect_se, eff_np.total_indirect_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.total_se, eff_np.total_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.indirect_se, eff_np.indirect_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.direct_se, eff_np.direct_se, rtol=1e-10)
