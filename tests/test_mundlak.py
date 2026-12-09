"""Tests for balanced-panel-only Mundlak estimator (fe_method='mundlak')."""

import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg


def _balanced_panel(n_u: int = 20, n_t: int = 8, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    u = np.repeat(np.arange(n_u), n_t)
    t = np.tile(np.arange(n_t), n_u)
    a = rng.normal(0.0, 4.0, n_u)[u]
    b = rng.normal(0.0, 3.0, n_t)[t]
    x1 = rng.normal(size=n_u * n_t) + 0.4 * a - 0.2 * b
    x2 = rng.integers(0, 3, size=n_u * n_t).astype(float)
    a_only = (u % 4).astype(float)
    cl = (u // 2).astype(int)
    y = 10.0 + a + b + 2.2 * x1 - 1.3 * x2 + rng.normal(0.0, 0.5, size=n_u * n_t)
    return pd.DataFrame({
        "y": y, "x1": x1, "x2": x2, "a_only": a_only,
        "u": u, "t": t, "cl": cl,
    })


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "u"}, {"CRV1": "cl"}])
def test_oneway_mundlak_matches_demean_and_pyfixest(fitter, se_method):
    pf = pytest.importorskip("pyfixest")
    df = _balanced_panel()
    formula = "y ~ x1 + x2 | u"
    m_mk = duckreg(formula, data=df, se_method=se_method, fe_method="mundlak", fitter=fitter)
    m_dm = duckreg(formula, data=df, se_method=se_method, fe_method="demean", fitter=fitter)
    ref = pf.feols(formula, data=df, vcov=se_method)

    assert m_mk.n_compressed_rows < m_mk.n_obs or fitter in ("numpy", "duckdb")
    np.testing.assert_allclose(m_mk.coef().to_numpy(), m_dm.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m_mk.se().to_numpy(), m_dm.se().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m_mk.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-10)
    np.testing.assert_allclose(m_mk.se().to_numpy(), np.asarray(ref.se()), rtol=1e-10)
    assert m_mk.results.df_t == m_dm.results.df_t


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "u"}, {"CRV1": "u + t"}])
def test_twoway_mundlak_matches_demean_and_pyfixest(fitter, se_method):
    pf = pytest.importorskip("pyfixest")
    df = _balanced_panel()
    formula = "y ~ x1 + x2 | u + t"
    m_mk = duckreg(formula, data=df, se_method=se_method, fe_method="mundlak", fitter=fitter)
    m_dm = duckreg(formula, data=df, se_method=se_method, fe_method="demean", fitter=fitter)
    ref = pf.feols(formula, data=df, vcov=se_method)

    np.testing.assert_allclose(m_mk.coef().to_numpy(), m_dm.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m_mk.se().to_numpy(), m_dm.se().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m_mk.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-10)
    np.testing.assert_allclose(m_mk.se().to_numpy(), np.asarray(ref.se()), rtol=1e-10)
    assert m_mk.results.df_t == m_dm.results.df_t


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_discrete_mundlak_compresses_and_matches_exact(fitter):
    pf = pytest.importorskip("pyfixest")
    rng = np.random.default_rng(23)
    n_u, n_t = 100, 4
    u = np.repeat(np.arange(n_u), n_t)
    t = np.tile(np.arange(n_t), n_u)
    x = rng.integers(0, 2, size=n_u * n_t).astype(float)
    y = 2.0 * (u % 7) - 1.5 * t + 3.0 * x + rng.normal(0.0, 0.4, size=n_u * n_t)
    df = pd.DataFrame({"y": y, "x": x, "u": u, "t": t})

    for formula, vcov in [("y ~ x | u", "iid"), ("y ~ x | u + t", "HC1"), ("y ~ x | u + t", {"CRV1": "u"})]:
        m_mk = duckreg(formula, data=df, se_method=vcov, fe_method="mundlak", fitter=fitter)
        ref = pf.feols(formula, data=df, vcov=vcov)
        if not isinstance(vcov, dict):
            assert m_mk.n_compressed_rows < m_mk.n_obs
        np.testing.assert_allclose(m_mk.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-10)
        np.testing.assert_allclose(m_mk.se().to_numpy(), np.asarray(ref.se()), rtol=1e-10)


def test_mundlak_collinearity_and_fe_absorbed_drop():
    pf = pytest.importorskip("pyfixest")
    df = _balanced_panel()
    formula = "y ~ x1 + a_only | u + t"
    ref = pf.feols(formula, data=df, vcov="HC1")
    with pytest.warns(UserWarning, match="a_only"):
        m_mk = duckreg(formula, data=df, se_method="HC1", fe_method="mundlak", fitter="duckdb")
    assert m_mk.dropped_collinear == ["a_only"]
    assert list(m_mk.coef().index) == ["x1"]
    np.testing.assert_allclose(m_mk.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-10)
    np.testing.assert_allclose(m_mk.se().to_numpy(), np.asarray(ref.se()), rtol=1e-10)


def test_mundlak_rejects_unbalanced_and_excess_fe():
    df = _balanced_panel()

    # Missing cell in 2-way
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u + t", data=df.iloc[1:], fe_method="mundlak", se_method="none")

    # Duplicate cell keeping N == G1 * G2 in 2-way
    dup = pd.concat([df.iloc[:-1], df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u + t", data=dup, fe_method="mundlak", se_method="none")

    # Unbalanced 1-way
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u", data=df.iloc[1:], fe_method="mundlak", se_method="none")

    # Singletons in 1-way
    s_df = pd.DataFrame({"y": [1.0, 2.0], "x1": [0.0, 1.0], "u": [0, 1]})
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u", data=s_df, fe_method="mundlak", se_method="none")

    # Subset / NULL makes panel unbalanced after filtering
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u + t", data=df, subset="NOT (u = 0 AND t = 0)", fe_method="mundlak", se_method="none")
    df_null = df.copy()
    df_null.loc[0, "x1"] = np.nan
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u + t", data=df_null, fe_method="mundlak", se_method="none")

    # >2 FEs
    df3 = df.assign(f3=df["u"] % 3)
    with pytest.raises(ValueError, match="fe_method='demean'"):
        duckreg("y ~ x1 | u + t + f3", data=df3, fe_method="mundlak", se_method="none")
