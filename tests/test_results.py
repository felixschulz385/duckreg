"""Inference and printing of the result objects."""

import warnings

import numpy as np
import pandas as pd

from omnireg import ols
from omnireg.core.results import FirstStageResults, RegressionResults


def test_results_degenerate_df_guards():
    # RegressionResults with df_t <= 0 must not fall back to Normal z; df_t is None still uses z
    res_zero = RegressionResults(
        coefficients=np.array([[1.0]]),
        coef_names=["x"],
        vcov=np.array([[0.25]]),
        df_t=0,
    )
    assert np.isnan(res_zero._crit_95)
    assert np.all(np.isnan(res_zero.p_values))

    res_none = RegressionResults(
        coefficients=np.array([[1.0]]),
        coef_names=["x"],
        vcov=np.array([[0.25]]),
        df_t=None,
    )
    assert np.isfinite(res_none._crit_95)
    assert np.isfinite(res_none.p_values[0])

    # t_stats with zero or NaN SE must not warn or crash
    res_zero_se = RegressionResults(
        coefficients=np.array([[1.0], [2.0]]),
        coef_names=["a", "b"],
        vcov=np.diag([0.0, np.nan]),
        df_t=10,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = res_zero_se.t_stats
    assert not caught
    assert np.all(np.isnan(t))

    # FirstStageResults with NaN vcov must not report is_weak_instrument=False
    fs_nan = FirstStageResults(
        endog_var="d",
        results=RegressionResults(
            coefficients=np.array([[1.0]]),
            coef_names=["z"],
            vcov=np.array([[np.nan]]),
            df_t=0,
        ),
        instrument_names=["z"],
    )
    assert (fs_nan.f_statistic, fs_nan.f_pvalue) == (None, None)
    assert fs_nan.is_weak_instrument is None

    # FirstStageResults with df_t <= 0 and finite vcov must return nan p-value
    fs_zero_df = FirstStageResults(
        endog_var="d",
        results=RegressionResults(
            coefficients=np.array([[2.0]]),
            coef_names=["z"],
            vcov=np.array([[0.25]]),
            df_t=0,
        ),
        instrument_names=["z"],
        f_statistic=16.0,
    )
    assert np.isnan(fs_zero_df.f_pvalue)


def test_student_t_pvalues_and_confint_use_dft():
    """p-values and 95% CIs use t(df_t), not hardcoded Normal 1.96."""
    from scipy import stats

    rng = np.random.default_rng(137)
    G = 8
    n = G * 20
    cl = np.repeat(np.arange(G), 20)
    x = rng.standard_normal(n)
    y = 1.0 + 0.3 * x + rng.standard_normal(G)[cl] * 0.5 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"y": y, "x": x, "cl": cl})

    m = ols("y ~ x", data=df, vcov={"CRV1": "cl"})
    assert m.results.df_t == G - 1
    expected_p = 2 * stats.t.sf(np.abs(m.tstat().to_numpy()), G - 1)
    expected_crit = stats.t.ppf(0.975, G - 1)
    np.testing.assert_allclose(m.pvalue().to_numpy(), expected_p, rtol=1e-12)
    ci = m.confint()
    np.testing.assert_allclose(
        ci["ci_upper"].to_numpy() - m.coef().to_numpy(),
        expected_crit * m.se().to_numpy(),
        rtol=1e-12,
    )


def test_results_to_string_stars_and_first_stage_none():
    """Significance stars render and FirstStageResults.to_string handles vcov='none'."""
    rng = np.random.default_rng(31)
    n = 300
    z = rng.standard_normal(n)
    x = rng.standard_normal(n)
    endog = 0.9 * z + rng.normal(0.0, 0.2, size=n)
    y = 1.0 + 2.5 * endog + 1.5 * x + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x, "endog": endog, "z": z})

    m_ols = ols("y ~ x + endog", data=df, vcov="HC1")
    assert "***" in m_ols.results.to_string()

    m_iv_none = ols("y ~ x | 0 | (endog ~ z)", data=df, vcov="none")
    fs_text = m_iv_none.first_stage["endog"].to_string()
    assert "F-statistic: N/A" in fs_text
    assert "P-value: N/A" in fs_text


def test_first_stage_to_string_prints_estimates():
    """FirstStageResults.to_string() must print regressor/instrument estimates, not just header."""
    rng = np.random.default_rng(206)
    n = 200
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    endog = 1.5 * z - 0.5 * x + rng.normal(0, 0.3, size=n)
    y = 2.0 * endog + x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog})

    m = ols("y ~ x | | (endog ~ z)", data=df)
    text = m.first_stage["endog"].to_string()
    assert "REGRESSION RESULTS" not in text
    assert "Variable" in text
    assert "z" in text
    assert "x" in text
    assert "1.5" in text or f"{m.first_stage['endog'].coefficients.flatten()[2]:.4f}" in text
