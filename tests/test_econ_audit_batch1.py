"""Regression tests for Econometrics Audit Batch 1 (E1, E3, E4, E5)."""

import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import DuckMediation, duckreg
from duckreg.core.linalg import collinear_columns
from duckreg.core.results import FirstStageResults, RegressionResults
from duckreg.core.transformers.iterative_demean import IterativeDemeanTransformer
from duckreg.core.vcov import (
    SSCConfig,
    VcovContext,
    compute_cluster_vcov,
    compute_ssc,
    compute_twoway_cluster_vcov,
)
from duckreg.utils.formula_parser import FormulaParser


# --------------------------------------------------------------------------- E1
@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_near_balanced_2fe_probe_drops_absorbed_sum(demean_backend, fitter, monkeypatch):
    # Without memory for the solver, DuckDB absorbs by alternating means; NumPy solves directly.
    monkeypatch.setattr(IterativeDemeanTransformer, "_memory_limit_bytes", lambda self: 0)
    rng = np.random.default_rng(101)
    n_u, n_t = 40, 20
    rows = [(u, t) for u in range(n_u) for t in range(n_t) if not (u < 5 and t == 0)]
    df = pd.DataFrame(rows, columns=["u", "t"])
    a = rng.normal(size=n_u)[df["u"]]
    b = rng.normal(size=n_t)[df["t"]]
    df["ab"] = a + b
    df["x"] = rng.normal(size=len(df))
    df["y"] = 1.5 * df["x"] + a + b + rng.normal(0, 0.2, size=len(df))

    with pytest.warns(UserWarning, match="ab"):
        m = duckreg(
            "y ~ x + ab | u + t",
            data=df,
            se_method="HC1",
            fitter=fitter,
            demean_backend=demean_backend,
        )
    ref = duckreg(
        "y ~ x | u + t",
        data=df,
        se_method="HC1",
        fitter=fitter,
        demean_backend=demean_backend,
    )
    expected_engine = "duckdb" if (fitter == "duckdb" or demean_backend == "duckdb") else "numpy"
    assert m.metadata["resolved_demean_backend"] == expected_engine
    assert m.as_dict()["estimation_info"]["demean_method"] == ("probe" if expected_engine == "duckdb" else "direct")
    assert m.results.dropped_collinear == ["ab"]
    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_3fe_pcg_drops_absorbed_sum(demean_backend, fitter):
    rng = np.random.default_rng(102)
    n_u, n_t, n_s = 120, 30, 25
    # Banded 3-way network so probe does not converge in 8 sweeps -> PCG path.
    rows = [
        (u, (u + dt) % n_t, (u + ds) % n_s)
        for u in range(n_u)
        for dt in range(3)
        for ds in range(3)
    ]
    df = pd.DataFrame(rows, columns=["u", "t", "s"])
    a = rng.normal(size=n_u)[df["u"]]
    b = rng.normal(size=n_t)[df["t"]]
    c = rng.normal(size=n_s)[df["s"]]
    df["abc"] = a + b + c
    df["x"] = rng.normal(size=len(df))
    df["y"] = -0.8 * df["x"] + a + b + c + rng.normal(0, 0.2, size=len(df))

    with pytest.warns(UserWarning, match="abc"):
        m = duckreg(
            "y ~ x + abc | u + t + s",
            data=df,
            se_method="HC1",
            fitter=fitter,
            demean_backend=demean_backend,
        )
    ref = duckreg(
        "y ~ x | u + t + s",
        data=df,
        se_method="HC1",
        fitter=fitter,
        demean_backend=demean_backend,
    )
    expected_engine = "duckdb" if (fitter == "duckdb" or demean_backend == "duckdb") else "numpy"
    assert m.metadata["resolved_demean_backend"] == expected_engine
    assert m.as_dict()["estimation_info"]["demean_method"] == "direct"
    assert m.results.dropped_collinear == ["abc"]
    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-7)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-7)


@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("fe_formula", ["u + t", "t + u"])
def test_staggered_2fe_a_only_pre_probe_sd_does_not_trip_guard(demean_backend, fe_formula):
    rng = np.random.default_rng(103)
    # Staggered panel: units adopt over different windows -> slow MAP -> direct two-way solve.
    rows = []
    for u in range(120):
        start = u % 10
        for t in range(start, start + 6):
            rows.append((u, t))
    df = pd.DataFrame(rows, columns=["u", "t"])
    u_eff = rng.normal(size=120)[df["u"]]
    t_eff = rng.normal(size=16)[df["t"]]
    df["a_only"] = u_eff
    df["x"] = rng.normal(size=len(df))
    df["y"] = 2.0 * df["x"] + u_eff + t_eff + rng.normal(0, 0.2, size=len(df))

    with pytest.warns(UserWarning, match="a_only"):
        m = duckreg(
            f"y ~ x + a_only | {fe_formula}",
            data=df,
            se_method="HC1",
            demean_backend=demean_backend,
        )
    ref = duckreg(
        f"y ~ x | {fe_formula}",
        data=df,
        se_method="HC1",
        demean_backend=demean_backend,
    )
    assert m.metadata["resolved_demean_backend"] == demean_backend
    assert m.as_dict()["estimation_info"]["demean_method"] == "direct"
    assert m.results.dropped_collinear == ["a_only"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("with_fe", [False, True])
def test_mixed_scale_and_tiny_sole_regressor_kept(fitter, with_fe):
    rng = np.random.default_rng(104)
    n = 1000
    fe = np.repeat(np.arange(20), n // 20)
    x_big = 1e13 * rng.normal(size=n)
    x_one = rng.normal(size=n)
    y_mix = 1.0 + 1e-13 * x_big + 2.0 * x_one + 0.3 * (fe % 5) + rng.normal(0, 0.1, size=n)
    df_mix = pd.DataFrame({"y": y_mix, "x_big": x_big, "x_one": x_one, "fe": fe})
    f_mix = "y ~ x_big + x_one | fe" if with_fe else "y ~ x_big + x_one"
    m_mix = duckreg(f_mix, data=df_mix, se_method="HC1", fitter=fitter)
    assert m_mix.results.dropped_collinear == []
    np.testing.assert_allclose(m_mix.coef()["x_big"], 1e-13, rtol=1e-1, atol=0.0)
    np.testing.assert_allclose(m_mix.coef()["x_one"], 2.0, rtol=1e-2)

    x_tiny = 1e-13 * rng.normal(size=n)
    y_tiny = 1.0 + 3e13 * x_tiny + (0.3 * (fe % 5) if with_fe else 0.0) + rng.normal(0, 0.1, size=n)
    df_tiny = pd.DataFrame({"y": y_tiny, "x_tiny": x_tiny, "fe": fe})
    f_tiny = "y ~ x_tiny | fe" if with_fe else "y ~ x_tiny"
    m_tiny = duckreg(f_tiny, data=df_tiny, se_method="HC1", fitter=fitter)
    assert m_tiny.results.dropped_collinear == []
    np.testing.assert_allclose(m_tiny.coef()["x_tiny"], 3e13, rtol=1e-3)


def test_collinear_columns_extreme_scales_no_overflow():
    # d ~ 1e200 and d ~ 1e-200 must not overflow/underflow sqrt(d_i * d_j).
    assert collinear_columns(np.diag([1e200, 1e200])) == []
    assert collinear_columns(np.diag([1e-200, 1e-200])) == []
    assert collinear_columns(np.array([[1e200, 1e200], [1e200, 1e200]])) == [1]
    assert collinear_columns(np.array([[1e-200, 1e-200], [1e-200, 1e-200]])) == [1]
    assert collinear_columns(np.array([[1e200, 0.5], [0.5, 1e-200]])) == []


@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_2sls_and_mediation_2fe_absorbed_variables(demean_backend, fitter):
    rng = np.random.default_rng(105)
    rows = [(u, t) for u in range(40) for t in range(15) if not (u < 4 and t == 0)]
    df = pd.DataFrame(rows, columns=["u", "t"])
    a = rng.normal(size=40)[df["u"]]
    b = rng.normal(size=15)[df["t"]]
    df["ab"] = a + b
    df["z"] = rng.normal(size=len(df))
    df["d"] = 0.7 * df["z"] + rng.normal(size=len(df))
    df["w"] = rng.normal(size=len(df))
    df["m"] = 0.5 * df["w"] + rng.normal(size=len(df))
    df["y"] = df["w"] + df["d"] + df["m"] + a + b + rng.normal(size=len(df))

    # Absorbed endogenous variable raises
    with pytest.raises(ValueError, match="collinear|absorbed|underidentified"):
        duckreg("y ~ w | u + t | (ab ~ z)", data=df, fitter=fitter, demean_backend=demean_backend)

    # Absorbed exogenous regressor in 2SLS is dropped with warning
    with pytest.warns(UserWarning, match="ab"):
        iv_exog = duckreg("y ~ w + ab | u + t | (d ~ z)", data=df, fitter=fitter, demean_backend=demean_backend)
    assert iv_exog.results.dropped_collinear == ["ab"]

    # Absorbed instrument in 2SLS raises underidentified
    with pytest.raises(ValueError, match="underidentified|collinear|absorbed"):
        duckreg("y ~ w | u + t | (d ~ ab)", data=df, fitter=fitter, demean_backend=demean_backend)

    # Absorbed control in 2FE mediation is dropped with warning
    med = DuckMediation(
        db_name=":memory:",
        table_name="data",
        outcome="y",
        exposures=["w"],
        mediators=["m"],
        controls=["ab"],
        fe_cols=["u", "t"],
        fitter=fitter,
        demean_backend=demean_backend,
        seed=1,
    )
    med.conn.register("data", df)
    with pytest.warns(UserWarning, match="ab"):
        med.fit(se_method="HC1")
    assert med.as_dict()["model_spec"]["dropped_collinear"] == ["ab"]


# --------------------------------------------------------------------------- E3
def test_iterative_demean_direct_two_way_honors_custom_tolerance():
    rng = np.random.default_rng(106)
    rows = [(u, t) for u in range(60) for t in range(u % 5, u % 5 + 5)]
    df = pd.DataFrame(rows, columns=["u", "t"])
    df["x"] = rng.normal(size=len(df))
    df["y"] = df["x"] + rng.normal(size=len(df))

    conn = duckdb.connect()
    conn.register("t_in", df)
    tr = IterativeDemeanTransformer(
        conn=conn, table_name="t_in", fe_cols=["u", "t"], tolerance=1e-11
    )
    tr.fit_transform(["x", "y"])
    assert tr.demean_method == "direct"

    # Impossibly tight tolerance must trigger the post-solve guard (proves rtol is not hardcoded 1e-8).
    conn2 = duckdb.connect()
    conn2.register("t_in", df)
    tr2 = IterativeDemeanTransformer(
        conn=conn2, table_name="t_in", fe_cols=["u", "t"], tolerance=1e-18
    )
    with pytest.raises(RuntimeError, match=r"1\.0e-18"):
        tr2.fit_transform(["x", "y"])


# --------------------------------------------------------------------------- E4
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
    m = duckreg("y ~ (x == 0)", data=df, se_method="iid")
    assert np.all(np.isfinite(m.coef().to_numpy()))


# --------------------------------------------------------------------------- E5
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_single_cluster_raises_value_error(fitter):
    bread = np.eye(2)
    ctx = VcovContext(N=20, k=2)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        compute_cluster_vcov(bread, np.ones((1, 2)), ctx, G=1)

    with pytest.raises(ValueError, match="at least 2 clusters"):
        compute_twoway_cluster_vcov(
            bread, ctx,
            meat_1=np.eye(2), G1=1,
            meat_2=np.eye(2), G2=5,
            meat_12=np.eye(2), G12=5,
        )

    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0],
        "x": [0.0, 1.0, 2.0, 3.0],
        "g1": [1, 1, 1, 1],
        "g2": [1, 2, 1, 2],
    })
    with pytest.raises(ValueError, match="at least 2 clusters"):
        duckreg("y ~ x", data=df, se_method={"CRV1": "g1"}, fitter=fitter)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        duckreg("y ~ x", data=df, se_method={"CRV1": "g1 + g2"}, fitter=fitter)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "g1 + g2"}])
def test_saturated_n_le_dfk_warns_and_returns_nan_inference(fitter, se_method):
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0],
        "x1": [1.0, 0.0, 0.0, 0.0],
        "x2": [0.0, 1.0, 0.0, 0.0],
        "x3": [0.0, 0.0, 1.0, 0.0],
        "g1": [0, 0, 1, 1],
        "g2": [0, 1, 0, 1],
    })
    with pytest.warns(UserWarning, match="degrees of freedom"):
        m = duckreg("y ~ x1 + x2 + x3", data=df, se_method=se_method, fitter=fitter)
    assert np.all(np.isnan(m.se().to_numpy()))
    assert np.all(np.isnan(m.pvalue().to_numpy()))
    assert np.all(np.isnan(m.confint().to_numpy()))


def test_compute_ssc_and_results_degenerate_df_guards():
    with pytest.warns(UserWarning, match="degrees of freedom"):
        ssc, dfk, dft = compute_ssc(SSCConfig(kadj=True), VcovContext(N=4, k=5), vcov_type="iid")
    assert np.isnan(ssc)
    assert dfk == 5
    assert dft == -1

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
    assert fs_nan.compute_f_statistic() == (None, None)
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
    )
    f_stat, f_pval = fs_zero_df.compute_f_statistic()
    assert np.isfinite(f_stat)
    assert np.isnan(f_pval)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("with_fe", [False, True])
def test_2sls_rss_uses_actual_x(fitter, with_fe):
    rng = np.random.default_rng(107)
    n = 400
    fe = np.repeat(np.arange(20), 20)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    w = rng.normal(size=n)
    d = 0.8 * z + 0.5 * w + 0.6 * u + rng.normal(0, 0.3, size=n)
    y = 1.0 + 1.5 * d - 0.5 * w + 0.4 * (fe % 5) + u
    df = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "fe": fe})

    formula = "y ~ w | fe | (d ~ z)" if with_fe else "y ~ w | 0 | (d ~ z)"
    m = duckreg(formula, data=df, se_method="HC1", fitter=fitter)
    beta = m.coef().to_numpy()

    if with_fe:
        # Within-demeaned actual X and y
        df_c = df.copy()
        for col in ("y", "w", "d"):
            df_c[col] = df_c[col] - df_c.groupby("fe")[col].transform("mean")
        X_actual = np.column_stack([df_c["w"], df_c["d"]])
        y_vec = df_c["y"].to_numpy()
    else:
        X_actual = np.column_stack([np.ones(n), df["w"], df["d"]])
        y_vec = df["y"].to_numpy()

    expected_rss = float(np.sum((y_vec - X_actual @ beta) ** 2))
    m_iid = duckreg(formula, data=df, se_method="iid", fitter=fitter)
    rss = m_iid.vcov_meta["sigma2"] * (m_iid.n_obs - 1)
    np.testing.assert_allclose(rss, expected_rss, rtol=1e-10)
