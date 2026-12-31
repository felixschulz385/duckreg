"""Large means, very different scales and integers that would overflow."""

import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from tests.helpers import lstsq_slopes, standard_errors


ENGINES = ["memory", "duckdb"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1"])
def test_large_mean_outcome_ses_match_raw_ols(engine, vcov):
    rng = np.random.default_rng(201)
    n = 3000
    x = rng.integers(0, 3, size=n).astype(float)
    y = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    X = np.column_stack([np.ones(n), x])
    yc = y - 1e8  # exact oracle: centred y, plain lstsq (not omnireg)
    b = np.linalg.lstsq(X, yc, rcond=None)[0]
    e = yc - X @ b
    inv = np.linalg.inv(X.T @ X)
    if vcov == "iid":
        truth = np.sqrt(np.diag(inv * (e @ e) / (n - 2)))
    else:
        meat = (X * e[:, None]).T @ (X * e[:, None])
        truth = np.sqrt(np.diag(inv @ meat @ inv * n / (n - 2)))
    se = standard_errors(pd.DataFrame({"y": y, "x": x}), vcov=vcov, engine=engine)
    np.testing.assert_allclose(se, truth, rtol=1e-4)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_large_mean_outcome_r_squared_matches_raw_ols(engine):
    rng = np.random.default_rng(201)
    n = 3000
    x = rng.integers(0, 3, size=n).astype(float)
    y = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    yc = y - 1e8
    X = np.column_stack([np.ones(n), x])
    e = yc - X @ np.linalg.lstsq(X, yc, rcond=None)[0]
    r2 = 1.0 - (e @ e) / np.sum((yc - yc.mean()) ** 2)
    m = ols("y ~ x", data=pd.DataFrame({"y": y, "x": x}), vcov="iid", engine=engine)
    actual_r2 = 1.0 - m.vcov_meta["sigma2"] * (n - 1) / np.sum((yc - yc.mean()) ** 2)
    np.testing.assert_allclose(actual_r2, r2, rtol=1e-6)


def test_large_mean_y_no_catastrophic_cancellation_duckdb():
    """Large-mean y must produce accurate positive SEs on DuckDB (iid and HC1)."""
    rng = np.random.default_rng(201)
    n = 300
    x = rng.normal(size=n)
    x_bin = rng.integers(0, 3, size=n).astype(float)
    y_cont = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    y_comp = 1e8 + 2.0 * x_bin + rng.normal(0.0, 0.2, size=n)
    df_cont = pd.DataFrame({"y": y_cont, "x": x})
    df_comp = pd.DataFrame({"y": y_comp, "x": x_bin})

    for df_case, comp in ((df_cont, -1), (df_comp, None)):
        for se in ("iid", "HC1"):
            m_np = ols("y ~ x", data=df_case, engine="memory", compression=comp, vcov=se)
            m_db = ols("y ~ x", data=df_case, engine="duckdb", compression=comp, vcov=se)
            se_np = m_np.se().to_numpy()
            se_db = m_db.se().to_numpy()
            assert np.all(np.isfinite(se_db)) and np.all(se_db > 0)
            np.testing.assert_allclose(se_db, se_np, rtol=1e-5)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
@pytest.mark.parametrize(
    "vcov",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
@pytest.mark.parametrize("x_shift", [1e8, 1e10])
def test_large_offset_ols_parity_all_se_and_compressions(
    engine, compression, vcov, x_shift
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

    m_ref = ols(
        "y ~ x", data=df_ref, vcov=vcov, engine=engine, compression=compression
    )
    m_sh = ols(
        "y ~ x", data=df_shifted, vcov=vcov, engine=engine, compression=compression
    )

    np.testing.assert_allclose(m_sh.coef()["x"], m_ref.coef()["x"], rtol=1e-7)
    np.testing.assert_allclose(m_sh.se()["x"], m_ref.se()["x"], rtol=1e-6)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("compression", [None, -1])
def test_mixed_shifted_and_unit_scale_plus_constant_dropping(engine, compression):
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

    m_ref = ols("y ~ x1 + x2", data=df_ref, vcov="HC3", engine=engine, compression=compression)
    with pytest.warns(UserWarning, match="x_const"):
        m_mix = ols(
            "y ~ x_const + x1 + x2",
            data=df_mix,
            vcov="HC3",
            engine=engine,
            compression=compression,
        )

    assert m_mix.results.dropped_collinear == ["x_const"]
    assert list(m_mix.coef_names_) == ["Intercept", "x1", "x2"]
    np.testing.assert_allclose(m_mix.coef()[["x1", "x2"]], m_ref.coef()[["x1", "x2"]], rtol=1e-7)
    np.testing.assert_allclose(m_mix.se()[["x1", "x2"]], m_ref.se()[["x1", "x2"]], rtol=1e-6)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_all_slopes_constant_keeps_only_intercept(engine):
    rng = np.random.default_rng(403)
    n = 120
    y = 1e8 + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "c1": np.full(n, 1e9), "c2": np.full(n, 1e9)})

    with pytest.warns(UserWarning, match="c1"):
        m = ols("y ~ c1 + c2", data=df, vcov="HC1", engine=engine, compression=-1)

    assert len(m.point_estimate) == 1
    assert list(m.coef_names_) == ["Intercept"]
    assert set(m.results.dropped_collinear) == {"c1", "c2"}
    np.testing.assert_allclose(m.coef()["Intercept"], float(np.mean(y)), rtol=1e-12)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}])
def test_2sls_shifted_exog_and_instrument(engine, vcov):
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

    m_ref = ols("y ~ w | 0 | (d ~ z)", data=df_ref, vcov=vcov, engine=engine)
    m_sh = ols("y ~ w | 0 | (d ~ z)", data=df_sh, vcov=vcov, engine=engine)

    np.testing.assert_allclose(m_sh.coef()[["w", "d"]], m_ref.coef()[["w", "d"]], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()[["w", "d"]], m_ref.se()[["w", "d"]], rtol=1e-5)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}])
def test_2sls_only_instrument_shifted(engine, vcov):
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

    m_ref = ols("y ~ w | 0 | (d ~ z)", data=df_ref, vcov=vcov, engine=engine)
    m_z = ols("y ~ w | 0 | (d ~ z)", data=df_z_only, vcov=vcov, engine=engine)

    np.testing.assert_allclose(m_z.coef()[["w", "d"]], m_ref.coef()[["w", "d"]], rtol=1e-6)
    np.testing.assert_allclose(m_z.se()[["w", "d"]], m_ref.se()[["w", "d"]], rtol=1e-5)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}])
def test_mundlak_shifted_regressor(engine, vcov):
    rng = np.random.default_rng(416)
    n_u, n_t = 20, 12
    u = np.repeat(np.arange(n_u), n_t)
    t = np.tile(np.arange(n_t), n_u)
    z = rng.normal(size=n_u * n_t)
    y = 1.0 + 0.4 * (u % 5) + 1.8 * z + rng.normal(0.0, 0.3, size=n_u * n_t)

    df_ref = pd.DataFrame({"y": y, "x": z, "u": u, "t": t, "c1": u})
    df_sh = pd.DataFrame({"y": y, "x": 1e9 + z, "u": u, "t": t, "c1": u})

    m_ref = ols("y ~ x | u + t", data=df_ref, fe_method="mundlak", vcov=vcov, engine=engine)
    m_sh = ols("y ~ x | u + t", data=df_sh, fe_method="mundlak", vcov=vcov, engine=engine)

    np.testing.assert_allclose(m_sh.coef()["x"], m_ref.coef()["x"], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()["x"], m_ref.se()["x"], rtol=1e-5)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize(
    "vcov",
    ["iid", "HC1", "HC2", "HC3", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}],
)
def test_mediation_shifted_exposure_multi_mediator(engine, vcov):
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

    m_ref = ols("y ~ x + via(m1, m2)", data=df_ref, vcov=vcov, engine=engine)
    m_sh = ols("y ~ x + via(m1, m2)", data=df_sh, vcov=vcov, engine=engine)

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


def test_small_scale_regressor_not_shrunk_by_default_alpha():
    """Small-scale regressors (1e-6) must not be biased by 1e-8 ridge penalty."""
    rng = np.random.default_rng(139)
    n = 1000
    x = rng.normal(0.0, 1e-6, size=n)
    y = 2.0 + 3.0e6 * x + rng.normal(0.0, 1e-4, size=n)
    df = pd.DataFrame({"y": y, "x": x})

    for engine in ("memory", "duckdb"):
        m = ols("y ~ x", data=df, vcov="HC1", engine=engine)
        np.testing.assert_allclose(m.coef()["x"], 3.0e6, rtol=1e-2)


def test_int32_large_values_no_overflow():
    """INT32 outcome/regressors >= 50_000 must not overflow in SQL multiplication."""
    rng = np.random.default_rng(202)
    n = 200
    x = (50_000 + rng.integers(0, 5_000, size=n)).astype(np.int32)
    z = (60_000 + rng.integers(0, 5_000, size=n)).astype(np.int32)
    endog = (55_000 + (z - 60_000) + rng.integers(-200, 200, size=n)).astype(np.int32)
    y = (70_000 + 2 * (endog - 55_000) + (x - 50_000) + rng.integers(-200, 200, size=n)).astype(np.int32)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog})

    for formula in ("y ~ x", "y ~ x | | (endog ~ z)"):
        m_np = ols(formula, data=df, engine="memory", vcov="HC1")
        m_db = ols(formula, data=df, engine="duckdb", vcov="HC1")
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-5)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fe", ["", " | g"])
@pytest.mark.parametrize("formula", ["y ~ big:big2", "y ~ i8*i8b", "y ~ i8^2", "y ~ big^2"])
def test_integer_products_do_not_overflow(formula, fe, engine):
    r = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({
        "g": r.integers(0, 10, n),
        "big": r.integers(50_000, 100_000, n).astype("int32"),
        "big2": r.integers(50_000, 100_000, n).astype("int32"),
        "i8": r.integers(-120, 120, n).astype("int8"),
        "i8b": r.integers(-120, 120, n).astype("int8"),
        "y": r.normal(size=n),
    })
    wide = df.astype("float64")
    cols = {
        "y ~ big:big2": [wide.big * wide.big2],
        "y ~ i8*i8b": [wide.i8, wide.i8b, wide.i8 * wide.i8b],
        "y ~ i8^2": [wide.i8 ** 2],
        "y ~ big^2": [wide.big ** 2],
    }[formula]
    model = ols(formula + fe, df, engine=engine)
    got = np.ravel(model.results.coefficients)[0 if fe else 1:]
    expected = lstsq_slopes(df.y, cols, df.g if fe else None)[0 if fe else 1:]
    np.testing.assert_allclose(got, expected, rtol=1e-6)
