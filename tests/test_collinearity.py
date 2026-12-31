"""Collinear regressors, and regressors that the fixed effects absorb."""

import numpy as np
import pandas as pd
import pytest

from omnireg import DuckMediation, ols


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1"])
def test_dummy_trap_drops_with_warning(engine, vcov):
    rng = np.random.default_rng(2)
    n = 5000
    a = rng.integers(0, 2, size=n).astype(float)
    df = pd.DataFrame({"a": a, "b": 1.0 - a, "x": rng.normal(size=n)})
    df["y"] = 1.0 + 2.0 * df["a"] + df["x"] + rng.normal(size=n)
    with pytest.warns(UserWarning, match="b"):
        m = ols("y ~ a + b + x", data=df, vcov=vcov, engine=engine)
    ref = ols("y ~ a + x", data=df, vcov=vcov, engine=engine)
    assert list(m.coef_names_) == ["Intercept", "a", "x"]
    assert m.results.dropped_collinear == ["b"]
    assert "Dropped (collinear): b" in m.summary()
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
    assert m.results.df_t == ref.results.df_t


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_time_invariant_regressor_with_unit_fe_drops_with_warning(engine):
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(200), 10)
    female = (rng.random(200) < 0.5).astype(float)[ids]
    df = pd.DataFrame({
        "y": rng.normal(size=ids.size), "x": rng.normal(size=ids.size),
        "female": female, "id": ids,
    })
    with pytest.warns(UserWarning, match="female"):
        m = ols("y ~ x + female | id", data=df, vcov="HC1", engine=engine)
    ref = ols("y ~ x | id", data=df, vcov="HC1", engine=engine)
    assert list(m.coef_names_) == ["x"]
    assert m.results.dropped_collinear == ["female"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
    assert m.results.df_t == ref.results.df_t


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_all_regressors_absorbed_by_fe_raises(engine):
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(200), 10)
    female = (rng.random(200) < 0.5).astype(float)[ids]
    df = pd.DataFrame({"y": rng.normal(size=ids.size), "female": female, "id": ids})
    with pytest.raises(ValueError, match="collinear|absorbed"):
        ols("y ~ female | id", data=df, vcov="HC1", engine=engine)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_time_invariant_regressor_with_two_way_fe_on_unbalanced_panel_drops(engine):
    rng = np.random.default_rng(7)
    rows = [(i, t) for i in range(300)
            for t in rng.choice(12, size=rng.integers(4, 12), replace=False)]
    df = pd.DataFrame(rows, columns=["id", "year"])
    df["female"] = (rng.random(300) < 0.5).astype(float)[df["id"]]
    df["x"] = rng.normal(size=len(df))
    df["y"] = df["x"] + rng.normal(size=len(df))
    with pytest.warns(UserWarning, match="female"):
        m = ols("y ~ x + female | id + year", data=df, vcov="HC1",
                    engine=engine)
    ref = ols("y ~ x | id + year", data=df, vcov="HC1",
                  engine=engine)
    assert list(m.coef_names_) == ["x"]
    assert m.results.dropped_collinear == ["female"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_single_absorbed_regressor_with_two_way_fe_raises(engine):
    rng = np.random.default_rng(7)
    rows = [(i, t) for i in range(150)
            for t in rng.choice(8, size=rng.integers(4, 8), replace=False)]
    df = pd.DataFrame(rows, columns=["id", "year"])
    df["female"] = (rng.random(150) < 0.5).astype(float)[df["id"]]
    df["y"] = rng.normal(size=len(df))
    with pytest.raises(ValueError, match="collinear|absorbed"):
        ols("y ~ female | id + year", data=df, vcov="HC1",
                engine=engine)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_near_balanced_2fe_drops_absorbed_sum(engine):
    rng = np.random.default_rng(101)
    n_u, n_t = 40, 20
    rows = [(u, t) for u in range(n_u) for t in range(n_t) if not (u < 5 and t == 0)]
    df = pd.DataFrame(rows, columns=["u", "t"])
    a = rng.normal(size=n_u)[df["u"]]
    b = rng.normal(size=n_t)[df["t"]]
    df["ab"] = a + b
    df["x"] = rng.normal(size=len(df))
    df["z"] = df["x"] + rng.normal(size=len(df))
    df["y"] = 1.5 * df["x"] + a + b + rng.normal(0, 0.2, size=len(df))

    with pytest.warns(UserWarning, match="ab"):
        m = ols(
            "y ~ ab | u + t | (x ~ z)",
            data=df,
            vcov="HC1",
            engine=engine,
        )
    ref = ols(
        "y ~ 1 | u + t | (x ~ z)",
        data=df,
        vcov="HC1",
        engine=engine,
    )
    assert m.metadata["resolved_engine"] == engine
    assert m.demean_method == "direct"
    assert m.results.dropped_collinear == ["ab"]
    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_3fe_pcg_drops_absorbed_sum(engine):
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
        m = ols(
            "y ~ x + abc | u + t + s",
            data=df,
            vcov="HC1",
            engine=engine,
        )
    ref = ols(
        "y ~ x | u + t + s",
        data=df,
        vcov="HC1",
        engine=engine,
    )
    assert m.metadata["resolved_engine"] == engine
    assert m.as_dict()["estimation_info"]["demean_method"] == "direct"
    assert m.results.dropped_collinear == ["abc"]
    assert list(m.coef_names_) == ["x"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-7)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-7)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("fe_formula", ["u + t", "t + u"])
def test_staggered_2fe_a_only_pre_probe_sd_does_not_trip_guard(engine, fe_formula):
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
        m = ols(
            f"y ~ x + a_only | {fe_formula}",
            data=df,
            vcov="HC1",
            engine=engine,
        )
    ref = ols(
        f"y ~ x | {fe_formula}",
        data=df,
        vcov="HC1",
        engine=engine,
    )
    assert m.metadata["resolved_engine"] == engine
    assert m.as_dict()["estimation_info"]["demean_method"] == "direct"
    assert m.results.dropped_collinear == ["a_only"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("with_fe", [False, True])
def test_mixed_scale_and_tiny_sole_regressor_kept(engine, with_fe):
    rng = np.random.default_rng(104)
    n = 1000
    fe = np.repeat(np.arange(20), n // 20)
    x_big = 1e13 * rng.normal(size=n)
    x_one = rng.normal(size=n)
    y_mix = 1.0 + 1e-13 * x_big + 2.0 * x_one + 0.3 * (fe % 5) + rng.normal(0, 0.1, size=n)
    df_mix = pd.DataFrame({"y": y_mix, "x_big": x_big, "x_one": x_one, "fe": fe})
    f_mix = "y ~ x_big + x_one | fe" if with_fe else "y ~ x_big + x_one"
    m_mix = ols(f_mix, data=df_mix, vcov="HC1", engine=engine)
    assert m_mix.results.dropped_collinear == []
    np.testing.assert_allclose(m_mix.coef()["x_big"], 1e-13, rtol=1e-1, atol=0.0)
    np.testing.assert_allclose(m_mix.coef()["x_one"], 2.0, rtol=1e-2)

    x_tiny = 1e-13 * rng.normal(size=n)
    y_tiny = 1.0 + 3e13 * x_tiny + (0.3 * (fe % 5) if with_fe else 0.0) + rng.normal(0, 0.1, size=n)
    df_tiny = pd.DataFrame({"y": y_tiny, "x_tiny": x_tiny, "fe": fe})
    f_tiny = "y ~ x_tiny | fe" if with_fe else "y ~ x_tiny"
    m_tiny = ols(f_tiny, data=df_tiny, vcov="HC1", engine=engine)
    assert m_tiny.results.dropped_collinear == []
    np.testing.assert_allclose(m_tiny.coef()["x_tiny"], 3e13, rtol=1e-3)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "fe1"}])
def test_collinearity_crv1_and_fe_parity(engine, vcov):
    rng = np.random.default_rng(42)
    n = 1200
    fe1 = np.repeat(np.arange(40), 30)
    fe2 = np.tile(np.arange(30), 40)
    x = rng.normal(size=n)
    a_i = (fe1 % 5).astype(float)
    b_t = (fe2 % 3).astype(float)
    d1 = rng.integers(0, 2, size=n).astype(float)
    d2 = 1.0 - d1
    y = 1.0 + 1.5 * x + 0.7 * d1 + 0.3 * a_i - 0.4 * b_t + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "x_dup": 2.0 * x, "d1": d1, "d2": d2,
                       "a_i": a_i, "b_t": b_t, "fe1": fe1, "fe2": fe2})
    pairs = [
        ("y ~ x + x_dup", "y ~ x"),
        ("y ~ d1 + d2", "y ~ d1"),
        ("y ~ x + a_i | fe1", "y ~ x | fe1"),
        ("y ~ x + a_i + b_t | fe1 + fe2", "y ~ x | fe1 + fe2"),
    ]
    for collin_f, clean_f in pairs:
        ref = ols(clean_f, data=df, vcov=vcov, engine=engine)
        with pytest.warns(UserWarning):
            fit = ols(collin_f, data=df, vcov=vcov, engine=engine)
        np.testing.assert_allclose(fit.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
        np.testing.assert_allclose(fit.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
        assert fit.results.df_t == ref.results.df_t


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "fe1"}])
def test_collinearity_matches_pyfixest(engine, vcov):
    pf = pytest.importorskip("pyfixest")
    rng = np.random.default_rng(42)
    n = 1200
    fe1 = np.repeat(np.arange(40), 30)
    fe2 = np.tile(np.arange(30), 40)
    x = rng.normal(size=n)
    a_i = (fe1 % 5).astype(float)
    b_t = (fe2 % 3).astype(float)
    d1 = rng.integers(0, 2, size=n).astype(float)
    d2 = 1.0 - d1
    y = 1.0 + 1.5 * x + 0.7 * d1 + 0.3 * a_i - 0.4 * b_t + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "x_dup": 2.0 * x, "d1": d1, "d2": d2,
                       "a_i": a_i, "b_t": b_t, "fe1": fe1, "fe2": fe2})
    for formula in (
        "y ~ x + x_dup",
        "y ~ d1 + d2",
        "y ~ x + a_i | fe1",
        "y ~ x + a_i + b_t | fe1 + fe2",
    ):
        ref = pf.feols(formula, data=df, vcov=vcov)
        with pytest.warns(UserWarning):
            fit = ols(formula, data=df, vcov=vcov, engine=engine)
        np.testing.assert_allclose(fit.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-7)
        np.testing.assert_allclose(fit.se().to_numpy(), np.asarray(ref.se()), rtol=1e-7)
        np.testing.assert_allclose(fit.confint().to_numpy(), np.asarray(ref.confint()), rtol=1e-7)
        if isinstance(vcov, dict):
            g = ref._G[0] if isinstance(ref._G, list) else ref._G
            assert fit.results.df_t == g - 1


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_redundant_instrument_drops_with_warning_in_2sls(engine):
    rng = np.random.default_rng(1)
    n = 2000
    z = rng.normal(size=n)
    x = z + rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z, "z2": 2 * z,
                       "w": rng.normal(size=n), "g": rng.integers(0, 10, n)})
    with pytest.warns(UserWarning, match="z2"):
        m = ols("y ~ w | g | (x ~ z + z2)", data=df, engine=engine)
    ref = ols("y ~ w | g | (x ~ z)", data=df, engine=engine)
    assert m.results.dropped_collinear == ["z2"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_2sls_custom_collin_tol_consistent_across_stages(engine):
    rng = np.random.default_rng(19)
    n = 1000
    z = rng.normal(size=n)
    # Almost collinear (noise ~ 1e-7 -> variance ~ 1e-14): kept at tol=1e-16, dropped at tol=1e-12
    z_near = z + 1e-7 * rng.normal(size=n)
    x = z + rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z, "z_near": z_near, "w": rng.normal(size=n)})
    m = ols("y ~ w | | (x ~ z + z_near)", data=df, engine=engine, collin_tol=1e-16)
    assert m.results.dropped_collinear == []
    assert "z_near" in m.first_stage["x"].coef_names
    with pytest.warns(UserWarning, match="z_near"):
        m_drop = ols("y ~ w | | (x ~ z + z_near)", data=df, engine=engine, collin_tol=1e-10)
    assert m_drop.results.dropped_collinear == ["z_near"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_2sls_underidentified_or_absorbed_endog_raises(engine):
    rng = np.random.default_rng(11)
    n = 1000
    g = rng.integers(0, 20, n)
    z = (g % 5).astype(float)  # absorbed by FE g
    x = rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z,
                       "w": rng.normal(size=n), "g": g})
    with pytest.raises(ValueError, match="underidentified|collinear|absorbed"):
        ols("y ~ w | g | (x ~ z)", data=df, engine=engine)
    df["x_abs"] = z
    df["z_ok"] = rng.normal(size=n)
    with pytest.raises(ValueError, match="collinear|absorbed"):
        ols("y ~ w | g | (x_abs ~ z_ok)", data=df, engine=engine)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_2sls_and_mediation_2fe_absorbed_variables(engine):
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
        ols("y ~ w | u + t | (ab ~ z)", data=df, engine=engine)

    # Absorbed exogenous regressor in 2SLS is dropped with warning
    with pytest.warns(UserWarning, match="ab"):
        iv_exog = ols("y ~ w + ab | u + t | (d ~ z)", data=df, engine=engine)
    assert iv_exog.results.dropped_collinear == ["ab"]

    # Absorbed instrument in 2SLS raises underidentified
    with pytest.raises(ValueError, match="underidentified|collinear|absorbed"):
        ols("y ~ w | u + t | (d ~ ab)", data=df, engine=engine)

    # Absorbed control in 2FE mediation is dropped with warning
    med = DuckMediation(
        db_name=":memory:",
        table_name="data",
        outcome="y",
        exposures=["w"],
        mediators=["m"],
        controls=["ab"],
        fe_cols=["u", "t"],
        engine=engine,
        seed=1,
    )
    med.conn.register("data", df)
    with pytest.warns(UserWarning, match="ab"):
        med.fit(vcov="HC1")
    assert med.as_dict()["model_spec"]["dropped_collinear"] == ["ab"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_mediation_drops_collinear_control_and_rejects_collinear_exposure(engine):
    from omnireg import DuckMediation

    rng = np.random.default_rng(12)
    n = 1000
    x = rng.normal(size=n)
    c1 = rng.normal(size=n)
    m = 0.5 * x + c1 + rng.normal(size=n)
    y = 0.4 * x + 0.8 * m + c1 + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "m": m, "c1": c1, "c2": 3.0 * c1})

    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m"], controls=["c1", "c2"], engine=engine, seed=1,
    )
    med.conn.register("data", df)
    with pytest.warns(UserWarning, match="c2"):
        med.fit(vcov="HC1")

    ref = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m"], controls=["c1"], engine=engine, seed=1,
    )
    ref.conn.register("data", df)
    ref.fit(vcov="HC1")
    np.testing.assert_allclose(med.mediation_results.effects.direct, ref.mediation_results.effects.direct, rtol=1e-10)
    np.testing.assert_allclose(med.mediation_results.effects.total_indirect, ref.mediation_results.effects.total_indirect, rtol=1e-10)
    np.testing.assert_allclose(med.mediation_results.effects.total_indirect_se, ref.mediation_results.effects.total_indirect_se, rtol=1e-10)
    assert med.as_dict()["model_spec"]["dropped_collinear"] == ["c2"]
    assert "Dropped  : c2 (collinear)" in med.summary()
    assert med.results is med.mediation_results.outcome_result
    np.testing.assert_allclose(med.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    assert med.results.dropped_collinear == ["c2"]

    df_bad = pd.DataFrame({"y": y, "x": x, "x_dup": 2.0 * x, "m": m, "c1": c1})
    med_bad = DuckMediation(
        db_name=":memory:", table_name="bad", outcome="y", exposures=["x", "x_dup"],
        mediators=["m"], controls=["c1"], engine=engine, seed=1,
    )
    med_bad.conn.register("bad", df_bad)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="collinear|absorbed"):
            med_bad.fit(vcov="HC1")
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []
