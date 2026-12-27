"""Regression tests for the v0.6 econometrics/SQL audit (numerics, collinearity, NaN)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg.core.engines.contract import Scores
from duckreg.core.engines.duckdb_engine import DuckDBEngine
from duckreg.core.spec import SampleSpec, Term
from duckreg import duckreg


def _se(df, formula="y ~ x", **kw):
    return duckreg(formula, data=df, **kw).se().to_numpy()


# ---------------------------------------------------------------- finding 1
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1"])
def test_large_mean_outcome_ses_match_raw_ols(fitter, se_method):
    rng = np.random.default_rng(201)
    n = 3000
    x = rng.integers(0, 3, size=n).astype(float)
    y = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    X = np.column_stack([np.ones(n), x])
    yc = y - 1e8  # exact oracle: centred y, plain lstsq (not duckreg)
    b = np.linalg.lstsq(X, yc, rcond=None)[0]
    e = yc - X @ b
    inv = np.linalg.inv(X.T @ X)
    if se_method == "iid":
        truth = np.sqrt(np.diag(inv * (e @ e) / (n - 2)))
    else:
        meat = (X * e[:, None]).T @ (X * e[:, None])
        truth = np.sqrt(np.diag(inv @ meat @ inv * n / (n - 2)))
    se = _se(pd.DataFrame({"y": y, "x": x}), se_method=se_method, fitter=fitter)
    np.testing.assert_allclose(se, truth, rtol=1e-4)


# ---------------------------------------------------------------- finding 2
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1"])
def test_dummy_trap_drops_with_warning(fitter, se_method):
    rng = np.random.default_rng(2)
    n = 5000
    a = rng.integers(0, 2, size=n).astype(float)
    df = pd.DataFrame({"a": a, "b": 1.0 - a, "x": rng.normal(size=n)})
    df["y"] = 1.0 + 2.0 * df["a"] + df["x"] + rng.normal(size=n)
    with pytest.warns(UserWarning, match="b"):
        m = duckreg("y ~ a + b + x", data=df, se_method=se_method, fitter=fitter)
    ref = duckreg("y ~ a + x", data=df, se_method=se_method, fitter=fitter)
    assert list(m.coef_names_) == ["Intercept", "a", "x"]
    assert m.results.dropped_collinear == ["b"]
    assert "Dropped (collinear): b" in m.summary()
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
    assert m.results.df_t == ref.results.df_t


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_time_invariant_regressor_with_unit_fe_drops_with_warning(fitter):
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(200), 10)
    female = (rng.random(200) < 0.5).astype(float)[ids]
    df = pd.DataFrame({
        "y": rng.normal(size=ids.size), "x": rng.normal(size=ids.size),
        "female": female, "id": ids,
    })
    with pytest.warns(UserWarning, match="female"):
        m = duckreg("y ~ x + female | id", data=df, se_method="HC1", fitter=fitter)
    ref = duckreg("y ~ x | id", data=df, se_method="HC1", fitter=fitter)
    assert list(m.coef_names_) == ["x"]
    assert m.results.dropped_collinear == ["female"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
    assert m.results.df_t == ref.results.df_t


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_all_regressors_absorbed_by_fe_raises(fitter):
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(200), 10)
    female = (rng.random(200) < 0.5).astype(float)[ids]
    df = pd.DataFrame({"y": rng.normal(size=ids.size), "female": female, "id": ids})
    with pytest.raises(ValueError, match="collinear|absorbed"):
        duckreg("y ~ female | id", data=df, se_method="HC1", fitter=fitter)


# ---------------------------------------------------------------- finding 5
@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["HC2", "HC3"])
def test_hc23_compressed_equals_raw_without_warning(fitter, se_method, caplog):
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.integers(0, 4, size=n).astype(float)
    y = 1.0 + 0.5 * x + rng.normal(0, 1 + x, size=n)
    df = pd.DataFrame({"y": y, "x": x})
    a = _se(df, se_method=se_method, fitter=fitter, compression=None)
    b = _se(df, se_method=se_method, fitter=fitter, compression=-1)
    np.testing.assert_allclose(a, b, rtol=1e-8)
    assert "Approximation" not in caplog.text


# --------------------------------------------------------------- finding 10
def test_float_nan_rows_dropped_identically_by_both_fitters(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(10)
    n = 2000
    x = rng.integers(0, 4, size=n).astype(float)
    y = 1.0 + 0.5 * x + rng.normal(size=n)
    y[np.flatnonzero(x == 2)[:5]] = np.nan  # real float NaN, not NULL
    path = tmp_path / "nan.parquet"
    # pyarrow keeps float NaN as NaN (pandas would write it as NULL)
    pq.write_table(pa.table({"y": pa.array(y, from_pandas=False), "x": x}), path)
    keep = ~np.isnan(y)
    ref = np.polyfit(x[keep], y[keep], 1)[::-1]  # [intercept, slope]
    for fitter in ("numpy", "duckdb"):
        m = duckreg("y ~ x", data=str(path), se_method="iid", fitter=fitter)
        np.testing.assert_allclose(m.coef().to_numpy(), ref, rtol=1e-8)
        assert m.n_obs == keep.sum()


# ----------------------------------------------------------------- finding 9
@pytest.mark.parametrize("order", ["firm + industry", "industry + firm"])
def test_fe_nesting_detected_in_either_fe_order(order):
    rng = np.random.default_rng(9)
    firm = np.repeat(np.arange(100), 8)
    industry = (firm % 10)[:]  # each firm maps to one industry; industry is coarser
    year = np.tile(np.arange(8), 100)
    x = rng.normal(size=firm.size)
    y = x + rng.normal(size=firm.size)
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "industry": industry, "year": year})
    m = duckreg(f"y ~ x | {order} + year", data=df, se_method="HC1", demean_backend="duckdb")
    k_fe, n_fe, k_nested, n_nested = m.get_vcov_fe_params()
    assert (k_nested, n_nested) == (10, 1)  # industry (10 levels) is spanned by firm
    assert k_fe == 100 + 10 + 8 and n_fe == 3


# ----------------------------------------------------------------- finding 4
def test_hc3_meat_sql_grows_quadratically_in_k():
    def size(k):
        names = ["y", *(f"x{i}" for i in range(k))]
        queries = []

        class Recorder:
            def __init__(self, conn):
                self.conn = conn

            def execute(self, query, *args):
                queries.append(query)
                return self.conn.execute(query, *args)

            def __getattr__(self, name):
                return getattr(self.conn, name)

        with duckdb.connect() as conn:
            conn.register("d", pd.DataFrame(np.random.default_rng(0).normal(size=(100, k + 1)), columns=names))
            engine = DuckDBEngine(Recorder(conn))
            frame = engine.prepare("d", [Term(c, ("col", c)) for c in names], SampleSpec(None, "keep"))
            queries.clear()
            engine.meat(frame, Scores(tuple(names[1:]), {"y": 1.0}, leverage=np.eye(k), power=1.0))
        return max(map(len, queries))

    # 4x the regressors: O(k^2) grows ~16x; the old O(k^4) form grew ~256x
    assert size(40) / size(10) < 40


@pytest.mark.parametrize("se_method", ["HC2", "HC3"])
def test_leverage_with_many_regressors_on_duckdb(se_method):
    k = 60  # 40 already exceeded DuckDB's expression depth limit
    df = pd.DataFrame(np.random.default_rng(3).normal(size=(400, k + 1)), columns=["y", *(f"x{i}" for i in range(k))])
    formula = "y ~ " + " + ".join(df.columns[1:])
    a, b = (duckreg(formula, data=df, se_method=se_method, fitter=f) for f in ("numpy", "duckdb"))
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-9, atol=1e-14)


# ----------------------------------------------------------------- finding 8
# ----------------------------------------------------------------- finding 3
def _corr_mediator_df(n=3000, seed=31):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    shared = rng.normal(size=n)  # common shock => mediator errors correlated
    m1 = 0.8 * x + shared + rng.normal(0, 0.5, n)
    m2 = -0.5 * x - 0.9 * shared + rng.normal(0, 0.5, n)
    y = 0.3 * x + 1.2 * m1 + 0.6 * m2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "g": rng.integers(0, 40, n)})


def _oracle_tie_se(df, se_method):
    """Stacked delta method on raw data: Var(TIE) = B'Cov(a)B + A'Var(b)A (+ 2 B'Cov(a,b)A)."""
    n = len(df)
    X = np.column_stack([np.ones(n), df["x"]])
    bread = np.linalg.inv(X.T @ X)
    Em, A = [], []
    for m in ("m1", "m2"):
        th = bread @ X.T @ df[m].to_numpy()
        A.append(th[1])
        Em.append(df[m].to_numpy() - X @ th)
    E = np.column_stack(Em)
    Xo = np.column_stack([np.ones(n), df["x"], df["m1"], df["m2"]])
    bo = np.linalg.inv(Xo.T @ Xo)
    tho = bo @ Xo.T @ df["y"].to_numpy()
    eo = df["y"].to_numpy() - Xo @ tho
    B = tho[2:]
    k, ko = X.shape[1], Xo.shape[1]
    u = X @ bread[:, 1]
    A = np.array(A)
    if se_method == "iid":
        covA = bread[1, 1] * (E.T @ E) / (n - 1) * (n - 1) / (n - k)
        covb = bo * (eo @ eo) / (n - 1) * (n - 1) / (n - ko)
        return float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A))
    if isinstance(se_method, dict):
        g_ids = df[next(iter(se_method.values()))].to_numpy()
        _, code = np.unique(g_ids, return_inverse=True)
        G = int(code.max()) + 1
        Sa = np.column_stack([np.bincount(code, weights=(E * u[:, None])[:, j], minlength=G) for j in range(2)])
        So = np.column_stack([np.bincount(code, weights=(Xo * eo[:, None])[:, j], minlength=G) for j in range(ko)])
        ssc_a = ((n - 1) / (n - k)) * (G / (G - 1))
        ssc_o = ((n - 1) / (n - ko)) * (G / (G - 1))
        covA = ssc_a * (Sa.T @ Sa)
        covb = ssc_o * (bo @ (So.T @ So) @ bo)
        covAb = np.sqrt(ssc_a * ssc_o) * (Sa.T @ (So @ bo[:, 2:]))
        return float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A + 2.0 * B @ covAb @ A))
    power = {"HC2": 0.5, "HC3": 1.0}.get(se_method, 0.0)
    sa = (1.0 / np.maximum(1.0 - np.sum((X @ bread) * X, axis=1), 1e-10) ** power) if power else 1.0
    so = (1.0 / np.maximum(1.0 - np.sum((Xo @ bo) * Xo, axis=1), 1e-10) ** power) if power else 1.0
    Psi = E * (u * sa)[:, None]
    covA = Psi.T @ Psi * n / (n - k)
    Po = Xo * (eo * so)[:, None]
    covb = bo @ (Po.T @ Po) @ bo * n / (n - ko)
    return float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A))


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", "HC2", "HC3", {"CRV1": "g"}])
def test_total_indirect_se_includes_cross_mediator_covariance(fitter, se_method):
    from duckreg import DuckMediation

    df = _corr_mediator_df()
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1", "m2"], controls=[], fe_cols=[], fe_method=None,
        cluster_col="g" if isinstance(se_method, dict) else None, fitter=fitter, seed=1,
    )
    med.conn.register("data", df)
    med.fit(se_method=se_method)
    got = float(np.ravel(med.mediation_results.effects.total_indirect_se)[0])
    np.testing.assert_allclose(got, _oracle_tie_se(df, se_method), rtol=1e-6)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", "HC2", "HC3", {"CRV1": "g"}])
def test_single_mediator_total_indirect_se_matches_indirect_se(fitter, se_method):
    """With one mediator, total indirect SE must equal the specific indirect SE."""
    from duckreg import DuckMediation

    df = _corr_mediator_df(n=1500)
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1"], controls=[], fe_cols=[], fe_method=None,
        cluster_col="g" if isinstance(se_method, dict) else None, fitter=fitter, seed=1,
    )
    med.conn.register("data", df)
    med.fit(se_method=se_method)
    eff = med.mediation_results.effects
    np.testing.assert_allclose(eff.total_indirect_se, np.ravel(eff.indirect_se), rtol=1e-12)


@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
def test_time_invariant_regressor_with_two_way_fe_on_unbalanced_panel_drops(demean_backend):
    rng = np.random.default_rng(7)
    rows = [(i, t) for i in range(300)
            for t in rng.choice(12, size=rng.integers(4, 12), replace=False)]
    df = pd.DataFrame(rows, columns=["id", "year"])
    df["female"] = (rng.random(300) < 0.5).astype(float)[df["id"]]
    df["x"] = rng.normal(size=len(df))
    df["y"] = df["x"] + rng.normal(size=len(df))
    with pytest.warns(UserWarning, match="female"):
        m = duckreg("y ~ x + female | id + year", data=df, se_method="HC1",
                    demean_backend=demean_backend)
    ref = duckreg("y ~ x | id + year", data=df, se_method="HC1",
                  demean_backend=demean_backend)
    assert list(m.coef_names_) == ["x"]
    assert m.results.dropped_collinear == ["female"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("demean_backend", ["numpy", "duckdb"])
def test_single_absorbed_regressor_with_two_way_fe_raises(demean_backend):
    rng = np.random.default_rng(7)
    rows = [(i, t) for i in range(150)
            for t in rng.choice(8, size=rng.integers(4, 8), replace=False)]
    df = pd.DataFrame(rows, columns=["id", "year"])
    df["female"] = (rng.random(150) < 0.5).astype(float)[df["id"]]
    df["y"] = rng.normal(size=len(df))
    with pytest.raises(ValueError, match="collinear|absorbed"):
        duckreg("y ~ female | id + year", data=df, se_method="HC1",
                demean_backend=demean_backend)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_redundant_instrument_drops_with_warning_in_2sls(fitter):
    rng = np.random.default_rng(1)
    n = 2000
    z = rng.normal(size=n)
    x = z + rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z, "z2": 2 * z,
                       "w": rng.normal(size=n), "g": rng.integers(0, 10, n)})
    with pytest.warns(UserWarning, match="z2"):
        m = duckreg("y ~ w | g | (x ~ z + z2)", data=df, fitter=fitter)
    ref = duckreg("y ~ w | g | (x ~ z)", data=df, fitter=fitter)
    assert m.results.dropped_collinear == ["z2"]
    np.testing.assert_allclose(m.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(m.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_2sls_custom_collin_tol_consistent_across_stages(fitter):
    rng = np.random.default_rng(19)
    n = 1000
    z = rng.normal(size=n)
    # Almost collinear (noise ~ 1e-7 -> variance ~ 1e-14): kept at tol=1e-16, dropped at tol=1e-12
    z_near = z + 1e-7 * rng.normal(size=n)
    x = z + rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z, "z_near": z_near, "w": rng.normal(size=n)})
    m = duckreg("y ~ w | | (x ~ z + z_near)", data=df, fitter=fitter, collin_tol=1e-16)
    assert m.results.dropped_collinear == []
    assert "z_near" in m.first_stage["x"].coef_names
    with pytest.warns(UserWarning, match="z_near"):
        m_drop = duckreg("y ~ w | | (x ~ z + z_near)", data=df, fitter=fitter, collin_tol=1e-10)
    assert m_drop.results.dropped_collinear == ["z_near"]


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_2sls_underidentified_or_absorbed_endog_raises(fitter):
    rng = np.random.default_rng(11)
    n = 1000
    g = rng.integers(0, 20, n)
    z = (g % 5).astype(float)  # absorbed by FE g
    x = rng.normal(size=n)
    df = pd.DataFrame({"y": x + rng.normal(size=n), "x": x, "z": z,
                       "w": rng.normal(size=n), "g": g})
    with pytest.raises(ValueError, match="underidentified|collinear|absorbed"):
        duckreg("y ~ w | g | (x ~ z)", data=df, fitter=fitter)
    df["x_abs"] = z
    df["z_ok"] = rng.normal(size=n)
    with pytest.raises(ValueError, match="collinear|absorbed"):
        duckreg("y ~ w | g | (x_abs ~ z_ok)", data=df, fitter=fitter)


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_mediation_drops_collinear_control_and_rejects_collinear_exposure(fitter):
    from duckreg import DuckMediation

    rng = np.random.default_rng(12)
    n = 1000
    x = rng.normal(size=n)
    c1 = rng.normal(size=n)
    m = 0.5 * x + c1 + rng.normal(size=n)
    y = 0.4 * x + 0.8 * m + c1 + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "m": m, "c1": c1, "c2": 3.0 * c1})

    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m"], controls=["c1", "c2"], fitter=fitter, seed=1,
    )
    med.conn.register("data", df)
    with pytest.warns(UserWarning, match="c2"):
        med.fit(se_method="HC1")

    ref = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m"], controls=["c1"], fitter=fitter, seed=1,
    )
    ref.conn.register("data", df)
    ref.fit(se_method="HC1")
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
        mediators=["m"], controls=["c1"], fitter=fitter, seed=1,
    )
    med_bad.conn.register("bad", df_bad)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="collinear|absorbed"):
            med_bad.fit(se_method="HC1")
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "fe1"}])
def test_collinearity_crv1_and_fe_parity(fitter, se_method):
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
        ref = duckreg(clean_f, data=df, se_method=se_method, fitter=fitter)
        with pytest.warns(UserWarning):
            fit = duckreg(collin_f, data=df, se_method=se_method, fitter=fitter)
        np.testing.assert_allclose(fit.coef().to_numpy(), ref.coef().to_numpy(), rtol=1e-10)
        np.testing.assert_allclose(fit.se().to_numpy(), ref.se().to_numpy(), rtol=1e-10)
        assert fit.results.df_t == ref.results.df_t


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
@pytest.mark.parametrize("se_method", ["iid", "HC1", {"CRV1": "fe1"}])
def test_collinearity_matches_pyfixest(fitter, se_method):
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
        ref = pf.feols(formula, data=df, vcov=se_method)
        with pytest.warns(UserWarning):
            fit = duckreg(formula, data=df, se_method=se_method, fitter=fitter)
        np.testing.assert_allclose(fit.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-7)
        np.testing.assert_allclose(fit.se().to_numpy(), np.asarray(ref.se()), rtol=1e-7)
        np.testing.assert_allclose(fit.confint().to_numpy(), np.asarray(ref.confint()), rtol=1e-7)
        if isinstance(se_method, dict):
            g = ref._G[0] if isinstance(ref._G, list) else ref._G
            assert fit.results.df_t == g - 1


@pytest.mark.parametrize("fitter", ["numpy", "duckdb"])
def test_large_mean_outcome_r_squared_matches_raw_ols(fitter):
    rng = np.random.default_rng(201)
    n = 3000
    x = rng.integers(0, 3, size=n).astype(float)
    y = 1e8 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    yc = y - 1e8
    X = np.column_stack([np.ones(n), x])
    e = yc - X @ np.linalg.lstsq(X, yc, rcond=None)[0]
    r2 = 1.0 - (e @ e) / np.sum((yc - yc.mean()) ** 2)
    m = duckreg("y ~ x", data=pd.DataFrame({"y": y, "x": x}), se_method="iid", fitter=fitter)
    actual_r2 = 1.0 - m.vcov_meta["sigma2"] * (n - 1) / np.sum((yc - yc.mean()) ** 2)
    np.testing.assert_allclose(actual_r2, r2, rtol=1e-6)
