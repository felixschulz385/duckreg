"""Tests for vcov dependence formulas (`~ a^b + c`, up to four terms) and the `vcov` rename."""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import pytest

from omnireg import DuckMediation, ols
from omnireg.core.vcov import VcovSpec, VcovTypeNotSupportedError, parse_vcov_specification


ENGINES = ("memory", "duckdb")

FORMULAS = [
    ("~ a", (("a",),)),
    ("~ a + b", (("a",), ("b",))),
    ("~ a^b", (("a", "b"),)),
    ("~ a^b + c", (("a", "b"), ("c",))),
    ("~ a + b + c", (("a",), ("b",), ("c",))),
    ("~ a^b + b^c + a^c", (("a", "b"), ("b", "c"), ("a", "c"))),
    ("~ a + b + c + d", (("a",), ("b",), ("c",), ("d",))),
]


def _make_data(n: int = 220, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 12, size=n)
    b = rng.integers(0, 10, size=n)
    c = rng.integers(0, 8, size=n)
    d = rng.integers(0, 9, size=n)
    fe1 = rng.integers(0, 6, size=n)
    fe2 = rng.integers(0, 5, size=n)
    x1 = rng.normal(size=n) + 0.15 * a + 0.1 * fe1
    x2 = rng.normal(size=n) - 0.1 * b + 0.1 * fe2
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    u = rng.normal(size=n)
    endog = 0.9 * z1 - 0.4 * z2 + 0.5 * u + 0.2 * x1 + rng.normal(scale=0.5, size=n)
    m1 = 0.7 * x1 - 0.3 * x2 + 0.3 * rng.normal(size=n) + 0.2 * np.sin(a)
    m2 = -0.5 * x1 + 0.6 * x2 + 0.3 * rng.normal(size=n) + 0.2 * np.cos(b)
    y = (
        1.2
        + 0.8 * x1
        - 0.4 * x2
        + 1.1 * endog
        + 0.9 * m1
        - 0.6 * m2
        + 0.3 * fe1
        - 0.2 * fe2
        + u
        + 0.25 * rng.normal(size=n)[a]
        + 0.2 * rng.normal(size=n)[b]
    )
    return pd.DataFrame({
        "y": y, "x1": x1, "x2": x2, "z1": z1, "z2": z2, "endog": endog,
        "m1": m1, "m2": m2, "a": a, "b": b, "c": c, "d": d, "fe1": fe1, "fe2": fe2,
    })


def _pair_weight_matrix(df: pd.DataFrame, terms: tuple[tuple[str, ...], ...]) -> np.ndarray:
    n = len(df)
    w = np.zeros((n, n), dtype=np.float64)
    for term in terms:
        if len(term) == 1:
            vals = df[term[0]].to_numpy()
            match = vals[:, None] == vals[None, :]
        else:
            keys = df[list(term)].to_numpy()
            match = np.all(keys[:, None, :] == keys[None, :, :], axis=2)
        w = np.maximum(w, match.astype(np.float64))
    return w


def _inclusion_exclusion_abs_weight_matrix(
    df: pd.DataFrame, terms: tuple[tuple[str, ...], ...]
) -> np.ndarray:
    n = len(df)
    weights: dict[tuple[str, ...], int] = {}
    for size in range(1, len(terms) + 1):
        sign = 1 if size % 2 == 1 else -1
        for combo in itertools.combinations(terms, size):
            union = tuple(sorted({col for t in combo for col in t}))
            weights[union] = weights.get(union, 0) + sign
    w_abs = np.zeros((n, n), dtype=np.float64)
    for cols, wt in weights.items():
        if wt == 0:
            continue
        if len(cols) == 1:
            vals = df[cols[0]].to_numpy()
            match = vals[:, None] == vals[None, :]
        else:
            keys = df[list(cols)].to_numpy()
            match = np.all(keys[:, None, :] == keys[None, :, :], axis=2)
        w_abs += abs(wt) * match.astype(np.float64)
    return w_abs


def _min_groups(df: pd.DataFrame, terms: tuple[tuple[str, ...], ...]) -> int:
    return min(df[list(term)].drop_duplicates().shape[0] for term in terms)


def _clamp_psd(vcov: np.ndarray, scale: np.ndarray) -> np.ndarray:
    k = vcov.shape[0]
    d2 = np.where(np.diag(scale) > 0.0, np.diag(scale), 1.0)
    vals, vecs = np.linalg.eigh(vcov)
    if np.all(vals >= 0.0):
        return vcov
    out = (vecs * np.maximum(vals, 0.0)) @ vecs.T
    out = 0.5 * (out + out.T)
    lost = (np.diag(vcov) < -1e-10 * d2) & (np.diag(out) <= 1e-12 * d2)
    out[lost, :] = np.nan
    out[:, lost] = np.nan
    return out


def _uncentre_intercept(v: np.ndarray, x_means: np.ndarray) -> np.ndarray:
    t = np.eye(len(v))
    t[0, 1:] = -x_means
    return t @ v @ t.T


def _direct_sandwich(
    df: pd.DataFrame,
    X: np.ndarray,
    scores: np.ndarray,
    terms: tuple[tuple[str, ...], ...],
    dfk: int,
    has_intercept: bool = False,
) -> np.ndarray:
    n = len(df)
    if has_intercept:
        x_means = X[:, 1:].mean(axis=0)
        e = scores[:, 0]
        X_c = np.column_stack([np.ones(n), X[:, 1:] - x_means])
        scores_c = X_c * e[:, None]
        bread = np.linalg.inv(X_c.T @ X_c)
    else:
        x_means = None
        scores_c = scores
        bread = np.linalg.inv(X.T @ X)
    w = _pair_weight_matrix(df, terms)
    meat = scores_c.T @ w @ scores_c
    g_min = _min_groups(df, terms)
    ssc = ((n - 1) / (n - dfk)) * (g_min / (g_min - 1))
    v = ssc * (bread @ meat @ bread)
    v = 0.5 * (v + v.T)
    if len(terms) > 1:
        w_abs = _inclusion_exclusion_abs_weight_matrix(df, terms)
        scale = abs(ssc) * (bread @ (scores_c.T @ w_abs @ scores_c) @ bread)
        v = _clamp_psd(v, scale)
    if x_means is not None:
        v = _uncentre_intercept(v, x_means)
    return v


def _demean_fe(df: pd.DataFrame, cols: list[str], fe_col: str) -> pd.DataFrame:
    out = df[cols].copy()
    out -= out.groupby(df[fe_col]).transform("mean")
    return out


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov_fml,terms", FORMULAS)
def test_ols_and_fe_match_direct_double_sum(engine, vcov_fml, terms):
    df = _make_data()
    # Pooled OLS
    fit = ols("y ~ x1 + x2", data=df, vcov=vcov_fml, engine=engine)
    X = np.column_stack([np.ones(len(df)), df["x1"].to_numpy(), df["x2"].to_numpy()])
    y = df["y"].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    scores = X * (y - X @ beta)[:, None]
    ref_v = _direct_sandwich(df, X, scores, terms, dfk=3, has_intercept=True)
    np.testing.assert_allclose(fit.vcov, ref_v, rtol=1e-9, atol=1e-12, equal_nan=True)
    assert fit.results.df_t == _min_groups(df, terms) - 1
    assert fit.as_dict()["model_spec"]["cluster_col"] == " + ".join("^".join(t) for t in terms)

    # Metadata counts
    meta = fit.vcov_meta
    if len(terms) == 1:
        assert "n_clusters_by_var" not in meta
        assert "n_clusters_intersection" not in meta
    else:
        assert meta["n_clusters_by_var"] == [
            df[list(t)].drop_duplicates().shape[0] for t in terms
        ]
        if len(terms) == 2:
            both = list(dict.fromkeys(c for t in terms for c in t))
            assert meta["n_clusters_intersection"] == df[both].drop_duplicates().shape[0]
        else:
            assert "n_clusters_intersection" not in meta

    # One-way FE
    fit_fe = ols("y ~ x1 + x2 | fe1", data=df, vcov=vcov_fml, engine=engine)
    dm = _demean_fe(df, ["y", "x1", "x2"], "fe1")
    X_fe = dm[["x1", "x2"]].to_numpy()
    y_fe = dm["y"].to_numpy()
    beta_fe = np.linalg.lstsq(X_fe, y_fe, rcond=None)[0]
    scores_fe = X_fe * (y_fe - X_fe @ beta_fe)[:, None]
    dfk_fe = 2 + df["fe1"].nunique()
    ref_v_fe = _direct_sandwich(df, X_fe, scores_fe, terms, dfk=dfk_fe)
    np.testing.assert_allclose(fit_fe.vcov, ref_v_fe, rtol=1e-9, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov_fml,terms", FORMULAS)
def test_2sls_matches_direct_double_sum(engine, vcov_fml, terms):
    df = _make_data()
    fit = ols("y ~ x1 | 0 | endog ~ z1 + z2", data=df, vcov=vcov_fml, engine=engine)
    n = len(df)
    Z = np.column_stack([np.ones(n), df["x1"], df["z1"], df["z2"]])
    X_act = np.column_stack([np.ones(n), df["x1"], df["endog"]])
    y = df["y"].to_numpy()
    pi = np.linalg.lstsq(Z, df["endog"].to_numpy(), rcond=None)[0]
    X_hat = np.column_stack([np.ones(n), df["x1"], Z @ pi])
    beta = np.linalg.lstsq(X_hat, y, rcond=None)[0]
    scores = X_hat * (y - X_act @ beta)[:, None]
    ref_v = _direct_sandwich(df, X_hat, scores, terms, dfk=3, has_intercept=True)
    np.testing.assert_allclose(fit.vcov, ref_v, rtol=1e-9, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov_fml,terms", FORMULAS)
def test_mediation_matches_direct_double_sum(engine, vcov_fml, terms):
    df = _make_data()
    fit = ols("y ~ x1 + x2 + via(m1, m2)", data=df, vcov=vcov_fml, engine=engine)
    n = len(df)
    X_m = np.column_stack([np.ones(n), df["x1"], df["x2"]])
    X_o = np.column_stack([np.ones(n), df["x1"], df["x2"], df["m1"], df["m2"]])
    m1, m2, y = df["m1"].to_numpy(), df["m2"].to_numpy(), df["y"].to_numpy()
    a1 = np.linalg.lstsq(X_m, m1, rcond=None)[0]
    a2 = np.linalg.lstsq(X_m, m2, rcond=None)[0]
    co = np.linalg.lstsq(X_o, y, rcond=None)[0]
    b_m = np.linalg.inv(X_m.T @ X_m)
    b_o = np.linalg.inv(X_o.T @ X_o)

    psi = np.column_stack([
        (X_m * (m1 - X_m @ a1)[:, None]) @ b_m,
        (X_m * (m2 - X_m @ a2)[:, None]) @ b_m,
        (X_o * (y - X_o @ co)[:, None]) @ b_o,
    ])
    w = _pair_weight_matrix(df, terms)
    g_min = _min_groups(df, terms)
    ssc_m = ((n - 1) / (n - 3)) * (g_min / (g_min - 1))
    ssc_o = ((n - 1) / (n - 5)) * (g_min / (g_min - 1))
    scales = np.r_[np.full(6, np.sqrt(ssc_m)), np.full(5, np.sqrt(ssc_o))]
    cov = (psi.T @ w @ psi) * np.outer(scales, scales)

    # Check only when each individual equation matrix is PSD (else block clamping applies)
    m1_v = cov[:3, :3]
    m2_v = cov[3:6, 3:6]
    o_v = cov[6:, 6:]
    if all(np.all(np.linalg.eigvalsh(blk) >= -1e-12) for blk in (m1_v, m2_v, o_v)):
        eff = fit.mediation_results.effects
        for j in range(2):
            idx_a1, idx_a2 = 1 + j, 3 + 1 + j
            idx_d, idx_b1, idx_b2 = 6 + 1 + j, 6 + 3, 6 + 4
            assert_se = lambda val, g: np.testing.assert_allclose(
                val, np.sqrt(max(float(g @ cov @ g), 0.0)), rtol=1e-8, atol=1e-11
            )
            g_dir = np.zeros(11); g_dir[idx_d] = 1.0
            assert_se(eff.direct_se[j], g_dir)

            g_i1 = np.zeros(11); g_i1[idx_a1] = co[3]; g_i1[idx_b1] = a1[1 + j]
            assert_se(eff.indirect_se[j, 0], g_i1)

            g_i2 = np.zeros(11); g_i2[idx_a2] = co[4]; g_i2[idx_b2] = a2[1 + j]
            assert_se(eff.indirect_se[j, 1], g_i2)

            g_tie = g_i1 + g_i2
            assert_se(eff.total_indirect_se[j], g_tie)

            g_tot = g_dir + g_tie
            assert_se(eff.total_se[j], g_tot)

    # Always verify memory and duckdb agree
    other = "duckdb" if engine == "memory" else "memory"
    fit2 = ols("y ~ x1 + x2 + via(m1, m2)", data=df, vcov=vcov_fml, engine=other)
    for attr in ("direct_se", "indirect_se", "total_indirect_se", "total_se"):
        np.testing.assert_allclose(
            getattr(fit.mediation_results.effects, attr),
            getattr(fit2.mediation_results.effects, attr),
            rtol=1e-9, atol=1e-12, equal_nan=True,
        )


@pytest.mark.parametrize("engine", ENGINES)
def test_simplification_drops_missing_values_in_superset_term(engine):
    df = _make_data()
    df_na = df.copy()
    df_na["b"] = df_na["b"].astype(float)
    df_na.loc[:25, "b"] = np.nan

    m_simple = ols("y ~ x1 + x2", data=df_na, vcov="~ a", engine=engine)
    m_sup = ols("y ~ x1 + x2", data=df_na, vcov="~ a + a^b", engine=engine)
    assert m_sup.n_obs == m_simple.n_obs == len(df_na)
    assert m_sup.as_dict()["model_spec"]["cluster_col"] == "a"
    np.testing.assert_allclose(m_sup.vcov, m_simple.vcov, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(m_sup.coef(), m_simple.coef(), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("engine", ENGINES)
def test_equivalent_cluster_syntaxes_agree(engine):
    df = _make_data()
    m1 = ols("y ~ x1 + x2", data=df, vcov={"CRV1": "a + b"}, engine=engine)
    m2 = ols("y ~ x1 + x2", data=df, vcov="cluster ~ a + b", engine=engine)
    m3 = ols("y ~ x1 + x2", data=df, vcov="~ a + b", engine=engine)
    for m in (m2, m3):
        np.testing.assert_allclose(m.vcov, m1.vcov, rtol=1e-12, atol=1e-14)
        assert m.as_dict()["model_spec"]["cluster_col"] == "a + b"


def test_se_method_argument_raises_type_error():
    df = _make_data(n=50)
    with pytest.raises(TypeError, match="vcov"):
        ols("y ~ x1", data=df, se_method="HC1")


def test_python_vcov_input_validation():
    df = _make_data(n=50)
    for bad in (["CRV1", "a"], 123, None, {"CRV1": "a", "HC1": "b"}, {}):
        with pytest.raises(TypeError):
            ols("y ~ x1", data=df, vcov=bad)
    with pytest.raises(ValueError, match="~ a"):
        ols("y ~ x1", data=df, vcov="a")
    with pytest.raises(ValueError, match="iid"):
        ols("y ~ x1", data=df, vcov="a")
    for unsupported in (
        "NW", "NW(3) ~ a", "DK(3) ~ a", "conley(50) ~ a + b", "CRV3", "CRV3 ~ a",
        "jackknife ~ a", "wild ~ a", "~ near(a, 2)", "~ dist(a, b, 50)",
        "HC1 ~ a", "HC2 ~ a", "HC3 ~ a", "iid ~ a", "hetero ~ a", "none ~ a",
    ):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification(unsupported)
    for invalid in ("~", "~ a + ", "~ a^", "~ foo(a)", "~ `unclosed", "foo ~ a"):
        with pytest.raises(ValueError):
            parse_vcov_specification(invalid)


@pytest.mark.parametrize("engine", ENGINES)
def test_merged_fe_cluster_and_literal_a_b_column(engine):
    df = _make_data()
    # a_b is its own column unrelated to a^b
    rng = np.random.default_rng(999)
    df["a_b"] = rng.integers(0, 7, size=len(df))

    m_pair = ols("y ~ x1 + x2 | a^b", data=df, vcov="~ a^b", engine=engine)
    assert m_pair.as_dict()["model_spec"]["cluster_col"] == "a^b"
    assert m_pair.get_vcov_fe_params()[3] == 1  # a^b FE is nested in a^b cluster term

    m_col = ols("y ~ x1 + x2 | a^b", data=df, vcov={"CRV1": "a_b"}, engine=engine)
    assert m_col.as_dict()["model_spec"]["cluster_col"] == "a_b"
    assert m_col.results.df_t == 6  # 7 groups in column a_b, not len(a^b)
    assert m_col.get_vcov_fe_params()[3] == 0  # random a_b does not nest a^b

    # Direct double sum check for column a_b with merged FE a^b
    df_fe = df.copy()
    df_fe["_cell"] = df["a"].astype(str) + "_" + df["b"].astype(str)
    m_ref = ols("y ~ x1 + x2 | _cell", data=df_fe, vcov="~ a_b", engine=engine)
    np.testing.assert_allclose(m_col.vcov, m_ref.vcov, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("engine", ENGINES)
def test_nested_fe_rules_for_interaction_terms(engine):
    rng = np.random.default_rng(55)
    n = 300
    firm = rng.integers(0, 15, size=n)
    year = rng.integers(0, 6, size=n)
    state = firm // 3
    x = rng.normal(size=n)
    y = 1.5 * x + 0.3 * firm + 0.2 * year + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "year": year, "state": state})

    # firm is NOT nested in firm^year
    m1 = ols("y ~ x | firm", data=df, vcov="~ firm^year", engine=engine)
    assert m1.get_vcov_fe_params()[3] == 0
    assert m1.vcov_meta["dfk"] == 1 + df["firm"].nunique()

    # firm^year FE IS nested in term firm and in term firm^year
    m2 = ols("y ~ x | firm^year", data=df, vcov="~ firm", engine=engine)
    assert m2.get_vcov_fe_params()[3] == 1
    assert m2.vcov_meta["dfk"] == 2  # k_eff (1) + 1 fully nested FE

    m3 = ols("y ~ x | firm^year", data=df, vcov="~ firm^year", engine=engine)
    assert m3.get_vcov_fe_params()[3] == 1
    assert m3.vcov_meta["dfk"] == 2

    # firm IS nested in state + firm^year (because of state)
    m4 = ols("y ~ x | firm", data=df, vcov="~ state + firm^year", engine=engine)
    assert m4.get_vcov_fe_params()[3] == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_special_column_names_and_backticks(engine):
    df = _make_data(n=120)
    df = df.rename(columns={"a": "near", "b": "dist", "c": "firm id", "d": "a+b"})
    m1 = ols("y ~ x1 + x2", data=df, vcov="~ near + dist + firm id + `a+b`", engine=engine)
    assert m1.as_dict()["model_spec"]["cluster_col"] == "near + dist + firm id + a+b"
    assert m1.vcov.shape == (3, 3)

    # Column named `count` inside an interaction term
    df2 = _make_data(n=120).rename(columns={"a": "count"})
    m2 = ols("y ~ x1 + x2", data=df2, vcov="~ count^b", engine=engine)
    assert m2.vcov.shape == (3, 3)


def test_multiway_psd_warning_and_few_clusters_error():
    warned = False
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = 80
        df = pd.DataFrame({
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "a": rng.integers(0, 3, n),
            "b": rng.integers(0, 3, n),
            "c": rng.integers(0, 3, n),
        })
        df["y"] = df["x"] + rng.normal(size=n)
        with pytest.warns() as record:
            ols("y ~ 0 + x + z", data=df, vcov="~ a + b + c")
        if any("Multi-way cluster variance-covariance matrix" in str(w.message) for w in record):
            warned = True
            break
    assert warned

    df_one = _make_data(n=40)
    df_one["c"] = 0
    with pytest.raises(ValueError, match="Multi-way.*at least 2"):
        ols("y ~ x1", data=df_one, vcov="~ a + b + c")


def test_twoway_matches_pyfixest():
    pf = pytest.importorskip("pyfixest")
    rng = np.random.default_rng(7)
    n = 1500
    a = rng.integers(0, 40, size=n)
    b = rng.integers(0, 30, size=n)
    fe1 = rng.integers(0, 10, size=n)
    fe2 = rng.integers(0, 8, size=n)
    x1 = rng.normal(size=n) + 0.1 * fe1
    x2 = rng.normal(size=n) - 0.1 * fe2
    y = (
        1.0 + 0.8 * x1 - 0.4 * x2 + 0.3 * fe1 - 0.2 * fe2
        + rng.normal(size=40)[a] + rng.normal(size=30)[b] + rng.normal(scale=0.5, size=n)
    )
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "a": a, "b": b, "fe1": fe1, "fe2": fe2})
    for formula, pf_fml in [
        ("y ~ x1 + x2", "y ~ x1 + x2"),
        ("y ~ x1 + x2 | fe1 + fe2", "y ~ x1 + x2 | fe1 + fe2"),
    ]:
        ref = pf.feols(pf_fml, data=df, vcov={"CRV1": "a + b"})
        for engine in ENGINES:
            fit = ols(formula, data=df, vcov="~ a + b", engine=engine)
            np.testing.assert_allclose(fit.se().to_numpy(), ref.se().to_numpy(), rtol=1e-7, atol=1e-10)
            np.testing.assert_allclose(fit.vcov, ref._vcov, rtol=1e-7, atol=1e-10)


def test_vcov_spec_formula_roundtrip_with_backticks():
    spec = VcovSpec.build("~ `a+b`^c + ` d `")
    assert spec.cluster_vars == ["a+b^c", " d "]
    assert spec.formula == "CRV1 ~ `a+b`^c + ` d `"
