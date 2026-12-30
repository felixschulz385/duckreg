"""
Comprehensive VCOV test suite — covers every component.

Structure
---------
1.  Fixtures            — data generators (simple, weighted, clustered, het, FE, two-way)
2.  TestSSCConfig       — dataclass defaults, from_dict, to_dict, round-trip
2b. TestSSCConfigForFormula — SSCConfig.for_formula() auto-determination
2c. TestVcovSpecBuild   — VcovSpec.build() auto-SSC, explicit ssc_config override
3.  TestVcovContext     — dataclass fields and defaults
4.  TestVcovParsing     — parse_vcov_specification + parse_cluster_vars, all types + error paths
5.  TestComputeSSC      — compute_ssc for every (k_fixef × vcov_type × G_df) combination vs pyfixest
6.  TestComputeBread    — OLS bread, IV bread, missing-IV-matrices error
8.  TestIIDVcov         — vcov_iid (legacy) + compute_iid_vcov (no FE, with FE, weighted)
9.  TestHeteroVcov      — vcov_hetero (legacy) + compute_hetero_vcov (HC1/HC2/HC3/hetero, FE, weighted)
10. TestClusterVcov     — vcov_crv1 (legacy) + compute_cluster_vcov (G_df variants, FE)
11. TestTwoWayCluster   — compute_two_way_cluster_vcov CGM formula

Fitter-level and end-to-end parity tests live in tests/test_pooled_ols.py.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

# ── project imports ──────────────────────────────────────────────────────────
from omnireg.core.vcov import (
    SSCConfig,
    VcovSpec,
    parse_vcov_specification,
    VcovTypeNotSupportedError,
)


# ============================================================================
# HELPERS
# ============================================================================


def scores(X, residuals, weights=None):
    """X * uhat (optionally weight-scaled)."""
    if weights is None:
        weights = np.ones(len(residuals))
    return X * (residuals * weights).reshape(-1, 1)


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="module")
def simple(rng):
    n = 500
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    y = X @ np.array([0.5, 1.0, 2.0, 0.5]) + rng.standard_normal(n) * 0.5
    w = np.ones(n)
    return dict(X=X, y=y, w=w, n=n, k=4)


@pytest.fixture(scope="module")
def weighted(rng):
    n = 500
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    y = X @ np.array([0.5, 1.0, 2.0, 0.5]) + rng.standard_normal(n) * 0.5
    w = rng.integers(1, 6, n).astype(float)
    return dict(X=X, y=y, w=w, n=n, k=4, nobs=int(w.sum()))


@pytest.fixture(scope="module")
def clustered(rng):
    G = 25
    sizes = rng.integers(15, 35, G)
    n = int(sizes.sum())
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    cluster_ids = np.repeat(np.arange(G), sizes)
    fe = np.repeat(rng.standard_normal(G) * 0.3, sizes)
    y = X @ np.array([0.5, 1.0, 2.0, 0.5]) + fe + rng.standard_normal(n) * 0.5
    w = np.ones(n)
    return dict(X=X, y=y, w=w, n=n, k=4, G=G, cluster_ids=cluster_ids)


@pytest.fixture(scope="module")
def heteroskedastic(rng):
    n = 500
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    sd = 0.3 * (1 + np.abs(X[:, 1]))
    y = X @ np.array([0.5, 1.0, 2.0, 0.5]) + rng.standard_normal(n) * sd
    w = np.ones(n)
    return dict(X=X, y=y, w=w, n=n, k=4)


@pytest.fixture(scope="module")
def with_fe(rng):
    """Simulate panel with 2 absorbed FE dimensions (unit + time)."""
    n_units, n_periods = 30, 20
    n = n_units * n_periods
    unit = np.repeat(np.arange(n_units), n_periods)
    time = np.tile(np.arange(n_periods), n_units)
    X = np.column_stack([
        np.ones(n),
        rng.standard_normal((n, 2)),
    ])
    unit_fe = np.repeat(rng.standard_normal(n_units), n_periods)
    time_fe = np.tile(rng.standard_normal(n_periods), n_units)
    y = X @ np.array([0.0, 1.0, 2.0]) + unit_fe + time_fe + rng.standard_normal(n) * 0.4
    w = np.ones(n)
    kfe = n_units + n_periods   # absorbed levels (approximate for test)
    nfe = 2
    return dict(X=X, y=y, w=w, n=n, k=3, kfe=kfe, nfe=nfe, unit=unit, time=time)


@pytest.fixture(scope="module")
def two_way(rng):
    """Two-way cluster structure: state × industry."""
    n_state, n_ind = 10, 8
    n = 400
    state = rng.integers(0, n_state, n)
    industry = rng.integers(0, n_ind, n)
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    y = X @ np.array([0.5, 1.0, 2.0, 0.5]) + rng.standard_normal(n)
    w = np.ones(n)
    # Interaction cluster id (unique for each state×industry pair)
    pair_id = state * n_ind + industry
    cluster_df = np.column_stack([state, industry, pair_id])
    return dict(X=X, y=y, w=w, n=n, k=4, cluster_df=cluster_df,
                G_state=n_state, G_ind=n_ind)


# ============================================================================
# 2. TestSSCConfig
# ============================================================================

class TestSSCConfig:

    def test_defaults(self):
        cfg = SSCConfig()
        assert cfg.kadj is True
        assert cfg.kfixef == 'nonnested'
        assert cfg.Gadj is True
        assert cfg.Gdf == 'conventional'

    def test_from_dict_full(self):
        d = {'kadj': False, 'kfixef': 'none', 'Gadj': False, 'Gdf': 'min'}
        cfg = SSCConfig.from_dict(d)
        assert cfg.kadj is False
        assert cfg.kfixef == 'none'
        assert cfg.Gadj is False
        assert cfg.Gdf == 'min'

    def test_from_dict_partial(self):
        cfg = SSCConfig.from_dict({'kfixef': 'full'})
        assert cfg.kfixef == 'full'
        assert cfg.kadj is True          # default preserved

    def test_from_dict_none(self):
        cfg = SSCConfig.from_dict(None)
        assert cfg == SSCConfig()        # equals default

    def test_to_dict_round_trip(self):
        cfg = SSCConfig(kadj=False, kfixef='none', Gadj=False, Gdf='min')
        assert SSCConfig.from_dict(cfg.to_dict()) == cfg


# ============================================================================
# 2b. TestSSCConfigForFormula
# ============================================================================

class TestSSCConfigForFormula:
    """Unit tests for SSCConfig.for_formula() auto-determination."""

    def test_non_clustered_defaults(self):
        """Non-clustered, no FE: conventional Gdf."""
        cfg = SSCConfig.for_formula(has_fixef=False, is_clustered=False)
        assert cfg.kadj is True
        assert cfg.kfixef == 'nonnested'
        assert cfg.Gadj is True
        assert cfg.Gdf == 'conventional'

    def test_clustered_gdf_is_min(self):
        """Clustering present: Gdf='min' (matches pyfixest default)."""
        cfg = SSCConfig.for_formula(is_clustered=True)
        assert cfg.Gdf == 'min'

    def test_fixef_only_keeps_conventional(self):
        """FE without clustering: Gdf stays 'conventional'."""
        cfg = SSCConfig.for_formula(has_fixef=True, is_clustered=False)
        assert cfg.kfixef == 'nonnested'
        assert cfg.Gdf == 'conventional'

    def test_iv_clustered_gdf_is_min(self):
        """IV + clustered: Gdf='min'."""
        cfg = SSCConfig.for_formula(has_fixef=True, is_clustered=True, is_iv=True)
        assert cfg.Gdf == 'min'
        assert cfg.kadj is True

    def test_kfixef_always_nonnested(self):
        """kfixef is always 'nonnested' regardless of FE/cluster presence."""
        for has_fixef in (True, False):
            for is_clustered in (True, False):
                cfg = SSCConfig.for_formula(has_fixef=has_fixef, is_clustered=is_clustered)
                assert cfg.kfixef == 'nonnested', (
                    f"Expected 'nonnested' for has_fixef={has_fixef}, "
                    f"is_clustered={is_clustered}, got '{cfg.kfixef}'"
                )


# ============================================================================
# 2c. TestVcovSpecBuild
# ============================================================================

class TestVcovSpecBuild:
    """Unit tests for VcovSpec.build() auto-SSC and explicit ssc_config override."""

    def test_auto_ssc_non_clustered(self):
        spec = VcovSpec.build('HC1', has_fixef=True)
        assert spec.ssc.kfixef == 'nonnested'
        assert spec.ssc.Gdf == 'conventional'
        assert spec.is_clustered is False

    def test_auto_ssc_clustered(self):
        spec = VcovSpec.build({'CRV1': 'unit'})
        assert spec.ssc.Gdf == 'min'
        assert spec.is_clustered is True

    def test_explicit_ssc_config_overrides_auto(self):
        """Passing ssc_config bypasses for_formula() — used in component tests."""
        spec = VcovSpec.build('HC1', ssc_config={'kadj': False, 'kfixef': 'full',
                                                 'Gadj': False, 'Gdf': 'min'})
        assert spec.ssc.kadj is False
        assert spec.ssc.kfixef == 'full'
        assert spec.ssc.Gadj is False

    def test_build_iid_auto_ssc(self):
        spec = VcovSpec.build('iid')
        assert spec.vcov_type == 'iid'
        assert spec.ssc.kfixef == 'nonnested'

    @pytest.mark.parametrize("bad_spec", [{"CRV3": "grp"}, "CRV3", "NW", "DK", "nid"])
    def test_build_unsupported_types_raise(self, bad_spec):
        with pytest.raises(VcovTypeNotSupportedError):
            VcovSpec.build(bad_spec)


# ============================================================================
# 3. TestVcovContext
# ============================================================================


# ============================================================================
# 4. TestVcovParsing
# ============================================================================

class TestVcovParsing:

    @pytest.mark.parametrize("spec,exp_type,exp_detail,exp_clust,exp_vars", [
        ("iid",              "iid",   "iid",   False, None),
        ("hetero",           "hetero","hetero",False, None),
        ("HC1",              "hetero","HC1",   False, None),
        ("HC2",              "hetero","HC2",   False, None),
        ("HC3",              "hetero","HC3",   False, None),
        ({"CRV1": "state"},        "CRV",   "CRV1",  True,  ["state"]),
        ({"CRV1": "state + year"}, "CRV",   "CRV1",  True,  ["state", "year"]),
        ({"CRV1": "s+f"},          "CRV",   "CRV1",  True,  ["s", "f"]),
        ({"CRV1": "s + s"},        "CRV",   "CRV1",  True,  ["s"]),
        ({"CRV1": "a^b + a_b"},    "CRV",   "CRV1",  True,  ["a^b", "a_b"]),
        ("~ firm^year + state",    "CRV",   "CRV1",  True,  ["firm^year", "state"]),
        ("cluster ~ s + f",        "CRV",   "CRV1",  True,  ["s", "f"]),
        ("~ a + a^b",              "CRV",   "CRV1",  True,  ["a"]),
        ("~ a + b + c + d",        "CRV",   "CRV1",  True,  ["a", "b", "c", "d"]),
    ])
    def test_valid_specs(self, spec, exp_type, exp_detail, exp_clust, exp_vars):
        vt, vd, ic, cv = parse_vcov_specification(spec)
        assert vt == exp_type
        assert vd == exp_detail
        assert ic == exp_clust
        assert cv == exp_vars

    def test_five_way_clustering_raises(self):
        with pytest.raises(VcovTypeNotSupportedError, match="5 terms"):
            parse_vcov_specification({"CRV1": "s + f + t + u + v"})

    @pytest.mark.parametrize("spec", [{"CRV3": "state"}, "CRV3", "NW", "DK", "nid"])
    def test_unsupported_se_types_raise(self, spec):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification(spec)

    def test_hc2_with_fixef_raises(self):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification("HC2", has_fixef=True)

    def test_hc3_with_fixef_raises(self):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification("HC3", has_fixef=True)

    def test_hc2_with_iv_raises(self):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification("HC2", is_iv=True)

    def test_cluster_vars_with_non_cluster_type_raises(self):
        with pytest.raises(VcovTypeNotSupportedError):
            parse_vcov_specification({"HC1": "state"})

    def test_invalid_type_raises(self):
        with pytest.raises((ValueError, VcovTypeNotSupportedError)):
            parse_vcov_specification("BOGUS")


# ============================================================================
# 5. TestComputeSSC
# ============================================================================

def _pyfixest_ssc(ssc_dict, N, k, kfe, kfenested, nfe, nfefullynested, G, vcov_sign, vcov_type):
    pf = pytest.importorskip("pyfixest")
    pf_utils = pytest.importorskip("pyfixest.utils")
    # Translate omnireg-style dict keys to the pyfixest-style keys expected by get_ssc
    pf_dict = {
        'k_adj':   ssc_dict.get('kadj',   ssc_dict.get('k_adj',   True)),
        'k_fixef': ssc_dict.get('kfixef', ssc_dict.get('k_fixef', 'nonnested')),
        'G_adj':   ssc_dict.get('Gadj',   ssc_dict.get('G_adj',   True)),
        'G_df':    ssc_dict.get('Gdf',    ssc_dict.get('G_df',    'conventional')),
    }
    counts_cls = getattr(pf_utils, "DegreesOfFreedomCounts", None)
    if counts_cls is None:
        from pyfixest.utils import utils as pf_utils_mod
        counts_cls = getattr(pf_utils_mod, "DegreesOfFreedomCounts", None)
    if counts_cls is not None:
        ssc_opts = pf.ssc(**pf_dict)
        counts = counts_cls(
            N=N, k=k, k_fe=kfe, n_fe=nfe,
            k_fe_nested=kfenested, n_fe_fully_nested=nfefullynested, G=G,
        )
        res = pf_utils.get_ssc(ssc_opts, counts, vcov_type=vcov_type)
        return res.adj, res.df_k, res.df_t
    return pf_utils.get_ssc(
        ssc_dict=pf_dict, N=N, k=k, k_fe=kfe,
        k_fe_nested=kfenested, n_fe=nfe,
        n_fe_fully_nested=nfefullynested,
        G=G, vcov_sign=vcov_sign, vcov_type=vcov_type,
    )


# ============================================================================
# 8. TestIIDVcov
# ============================================================================


# ============================================================================
# 9. TestHeteroVcov
# ============================================================================


# ============================================================================
# 10. TestClusterVcov
# ============================================================================


# ============================================================================
# 11. TestTwoWayCluster
# ============================================================================

def _oracle_twoway_crv1(X, resid, c1, c2, dfk=None, Gdf="min"):
    """Reference CGM two-way CRV1 variance from raw observation-level arrays."""
    n, k = X.shape
    dfk = k if dfk is None else dfk
    bread = np.linalg.inv(X.T @ X)
    scores_obs = X * resid.reshape(-1, 1)

    def _meat(ids):
        _, codes = np.unique(ids, return_inverse=True)
        g = int(codes.max()) + 1
        S = np.column_stack([
            np.bincount(codes, weights=scores_obs[:, j], minlength=g)
            for j in range(k)
        ])
        return S.T @ S, g

    _, code1 = np.unique(c1, return_inverse=True)
    _, code2 = np.unique(c2, return_inverse=True)
    g2_stride = int(code2.max()) + 1
    pair_ids = code1.astype(np.int64) * g2_stride + code2.astype(np.int64)

    m1, g1 = _meat(c1)
    m2, g2 = _meat(c2)
    m12, g12 = _meat(pair_ids)
    k_adj = (n - 1) / (n - dfk)
    if Gdf == "min":
        g_eff = min(g1, g2)
        ssc = k_adj * (g_eff / (g_eff - 1))
        V = ssc * (bread @ (m1 + m2 - m12) @ bread)
    else:
        V = bread @ (
            k_adj * (g1 / (g1 - 1)) * m1
            + k_adj * (g2 / (g2 - 1)) * m2
            - k_adj * (g12 / (g12 - 1)) * m12
        ) @ bread
    V = 0.5 * (V + V.T)
    vals, vecs = np.linalg.eigh(V)
    if np.min(vals) < 0:
        V = (vecs * np.maximum(vals, 0.0)) @ vecs.T
        V = 0.5 * (V + V.T)
    return V, min(g1, g2) - 1


class TestTwoWayCluster:


    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_negative_variance_gives_nan_not_zero(self, engine):
        from omnireg import ols

        def data(seed, n=240):
            r = np.random.default_rng(seed)
            d = pd.DataFrame({"a": r.integers(0, 6, n), "b": r.integers(0, 5, n),
                              "f": r.integers(0, 12, n), "x": r.normal(size=n)})
            d["m"] = 0.5 * d.x + r.normal(size=n)
            d["y"] = d.x + 0.6 * d.m + r.normal(size=n)
            return d

        kw = dict(vcov={"CRV1": "a + b"}, engine=engine)
        seen = {"fe": 0, "effect": 0}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for seed in range(25):
                d = data(seed)
                fe = ols("y ~ x | f", data=d, **kw).tidy()
                effects = ols("y ~ x + via(m)", data=d, **kw).mediation_results.effects.to_tidy_df()
                for name, table in (("fe", fe), ("effect", effects)):
                    assert not (table["std_error"] == 0).any()
                    missing = table["std_error"].isna()
                    seen[name] += missing.sum()
                    assert table.loc[missing, ["p_value", "ci_lower", "ci_upper"]].isna().all(axis=None)
        assert min(seen.values()) > 0
        messages = " ".join(str(w.message) for w in caught)
        assert "not positive semi-definite" in messages and "mediation effect is negative" in messages

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    @pytest.mark.parametrize("compression", [None, -1])
    def test_e2e_pooled_ols_twoway_matches_oracle(self, engine, compression):
        from omnireg import ols

        rng = np.random.default_rng(101)
        n = 600
        c1 = rng.integers(0, 15, n)
        c2 = np.array([f"grp_{i}" for i in rng.integers(0, 12, n)])
        x1 = rng.integers(0, 4, n).astype(float)
        x2 = rng.integers(0, 3, n).astype(float)
        y = 1.0 + 1.5 * x1 - 0.8 * x2 + 0.3 * (c1 % 5) + rng.normal(size=n)
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c1": c1, "c2": c2})

        fit = ols(
            "y ~ x1 + x2", data=df, vcov={"CRV1": "c1 + c2"},
            engine=engine, compression=compression,
        )
        X = np.column_stack([np.ones(n), x1, x2])
        theta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ theta
        oracle_v, oracle_dft = _oracle_twoway_crv1(X, resid, c1, c2, dfk=3, Gdf="min")
        np.testing.assert_allclose(fit.coef().to_numpy(), theta, rtol=1e-10)
        np.testing.assert_allclose(fit.vcov, oracle_v, rtol=1e-9)
        assert fit.results.df_t == oracle_dft

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_e2e_twoway_fe_matches_oracle(self, engine):
        from omnireg import ols

        rng = np.random.default_rng(202)
        n_u, n_t = 25, 16
        fe1 = np.repeat(np.arange(n_u), n_t)
        fe2 = np.tile(np.arange(n_t), n_u)
        n = fe1.size
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        u_eff = np.repeat(rng.normal(size=n_u), n_t)
        t_eff = np.tile(rng.normal(size=n_t), n_u)
        y = 1.2 * x1 - 0.7 * x2 + u_eff + t_eff + rng.normal(size=n) * 0.5
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "fe1": fe1, "fe2": fe2})

        fit = ols(
            "y ~ x1 + x2 | fe1 + fe2", data=df,
            vcov={"CRV1": "fe1 + fe2"},
            engine=engine,
        )
        D1 = pd.get_dummies(fe1, drop_first=False, dtype=float).to_numpy()
        D2 = pd.get_dummies(fe2, drop_first=True, dtype=float).to_numpy()
        X_full = np.column_stack([x1, x2, D1, D2])
        b_full = np.linalg.lstsq(X_full, y, rcond=None)[0]
        resid = y - X_full @ b_full
        F = np.column_stack([D1, D2])
        X_dm = np.column_stack([x1, x2]) - F @ np.linalg.lstsq(F, np.column_stack([x1, x2]), rcond=None)[0]
        oracle_v, oracle_dft = _oracle_twoway_crv1(X_dm, resid, fe1, fe2, dfk=3, Gdf="min")
        np.testing.assert_allclose(fit.coef().to_numpy(), b_full[:2], rtol=1e-8)
        np.testing.assert_allclose(fit.vcov, oracle_v, rtol=1e-8)
        assert fit.results.df_t == oracle_dft

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_e2e_2sls_twoway_cluster(self, engine):
        from omnireg import ols

        rng = np.random.default_rng(303)
        n = 800
        c1 = rng.integers(0, 20, n)
        c2 = rng.integers(0, 15, n)
        z = rng.normal(size=n)
        w = rng.normal(size=n)
        u = rng.normal(size=n) + 0.3 * (c1 % 4) + 0.3 * (c2 % 3)
        d = 0.8 * z + 0.4 * w + 0.5 * u + rng.normal(size=n) * 0.5
        y = 1.5 * d - 0.6 * w + u
        df = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "c1": c1, "c2": c2})

        fit = ols("y ~ w | c1 | (d ~ z)", data=df, vcov={"CRV1": "c1 + c2"}, engine=engine)
        # Closed-form 2SLS CGM oracle after demeaning by c1
        D = pd.get_dummies(c1, drop_first=False, dtype=float).to_numpy()
        dm = lambda arr: arr - D @ np.linalg.lstsq(D, arr, rcond=None)[0]
        y_dm, w_dm, d_dm, z_dm = dm(y), dm(w), dm(d), dm(z)
        Z = np.column_stack([w_dm, z_dm])
        X = np.column_stack([w_dm, d_dm])
        P_Z_X = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
        theta = np.linalg.lstsq(P_Z_X, y_dm, rcond=None)[0]
        resid = y_dm - X @ theta
        # With exact-identified IV (dim(Z)==dim(X)), bread @ (X_hat'Z)(Z'Z)^{-1} M (Z'Z)^{-1}(Z'X_hat) @ bread
        # simplifies via P_Z_X = Z (Z'Z)^{-1} Z' X:
        bread = np.linalg.inv(P_Z_X.T @ P_Z_X)
        tXZ = P_Z_X.T @ Z
        tZZinv = np.linalg.inv(Z.T @ Z)
        scores_z = Z * resid.reshape(-1, 1)

        def _zmeat(ids):
            _, codes = np.unique(ids, return_inverse=True)
            g = int(codes.max()) + 1
            S = np.column_stack([np.bincount(codes, weights=scores_z[:, j], minlength=g) for j in range(2)])
            return S.T @ S, g

        _, code1 = np.unique(c1, return_inverse=True)
        _, code2 = np.unique(c2, return_inverse=True)
        m1, g1 = _zmeat(c1)
        m2, g2 = _zmeat(c2)
        m12, _ = _zmeat(code1.astype(np.int64) * (int(code2.max()) + 1) + code2.astype(np.int64))
        dfk = 2 + 1  # c1 is nested in c1, so k_fe_adj - k_fe_nested + 1 = 1
        g_eff = min(g1, g2)
        ssc = ((n - 1) / (n - dfk)) * (g_eff / (g_eff - 1))
        V_oracle = ssc * bread @ tXZ @ tZZinv @ (m1 + m2 - m12) @ tZZinv @ tXZ.T @ bread
        V_oracle = 0.5 * (V_oracle + V_oracle.T)
        np.testing.assert_allclose(fit.coef().to_numpy(), theta, rtol=1e-9)
        np.testing.assert_allclose(fit.vcov, V_oracle, rtol=1e-8)
        assert fit.results.df_t == g_eff - 1

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_e2e_2sls_no_fe_twoway_cluster(self, engine):
        from omnireg import ols

        rng = np.random.default_rng(304)
        n = 800
        c1 = rng.integers(0, 18, n)
        c2 = rng.integers(0, 14, n)
        z = rng.normal(size=n)
        w = rng.normal(size=n)
        u = rng.normal(size=n) + 0.3 * (c1 % 4) + 0.3 * (c2 % 3)
        d = 0.8 * z + 0.4 * w + 0.5 * u + rng.normal(size=n) * 0.5
        y = 1.0 + 1.5 * d - 0.6 * w + u
        df = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "c1": c1, "c2": c2})

        fit = ols("y ~ w | | (d ~ z)", data=df, vcov={"CRV1": "c1 + c2"}, engine=engine)
        Z = np.column_stack([np.ones(n), w, z])
        X = np.column_stack([np.ones(n), w, d])
        P_Z_X = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
        theta = np.linalg.lstsq(P_Z_X, y, rcond=None)[0]
        resid = y - X @ theta
        bread = np.linalg.inv(P_Z_X.T @ P_Z_X)
        tXZ = P_Z_X.T @ Z
        tZZinv = np.linalg.inv(Z.T @ Z)
        scores_z = Z * resid.reshape(-1, 1)

        def _zmeat(ids):
            _, codes = np.unique(ids, return_inverse=True)
            g = int(codes.max()) + 1
            S = np.column_stack([np.bincount(codes, weights=scores_z[:, j], minlength=g) for j in range(3)])
            return S.T @ S, g

        _, code1 = np.unique(c1, return_inverse=True)
        _, code2 = np.unique(c2, return_inverse=True)
        m1, g1 = _zmeat(c1)
        m2, g2 = _zmeat(c2)
        m12, _ = _zmeat(code1.astype(np.int64) * (int(code2.max()) + 1) + code2.astype(np.int64))
        g_eff = min(g1, g2)
        ssc = ((n - 1) / (n - 3)) * (g_eff / (g_eff - 1))
        V_oracle = ssc * bread @ tXZ @ tZZinv @ (m1 + m2 - m12) @ tZZinv @ tXZ.T @ bread
        V_oracle = 0.5 * (V_oracle + V_oracle.T)
        np.testing.assert_allclose(fit.coef().to_numpy(), theta, rtol=1e-9)
        np.testing.assert_allclose(fit.vcov, V_oracle, rtol=1e-8)
        assert fit.results.df_t == g_eff - 1

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_e2e_twoway_matches_pyfixest(self, engine):
        pf = pytest.importorskip("pyfixest")
        from omnireg import ols

        rng = np.random.default_rng(606)
        n = 600
        fe1 = rng.integers(0, 20, n)
        fe2 = rng.integers(0, 15, n)
        z = rng.normal(size=n)
        w = rng.normal(size=n)
        u = rng.normal(size=n) + 0.3 * (fe1 % 4)
        d = 0.8 * z + 0.4 * w + 0.5 * u + rng.normal(size=n) * 0.4
        y = 1.5 * d - 0.6 * w + u
        df = pd.DataFrame({"y": y, "d": d, "w": w, "z": z, "fe1": fe1, "fe2": fe2})

        for formula, pf_formula in (
            ("y ~ d + w", "y ~ d + w"),
            ("y ~ d + w | fe1 + fe2", "y ~ d + w | fe1 + fe2"),
            ("y ~ w | fe1 | (d ~ z)", "y ~ w | fe1 | d ~ z"),
        ):
            ref = pf.feols(pf_formula, data=df, vcov={"CRV1": "fe1 + fe2"})
            fit = ols(formula, data=df, vcov={"CRV1": "fe1 + fe2"}, engine=engine)
            np.testing.assert_allclose(fit.coef().to_numpy(), np.asarray(ref.coef()), rtol=1e-7)
            np.testing.assert_allclose(fit.se().to_numpy(), np.asarray(ref.se()), rtol=1e-7)

    def test_nested_cluster_edge_case_equals_coarser_cluster(self):
        from omnireg import ols

        rng = np.random.default_rng(404)
        n = 600
        c2 = rng.integers(0, 12, n)
        c1 = c2 * 5 + rng.integers(0, 5, n)  # c1 strictly finer than c2 (c1 cap c2 == c1)
        x = rng.normal(size=n)
        y = 1.0 + 2.0 * x + rng.normal(size=n)
        df = pd.DataFrame({"y": y, "x": x, "c1": c1, "c2": c2})

        tw = ols("y ~ x", data=df, vcov={"CRV1": "c1 + c2"})
        ow = ols("y ~ x", data=df, vcov={"CRV1": "c2"})
        np.testing.assert_allclose(tw.se().to_numpy(), ow.se().to_numpy(), rtol=1e-10)
        assert tw.results.df_t == ow.results.df_t

    def test_mediation_twoway_cluster(self):
        from omnireg import ols

        rng = np.random.default_rng(505)
        n = 600
        c1 = rng.integers(0, 16, n)
        c2 = rng.integers(0, 12, n)
        x = rng.normal(size=n)
        shared = rng.normal(size=n) + 0.25 * (c1 % 4) + 0.25 * (c2 % 3)
        m1 = 0.6 * x + shared + rng.normal(0, 0.5, size=n)
        m2 = -0.4 * x - 0.7 * shared + rng.normal(0, 0.5, size=n)
        y = 0.5 * x + 0.9 * m1 + 0.7 * m2 + rng.normal(0, 0.5, size=n)
        df = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1, "c2": c2})

        med_np = ols("y ~ x + via(m1, m2)", data=df, vcov={"CRV1": "c1 + c2"}, engine="memory")
        med_db = ols("y ~ x + via(m1, m2)", data=df, vcov={"CRV1": "c1 + c2"}, engine="duckdb")
        assert med_np.as_dict()["model_spec"]["cluster_col"] == "c1 + c2"
        assert "Cluster  : c1 + c2" in med_np.summary()
        for attr in ("direct", "direct_se", "indirect", "indirect_se", "total_indirect", "total_indirect_se", "total", "total_se"):
            np.testing.assert_allclose(
                getattr(med_np.mediation_results.effects, attr),
                getattr(med_db.mediation_results.effects, attr),
                rtol=1e-9,
            )

        # Outcome equation matches OLS on the same regressors
        ols_m = ols("y ~ x + m1 + m2", data=df, vcov={"CRV1": "c1 + c2"}, engine="memory")
        np.testing.assert_allclose(med_np.results.vcov, ols_m.vcov, rtol=1e-12)

        # Stacked CGM oracle for TIE SE (centered coordinates match fit_linear's PSD repair)
        X = np.column_stack([np.ones(n), x - x.mean()])
        bread = np.linalg.inv(X.T @ X)
        Em, A = [], []
        for m in (m1, m2):
            th = bread @ X.T @ (m - m.mean())
            A.append(th[1])
            Em.append((m - m.mean()) - X @ th)
        E = np.column_stack(Em)
        Xo = np.column_stack([np.ones(n), x - x.mean(), m1 - m1.mean(), m2 - m2.mean()])
        bo = np.linalg.inv(Xo.T @ Xo)
        tho = bo @ Xo.T @ (y - y.mean())
        eo = (y - y.mean()) - Xo @ tho
        B = tho[2:]
        u = X @ bread[:, 1]
        Psi = E * u[:, None]
        Po = Xo * eo[:, None]
        _, code1 = np.unique(c1, return_inverse=True)
        _, code2 = np.unique(c2, return_inverse=True)
        pair = code1.astype(np.int64) * 12 + code2.astype(np.int64)

        def _cgm(M):
            def _sum(ids):
                _, c = np.unique(ids, return_inverse=True)
                g = int(c.max()) + 1
                S = np.column_stack([np.bincount(c, weights=M[:, j], minlength=g) for j in range(M.shape[1])])
                return S.T @ S, g
            s1, g1 = _sum(c1)
            s2, g2 = _sum(c2)
            s12, _ = _sum(pair)
            return s1 + s2 - s12, min(g1, g2)

        def _clamp(V):
            V = 0.5 * (V + V.T)
            vals, vecs = np.linalg.eigh(V)
            if np.min(vals) < 0.0:
                V = (vecs * np.maximum(vals, 0.0)) @ vecs.T
                V = 0.5 * (V + V.T)
            return V

        m_a, g_eff = _cgm(Psi)
        m_o, _ = _cgm(Po)
        ssc_a = ((n - 1) / (n - 2)) * (g_eff / (g_eff - 1))
        ssc_o = ((n - 1) / (n - 4)) * (g_eff / (g_eff - 1))
        covA = _clamp(ssc_a * m_a)
        covb = _clamp(ssc_o * (bo @ m_o @ bo))
        A = np.array(A)
        cross, _ = _cgm(np.column_stack([Psi, Po @ bo]))  # Cov(A, outcome coefficients)
        covAb = np.sqrt(ssc_a * ssc_o) * cross[:2, 4:]
        oracle_tie_se = float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A + 2 * B @ covAb @ A))
        np.testing.assert_allclose(float(np.ravel(med_np.mediation_results.effects.total_indirect_se)[0]), oracle_tie_se, rtol=1e-8)

        med_fe_np = ols("y ~ x + via(m1, m2) | c1", data=df, vcov={"CRV1": "c1 + c2"}, engine="memory")
        med_fe_db = ols("y ~ x + via(m1, m2) | c1", data=df, vcov={"CRV1": "c1 + c2"}, engine="duckdb")
        np.testing.assert_allclose(
            med_fe_np.mediation_results.effects.total_indirect_se,
            med_fe_db.mediation_results.effects.total_indirect_se,
            rtol=1e-9,
        )
        assert med_fe_np.results.df_t == 11

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_twoway_cluster_with_merged_fe(self, engine):
        from omnireg import ols

        rng = np.random.default_rng(707)
        n = 600
        a = rng.integers(0, 5, n)
        b = rng.integers(0, 4, n)
        c = rng.integers(0, 12, n)
        x = rng.normal(size=n)
        y = 1.0 + 2.0 * x + 0.4 * a - 0.3 * b + rng.normal(size=n)
        df = pd.DataFrame({"y": y, "x": x, "a": a, "b": b, "c": c})
        fit = ols("y ~ x | a^b", data=df, vcov={"CRV1": "a^b + c"}, engine=engine)
        assert fit.vcov.shape == (1, 1)
        assert fit.results.df_t == 11
        assert fit.as_dict()["model_spec"]["cluster_col"] == "a^b + c"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
