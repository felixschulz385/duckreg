"""
Pooled (no FE) OLS and IV accuracy tests — including VCOV function tests.

Structure
---------
A.  Helpers             — ols(), scores() for building vcov matrices from scratch
B.  Low-level fixtures  — generic numpy arrays (simple, weighted, clustered, het, FE)
C.  Panel fixtures      — balanced panel parquet file for end-to-end accuracy
D.  TestPooledCoef      — coefficient / SE parity vs pyfixest.feols (8 + 1 tests)
H.  TestVcovVsPyfixest  — numerical SE parity with pyfixest for all SE types

FE-method-specific tests live in:
  - tests/test_fe_demean.py   (iterative-demean method)
  - tests/test_2sls.py        (2SLS)
"""

import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg

from duckreg.core.vcov import (
    SSCConfig,
    VcovContext,
    compute_iid_vcov,
    compute_hetero_vcov,
    compute_cluster_vcov,
)
from duckreg.core.linalg import safe_solve, safe_inv
from tests.helpers import (
    assert_coef_se_close,
    assert_coef_near_true,
    duckreg_coef_se,
    duckreg_se_method,
    make_fe_regression_panel,
    pyfixest_coef_se,
    pyfixest_vcov,
)

ENGINES = ["numpy", "duckdb"]


# ============================================================================
# A. Helpers
# ============================================================================

def ols(X, y, weights=None):
    """Return theta, XtXinv, residuals, rss for WLS."""
    if weights is None:
        weights = np.ones(len(y))
    w = weights.flatten()
    sqw = np.sqrt(w).reshape(-1, 1)
    Xw = X * sqw
    yw = (y * sqw.flatten())
    XtX = Xw.T @ Xw
    Xty = Xw.T @ yw
    theta = safe_solve(XtX, Xty)
    XtXinv = safe_inv(XtX)
    residuals = y.flatten() - X @ theta
    rss = float((residuals ** 2 * w).sum())
    return theta, XtXinv, residuals, rss


def scores(X, residuals, weights=None):
    """X * uhat (optionally weight-scaled)."""
    if weights is None:
        weights = np.ones(len(residuals))
    return X * (residuals * weights).reshape(-1, 1)


# ============================================================================
# B. Low-level fixtures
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


# ============================================================================
# C. Panel fixtures
# ============================================================================

def _make_balanced_panel() -> pd.DataFrame:
    return make_fe_regression_panel(n_pixels=1000, n_years=10)


@pytest.fixture(scope="module")
def balanced_df():
    return _make_balanced_panel()


@pytest.fixture(scope="module")
def balanced_path(balanced_df, tmp_path_factory):
    path = tmp_path_factory.mktemp("pooled_ols") / "balanced.parquet"
    balanced_df.to_parquet(path, index=False)
    return str(path)


# ============================================================================
# D. TestPooledCoef — coefficient / SE parity vs pyfixest
# ============================================================================

def _duckreg(formula, path, vcov, engine):
    return duckreg(formula=formula, data=path, seed=42,
                   compression=5, se_method=vcov, engine=engine)


def check_pooled(df, path, *, engine, has_iv, vcov):
    pf = pytest.importorskip("pyfixest")
    f_pf = ("modis_median ~ exog_control + [ntl_harm ~ rainfall]"
            if has_iv else "modis_median ~ ntl_harm + exog_control")
    fit_pf = pf.feols(f_pf, df, vcov=pyfixest_vcov(vcov))

    if has_iv:
        f_dr = "modis_median ~ exog_control | 0 | (ntl_harm ~ rainfall)"
    else:
        f_dr = "modis_median ~ ntl_harm + exog_control"

    m = _duckreg(f_dr, path, duckreg_se_method(vcov), engine)
    pf_coef, pf_se = pyfixest_coef_se(fit_pf, "ntl_harm", has_iv)
    dr_coef, dr_se = duckreg_coef_se(m)

    assert_coef_se_close(
        dr_coef,
        pf_coef,
        dr_se,
        pf_se,
        coef_rtol=1e-3 if has_iv else 1e-4,
        se_rtol=1e-2 if has_iv else 5e-3,
        label=f"pooled iv={has_iv} engine={engine} vcov={vcov}",
    )


# 8 pooled tests: 2 fitters × 2 IV × 2 vcov classes
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("has_iv", [False, True])
@pytest.mark.parametrize("vcov", ["HC1", "CRV1"])
def test_pooled(balanced_df, balanced_path, engine, has_iv, vcov):
    """Pooled OLS/IV: engine and SE method are the only axes that matter here."""
    check_pooled(balanced_df, balanced_path, engine=engine, has_iv=has_iv, vcov=vcov)


# 1 pooled iid sanity test
def test_pooled_iid_sanity(balanced_df, balanced_path):
    check_pooled(balanced_df, balanced_path, engine="numpy", has_iv=False, vcov="iid")


def test_pooled_simple_dgp_matches_pyfixest_and_truth(parquet_path_factory):
    pf = pytest.importorskip("pyfixest")
    rng = np.random.default_rng(123)
    n = 1200
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
        }
    )
    df["y"] = 1.0 + 1.5 * df["x1"] + 0.8 * df["x2"] + rng.standard_normal(n) * 0.4
    path = parquet_path_factory(df, "pooled_simple_truth.parquet")

    pf_fit = pf.feols("y ~ x1 + x2", data=df, vcov="HC1")
    model = duckreg("y ~ x1 + x2", data=path, se_method="HC1", engine="duckdb")
    summary = model.tidy().set_index("variable")

    np.testing.assert_allclose(
        float(summary.loc["x1", "estimate"]),
        float(pf_fit.coef().loc["x1"]),
        rtol=1e-4,
        err_msg="pooled x1 coefficient mismatch vs pyfixest",
    )
    np.testing.assert_allclose(
        float(summary.loc["x2", "estimate"]),
        float(pf_fit.coef().loc["x2"]),
        rtol=1e-4,
        err_msg="pooled x2 coefficient mismatch vs pyfixest",
    )
    np.testing.assert_allclose(
        float(summary.loc["x1", "std_error"]),
        float(pf_fit.se().loc["x1"]),
        rtol=5e-3,
        err_msg="pooled x1 SE mismatch vs pyfixest",
    )
    np.testing.assert_allclose(
        float(summary.loc["x2", "std_error"]),
        float(pf_fit.se().loc["x2"]),
        rtol=5e-3,
        err_msg="pooled x2 SE mismatch vs pyfixest",
    )
    assert_coef_near_true(
        float(summary.loc["x1", "estimate"]),
        1.5,
        rtol=0.03,
        label="pooled x1 vs DGP",
    )
    assert_coef_near_true(
        float(summary.loc["x2", "estimate"]),
        0.8,
        rtol=0.05,
        label="pooled x2 vs DGP",
    )


# ============================================================================
# H. TestVcovVsPyfixest
# ============================================================================

class TestVcovVsPyfixest:
    """Numerical parity with pyfixest.feols for all SE types.

    Uses pyfixest as an oracle — runs feols() on the same data and compares
    standard errors returned by duckreg compute functions.
    """

    @pytest.fixture(autouse=True)
    def _pyfixest(self):
        try:
            from pyfixest.estimation import feols
            self._feols = feols
        except ImportError:
            pytest.skip("pyfixest not available")

    def _pyfixest_se(self, df, formula, vcov):
        fit = self._feols(formula, data=df, vcov=vcov)
        return fit.se()

    # ── IID ────────────────────────────────────────────────────────────────

    def test_iid_parity(self, simple, rng):
        X, y, n, k = simple['X'], simple['y'], simple['n'], simple['k']
        df = pd.DataFrame(X[:, 1:], columns=['x1', 'x2', 'x3'])
        df['y'] = y
        theta, XtXinv, resid, rss = ols(X, y)

        ctx = VcovContext(N=n, k=k)
        cfg = SSCConfig.from_dict({'kadj': True, 'kfixef': 'none', 'Gadj': True, 'Gdf': 'conventional'})
        vcov, _ = compute_iid_vcov(XtXinv, rss, ctx, cfg)
        our_se = np.sqrt(np.diag(vcov))[1:]   # drop intercept

        ref_se = self._pyfixest_se(df, 'y ~ x1 + x2 + x3', vcov='iid').values[1:]
        np.testing.assert_allclose(our_se, ref_se, rtol=1e-4,
                                   err_msg="IID SE mismatch vs pyfixest")

    # ── HC1 ────────────────────────────────────────────────────────────────

    def test_hc1_parity(self, heteroskedastic, rng):
        X, y, n, k = heteroskedastic['X'], heteroskedastic['y'], heteroskedastic['n'], heteroskedastic['k']
        df = pd.DataFrame(X[:, 1:], columns=['x1', 'x2', 'x3'])
        df['y'] = y
        theta, XtXinv, resid, _ = ols(X, y)
        sc = X * resid.reshape(-1, 1)

        cfg = SSCConfig.from_dict({'kadj': True, 'kfixef': 'full', 'Gadj': True, 'Gdf': 'conventional'})
        vcov, _ = compute_hetero_vcov(
            bread=XtXinv, meat=sc.T @ sc, vcov_type_detail='HC1',
            ssc_config=cfg, N=n, k=k)
        our_se = np.sqrt(np.diag(vcov))[1:]

        ref_se = self._pyfixest_se(df, 'y ~ x1 + x2 + x3', vcov='HC1').values[1:]
        np.testing.assert_allclose(our_se, ref_se, rtol=1e-4,
                                   err_msg="HC1 SE mismatch vs pyfixest")

    # ── CRV1 ───────────────────────────────────────────────────────────────

    def test_crv1_parity(self, clustered, rng):
        X, y, n, k = clustered['X'], clustered['y'], clustered['n'], clustered['k']
        cids = clustered['cluster_ids']
        df = pd.DataFrame(X[:, 1:], columns=['x1', 'x2', 'x3'])
        df['y'] = y
        df['cluster'] = cids.astype(str)

        theta, XtXinv, resid, _ = ols(X, y)
        sc = X * resid.reshape(-1, 1)
        G = len(np.unique(cids))
        cs = np.zeros((G, k))
        np.add.at(cs, np.unique(cids, return_inverse=True)[1], sc)
        ctx = VcovContext(N=n, k=k)
        cfg = SSCConfig.from_dict({'kadj': True, 'kfixef': 'full', 'Gadj': True, 'Gdf': 'conventional'})
        vcov, _ = compute_cluster_vcov(XtXinv, cs.T @ cs, ctx, G, cfg)
        our_se = np.sqrt(np.diag(vcov))[1:]

        ref_se = self._pyfixest_se(df, 'y ~ x1 + x2 + x3',
                                   vcov={'CRV1': 'cluster'}).values[1:]
        np.testing.assert_allclose(our_se, ref_se, rtol=1e-3,
                                   err_msg="CRV1 SE mismatch vs pyfixest")

    # ── HC2 ────────────────────────────────────────────────────────────────

    def test_hc2_parity(self, simple):
        """HC2 (leverage-corrected) SEs must match pyfixest to 0.1%."""
        X, y, n, k = simple['X'], simple['y'], simple['n'], simple['k']
        df = pd.DataFrame(X[:, 1:], columns=['x1', 'x2', 'x3'])
        df['y'] = y
        our_se = duckreg('y ~ x1 + x2 + x3', data=df, se_method='HC2').se().values[1:]
        ref_se = self._pyfixest_se(df, 'y ~ x1 + x2 + x3', vcov='HC2').values[1:]
        np.testing.assert_allclose(our_se, ref_se, rtol=1e-3,
                                   err_msg="HC2 SE mismatch vs pyfixest")


# ============================================================================
# I. TestCompressionStructure — DuckRegression (no FE) compression properties
# ============================================================================

class TestCompressionStructure:
    """Verify that DuckRegression (no FE) builds df_compressed correctly."""

    def test_required_columns_present(self, balanced_path):
        """df_compressed must contain count, sum_<outcome>, and sum_<outcome>_sq."""
        m = duckreg("modis_median ~ ntl_harm + exog_control",
                    data=balanced_path, compression=3, se_method="none", retain_compressed=True)
        for col in ("count", "sum_modis_median", "sum_modis_median_sq"):
            assert col in m.df_compressed.columns, f"Missing column: {col!r}"

    def test_count_sums_to_n(self, balanced_df, balanced_path):
        """Sum of count column must equal the number of original rows."""
        m = duckreg("modis_median ~ ntl_harm + exog_control",
                    data=balanced_path, compression=3, se_method="none", retain_compressed=True)
        assert m.df_compressed["count"].sum() == len(balanced_df)

    def test_higher_precision_more_strata(self, balanced_path):
        """compression=5 must yield at least as many strata as compression=3."""
        m3 = duckreg("modis_median ~ ntl_harm + exog_control",
                     data=balanced_path, compression=3, se_method="none", retain_compressed=True)
        m5 = duckreg("modis_median ~ ntl_harm + exog_control",
                     data=balanced_path, compression=5, se_method="none", retain_compressed=True)
        assert len(m5.df_compressed) >= len(m3.df_compressed)

    def test_compression_reduces_strata_count(self, balanced_df, balanced_path):
        """compression=1 must reduce the sample into fewer compressed strata."""
        m = duckreg("modis_median ~ ntl_harm + exog_control",
                    data=balanced_path, compression=1, se_method="none")
        assert 0 < m.n_compressed_rows < len(balanced_df)
        assert m.n_obs == len(balanced_df)

    def test_cluster_column_preserved(self, balanced_path):
        """When CRV1 is requested the cluster column must survive into df_compressed."""
        m = duckreg("modis_median ~ ntl_harm + exog_control",
                    data=balanced_path, compression=3,
                    se_method={"CRV1": "country"}, retain_compressed=True)
        assert "country" in m.df_compressed.columns

    def test_remove_singletons_no_op_without_fe(self, balanced_df, balanced_path):
        """remove_singletons=True must have no effect on a pooled OLS model."""
        m = duckreg("modis_median ~ ntl_harm",
                    data=balanced_path, compression=3, se_method="none",
                    remove_singletons=True)
        assert m.n_obs == len(balanced_df)

    def test_compression_minus_one_disables_grouping(self, balanced_df, balanced_path):
        m = duckreg("modis_median ~ ntl_harm + exog_control",
                    data=balanced_path, compression=-1, se_method="none", retain_compressed=True)
        assert m.n_compressed_rows == len(balanced_df)
        assert len(m.df_compressed) == len(balanced_df)
        assert np.all(m.df_compressed["count"].values == 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
