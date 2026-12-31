"""
Unit and integration tests for Duck2SLS.

Covers components *specific* to the 2SLS estimator.  The following aspects
are deliberately NOT re-tested here because they are covered by other suites:

  - test_compression.py       coefficient accuracy vs pyfixest for IV models
  - test_data_prep.py         singleton removal (including for Duck2SLS)
  - test_vcov.py              building blocks of the sandwich estimator
  - test_unbalanced_panel.py  FE classification / Wooldridge correction
"""

import warnings
import os
import tempfile
import gc
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from omnireg import _core, ols
from omnireg.estimators.Duck2SLS import Duck2SLS
from omnireg.utils.formula_parser import FormulaParser
from tests.helpers import assert_coef_near_true, make_iv_panel_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_parser = FormulaParser()


def _parse(f: str):
    return _parser.parse(f)


def _make_parquet(df: pd.DataFrame) -> str:
    """Write *df* to a temp parquet file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as fh:
        path = fh.name
    df.to_parquet(path, index=False)
    return path


def _build(parquet_path: str, formula: str, **kwargs) -> Duck2SLS:
    """Construct a Duck2SLS from a parquet path (not yet fitted)."""
    f = _parse(formula)
    return Duck2SLS(
        db_name=":memory:",
        table_name=f"read_parquet('{parquet_path}')",
        formula=f,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def iv_panel_data():
    """Panel with a strong instrument and known true 2SLS coefficient.

    DGP:
        z_i          ~ N(0, 1)   first-stage instrument
        endog = 0.8*z + u_endog  (strong first stage, F >> 10)
        y = 2.0*endog + 1.0*x + firm_fe + eps
    True *causal* coefficient on endog: 2.0
    """
    return make_iv_panel_data(n_firms=80, n_years=8, seed=0)


@pytest.fixture(scope="module")
def iv_parquet(iv_panel_data, tmp_path_factory):
    path = tmp_path_factory.mktemp("test_2sls") / "iv_panel.parquet"
    iv_panel_data.to_parquet(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def fitted_numpy(iv_parquet):
    """Duck2SLS, numpy engine, no FE, fitted."""
    m = _build(iv_parquet, "y ~ x | | (endog ~ z)", engine="memory", remove_singletons=False)
    m.fit(vcov="HC1")
    return m


@pytest.fixture(scope="module")
def fitted_numpy_fe(iv_parquet):
    """Duck2SLS, numpy engine, one FE (firm_id), fitted."""
    m = _build(
        iv_parquet,
        "y ~ x | firm_id | (endog ~ z)",
        engine="memory",
        method="demean",
        remove_singletons=False,
    )
    m.fit(vcov="HC1")
    return m


@pytest.fixture(scope="module")
def fitted_duckdb(iv_parquet):
    """Duck2SLS, duckdb engine, no FE, fitted."""
    m = _build(iv_parquet, "y ~ x | | (endog ~ z)", engine="duckdb", remove_singletons=False)
    m.fit(vcov="HC1")
    return m


# ===========================================================================
# Construction and validation
# ===========================================================================

class TestConstruction:
    def test_defaults(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        assert m.method == "demean"
        assert m.engine == "memory"
        assert m.endogenous_vars == ["endog"]
        assert m.instrument_vars == ["z"]

    def test_method_demean_accepted(self, iv_parquet):
        """method='demean' is the supported FE absorption strategy."""
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)", method="demean")
        assert m.method == "demean"

    def test_invalid_method_raises(self, iv_parquet):
        """Unsupported method names must raise ValueError."""
        with pytest.raises(ValueError, match="demean"):
            _build(iv_parquet, "y ~ x | | (endog ~ z)", method="invalid")

    def test_formula_extractions(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)")
        assert "endog" in m.endogenous_vars
        assert "z" in m.instrument_vars
        assert "x" in m.exogenous_vars
        assert "firm_id" in m.fe_cols

    def test_first_stage_results_empty_before_fit(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        assert m.first_stage == {}

    def test_results_none_before_fit(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        assert m.results is None


# ===========================================================================
# Variable roles
# ===========================================================================

class TestVariableRoles:
    def test_exogenous_excludes_endogenous_and_intercept(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        assert m.exogenous_vars == ["x"]
        assert m.instrument_vars == ["z"]


# ===========================================================================
# Display-name builders
# ===========================================================================

class TestDisplayNameBuilders:
    def test_second_stage_coef_names_start_with_intercept(self, fitted_numpy):
        assert fitted_numpy.coef_names_[0] == "Intercept"

    def test_second_stage_coef_names_contains_endog_display(self, fitted_numpy):
        # The display name "endog" should appear (not the "fitted_endog" sql name)
        assert "endog" in fitted_numpy.coef_names_

    def test_second_stage_coef_names_contains_exog(self, fitted_numpy):
        assert "x" in fitted_numpy.coef_names_

    def test_first_stage_coef_names_contains_instrument(self, fitted_numpy):
        fs_res = fitted_numpy.first_stage["endog"]
        assert "z" in fs_res.coef_names

    def test_first_stage_coef_names_start_with_intercept(self, fitted_numpy):
        fs_res = fitted_numpy.first_stage["endog"]
        assert fs_res.coef_names[0] == "Intercept"

    def test_coef_names_length_matches_coefficients(self, fitted_numpy):
        n_coefs   = len(fitted_numpy.point_estimate.flatten())
        n_names   = len(fitted_numpy.coef_names_)
        assert n_coefs == n_names

    def test_fe_coef_names_no_fitted_prefix(self, fitted_numpy_fe):
        """Second-stage coefficient names should show display names, not 'fitted_*'."""
        for name in fitted_numpy_fe.coef_names_:
            assert not name.startswith("fitted_"), (
                f"Unexpected 'fitted_' prefix in coef name: {name!r}"
            )


# ===========================================================================
# Step-by-step calls and first-stage fitted values
# ===========================================================================

class TestFitOnly:
    @pytest.mark.parametrize("step", ["prepare_data", "compress_data", "estimate", "fit_vcov"])
    def test_step_methods_raise(self, iv_parquet, step):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        with pytest.raises(NotImplementedError, match="Use fit"):
            getattr(m, step)()

    @pytest.mark.parametrize("engine", ["memory", "duckdb"])
    def test_fitted_values_one_per_observation(self, iv_parquet, engine):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)", engine=engine,
                   remove_singletons=False, retain_compressed=True)
        m.fit(vcov="HC1")
        df = m.df_compressed
        assert len(df) == m.n_obs == 80 * 8
        assert df["fitted_endog"].notna().all()
        for col in ("sum_y", "endog", "z"):
            assert col in df.columns


# ===========================================================================
# First-stage results
# ===========================================================================

class TestFirstStage:
    def test_first_stage_dict_keys_match_endogenous(self, fitted_numpy):
        assert set(fitted_numpy.first_stage.keys()) == {"endog"}

    def test_first_stage_has_f_statistic(self, fitted_numpy):
        fs = fitted_numpy.first_stage["endog"]
        assert fs.f_statistic is not None
        assert np.isfinite(fs.f_statistic)

    def test_first_stage_strong_instrument(self, fitted_numpy):
        """Our instrument has a first-stage F >> 10."""
        fs = fitted_numpy.first_stage["endog"]
        assert fs.f_statistic > 10, (
            f"Expected strong instrument (F > 10), got F={fs.f_statistic:.2f}"
        )

    def test_get_first_stage_f_stats(self, fitted_numpy):
        fstats = fitted_numpy.get_first_stage_f_stats()
        assert isinstance(fstats, dict)
        assert "endog" in fstats
        assert fstats["endog"] > 10

    def test_has_weak_instruments_false_for_strong(self, fitted_numpy):
        assert fitted_numpy.has_weak_instruments() is False

    def test_has_weak_instruments_true_for_weak(self, iv_parquet):
        """A near-zero instrument should trigger is_weak_instrument."""
        # Build data with a weak instrument
        df = pd.read_parquet(iv_parquet).copy()
        rng = np.random.default_rng(99)
        df["z_weak"] = rng.standard_normal(len(df)) * 0.001   # tiny
        path = _make_parquet(df)
        try:
            m = _build(path, "y ~ x | | (endog ~ z_weak)", engine="memory",
                       remove_singletons=False)
            m.fit(vcov="HC1")
            assert m.has_weak_instruments() is True
        finally:
            os.unlink(path)

    def test_first_stage_coef_count_no_fe(self, fitted_numpy):
        fs = fitted_numpy.first_stage["endog"]
        coef_flat = fs.results.coefficients.flatten()
        n_coefs = len(coef_flat)
        # With no FE: intercept + x + z = 3
        assert n_coefs == 3

    def test_first_stage_coef_count_with_fe(self, fitted_numpy_fe):
        fs = fitted_numpy_fe.first_stage["endog"]
        coef_flat = fs.results.coefficients.flatten()
        # Demean FE path: no intercept, only x and z remain in the first stage.
        assert len(coef_flat) == 2

    def test_first_stage_n_obs_matches_panel(self, fitted_numpy):
        fs = fitted_numpy.first_stage["endog"]
        assert fs.results.n_obs == 80 * 8


# ===========================================================================
# Properties
# ===========================================================================

class TestProperties:
    def test_results_none_without_vcov(self, iv_parquet):
        """results property requires at least point_estimate."""
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)", remove_singletons=False)
        assert m.results is None

    def test_results_not_none_after_fit(self, fitted_numpy):
        assert fitted_numpy.results is not None

    def test_results_has_correct_coef_names(self, fitted_numpy):
        res = fitted_numpy.results
        assert res.coef_names == fitted_numpy.coef_names_

    def test_results_has_vcov(self, fitted_numpy):
        res = fitted_numpy.results
        assert res.vcov is not None
        k = len(fitted_numpy.point_estimate.flatten())
        assert res.vcov.shape == (k, k)

    def test_results_vcov_is_symmetric(self, fitted_numpy):
        vcov = fitted_numpy.results.vcov
        np.testing.assert_allclose(vcov, vcov.T, atol=1e-12)

    def test_results_vcov_is_positive_semidefinite(self, fitted_numpy):
        eigvals = np.linalg.eigvalsh(fitted_numpy.results.vcov)
        assert np.all(eigvals >= -1e-10), "VCov must be PSD"

    def test_results_n_obs(self, fitted_numpy):
        assert fitted_numpy.results.n_obs == 80 * 8


# ===========================================================================
# Numpy vs DuckDB consistency
# ===========================================================================

class TestNumpyDuckdbConsistency:
    def test_coefficients_close(self, fitted_numpy, fitted_duckdb):
        np.testing.assert_allclose(
            fitted_numpy.point_estimate.flatten(),
            fitted_duckdb.point_estimate.flatten(),
            rtol=1e-4, atol=1e-6,
            err_msg="Numpy and DuckDB fitters should give same second-stage coefs",
        )

    def test_se_close(self, fitted_numpy, fitted_duckdb):
        se_np = np.sqrt(np.diag(fitted_numpy.results.vcov))
        se_db = np.sqrt(np.diag(fitted_duckdb.results.vcov))
        np.testing.assert_allclose(
            se_np, se_db, rtol=1e-3, atol=1e-6,
            err_msg="Numpy and DuckDB SEs should be very close",
        )

    def test_n_obs_matches(self, fitted_numpy, fitted_duckdb):
        assert fitted_numpy.n_obs == fitted_duckdb.n_obs


# ===========================================================================
# Demean FE absorption path
# ===========================================================================

class TestDemeanPath:
    """Tests for Duck2SLS with method='demean' (MAP-based FE absorption)."""

    @pytest.fixture(scope="class")
    @classmethod
    def fitted_demean_fe(cls, iv_parquet):
        """Duck2SLS, demean FE, one FE (firm_id), fitted."""
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   method="demean", engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        return m

    def test_demean_fit_produces_results(self, fitted_demean_fe):
        """demean path must produce a valid Results object."""
        assert fitted_demean_fe.results is not None
        assert fitted_demean_fe.vcov is not None

    def test_demean_coef_near_true_value(self, fitted_demean_fe):
        """endog coefficient should be near the DGP value of 2.0."""
        idx = fitted_demean_fe.coef_names_.index("endog")
        coef = fitted_demean_fe.point_estimate.flatten()[idx]
        assert abs(coef - 2.0) < 0.5, (
            f"Demean 2SLS endog coef {coef:.4f} deviates > 0.5 from true value 2.0"
        )

    def test_demean_first_stage_strong(self, fitted_demean_fe):
        """First-stage F-statistic should exceed 10 for the strong instrument."""
        assert fitted_demean_fe.has_weak_instruments() is False

    def test_demean_vcov_is_psd(self, fitted_demean_fe):
        """VCov from demean path must be positive semi-definite."""
        eigvals = np.linalg.eigvalsh(fitted_demean_fe.vcov)
        assert np.all(eigvals >= -1e-10), "Demean 2SLS VCov is not PSD"


# ===========================================================================
# Coefficient accuracy (sanity check – not vs pyfixest)
# ===========================================================================

class TestCoefficientSanity:
    def test_endog_coef_near_true_value(self, fitted_numpy):
        """Second-stage endog coefficient should be near 2.0 (true DGP value)."""
        idx   = fitted_numpy.coef_names_.index("endog")
        coef  = fitted_numpy.point_estimate.flatten()[idx]
        assert abs(coef - 2.0) < 0.5, (
            f"Expected endog coef ≈ 2.0, got {coef:.4f}"
        )

    def test_fe_model_endog_coef_near_true_value(self, fitted_numpy_fe):
        idx  = fitted_numpy_fe.coef_names_.index("endog")
        coef = fitted_numpy_fe.point_estimate.flatten()[idx]
        assert abs(coef - 2.0) < 0.5

    def test_duckdb_endog_coef_near_true_value(self, fitted_duckdb):
        idx  = fitted_duckdb.coef_names_.index("endog")
        coef = fitted_duckdb.point_estimate.flatten()[idx]
        assert abs(coef - 2.0) < 0.5

    def test_endog_coef_vs_pyfixest(self, fitted_numpy, iv_panel_data):
        """Second-stage coefficient must match pyfixest IV oracle (no-FE model) within 5%."""
        pf = pytest.importorskip("pyfixest")
        fit_pf = pf.feols("y ~ x + [endog ~ z]", data=iv_panel_data, vcov="HC1")
        pf_coef = float(fit_pf.tidy().loc["endog", "Estimate"])
        idx = fitted_numpy.coef_names_.index("endog")
        dr_coef = float(fitted_numpy.point_estimate.flatten()[idx])
        np.testing.assert_allclose(
            dr_coef, pf_coef, rtol=0.05, atol=0.01,
            err_msg=(
                f"2SLS endog coef {dr_coef:.4f} deviates >5% "
                f"from pyfixest oracle {pf_coef:.4f}"
            ),
        )
        assert_coef_near_true(
            dr_coef,
            2.0,
            rtol=0.25,
            label="2SLS pooled endog vs DGP",
        )


# ===========================================================================
# VCov
# ===========================================================================

class TestVCov:
    def test_vcov_shape(self, fitted_numpy):
        k = len(fitted_numpy.point_estimate.flatten())
        assert fitted_numpy.vcov.shape == (k, k)

    def test_vcov_symmetric(self, fitted_numpy_fe):
        vcov = fitted_numpy_fe.vcov
        np.testing.assert_allclose(vcov, vcov.T, atol=1e-12)

    def test_se_positive(self, fitted_numpy):
        se = np.sqrt(np.diag(fitted_numpy.vcov))
        assert np.all(se > 0)

    def test_se_positive_fe(self, fitted_numpy_fe):
        se = np.sqrt(np.diag(fitted_numpy_fe.vcov))
        assert np.all(se > 0)

    def test_crv1_se_positive(self, iv_parquet):
        """Cluster-robust (CRV1) SEs must be positive for a clustered 2SLS model."""
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov={"CRV1": "firm_id"})
        se = np.sqrt(np.diag(m.vcov))
        assert np.all(se > 0), "CRV1 SEs contain non-positive values"


# ===========================================================================
# Output methods
# ===========================================================================

class TestOutputMethods:
    def test_summary_returns_string(self, fitted_numpy):
        text = fitted_numpy.summary()
        assert isinstance(text, str)
        assert "FIRST STAGE DIAGNOSTICS" in text

    def test_as_dict_returns_structured_output(self, fitted_numpy):
        result = fitted_numpy.as_dict()
        assert "coefficients" in result
        assert "iv_diagnostics" in result

    def test_summary_can_hide_iv_diagnostics(self, fitted_numpy):
        text = fitted_numpy.summary(include_diagnostics=False)
        assert "FIRST STAGE DIAGNOSTICS" not in text

    def test_tidy_returns_dataframe(self, fitted_numpy):
        df = fitted_numpy.tidy()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_tidy_has_endog_variable(self, fitted_numpy):
        df = fitted_numpy.tidy()
        assert "endog" in set(df["variable"])

    def test_tidy_has_estimate_column(self, fitted_numpy):
        df = fitted_numpy.tidy()
        assert "estimate" in df.columns

    def test_tidy_has_variable_column(self, fitted_numpy):
        df = fitted_numpy.tidy()
        assert "variable" in df.columns

    def test_tidy_coef_se_accessors(self, fitted_numpy):
        assert isinstance(fitted_numpy.tidy(), pd.DataFrame)
        assert isinstance(fitted_numpy.coef(), pd.Series)
        assert isinstance(fitted_numpy.se(), pd.Series)
        assert isinstance(fitted_numpy.tstat(), pd.Series)
        assert isinstance(fitted_numpy.pvalue(), pd.Series)
        assert isinstance(fitted_numpy.confint(), pd.DataFrame)

    def test_tidy_raises_before_fit(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        with pytest.raises(ValueError, match="Call fit\\(\\) first"):
            m.tidy()

    def test_tidy_matches_coef_names(self, fitted_numpy):
        df = fitted_numpy.tidy().set_index("variable")
        names = set(fitted_numpy.coef_names_) - {"Intercept"}
        for n in names:
            assert n in df.index, f"Expected {n!r} in tidy output"

    def test_summary_raises_before_fit(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)")
        with pytest.raises(ValueError, match="Call fit\\(\\) first"):
            m.summary()


# ===========================================================================
# Multiple endogenous variables
# ===========================================================================

class TestMultipleEndogenousVariables:
    @pytest.fixture(scope="class")
    @classmethod
    def multi_endog_data(cls):
        rng = np.random.default_rng(7)
        n = 500
        df = pd.DataFrame({
            "y":      np.zeros(n),
            "x":      rng.standard_normal(n),
            "endog1": np.zeros(n),
            "endog2": np.zeros(n),
            "z1":     rng.standard_normal(n),
            "z2":     rng.standard_normal(n),
        })
        df["endog1"] = 0.8 * df["z1"] + rng.standard_normal(n) * 0.3
        df["endog2"] = 0.7 * df["z2"] + rng.standard_normal(n) * 0.3
        df["y"]      = 1.5 * df["endog1"] + 0.5 * df["endog2"] + df["x"] + rng.standard_normal(n) * 0.5
        return df

    @pytest.fixture(scope="class")
    @classmethod
    def multi_endog_parquet(cls, multi_endog_data):
        path = _make_parquet(multi_endog_data)
        yield path
        if os.path.exists(path):
            os.unlink(path)

    def test_two_first_stage_results(self, multi_endog_parquet):
        m = _build(
            multi_endog_parquet,
            "y ~ x | | (endog1 + endog2 ~ z1 + z2)",
            engine="memory", remove_singletons=False,
        )
        m.fit(vcov="HC1")
        assert set(m.first_stage.keys()) == {"endog1", "endog2"}

    def test_f_stats_for_both_endogenous(self, multi_endog_parquet):
        m = _build(
            multi_endog_parquet,
            "y ~ x | | (endog1 + endog2 ~ z1 + z2)",
            engine="memory", remove_singletons=False,
        )
        m.fit(vcov="HC1")
        fstats = m.get_first_stage_f_stats()
        for k, v in fstats.items():
            assert v is not None and v > 0, f"Expected positive F-stat for {k}"

    def test_coef_names_include_both_endog(self, multi_endog_parquet):
        m = _build(
            multi_endog_parquet,
            "y ~ x | | (endog1 + endog2 ~ z1 + z2)",
            engine="memory", remove_singletons=False,
        )
        m.fit(vcov="HC1")
        assert "endog1" in m.coef_names_
        assert "endog2" in m.coef_names_

    def test_two_fitted_columns(self, multi_endog_parquet):
        m = _build(
            multi_endog_parquet,
            "y ~ x | | (endog1 + endog2 ~ z1 + z2)",
            engine="memory", remove_singletons=False, retain_compressed=True,
        )
        m.fit(vcov="HC1")
        fitted = [c for c in m.df_compressed.columns if c.startswith("fitted_")]
        assert fitted == ["fitted_endog1", "fitted_endog2"]

    def test_demean_path_two_first_stage_results(self, multi_endog_data):
        df = multi_endog_data.copy()
        df["firm_id"] = np.repeat(np.arange(50), 10)
        path = _make_parquet(df)
        try:
            m = _build(
                path,
                "y ~ x | firm_id | (endog1 + endog2 ~ z1 + z2)",
                engine="memory", method="demean", remove_singletons=False,
            )
            m.fit(vcov="HC1")
            assert set(m.first_stage.keys()) == {"endog1", "endog2"}
            assert "endog1" in m.coef_names_
            assert "endog2" in m.coef_names_
        finally:
            if os.path.exists(path):
                os.unlink(path)


# ===========================================================================
# Subset / WHERE clause
# ===========================================================================

class TestSubset:
    def test_subset_reduces_n_obs(self, iv_parquet, iv_panel_data):
        full_n = len(iv_panel_data)
        m = _build(
            iv_parquet, "y ~ x | | (endog ~ z)",
            subset="year >= 2014", remove_singletons=False,
        )
        m.fit(vcov="HC1")
        assert m.n_obs < full_n
        assert m.n_obs > 0


# ===========================================================================
# Over-identification (more instruments than endogenous variables)
# ===========================================================================

class TestOveridentification:
    """Tests for the over-identified 2SLS case: 1 endogenous variable, 2 instruments."""

    @pytest.fixture(scope="class")
    @classmethod
    def overid_parquet(cls):
        rng = np.random.default_rng(77)
        n = 500
        x  = rng.standard_normal(n)
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        endog = 0.7 * z1 + 0.5 * z2 + rng.standard_normal(n) * 0.3
        y = 2.0 * endog + x + rng.standard_normal(n) * 0.5
        df = pd.DataFrame({"y": y, "x": x, "endog": endog, "z1": z1, "z2": z2})
        path = _make_parquet(df)
        yield path
        if os.path.exists(path):
            os.unlink(path)

    def test_fit_succeeds(self, overid_parquet):
        """Over-identified 2SLS (1 endog, 2 instruments) must fit without error."""
        m = _build(overid_parquet, "y ~ x | | (endog ~ z1 + z2)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        assert m.results is not None

    def test_coef_near_true_value(self, overid_parquet):
        """endog coefficient should be near the DGP value of 2.0."""
        m = _build(overid_parquet, "y ~ x | | (endog ~ z1 + z2)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        idx = m.coef_names_.index("endog")
        coef = m.point_estimate.flatten()[idx]
        assert abs(coef - 2.0) < 0.5, (
            f"Over-identified 2SLS endog coef {coef:.4f} deviates > 0.5 from true value 2.0"
        )

    def test_first_stage_f_both_instruments(self, overid_parquet):
        """First-stage F-statistic using both instruments should exceed 10."""
        m = _build(overid_parquet, "y ~ x | | (endog ~ z1 + z2)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        assert m.has_weak_instruments() is False

    def test_vcov_shape_matches_second_stage(self, overid_parquet):
        """VCov must be square with side equal to the number of second-stage coefs."""
        m = _build(overid_parquet, "y ~ x | | (endog ~ z1 + z2)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        k = len(m.point_estimate.flatten())
        assert m.vcov.shape == (k, k)


# ===========================================================================
# End-to-end SE parity — Duck2SLS vs pyfixest (IV + one-way FE)
# ===========================================================================

class TestEndToEndSEParity2SLS:
    """Numerical SE parity: Duck2SLS (demean FE) vs pyfixest.feols, one-way FE.

    Uses the module-level *iv_panel_data* fixture (80 firms × 8 years, strong
    instrument).  The FE is firm_id; pyfixest absorbs the
    same FE via within-transformation so coefficients and SEs must agree within
    tight tolerances.
    """

    @pytest.fixture(autouse=True)
    def _pyfixest(self):
        try:
            import pyfixest  # noqa: F401
        except ImportError:
            pytest.skip("pyfixest not available")

    def test_coefs_match_pyfixest(self, iv_parquet, iv_panel_data):
        """Second-stage *endog* coefficient must match pyfixest IV+FE oracle."""
        import pyfixest as pf
        pf_fit = pf.feols(
            "y ~ x + [endog ~ z] | firm_id",
            data=iv_panel_data, vcov="HC1",
        )
        pf_coef = float(pf_fit.tidy().loc["endog", "Estimate"])

        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   method="demean", engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        idx     = m.coef_names_.index("endog")
        dr_coef = float(m.point_estimate.flatten()[idx])

        np.testing.assert_allclose(
            dr_coef, pf_coef, rtol=1e-3,
            err_msg=(
                f"2SLS endog coef {dr_coef:.4f} diverges from "
                f"pyfixest oracle {pf_coef:.4f}"
            ),
        )
        assert_coef_near_true(
            dr_coef,
            2.0,
            rtol=0.25,
            label="2SLS FE endog vs DGP",
        )

    @pytest.mark.parametrize("pf_vcov,dr_vcov,rtol", [
        ("HC1",              "HC1",               1e-2),
        # iid-IV: omnireg/pyfixest differ in σ² normalisation for homoskedastic IV
        ("iid",              "iid",               1e-2),
        ({"CRV1": "firm_id"}, {"CRV1": "firm_id"}, 1e-2),
    ])
    def test_se_parity(self, iv_parquet, iv_panel_data, pf_vcov, dr_vcov, rtol):
        """SE for *endog* must agree with pyfixest within tolerance.

        HC1 and CRV1 use 1 % (matching IV demean tolerance in test_fe_demean.py).
        iid-IV is allowed 10 % because omnireg and pyfixest differ in how σ²
        is normalised for the homoskedastic IV formula.
        """
        import pyfixest as pf
        pf_fit = pf.feols(
            "y ~ x + [endog ~ z] | firm_id",
            data=iv_panel_data, vcov=pf_vcov,
        )
        pf_se = float(pf_fit.tidy().loc["endog", "Std. Error"])

        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   method="demean", engine="memory", remove_singletons=False)
        m.fit(vcov=dr_vcov)
        idx   = m.coef_names_.index("endog")
        dr_se = float(np.sqrt(np.diag(m.vcov))[idx])

        np.testing.assert_allclose(
            dr_se, pf_se, rtol=rtol,
            err_msg=(
                f"SE mismatch (2SLS demean) for vcov={pf_vcov}: "
                f"omnireg={dr_se:.6f} pyfixest={pf_se:.6f}"
            ),
        )

    def test_duckdb_fitter_se_parity(self, iv_parquet, iv_panel_data):
        """DuckDB engine SE must agree with pyfixest HC1 oracle within 1 %."""
        import pyfixest as pf
        pf_fit = pf.feols(
            "y ~ x + [endog ~ z] | firm_id",
            data=iv_panel_data, vcov="HC1",
        )
        pf_se = float(pf_fit.tidy().loc["endog", "Std. Error"])

        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   method="demean", engine="duckdb", remove_singletons=False)
        m.fit(vcov="HC1")
        idx   = m.coef_names_.index("endog")
        dr_se = float(np.sqrt(np.diag(m.vcov))[idx])

        np.testing.assert_allclose(
            dr_se, pf_se, rtol=1e-2,
            err_msg=(
                f"DuckDB engine SE {dr_se:.6f} diverges from "
                f"pyfixest HC1 {pf_se:.6f}"
            ),
        )


# ===========================================================================
# Compression correctness for Duck2SLS
# ===========================================================================

class TestCompressionCorrectness2SLS:
    """Verify nobs tracking and compression stability for the 2SLS path.

    Mirrors :class:`TestCompressionCorrectness` in *test_fe_demean.py*.
    """

    def test_nobs_is_observation_count_not_strata(self, iv_parquet, iv_panel_data):
        """m.n_obs must equal the number of observations, not compressed strata."""
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="iid")
        assert m.n_obs == len(iv_panel_data), (
            f"m.n_obs={m.n_obs} but len(iv_panel_data)={len(iv_panel_data)}; "
            "N reflects compressed row count instead of original observations"
        )

    def test_vcov_meta_n_equals_nobs(self, iv_parquet, iv_panel_data):
        """vcov_meta['N'] must match the un-compressed observation count."""
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="iid")
        assert m.vcov_meta.get('N', m.n_obs) == len(iv_panel_data)

    def test_compression_se_stability(self, iv_parquet):
        """compression=5 must not shift SEs by more than 1 %."""
        m_exact = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="memory", remove_singletons=False)
        m_exact.fit(vcov="HC1")

        m_rounded = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                           engine="memory", remove_singletons=False,
                           compression=5)
        m_rounded.fit(vcov="HC1")

        se_exact   = np.sqrt(np.diag(m_exact.vcov))
        se_rounded = np.sqrt(np.diag(m_rounded.vcov))

        np.testing.assert_allclose(
            se_rounded, se_exact, rtol=0.01,
            err_msg=(
                "compression=5 caused >1 % SE deviation for Duck2SLS. "
                "Check that rounding affects strata formation only, "
                "not the residual or score computation."
            ),
        )

    def test_df_compressed_structure(self, iv_parquet):
        """After fitting, df_compressed must contain the standard aggregation columns."""
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="duckdb", remove_singletons=False, retain_compressed=True)
        m.fit(vcov="iid")
        for col in ("count", "sum_y", "sum_y_sq"):
            assert col in m.df_compressed.columns, (
                f"Missing column {col!r} in df_compressed"
            )
        assert m.df_compressed["count"].sum() == m.n_obs

    def test_duckdb_df_compressed_fetches_lazily(self, iv_parquet):
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="duckdb", remove_singletons=False, keep_connection_open=True)
        try:
            m.fit(vcov="iid")
            assert m._df_compressed is None
            assert not m._data_fetched
            assert m.df_compressed is not None
            assert m._data_fetched
        finally:
            m.close()

    def test_compression_minus_one_disables_grouping(self, iv_parquet, iv_panel_data):
        m = _build(iv_parquet, "y ~ x | firm_id | (endog ~ z)",
                   engine="duckdb", remove_singletons=False, compression=-1,
                   retain_compressed=True)
        m.fit(vcov="iid")
        assert m.n_compressed_rows == len(iv_panel_data)
        assert np.all(m.df_compressed["count"].values == 1)

    def test_no_fe_nobs_is_full_dataset(self, iv_parquet, iv_panel_data):
        """Even without FE, n_obs must equal total observations."""
        m = _build(iv_parquet, "y ~ x | | (endog ~ z)",
                   engine="memory", remove_singletons=False)
        m.fit(vcov="HC1")
        assert m.n_obs == len(iv_panel_data)


# ===========================================================================
# Singleton removal for Duck2SLS
# ===========================================================================

def _make_singleton_iv_panel() -> pd.DataFrame:
    """Panel with 6 firms × 5 years plus one singleton firm (id 99)."""
    rng = np.random.default_rng(17)
    rows = [
        {
            "firm_id": f, "year": t,
            "x": float(rng.standard_normal()),
            "z": float(rng.standard_normal()),
        }
        for f in range(6) for t in range(5)
    ]
    rows.append({"firm_id": 99, "year": 0,
                 "x": float(rng.standard_normal()),
                 "z": float(rng.standard_normal())})
    df = pd.DataFrame(rows)
    firm_fe = {f: rng.standard_normal() for f in df["firm_id"].unique()}
    df["endog"] = 0.8 * df["z"] + df["firm_id"].map(firm_fe) + rng.standard_normal(len(df)) * 0.3
    df["y"] = 2.0 * df["endog"] + df["x"] + df["firm_id"].map(firm_fe) + rng.standard_normal(len(df)) * 0.5
    return df


@pytest.fixture(scope="module")
def singleton_iv_parquet():
    df = _make_singleton_iv_panel()
    path = _make_parquet(df)
    yield path, len(df)  # 31 rows
    if os.path.exists(path):
        os.unlink(path)


class TestSingletonRemoval2SLS:
    """Verify singleton group removal for Duck2SLS."""

    def test_removes_singleton_by_default(self, singleton_iv_parquet):
        path, total = singleton_iv_parquet
        m = _build(path, "y ~ x | firm_id | (endog ~ z)", remove_singletons=True)
        m.fit(vcov="HC1")
        assert m.n_obs == total - 1

    def test_keeps_singletons_when_disabled(self, singleton_iv_parquet):
        path, total = singleton_iv_parquet
        m = _build(path, "y ~ x | firm_id | (endog ~ z)", remove_singletons=False)
        m.fit(vcov="HC1")
        assert m.n_obs == total

    def test_estimation_succeeds_after_removal(self, singleton_iv_parquet):
        path, _ = singleton_iv_parquet
        m = _build(path, "y ~ x | firm_id | (endog ~ z)", remove_singletons=True)
        m.fit(vcov="HC1")
        assert m.results is not None
        assert m.vcov is not None
        se = np.sqrt(np.diag(m.vcov))
        assert np.all(se > 0), "SEs must be positive after singleton removal"


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_no_first_stage_f_with_too_few_clusters(engine):
    rng = np.random.default_rng(12)
    df = pd.DataFrame(rng.normal(size=(300, 5)), columns=["x", "z1", "z2", "z3", "v"])
    df["d1"] = df.z1 + 0.5 * df.z2 + df.x + df.v
    df["y"] = df.d1 + df.v + rng.normal(size=300)
    df["g"] = np.arange(300) % 3  # three clusters: the covariance matrix has rank 2
    kw = dict(data=df, vcov={"CRV1": "g"}, engine=engine)
    with pytest.warns(UserWarning, match="first-stage F of 'd1'"):
        model = ols("y ~ x | 0 | (d1 ~ z1 + z2 + z3)", **kw)
    assert model.first_stage["d1"].f_statistic is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not model.has_weak_instruments()
        model.summary()
    df["z1"] *= 1e8  # units do not matter
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ols("y ~ x | 0 | (d1 ~ z1 + z2)", **kw).first_stage["d1"].f_statistic > 0


def _make_iv_df(n: int = 400, seed: int = 501) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fe1 = np.repeat(np.arange(20), n // 20)
    fe2 = np.tile(np.arange(10), n // 10)
    c1 = rng.integers(0, 25, size=n)
    c2 = rng.integers(0, 15, size=n)
    x = rng.normal(size=n) + 0.15 * (fe1 % 5)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    u = rng.normal(size=n)
    d1 = 0.8 * z1 + 0.3 * z2 + 0.4 * x + 0.5 * u + 0.1 * (fe2 % 3) + rng.normal(0, 0.25, size=n)
    d2 = -0.5 * z1 + 0.9 * z2 + 0.2 * x + 0.3 * u + rng.normal(0, 0.25, size=n)
    y = 1.2 + 1.8 * d1 - 0.7 * d2 + 0.9 * x + 0.2 * (fe1 % 4) - 0.1 * (fe2 % 3) + u
    return pd.DataFrame({
        "y": y, "x": x, "d1": d1, "d2": d2, "z1": z1, "z2": z2,
        "fe1": fe1, "fe2": fe2, "c1": c1, "c2": c2,
    })


@pytest.mark.parametrize("engine", ["duckdb", "memory"])
@pytest.mark.parametrize("fe", ["0", "fe1"])
def test_no_scratch_objects_after_fit(tmp_path, fe, engine):
    df = _make_iv_df(n=240, seed=502)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)

    m = Duck2SLS(
        db_name=":memory:", table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse(f"y ~ x | {fe} | (d1 ~ z1)"),
        engine=engine, keep_connection_open=True, retain_compressed=True,
    )
    m.fit(vcov="HC1")
    try:
        left = m.conn.execute(
            "SELECT table_name FROM duckdb_tables() UNION ALL "
            "SELECT view_name FROM duckdb_views() WHERE NOT internal"
        ).fetchall()
        assert left == []
    finally:
        m.close()


def _manual_2sls(X_actual: np.ndarray, Z: np.ndarray, y: np.ndarray, vcov: str, clusters=None):
    """Exact closed-form 2SLS point estimates, SEs, and actual-X RSS."""
    n, k = X_actual.shape
    ZZ_inv = np.linalg.inv(Z.T @ Z)
    X_hat = Z @ (ZZ_inv @ (Z.T @ X_actual))
    bread = np.linalg.inv(X_hat.T @ X_hat)
    beta = bread @ (X_hat.T @ y)
    u = y - X_actual @ beta
    rss = float(u @ u)
    if vcov == "none":
        return beta, None, rss
    tXZ = X_hat.T @ Z
    tZX = tXZ.T
    if vcov == "iid":
        sigma2 = rss / (n - 1)
        ssc = (n - 1) / (n - k)
        vcov = ssc * bread * sigma2
    elif vcov in ("HC1", "HC2", "HC3"):
        ssc = n / (n - k)
        if vcov == "HC1":
            scale = np.ones(n)
        else:
            h = np.sum((X_hat @ bread) * X_hat, axis=1)
            denom = np.maximum(1.0 - h, 1e-10)
            scale = 1.0 / (denom if vcov == "HC2" else denom ** 2)
        Zw = Z * (u * np.sqrt(scale))[:, None]
        omega = Zw.T @ Zw
        vcov = ssc * (bread @ tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX @ bread)
    elif isinstance(vcov, dict) and "CRV1" in vcov:
        scores_z = Z * u[:, None]
        if len(clusters) == 1:
            S = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            G = len(S)
            ssc = ((n - 1) / (n - k)) * (G / (G - 1))
            omega = S.T @ S
        else:
            S1 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[0]), sort=False).sum().to_numpy()
            S2 = pd.DataFrame(scores_z).groupby(pd.Series(clusters[1]), sort=False).sum().to_numpy()
            S12 = pd.DataFrame(scores_z).groupby(
                pd.Series(list(zip(clusters[0], clusters[1]))), sort=False
            ).sum().to_numpy()
            G_min = min(len(S1), len(S2))
            ssc = ((n - 1) / (n - k)) * (G_min / (G_min - 1))
            omega = S1.T @ S1 + S2.T @ S2 - S12.T @ S12
        vcov = ssc * (bread @ tXZ @ ZZ_inv @ omega @ ZZ_inv @ tZX @ bread)
        eigvals, eigvecs = np.linalg.eigh(vcov)
        vcov = eigvecs @ np.diag(np.maximum(eigvals, 0.0)) @ eigvecs.T
    else:
        raise ValueError(f"Unsupported vcov: {vcov}")
    return beta, np.sqrt(np.diag(vcov)), rss


def _rss(m):
    """Residual sum of squares behind the reported iid variance."""
    return m.vcov_meta["sigma2"] * (m.n_obs - 1)


@pytest.mark.parametrize("formula,has_intercept,exog_cols,endog_cols,inst_cols", [
    ("y ~ x | 0 | (d1 ~ z1)", True, ["x"], ["d1"], ["z1"]),
    ("y ~ 0 + x | 0 | (d1 ~ z1)", False, ["x"], ["d1"], ["z1"]),
    ("y ~ 0 | 0 | (d1 ~ z1)", False, [], ["d1"], ["z1"]),
    ("y ~ 1 | 0 | (d1 ~ z1)", True, [], ["d1"], ["z1"]),
    ("y ~ x | 0 | (d1 ~ z1 + z2)", True, ["x"], ["d1"], ["z1", "z2"]),
    ("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", True, ["x"], ["d1", "d2"], ["z1", "z2"]),
])
@pytest.mark.parametrize("vcov", ["none", "iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
def test_nofe_parity_all_specs_and_vcov(formula, has_intercept, exog_cols, endog_cols, inst_cols, vcov):
    df = _make_iv_df(n=300, seed=503)
    m_duck = ols(formula, data=df, vcov=vcov, engine="duckdb")
    m_np = ols(formula, data=df, vcov=vcov, engine="memory")

    n = len(df)
    ones = [np.ones(n)] if has_intercept else []
    X_actual = np.column_stack(ones + [df[c].to_numpy() for c in exog_cols + endog_cols])
    Z = np.column_stack(ones + [df[c].to_numpy() for c in exog_cols + inst_cols])
    y = df["y"].to_numpy()
    clusters = None
    if isinstance(vcov, dict):
        clusters = [df["c1"].to_numpy()] if vcov["CRV1"] == "c1" else [df["c1"].to_numpy(), df["c2"].to_numpy()]
    ref_beta, ref_se, ref_rss = _manual_2sls(X_actual, Z, y, vcov, clusters=clusters)

    np.testing.assert_allclose(m_duck.point_estimate.flatten(), ref_beta, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(m_np.point_estimate.flatten(), ref_beta, rtol=1e-10, atol=1e-12)
    if vcov == "iid":
        np.testing.assert_allclose(_rss(m_duck), ref_rss, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(_rss(m_np), ref_rss, rtol=1e-10, atol=1e-12)

    if vcov == "none":
        assert m_duck.vcov is None and m_np.vcov is None
    else:
        np.testing.assert_allclose(m_duck.se().to_numpy(), ref_se, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m_np.se().to_numpy(), ref_se, rtol=1e-10, atol=1e-12)
        for e in endog_cols:
            np.testing.assert_allclose(
                m_duck.first_stage[e].f_statistic,
                m_np.first_stage[e].f_statistic,
                rtol=1e-10,
            )


@pytest.mark.parametrize("fe_formula", ["fe1", "fe1 + fe2"])
@pytest.mark.parametrize("remove_singletons", [True, False])
@pytest.mark.parametrize("vcov", ["none", "iid", "HC1", {"CRV1": "c1"}, {"CRV1": "c1 + c2"}])
def test_fe_parity_duckdb_vs_numpy(fe_formula, remove_singletons, vcov):
    df = _make_iv_df(n=300, seed=504)
    if remove_singletons:
        # Inject one singleton observation in fe1 (and fe2)
        extra = df.iloc[[0]].copy()
        extra["fe1"] = 9999
        extra["fe2"] = 9999
        df = pd.concat([df, extra], ignore_index=True)

    formula = f"y ~ x | {fe_formula} | (d1 ~ z1 + z2)"
    m_duck = ols(
        formula, data=df, vcov=vcov, engine="duckdb",
        remove_singletons=remove_singletons,
    )
    m_np = ols(
        formula, data=df, vcov=vcov, engine="memory",
        remove_singletons=remove_singletons,
    )

    assert m_duck.n_obs == m_np.n_obs
    np.testing.assert_allclose(m_duck.point_estimate.flatten(), m_np.point_estimate.flatten(), rtol=1e-10, atol=1e-12)
    if vcov == "iid":
        np.testing.assert_allclose(_rss(m_duck), _rss(m_np), rtol=1e-10, atol=1e-12)
    if vcov != "none":
        np.testing.assert_allclose(m_duck.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            m_duck.first_stage["d1"].f_statistic,
            m_np.first_stage["d1"].f_statistic,
            rtol=1e-10,
        )


@pytest.mark.parametrize("engine", ["duckdb", "memory"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "c1"}])
def test_large_offset_all_variables_shifted(engine, vcov):
    df_ref = _make_iv_df(n=300, seed=505)
    df_sh = df_ref.copy()
    for col in ("y", "x", "d1", "z1", "z2"):
        df_sh[col] = 1e8 + df_ref[col]

    m_ref = ols("y ~ x | 0 | (d1 ~ z1 + z2)", data=df_ref, vcov=vcov, engine="memory")
    m_sh = ols("y ~ x | 0 | (d1 ~ z1 + z2)", data=df_sh, vcov=vcov, engine=engine)

    np.testing.assert_allclose(m_sh.coef()[["x", "d1"]], m_ref.coef()[["x", "d1"]], rtol=1e-6)
    np.testing.assert_allclose(m_sh.se()[["x", "d1"]], m_ref.se()[["x", "d1"]], rtol=1e-5)
    if vcov == "iid":
        np.testing.assert_allclose(_rss(m_sh), _rss(m_ref), rtol=1e-6)
    np.testing.assert_allclose(
        m_sh.first_stage["d1"].f_statistic, m_ref.first_stage["d1"].f_statistic, rtol=1e-5
    )


def test_noiseless_and_shifted_no_intercept_rss_cancellation_fallback():
    rng = np.random.default_rng(506)
    n = 300
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x
    # Exact noiseless structural equation (eps = 0)
    y_exact = 2.5 + 1.7 * d - 0.9 * x
    df_exact = pd.DataFrame({"y": y_exact, "x": x, "d": d, "z": z})

    m_exact_duck = ols("y ~ x | 0 | (d ~ z)", data=df_exact, vcov="iid", engine="duckdb")
    m_exact_np = ols("y ~ x | 0 | (d ~ z)", data=df_exact, vcov="iid", engine="memory")
    assert _rss(m_exact_duck) == pytest.approx(0.0, abs=1e-12)
    assert _rss(m_exact_np) == pytest.approx(0.0, abs=1e-12)

    # Shifted outcome without intercept, with constant regressor so X@theta absorbs shift
    df_sh = pd.DataFrame({
        "y": 1e8 + 1.5 * d + 0.5 * x + rng.normal(0, 0.1, size=n),
        "const": np.ones(n),
        "x": x,
        "d": d,
        "z": z,
    })
    m_sh_duck = ols("y ~ 0 + const + x | 0 | (d ~ z)", data=df_sh, vcov="iid", engine="duckdb")
    m_sh_np = ols("y ~ 0 + const + x | 0 | (d ~ z)", data=df_sh, vcov="iid", engine="memory")
    np.testing.assert_allclose(_rss(m_sh_duck), _rss(m_sh_np), rtol=1e-7)
    np.testing.assert_allclose(m_sh_duck.point_estimate.flatten(), m_sh_np.point_estimate.flatten(), rtol=1e-6)


@pytest.mark.parametrize("engine", ["duckdb", "memory"])
def test_overlapping_and_collinear_exog_inst_and_error_cases(engine):
    df = _make_iv_df(n=200, seed=507)
    df["x_dup"] = 2.0 * df["x"]
    df["z_dup"] = 3.0 * df["z1"]

    # Overlapping column across exog and inst (both dropped properly)
    with pytest.warns(UserWarning):
        m_ov = ols("y ~ x | 0 | (d1 ~ x + z1)", data=df, vcov="HC1", engine=engine)
    m_ref = ols("y ~ x | 0 | (d1 ~ z1)", data=df, vcov="HC1", engine=engine)
    np.testing.assert_allclose(m_ov.point_estimate.flatten(), m_ref.point_estimate.flatten(), rtol=1e-10)
    np.testing.assert_allclose(m_ov.se().to_numpy(), m_ref.se().to_numpy(), rtol=1e-10)

    # Collinear exog and collinear inst
    with pytest.warns(UserWarning):
        m_col = ols("y ~ x + x_dup | 0 | (d1 ~ z1 + z_dup)", data=df, vcov="HC1", engine=engine)
    np.testing.assert_allclose(m_col.point_estimate.flatten(), m_ref.point_estimate.flatten(), rtol=1e-10)

    # Underidentified after dropping collinear instrument
    with pytest.raises(ValueError, match="underidentified"):
        ols("y ~ x | 0 | (d1 + d2 ~ z1 + z_dup)", data=df, vcov="HC1", engine=engine)

    # FE-absorbed instrument
    df["fe_abs"] = df["fe1"].astype(float)
    with pytest.raises(ValueError, match="underidentified"):
        ols("y ~ x | fe1 | (d1 ~ fe_abs)", data=df, vcov="HC1", engine=engine)

    # Singular second stage (d2 = d1 identically)
    df["d_copy"] = df["d1"]
    with pytest.raises(ValueError, match="collinear"):
        ols("y ~ x | 0 | (d1 + d_copy ~ z1 + z2)", data=df, vcov="HC1", engine=engine)


def test_iid_first_stage_matches_across_engines():
    df = _make_iv_df(n=240, seed=508)

    m_iid = ols("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", data=df, vcov="iid", engine="duckdb")
    assert np.all(np.isfinite(m_iid.se().to_numpy()))

    # Compare against numpy engine
    m_np = ols("y ~ x | 0 | (d1 + d2 ~ z1 + z2)", data=df, vcov="iid", engine="memory")
    np.testing.assert_allclose(m_iid.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-10)
    for e in ("d1", "d2"):
        np.testing.assert_allclose(
            m_iid.first_stage[e].f_statistic, m_np.first_stage[e].f_statistic, rtol=1e-10
        )


def test_lazy_df_compressed_after_gc_and_retain_compressed(tmp_path):
    df = _make_iv_df(n=200, seed=509)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)

    m_lazy = Duck2SLS(
        db_name=":memory:",
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | fe1 | (d1 ~ z1)"),
        engine="duckdb",
        keep_connection_open=True,
    )
    m_lazy.fit(vcov="HC1")
    try:
        assert m_lazy._df_compressed is None
        assert not m_lazy._data_fetched
        gc.collect()
        dfc = m_lazy.df_compressed
        assert len(dfc) == m_lazy.n_obs
        assert "sum_y" in dfc.columns
        assert "fitted_d1" in dfc.columns
    finally:
        m_lazy.close()

    m_ret = ols(
        "y ~ x | fe1 | (d1 ~ z1)",
        data=df,
        vcov="HC1",
        engine="duckdb",
        retain_compressed=True,
    )
    assert m_ret.df_compressed is not None
    assert len(m_ret.df_compressed) == m_ret.n_obs


def test_memory_error_fallback_numpy_to_duckdb(monkeypatch):
    df = _make_iv_df(n=200, seed=510)
    ref = ols("y ~ x | fe1 | (d1 ~ z1)", data=df, vcov="HC1", engine="duckdb")

    ref_nofe = ols("y ~ x | 0 | (d1 ~ z1)", data=df, vcov="HC1", engine="duckdb")

    for formula, expected in [("y ~ x | fe1 | (d1 ~ z1)", ref), ("y ~ x | 0 | (d1 ~ z1)", ref_nofe)]:
        with patch.object(_core, "fit_arrays", side_effect=MemoryError("oom")):
            m = ols(formula, data=df, vcov="HC1", engine="auto")
        assert m.resolved_engine == "duckdb"
        assert m.metadata.get("memory_fallback") is True
        np.testing.assert_allclose(m.point_estimate, expected.point_estimate, rtol=1e-10)
        np.testing.assert_allclose(m.vcov, expected.vcov, rtol=1e-10)


def test_auto_engine_uses_duckdb_when_2sls_exceeds_the_budget(tmp_path):
    rng = np.random.default_rng(511)
    n = 55_000
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    d = 0.8 * z + 0.3 * x + rng.normal(0, 0.3, size=n)
    y = 1.0 + 1.5 * d + 0.5 * x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z})

    m_large = ols("y ~ x | 0 | (d ~ z)", data=df, vcov="HC1", engine="auto", memory_limit="10MB", resources="off")
    assert m_large.resolved_engine == "duckdb"

    # Also works when compression=None
    m_comp_none = ols(
        "y ~ x | 0 | (d ~ z)", data=df, vcov="none", engine="auto", compression=None, memory_limit="10MB", resources="off"
    )
    assert m_comp_none.resolved_engine == "duckdb"

    # Duck2SLS on its own has no such limit
    pq_path = tmp_path / "large.parquet"
    df.to_parquet(pq_path, index=False)
    m_direct = Duck2SLS(
        db_name=":memory:",
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | 0 | (d ~ z)"),
        engine="auto",
    )
    m_direct.fit(vcov="none")
    assert m_direct.resolved_engine == "memory"

    m_small = ols("y ~ x | 0 | (d ~ z)", data=df, vcov="HC1", engine="auto")
    assert m_small.resolved_engine == "memory"


def test_file_backed_db_and_step_methods_and_exact_first_stage(tmp_path):
    df = _make_iv_df(n=200, seed=512)
    pq_path = tmp_path / "iv.parquet"
    df.to_parquet(pq_path, index=False)
    db_file = str(tmp_path / "iv_scratch.duckdb")

    # File-backed DuckDB with registered DataFrame (no-FE)
    m_df = ols("y ~ x | 0 | (d1 ~ z1)", data=df, vcov="HC1", engine="duckdb", db_name=db_file)
    m_df_ref = ols("y ~ x | 0 | (d1 ~ z1)", data=df, vcov="HC1", engine="memory")
    np.testing.assert_allclose(m_df.point_estimate, m_df_ref.point_estimate, rtol=1e-10)
    np.testing.assert_allclose(m_df.vcov, m_df_ref.vcov, rtol=1e-10)

    # File-backed DuckDB with Parquet + FE; a second fit() with another vcov
    m_fe = Duck2SLS(
        db_name=db_file,
        table_name=f"read_parquet('{pq_path}')",
        formula=FormulaParser().parse("y ~ x | fe1 | (d1 ~ z1)"),
        engine="duckdb",
        keep_connection_open=True,
    )
    try:
        m_fe.fit(vcov="HC1")
        v_hc1 = m_fe.vcov.copy()
        with pytest.raises(NotImplementedError, match="Use fit"):
            m_fe.fit_vcov("iid")
        m_fe_np = ols("y ~ x | fe1 | (d1 ~ z1)", data=df, vcov="iid", engine="memory")
        assert not np.allclose(v_hc1, m_fe_np.vcov)
    finally:
        m_fe.close()

    # Exact-fit (noiseless) first stage triggers fs_rss=None -> SQL fallback
    df_exact = df.copy()
    df_exact["d1"] = 2.0 * df_exact["z1"] + 0.5 * df_exact["x"] + 1.0
    m_ex = ols("y ~ x | 0 | (d1 ~ z1)", data=df_exact, vcov="iid", engine="duckdb")
    assert m_ex.first_stage["d1"].results.vcov is not None
    assert np.allclose(m_ex.first_stage["d1"].results.vcov, 0.0, atol=1e-24)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("with_fe", [False, True])
def test_2sls_rss_uses_actual_x(engine, with_fe):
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
    m = ols(formula, data=df, vcov="HC1", engine=engine)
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
    m_iid = ols(formula, data=df, vcov="iid", engine=engine)
    rss = m_iid.vcov_meta["sigma2"] * (m_iid.n_obs - 1)
    np.testing.assert_allclose(rss, expected_rss, rtol=1e-10)


def test_2sls_first_stage_honors_vcov_and_reserved_fe_name():
    """2SLS first stage honors vcov and quotes reserved FE names."""
    rng = np.random.default_rng(37)
    n_groups, n_t = 30, 8
    n = n_groups * n_t
    grp = np.repeat(np.arange(n_groups), n_t)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    fe = rng.standard_normal(n_groups)[grp]
    endog = 0.8 * z + 0.3 * x + fe + rng.normal(0.0, 0.3, size=n)
    y = 2.0 * endog + 1.0 * x + fe + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "endog": endog, "z": z, "group": grp})

    m_iid = ols("y ~ x | group | (endog ~ z)", data=df, vcov="iid")
    m_hc1 = ols("y ~ x | group | (endog ~ z)", data=df, vcov="HC1")
    assert m_iid.first_stage["endog"].results.se_type == "iid"
    assert m_hc1.first_stage["endog"].results.se_type == "HC1"
    assert m_iid.first_stage["endog"].f_statistic != m_hc1.first_stage["endog"].f_statistic


def test_2sls_preserves_exogenous_interactions():
    """Duck2SLS must include exogenous interactions (x1 * x2, x1:x2) in all paths."""
    rng = np.random.default_rng(61)
    n_units, n_t = 30, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    z = rng.standard_normal(n)
    fe = rng.standard_normal(n_units)[unit]
    endog = 0.9 * z + 0.2 * x1 + 0.3 * (x1 * x2) + fe + rng.normal(0.0, 0.2, size=n)
    y = 1.0 + 0.5 * x1 - 0.4 * x2 + 2.5 * (x1 * x2) + 1.8 * endog + fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "z": z, "endog": endog, "unit": unit})

    for formula in ("y ~ x1 * x2 | | (endog ~ z)", "y ~ x1 * x2 | unit | (endog ~ z)"):
        m_np = ols(formula, data=df, vcov="HC1", engine="memory")
        m_db = ols(formula, data=df, vcov="HC1", engine="duckdb")
        assert "x1:x2" in m_np.coef_names_
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-5)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-4)
        assert abs(m_np.coef()["x1:x2"] - 2.5) < 0.2
        assert abs(m_np.coef()["endog"] - 1.8) < 0.2


def test_duckdb_2sls_discrete_instrument_se_matches_numpy():
    """DuckDB 2SLS without FE must preserve within-stratum residual variance."""
    rng = np.random.default_rng(103)
    n = 2000
    z = rng.integers(0, 2, size=n).astype(float)
    u = rng.normal(0.0, 1.0, size=n)
    d = (0.4 * z + 0.5 * u + rng.normal(0.0, 0.5, size=n) > 0.2).astype(float)
    y = 1.0 + 2.5 * d + u
    df = pd.DataFrame({"y": y, "d": d, "z": z})

    for se in ("iid", "HC1"):
        m_np = ols("y ~ 1 | 0 | (d ~ z)", data=df, vcov=se, engine="memory")
        m_db = ols("y ~ 1 | 0 | (d ~ z)", data=df, vcov=se, engine="duckdb")
        assert np.all(m_db.se().to_numpy() > 0.05)
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-6)


def test_2sls_merged_fe_cluster():
    """No stray 'None' column, merged-FE clustering works, XtX reused."""

    rng = np.random.default_rng(149)
    n_a, n_b, rep = 6, 4, 10
    n = n_a * n_b * rep
    a = np.repeat(np.arange(n_a), n_b * rep)
    b = np.tile(np.repeat(np.arange(n_b), rep), n_a)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, n)
    y = 1.5 * endog + 0.5 * x + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "a": a, "b": b})

    # Merged FE clustering in 2SLS must not fail in raw-table WHERE clause
    m_crv = ols("y ~ x | a^b | (endog ~ z)", data=df, vcov={"CRV1": "a^b"}, engine="duckdb")
    assert m_crv.vcov is not None


def test_2sls_does_not_import_scipy_stats_when_debug_disabled():
    code = """
import sys
import numpy as np
import pandas as pd
from omnireg import ols

rng = np.random.default_rng(7)
n = 300
x = rng.normal(size=n)
z = rng.normal(size=n)
d = 0.7 * z + 0.3 * x + rng.normal(size=n)
y = 1.0 + 1.5 * d + 0.5 * x + rng.normal(size=n)
df = pd.DataFrame({"y": y, "x": x, "d": d, "z": z})

m = ols("y ~ x | 0 | (d ~ z)", data=df, vcov="HC1", engine="duckdb")
assert "scipy.stats" not in sys.modules, f"scipy.stats imported: {sys.modules.get('scipy.stats')}"
fstat = m.first_stage["d"].f_statistic
assert fstat is not None and fstat > 10.0
assert m.first_stage["d"].f_pvalue < 1e-3
assert "scipy.stats" in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
