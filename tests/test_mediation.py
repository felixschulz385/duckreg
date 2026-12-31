"""
Tests for DuckMediation — generalized linear mediation estimator.

Covers:
1.  No FE, NumPy backend
2.  No FE, DuckDB backend
3.  Invalid FE method rejection
4.  Demean FE path
5.  Clustered SE path
6.  Zero mediators (plain outcome regression)
7.  One mediator
8.  Multiple mediators
9.  Multiple exposures
10. Controls included
11. Coefficient recovery for known DGP
12. Indirect effects = product of estimated paths
13. Total indirect = sum of specific indirect effects
14. Total effect = direct + total indirect
15. Tidy / summary output contains expected labels and rows
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from omnireg import DuckMediation, MediationResults, MediationEffects, ols
from omnireg.core.vcov import VcovSpec
from omnireg.utils.formula_parser import FormulaParser


# ============================================================================
# Fixtures — synthetic data
# ============================================================================

@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


def _make_df(
    n: int,
    n_units: int,
    rng: np.random.Generator,
    a1: float = 0.8,
    a2: float = -0.5,
    b1: float = 1.2,
    b2: float = 0.6,
    c_prime: float = 0.3,
    gamma: float = 0.5,   # control coefficient in outcome
    psi1: float = 0.4,    # control coefficient in mediator 1
    psi2: float = 0.2,    # control coefficient in mediator 2
    fe_sd: float = 0.5,
) -> pd.DataFrame:
    """Generate a synthetic mediation dataset.

    True coefficients
    -----------------
    M1 = a1 * X + psi1 * C + unit_fe + noise
    M2 = a2 * X + psi2 * C + unit_fe + noise
    Y  = c_prime * X + b1 * M1 + b2 * M2 + gamma * C + unit_fe + noise
    """
    unit = rng.integers(0, n_units, size=n)
    fe   = rng.normal(0, fe_sd, size=n_units)[unit]

    X = rng.normal(0, 1, n)
    C = rng.normal(0, 1, n)

    M1 = a1 * X + psi1 * C + fe + rng.normal(0, 0.5, n)
    M2 = a2 * X + psi2 * C + fe + rng.normal(0, 0.5, n)
    Y  = c_prime * X + b1 * M1 + b2 * M2 + gamma * C + fe + rng.normal(0, 0.5, n)

    return pd.DataFrame({
        "y": Y, "x": X, "m1": M1, "m2": M2, "c": C, "unit": unit
    })


@pytest.fixture(scope="module")
def df_basic(rng) -> pd.DataFrame:
    return _make_df(n=2000, n_units=50, rng=rng)


@pytest.fixture(scope="module")
def df_no_fe(rng) -> pd.DataFrame:
    """Dataset where FE are zero — simpler coefficient recovery."""
    n = 2000
    X  = rng.normal(0, 1, n)
    C  = rng.normal(0, 1, n)
    M1 = 0.8 * X + 0.4 * C + rng.normal(0, 0.3, n)
    M2 = -0.5 * X + 0.2 * C + rng.normal(0, 0.3, n)
    Y  = 0.3 * X + 1.2 * M1 + 0.6 * M2 + 0.5 * C + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": Y, "x": X, "m1": M1, "m2": M2, "c": C})


# ============================================================================
# Helper: fit DuckMediation from a DataFrame
# ============================================================================

def fit_mediation(
    df: pd.DataFrame,
    outcome: str = "y",
    exposures: list = None,
    mediators: list = None,
    controls: list = None,
    fe_cols: list = None,
    fe_method: str = "demean",
    cluster_col: str = None,
    vcov: str = "HC1",
    engine: str = "memory",
) -> DuckMediation:
    med = DuckMediation(
        db_name=":memory:",
        table_name="data",
        outcome=outcome,
        exposures=exposures or ["x"],
        mediators=mediators if mediators is not None else ["m1"],
        controls=controls or [],
        fe_cols=fe_cols or [],
        fe_method=fe_method,
        cluster_col=cluster_col,
        engine=engine,
        seed=42,
    )
    # Register the data in the estimator's own connection
    med.conn.register("data", df)
    med.fit(vcov=vcov)
    return med


# ============================================================================
# 1. No FE, NumPy backend — basic smoke test
# ============================================================================

class TestNoFENumpy:
    def test_fit_runs(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], fe_method=None)
        assert med.mediation_results is not None

    def test_n_obs(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], fe_method=None)
        assert med.n_obs == len(df_no_fe)

    def test_outcome_coef_names(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], mediators=["m1"],
                            fe_method=None)
        names = med.mediation_results.outcome_result.coef_names
        assert "Intercept" in names
        assert "x" in names
        assert "m1" in names

    def test_mediator_coef_names(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], mediators=["m1"],
                            fe_method=None)
        names = med.mediation_results.mediator_results["m1"].coef_names
        assert "Intercept" in names
        assert "x" in names

    def test_effects_not_none(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], mediators=["m1"],
                            fe_method=None)
        assert med.mediation_results.effects is not None


# ============================================================================
# 2. No FE, DuckDB backend
# ============================================================================

class TestNoFEDuckDB:
    def test_fit_duckdb(self, df_no_fe):
        med = fit_mediation(df_no_fe, fe_cols=[], fe_method=None,
                            engine="duckdb")
        assert med.mediation_results is not None
        assert med.n_obs == len(df_no_fe)


# ============================================================================
# 3. Invalid FE method rejection
# ============================================================================

class TestInvalidFEMethod:
    def test_invalid_fe_method_raises(self, df_basic):
        with pytest.raises(ValueError, match="fe_method"):
            fit_mediation(df_basic, fe_cols=["unit"], fe_method="mundlak",
                          mediators=["m1"])


# ============================================================================
# 4. Demean FE path
# ============================================================================

class TestDemeanFE:
    def test_fit_runs(self, df_basic):
        med = fit_mediation(df_basic, fe_cols=["unit"], fe_method="demean",
                            mediators=["m1"])
        assert med.mediation_results is not None

    def test_no_intercept_in_demean(self, df_basic):
        med = fit_mediation(df_basic, fe_cols=["unit"], fe_method="demean",
                            mediators=["m1"])
        # Demean path: no 'Intercept' term in coefficient names
        names = med.mediation_results.outcome_result.coef_names
        assert "Intercept" not in names

    def test_effects_present(self, df_basic):
        med = fit_mediation(df_basic, fe_cols=["unit"], fe_method="demean",
                            mediators=["m1"])
        assert med.mediation_results.effects is not None

    def test_df_correction_positive(self, df_basic):
        med = fit_mediation(df_basic, fe_cols=["unit"], fe_method="demean",
                            mediators=["m1"])
        # df_correction should be > 0 (absorbed FE levels)
        assert med._df_correction > 0


# ============================================================================
# 5. Clustered SE path
# ============================================================================

class TestClusteredSE:
    def test_crv1_via_dict(self, df_basic):
        med = fit_mediation(
            df_basic, fe_cols=[], fe_method=None,
            mediators=["m1"], vcov={"CRV1": "unit"}
        )
        assert med.se == "CRV1"
        outcome_res = med.mediation_results.outcome_result
        assert outcome_res.vcov is not None

    def test_crv1_via_cluster_col(self, df_basic):
        med = fit_mediation(
            df_basic, fe_cols=[], fe_method=None,
            mediators=["m1"], cluster_col="unit", vcov="CRV1"
        )
        assert med.se == "CRV1"


# ============================================================================
# 6. Zero mediators
# ============================================================================

class TestZeroMediators:
    def test_no_mediator_eq(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=[], fe_cols=[], fe_method=None)
        assert len(med.mediation_results.mediator_results) == 0

    def test_effects_direct_only(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=[], fe_cols=[], fe_method=None)
        eff = med.mediation_results.effects
        assert eff is not None
        assert len(eff.exposure_names) == 1
        assert len(eff.mediator_names) == 0
        # Total indirect should be 0
        np.testing.assert_array_almost_equal(eff.total_indirect, [0.0])
        # Total = direct
        np.testing.assert_array_almost_equal(eff.total, eff.direct)


# ============================================================================
# 7. One mediator
# ============================================================================

class TestOneMediator:
    def test_indirect_equals_a_times_b(self, df_no_fe):
        """IE = A * B (product of estimated path coefficients)."""
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        # A = coefficient of x in mediator equation
        m1_coefs = med.mediation_results.mediator_results["m1"].coefficients.flatten()
        m1_names = med.mediation_results.mediator_results["m1"].coef_names
        a_idx = m1_names.index("x")
        A = m1_coefs[a_idx]
        # B = coefficient of m1 in outcome equation
        out_coefs = med.mediation_results.outcome_result.coefficients.flatten()
        out_names = med.mediation_results.outcome_result.coef_names
        b_idx = out_names.index("m1")
        B = out_coefs[b_idx]

        expected_ie = A * B
        np.testing.assert_allclose(eff.indirect[0, 0], expected_ie, rtol=1e-10)

    def test_total_indirect_equals_indirect(self, df_no_fe):
        """With one mediator, TIE == IE[0, 0]."""
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        np.testing.assert_allclose(eff.total_indirect[0], eff.indirect[0, 0], rtol=1e-12)

    def test_total_equals_direct_plus_total_indirect(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        np.testing.assert_allclose(eff.total[0], eff.direct[0] + eff.total_indirect[0], rtol=1e-12)

    def test_direct_se_positive(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        assert eff.direct_se is not None
        assert eff.direct_se[0] > 0

    def test_indirect_se_positive(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        assert eff.indirect_se is not None
        assert eff.indirect_se[0, 0] > 0


# ============================================================================
# 8. Multiple mediators
# ============================================================================

class TestMultipleMediators:
    def test_two_mediator_equations(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1", "m2"], fe_cols=[],
                            fe_method=None)
        assert len(med.mediation_results.mediator_results) == 2
        assert "m1" in med.mediation_results.mediator_results
        assert "m2" in med.mediation_results.mediator_results

    def test_indirect_shape(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1", "m2"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        # 1 exposure × 2 mediators
        assert eff.indirect.shape == (1, 2)
        assert eff.indirect_se.shape == (1, 2)

    def test_each_indirect_equals_product(self, df_no_fe):
        """IE[0,k] = A_k * B_k for each mediator k."""
        med = fit_mediation(df_no_fe, mediators=["m1", "m2"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        out_coefs = med.mediation_results.outcome_result.coefficients.flatten()
        out_names = med.mediation_results.outcome_result.coef_names

        for k, med_name in enumerate(["m1", "m2"]):
            m_coefs = med.mediation_results.mediator_results[med_name].coefficients.flatten()
            m_names = med.mediation_results.mediator_results[med_name].coef_names
            A = m_coefs[m_names.index("x")]
            B = out_coefs[out_names.index(med_name)]
            expected = A * B
            np.testing.assert_allclose(eff.indirect[0, k], expected, rtol=1e-10)

    def test_tie_equals_sum_of_specific_ie(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1", "m2"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        expected_tie = eff.indirect[0, 0] + eff.indirect[0, 1]
        np.testing.assert_allclose(eff.total_indirect[0], expected_tie, rtol=1e-12)

    def test_total_equals_direct_plus_tie(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1", "m2"], fe_cols=[],
                            fe_method=None)
        eff = med.mediation_results.effects
        np.testing.assert_allclose(
            eff.total[0], eff.direct[0] + eff.total_indirect[0], rtol=1e-12
        )


# ============================================================================
# 9. Multiple exposures
# ============================================================================

class TestMultipleExposures:
    @pytest.fixture(scope="class")
    @classmethod
    def df_multi_x(cls, rng) -> pd.DataFrame:
        n = 2000
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        M1 = 0.6 * X1 - 0.4 * X2 + rng.normal(0, 0.3, n)
        Y  = 0.2 * X1 + 0.5 * X2 + 0.8 * M1 + rng.normal(0, 0.3, n)
        return pd.DataFrame({"y": Y, "x1": X1, "x2": X2, "m1": M1})

    def test_indirect_shape_multi_x(self, df_multi_x):
        med = fit_mediation(
            df_multi_x,
            exposures=["x1", "x2"], mediators=["m1"],
            fe_cols=[], fe_method=None,
        )
        eff = med.mediation_results.effects
        assert eff.indirect.shape == (2, 1)

    def test_direct_shape_multi_x(self, df_multi_x):
        med = fit_mediation(
            df_multi_x,
            exposures=["x1", "x2"], mediators=["m1"],
            fe_cols=[], fe_method=None,
        )
        eff = med.mediation_results.effects
        assert eff.direct.shape == (2,)

    def test_total_indirect_shape_multi_x(self, df_multi_x):
        med = fit_mediation(
            df_multi_x,
            exposures=["x1", "x2"], mediators=["m1"],
            fe_cols=[], fe_method=None,
        )
        eff = med.mediation_results.effects
        assert eff.total_indirect.shape == (2,)

    def test_indirect_equals_product_multi_x(self, df_multi_x):
        """IE[j, 0] = A_0[j] * B[0] for both exposures."""
        med = fit_mediation(
            df_multi_x,
            exposures=["x1", "x2"], mediators=["m1"],
            fe_cols=[], fe_method=None,
        )
        eff = med.mediation_results.effects
        m1_coefs = med.mediation_results.mediator_results["m1"].coefficients.flatten()
        m1_names = med.mediation_results.mediator_results["m1"].coef_names
        out_coefs = med.mediation_results.outcome_result.coefficients.flatten()
        out_names = med.mediation_results.outcome_result.coef_names

        B = out_coefs[out_names.index("m1")]
        for j, xname in enumerate(["x1", "x2"]):
            A_j = m1_coefs[m1_names.index(xname)]
            np.testing.assert_allclose(eff.indirect[j, 0], A_j * B, rtol=1e-10)


# ============================================================================
# 10. Controls included
# ============================================================================

class TestWithControls:
    def test_control_in_coef_names(self, df_no_fe):
        med = fit_mediation(
            df_no_fe, mediators=["m1"], controls=["c"],
            fe_cols=[], fe_method=None
        )
        names = med.mediation_results.outcome_result.coef_names
        assert "c" in names
        med_names = med.mediation_results.mediator_results["m1"].coef_names
        assert "c" in med_names

    def test_exposure_coef_ignores_control_index(self, df_no_fe):
        """Exposure index in mediator equation must still be correct when controls present."""
        med = fit_mediation(
            df_no_fe, mediators=["m1"], controls=["c"],
            fe_cols=[], fe_method=None
        )
        eff = med.mediation_results.effects
        # Direct structural check: IE = A * B
        m1_coefs = med.mediation_results.mediator_results["m1"].coefficients.flatten()
        m1_names = med.mediation_results.mediator_results["m1"].coef_names
        out_coefs = med.mediation_results.outcome_result.coefficients.flatten()
        out_names = med.mediation_results.outcome_result.coef_names
        A = m1_coefs[m1_names.index("x")]
        B = out_coefs[out_names.index("m1")]
        np.testing.assert_allclose(eff.indirect[0, 0], A * B, rtol=1e-10)


# ============================================================================
# 11. Coefficient recovery (large-sample consistency check)
# ============================================================================

class TestCoefficientRecovery:
    TRUE_A = 0.8       # x → m1
    TRUE_B = 1.2       # m1 → y
    TRUE_CP = 0.3      # direct x → y

    @pytest.fixture(scope="class")
    @classmethod
    def df_large(cls, rng) -> pd.DataFrame:
        n = 10_000
        X  = rng.normal(0, 1, n)
        M1 = cls.TRUE_A * X + rng.normal(0, 0.3, n)
        Y  = cls.TRUE_CP * X + cls.TRUE_B * M1 + rng.normal(0, 0.3, n)
        return pd.DataFrame({"y": Y, "x": X, "m1": M1})

    def test_a_recovered(self, df_large):
        med = fit_mediation(df_large, mediators=["m1"], fe_cols=[], fe_method=None)
        m1_coefs = med.mediation_results.mediator_results["m1"].coefficients.flatten()
        m1_names = med.mediation_results.mediator_results["m1"].coef_names
        A_hat = m1_coefs[m1_names.index("x")]
        assert abs(A_hat - self.TRUE_A) < 0.05

    def test_b_recovered(self, df_large):
        med = fit_mediation(df_large, mediators=["m1"], fe_cols=[], fe_method=None)
        out_coefs = med.mediation_results.outcome_result.coefficients.flatten()
        out_names = med.mediation_results.outcome_result.coef_names
        B_hat = out_coefs[out_names.index("m1")]
        assert abs(B_hat - self.TRUE_B) < 0.05

    def test_direct_recovered(self, df_large):
        med = fit_mediation(df_large, mediators=["m1"], fe_cols=[], fe_method=None)
        eff = med.mediation_results.effects
        assert abs(eff.direct[0] - self.TRUE_CP) < 0.05

    def test_indirect_recovered(self, df_large):
        TRUE_IE = self.TRUE_A * self.TRUE_B
        med = fit_mediation(df_large, mediators=["m1"], fe_cols=[], fe_method=None)
        eff = med.mediation_results.effects
        assert abs(eff.indirect[0, 0] - TRUE_IE) < 0.1

    def test_total_recovered(self, df_large):
        TRUE_TE = self.TRUE_CP + self.TRUE_A * self.TRUE_B
        med = fit_mediation(df_large, mediators=["m1"], fe_cols=[], fe_method=None)
        eff = med.mediation_results.effects
        assert abs(eff.total[0] - TRUE_TE) < 0.1


# ============================================================================
# 12. Output format tests
# ============================================================================

class TestOutputFormats:
    def test_tidy_returns_dataframe(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        df = med.tidy()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_tidy_df_has_required_columns(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        df = med.tidy()
        for col in ("estimate", "std_error"):
            assert col in df.columns

    def test_effects_tidy_has_effect_types(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        eff_df = med.mediation_results.effects.to_tidy_df()
        effect_types = set(eff_df["effect_type"].tolist())
        assert "direct" in effect_types
        assert "indirect" in effect_types
        assert "total_indirect" in effect_types
        assert "total" in effect_types

    def test_equations_df_has_equation_column(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        df = med.mediation_results.equations_df()
        assert "equation" in df.columns
        equations = set(df["equation"].tolist())
        assert "mediator:m1" in equations
        assert "outcome" in equations

    def test_as_dict_keys(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        s = med.as_dict()
        for key in ("model_spec", "sample_info", "equations", "effects"):
            assert key in s

    def test_summary_returns_formatted_string(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[], fe_method=None)
        out = med.summary()
        assert isinstance(out, str)
        assert "MEDIATION" in out


# ============================================================================
# 13. Standard error sanity checks
# ============================================================================

class TestSETypes:
    def test_hc1_se_positive(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None, vcov="HC1")
        se = med.mediation_results.outcome_result.std_errors
        assert se is not None and np.all(se > 0)

    def test_iid_se_positive(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None, vcov="iid")
        se = med.mediation_results.outcome_result.std_errors
        assert se is not None and np.all(se > 0)

    def test_se_type_stored(self, df_no_fe):
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None, vcov="HC1")
        assert med.mediation_results.se_type is not None

    def test_indirect_se_delta_method_structure(self, df_no_fe):
        """IE_se^2 ≈ B^2 * Var(A) + A^2 * Var(B) for one mediator."""
        med = fit_mediation(df_no_fe, mediators=["m1"], fe_cols=[],
                            fe_method=None, vcov="HC1")
        eff  = med.mediation_results.effects

        m1_res  = med.mediation_results.mediator_results["m1"]
        out_res = med.mediation_results.outcome_result

        m1_coefs = m1_res.coefficients.flatten()
        m1_vcov  = m1_res.vcov
        m1_names = m1_res.coef_names
        out_coefs = out_res.coefficients.flatten()
        out_vcov  = out_res.vcov
        out_names = out_res.coef_names

        A     = m1_coefs[m1_names.index("x")]
        B     = out_coefs[out_names.index("m1")]
        x_in_m1   = m1_names.index("x")
        m1_in_out = out_names.index("m1")

        var_A = m1_vcov[x_in_m1, x_in_m1]
        var_B = out_vcov[m1_in_out, m1_in_out]

        expected_var = B ** 2 * var_A + A ** 2 * var_B
        computed_var = eff.indirect_se[0, 0] ** 2
        np.testing.assert_allclose(computed_var, expected_var, rtol=1e-10)


# ============================================================================
# 14. Engine-core equivalence, stacked influence SEs, and large offsets
# ============================================================================

def _engine_core_panel(n=900, seed=77):
    r = np.random.default_rng(seed)
    g1 = np.arange(n) % 25
    g2 = (np.arange(n) // 25 + r.integers(0, 6, n)) % 18
    f1 = np.arange(n) % 30
    f2 = (np.arange(n) // 30 + np.arange(n)) % 10
    x = r.normal(size=n) + 0.4 * r.normal(size=25)[g1]
    c = (r.exponential(size=25) - 1)[g1] + 0.6 * r.normal(size=18)[g2]
    fe_eff = 0.25 * r.normal(size=30)[f1] - 0.2 * r.normal(size=10)[f2]
    m1 = 0.7 * x + 0.6 * c + fe_eff + r.normal(0, 0.5, n)
    m2 = -0.4 * x - 0.5 * c + 0.5 * fe_eff + r.normal(0, 0.5, n)
    m3 = 0.3 * x + 0.4 * c - 0.3 * fe_eff + r.normal(0, 0.5, n)
    y = 0.4 * x + 0.8 * m1 - 0.5 * m2 + 0.6 * m3 + 0.5 * c + fe_eff + r.normal(0, 0.5, n)
    return pd.DataFrame(dict(y=y, x=x, x_1e8=1e8 + x, m1=m1, m2=m2, m3=m3, f1=f1, f2=f2, g1=g1, g2=g2))


def _stacked_influence_ses(df, mediators, vcov, fe_cols, model):
    """Exact stacked influence-function SEs for (indirect, total_indirect, total)."""
    cols = ["y", "x", *mediators]
    raw = df[cols].astype(float)
    if fe_cols:
        dummies = np.column_stack(
            [np.ones(len(df))]
            + [pd.get_dummies(df[f], drop_first=True).to_numpy(float) for f in fe_cols]
        )
        proj = raw.to_numpy() - dummies @ np.linalg.lstsq(dummies, raw.to_numpy(), rcond=None)[0]
        data = pd.DataFrame(proj, columns=cols)
        const = []
    else:
        data = raw - raw.mean() if vcov != "iid" else raw
        const = [np.ones(len(df))]

    def cov_from_scores(psi, ssc_mat=None):
        if vcov == "iid":
            raise AssertionError("handled explicitly")
        if vcov == "HC1":
            return psi.T @ psi
        keys = [df[c] for c in ([vcov["CRV1"]] if "+" not in vcov["CRV1"] else [v.strip() for v in vcov["CRV1"].split("+")])]

        def meat(k_list):
            S = pd.DataFrame(psi).groupby(k_list).sum().to_numpy()
            return S.T @ S

        if len(keys) == 1:
            return meat(keys)
        return meat(keys[:1]) + meat(keys[1:]) - meat(keys)

    n = len(df)
    k0 = len(const)

    def fit_eq(dep, rhs, res):
        X = np.column_stack(const + [data[v] for v in rhs])
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ X.T @ data[dep].to_numpy()
        e = data[dep].to_numpy() - X @ beta
        psi = (X * e[:, None]) @ XtX_inv
        if vcov == "iid":
            base_v = np.diag(XtX_inv) * (e @ e) / max(1, n - 1)
        else:
            base_v = np.diag(cov_from_scores(psi))
        ssc = np.diag(res.vcov)[k0:] / base_v[k0:]
        np.testing.assert_allclose(ssc, ssc[0], rtol=1e-6)
        return beta[k0:], psi[:, k0:] * np.sqrt(ssc[0]), e, float(ssc[0]), float(XtX_inv[k0, k0])

    res = model.mediation_results
    a, psi_a, e_a, ssc_a_list, bread_pp_list = [], [], [], [], []
    for med in mediators:
        b_m, p_m, e_m, ssc_m, bpp = fit_eq(med, ["x"], res.mediator_results[med])
        a.append(b_m[0])
        psi_a.append(p_m[:, 0])
        e_a.append(e_m)
        ssc_a_list.append(ssc_m)
        bread_pp_list.append(bpp)
    theta, psi_out, _, ssc_o, _ = fit_eq("y", ["x", *mediators], res.outcome_result)
    b = theta[1:]
    nm = len(mediators)

    if vcov in ("iid", "HC1"):
        # Unclustered: Cov(A, B) = 0 by convention; Cov(A_k, A_l) is nonzero for correlated mediators
        if vcov == "iid":
            E = np.column_stack(e_a)
            cov_a = ssc_a_list[0] * bread_pp_list[0] * (E.T @ E) / max(1, n - 1)
            cov_b = res.outcome_result.vcov[k0:, k0:]
        else:
            Pa = np.column_stack(psi_a)
            cov_a = Pa.T @ Pa
            cov_b = psi_out.T @ psi_out
        ie_se = np.array([
            np.sqrt(b[k] ** 2 * cov_a[k, k] + a[k] ** 2 * cov_b[1 + k, 1 + k])
            for k in range(nm)
        ])
        g_tie = np.array([0.0, *a])
        tie_se = float(np.sqrt(b @ cov_a @ b + g_tie @ cov_b @ g_tie))
        g_te = np.array([1.0, *a])
        te_se = float(np.sqrt(b @ cov_a @ b + g_te @ cov_b @ g_te))
        return ie_se, tie_se, te_se

    indirect = [b[k] * psi_a[k] + a[k] * psi_out[:, 1 + k] for k in range(nm)]
    total_indirect = sum(indirect)
    total = total_indirect + psi_out[:, 0]
    se = np.sqrt(np.diag(cov_from_scores(np.column_stack([*indirect, total_indirect, total]))))
    return se[:-2], float(se[-2]), float(se[-1])


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("fe_cols", [[], ["f1"], ["f1", "f2"]])
@pytest.mark.parametrize("mediators", [["m1"], ["m1", "m2", "m3"]])
@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "g1"}, {"CRV1": "g1 + g2"}])
def test_mediation_equations_and_stacked_ses(engine, fe_cols, mediators, vcov):
    from omnireg import ols

    df = _engine_core_panel()
    fe_part = f" | {' + '.join(fe_cols)}" if fe_cols else ""
    med_part = ", ".join(mediators)
    model = ols(f"y ~ x + via({med_part}){fe_part}", data=df, vcov=vcov, engine=engine)

    # Every equation equals omnireg OLS/FE on the same sample
    for m in mediators:
        ols_m = ols(f"{m} ~ x{fe_part}", data=df, vcov=vcov, engine=engine)
        res_m = model.mediation_results.mediator_results[m]
        np.testing.assert_allclose(res_m.coefficients.ravel(), ols_m.results.coefficients.ravel(), rtol=1e-10)
        np.testing.assert_allclose(res_m.vcov, ols_m.vcov, rtol=1e-10)
    ols_y = ols(f"y ~ x + {' + '.join(mediators)}{fe_part}", data=df, vcov=vcov, engine=engine)
    np.testing.assert_allclose(model.results.coefficients.ravel(), ols_y.results.coefficients.ravel(), rtol=1e-10)
    np.testing.assert_allclose(model.results.vcov, ols_y.vcov, rtol=1e-10)

    # Effect SEs match stacked influence-function calculation
    eff = model.mediation_results.effects
    ie_se, tie_se, te_se = _stacked_influence_ses(df, mediators, vcov, fe_cols, model)
    np.testing.assert_allclose(np.ravel(eff.indirect_se), ie_se, rtol=1e-6)
    np.testing.assert_allclose(eff.total_indirect_se, [tie_se], rtol=1e-6)
    np.testing.assert_allclose(eff.total_se, [te_se], rtol=1e-6)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("fe_part", ["", " | f1"])
@pytest.mark.parametrize("vcov", ["HC1", {"CRV1": "g1"}])
def test_mediation_mean_1e8_exposure(engine, fe_part, vcov):
    from omnireg import ols

    df = _engine_core_panel()
    ref = ols(f"y ~ x + via(m1, m2){fe_part}", data=df, vcov=vcov, engine=engine)
    big = ols(f"y ~ x_1e8 + via(m1, m2){fe_part}", data=df, vcov=vcov, engine=engine)

    for attr in ("direct", "direct_se", "indirect", "indirect_se", "total_indirect", "total_indirect_se", "total", "total_se"):
        np.testing.assert_allclose(
            getattr(big.mediation_results.effects, attr),
            getattr(ref.mediation_results.effects, attr),
            rtol=1e-7,
        )


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_mediation_direct_class_expression_and_step_errors(engine):
    df = _engine_core_panel(n=200, seed=11)
    df["col"] = np.where(df["x"] > 0, 190, 100)
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y",
        exposures=["(col == 190)"], mediators=["m1", "m2"], engine=engine, seed=1,
    )
    med.conn.register("data", df)
    med.fit(vcov="HC1")
    assert med.mediation_results.outcome_result.coef_names == ["Intercept", "col_eq_190", "m1", "m2"]
    for method_name in ("prepare_data", "compress_data", "estimate", "fit_vcov"):
        with pytest.raises(NotImplementedError, match="Use fit\\(\\)"):
            getattr(med, method_name)()


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["HC2", "HC3"])
def test_mediation_multi_mediator_hc2_hc3(engine, vcov):
    from omnireg import ols

    df = _engine_core_panel(n=300, seed=19)
    m_np = ols("y ~ x + via(m1, m2, m3)", data=df, vcov=vcov, engine="memory")
    m_fit = ols("y ~ x + via(m1, m2, m3)", data=df, vcov=vcov, engine=engine)
    for attr in ("direct_se", "indirect_se", "total_indirect_se", "total_se"):
        np.testing.assert_allclose(
            getattr(m_fit.mediation_results.effects, attr),
            getattr(m_np.mediation_results.effects, attr),
            rtol=1e-10,
        )


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_mediation_case_insensitive_cluster_and_cell_cluster_col(engine):
    from omnireg import ols

    df = _engine_core_panel(n=300, seed=23)
    m_dup = ols("y ~ x + via(m1, m2)", data=df, vcov={"CRV1": "g1 + G1"}, engine=engine)
    m_one = ols("y ~ x + via(m1, m2)", data=df, vcov={"CRV1": "g1"}, engine=engine)
    for attr in ("direct_se", "indirect_se", "total_indirect_se", "total_se"):
        np.testing.assert_allclose(
            getattr(m_dup.mediation_results.effects, attr),
            getattr(m_one.mediation_results.effects, attr),
            rtol=1e-10,
        )

    med_cell = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1"], cluster_col="g1^g2", engine=engine, seed=1,
    )
    med_cell.conn.register("data", df)
    med_cell.fit(vcov="CRV1")
    df_cell = df.assign(g1_g2=df["g1"].astype(str) + "_" + df["g2"].astype(str))
    ref_cell = ols("y ~ x + via(m1)", data=df_cell, vcov={"CRV1": "g1_g2"}, engine=engine)
    np.testing.assert_allclose(
        med_cell.mediation_results.effects.total_se,
        ref_cell.mediation_results.effects.total_se,
        rtol=1e-10,
    )


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_mediation_control_dropped_only_in_outcome_eq(engine):
    df = _engine_core_panel(n=300, seed=29)
    df["c_med_only"] = df["m1"]  # collinear with m1 in outcome eq, non-collinear in mediator eq
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1", "m2"], controls=["c_med_only"], engine=engine, seed=1,
    )
    med.conn.register("data", df)
    with pytest.warns(UserWarning, match="c_med_only"):
        med.fit(vcov={"CRV1": "g1"})
    assert med.mediation_results.mediator_results["m1"].dropped_collinear == []
    assert med.mediation_results.outcome_result.dropped_collinear == ["c_med_only"]
    assert med.dropped_collinear == ["c_med_only"]


ENGINES = ["memory", "duckdb"]


def _corr_mediator_df(n=3000, seed=31):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    shared = rng.normal(size=n)  # common shock => mediator errors correlated
    m1 = 0.8 * x + shared + rng.normal(0, 0.5, n)
    m2 = -0.5 * x - 0.9 * shared + rng.normal(0, 0.5, n)
    y = 0.3 * x + 1.2 * m1 + 0.6 * m2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "g": rng.integers(0, 40, n)})


def _oracle_tie_se(df, vcov):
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
    if vcov == "iid":
        covA = bread[1, 1] * (E.T @ E) / (n - 1) * (n - 1) / (n - k)
        covb = bo * (eo @ eo) / (n - 1) * (n - 1) / (n - ko)
        return float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A))
    if isinstance(vcov, dict):
        g_ids = df[next(iter(vcov.values()))].to_numpy()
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
    power = {"HC2": 0.5, "HC3": 1.0}.get(vcov, 0.0)
    sa = (1.0 / np.maximum(1.0 - np.sum((X @ bread) * X, axis=1), 1e-10) ** power) if power else 1.0
    so = (1.0 / np.maximum(1.0 - np.sum((Xo @ bo) * Xo, axis=1), 1e-10) ** power) if power else 1.0
    Psi = E * (u * sa)[:, None]
    covA = Psi.T @ Psi * n / (n - k)
    Po = Xo * (eo * so)[:, None]
    covb = bo @ (Po.T @ Po) @ bo * n / (n - ko)
    return float(np.sqrt(B @ covA @ B + A @ covb[2:, 2:] @ A))


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", "HC2", "HC3", {"CRV1": "g"}])
def test_total_indirect_se_includes_cross_mediator_covariance(engine, vcov):
    from omnireg import DuckMediation

    df = _corr_mediator_df()
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1", "m2"], controls=[], fe_cols=[], fe_method=None,
        cluster_col="g" if isinstance(vcov, dict) else None, engine=engine, seed=1,
    )
    med.conn.register("data", df)
    med.fit(vcov=vcov)
    got = float(np.ravel(med.mediation_results.effects.total_indirect_se)[0])
    np.testing.assert_allclose(got, _oracle_tie_se(df, vcov), rtol=1e-6)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["iid", "HC1", "HC2", "HC3", {"CRV1": "g"}])
def test_single_mediator_total_indirect_se_matches_indirect_se(engine, vcov):
    """With one mediator, total indirect SE must equal the specific indirect SE."""
    from omnireg import DuckMediation

    df = _corr_mediator_df(n=1500)
    med = DuckMediation(
        db_name=":memory:", table_name="data", outcome="y", exposures=["x"],
        mediators=["m1"], controls=[], fe_cols=[], fe_method=None,
        cluster_col="g" if isinstance(vcov, dict) else None, engine=engine, seed=1,
    )
    med.conn.register("data", df)
    med.fit(vcov=vcov)
    eff = med.mediation_results.effects
    np.testing.assert_allclose(eff.total_indirect_se, np.ravel(eff.indirect_se), rtol=1e-12)


def _frame_clustered(n_g=40, m=12, seed=3):
    r = np.random.default_rng(seed)
    n = n_g * m
    g1 = np.repeat(np.arange(n_g), m)
    g2 = np.tile(np.arange(30), n)[:n]
    fe = r.integers(0, 6, n)
    c = (r.exponential(size=n_g) - 1)[g1] + 0.5 * r.normal(size=30)[g2]
    cx = r.normal(size=n_g)[g1]
    x = cx + 0.3 * r.normal(size=n)
    m1 = 0.5 * x + c + 0.2 * fe + r.normal(size=n)
    m2 = 0.3 * x - 0.5 * c + r.normal(size=n)
    y = 0.3 * x + 0.6 * m1 - 0.4 * m2 + c * cx + 0.1 * fe + r.normal(size=n)
    return pd.DataFrame(dict(y=y, x=x, m1=m1, m2=m2, g1=g1, g2=g2, fe=fe))


def _stacked_effects_se(df, mediators, clusters, fe, model):
    """SEs from one influence function per effect, stacked over both equations.

    Each equation's influence function is scaled by the square root of its
    small-sample factor, read off omnireg's own per-equation slope variances.
    """
    cols = ["y", "x", *mediators]
    data = df[cols].astype(float)
    if fe:
        data = data - data.groupby(df.fe).transform("mean")
    const = [] if fe else [np.ones(len(df))]

    def cluster_cov(psi):
        def meat(keys):
            S = pd.DataFrame(psi).groupby(keys).sum().to_numpy()
            return S.T @ S
        keys = [df[c] for c in clusters]
        if len(keys) == 1:
            return meat(keys)
        return meat(keys[:1]) + meat(keys[1:]) - meat(keys)

    def equation(dep, rhs, result):
        X = np.column_stack(const + [data[v] for v in rhs])
        beta = np.linalg.lstsq(X, data[dep], rcond=None)[0]
        psi = (X * (data[dep] - X @ beta).to_numpy()[:, None]) @ np.linalg.inv(X.T @ X)
        k0 = len(const)
        ssc = np.diag(result.vcov)[k0:] / np.diag(cluster_cov(psi))[k0:]
        np.testing.assert_allclose(ssc, ssc[0], rtol=1e-6)
        assert 0.9 < ssc[0] < 1.2
        return beta[k0:], psi[:, k0:] * np.sqrt(ssc[0])

    results = model.mediation_results
    a, psi_a = [], []
    for med in mediators:
        beta, psi = equation(med, ["x"], results.mediator_results[med])
        a.append(beta[0])
        psi_a.append(psi[:, 0])
    theta, psi_out = equation("y", ["x", *mediators], results.outcome_result)
    b = theta[1:]

    indirect = [b[k] * psi_a[k] + a[k] * psi_out[:, 1 + k] for k in range(len(mediators))]
    total_indirect = sum(indirect)
    total = total_indirect + psi_out[:, 0]
    se = np.sqrt(np.diag(cluster_cov(np.column_stack([*indirect, total_indirect, total]))))
    return se[:-2], se[-2], se[-1]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fe", [False, True])
@pytest.mark.parametrize("clusters", [["g1"], ["g1", "g2"]])
@pytest.mark.parametrize("mediators", [["m1"], ["m1", "m2"]])
def test_clustered_mediation_se_matches_stacked_influence(mediators, clusters, fe, engine):
    df = _frame_clustered()
    formula = f"y ~ x + via({', '.join(mediators)})" + (" | fe" if fe else "")
    model = ols(formula, df, vcov={"CRV1": " + ".join(clusters)}, engine=engine)
    eff = model.mediation_results.effects
    indirect, total_indirect, total = _stacked_effects_se(df, mediators, clusters, fe, model)
    np.testing.assert_allclose(np.ravel(eff.indirect_se), indirect, rtol=1e-6)
    np.testing.assert_allclose(eff.total_indirect_se, [total_indirect], rtol=1e-6)
    np.testing.assert_allclose(eff.total_se, [total], rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov", ["iid", "HC1"])
def test_unclustered_mediation_se_has_no_cross_equation_term(vcov, engine):
    df = _frame_clustered()
    model = ols("y ~ x + via(m1)", df, vcov=vcov, engine=engine)
    res, eff = model.mediation_results, model.mediation_results.effects
    med, out = res.mediator_results["m1"], res.outcome_result
    a, b = med.coefficients.flat[1], out.coefficients.flat[2]
    expected = np.sqrt(b**2 * med.vcov[1, 1] + a**2 * out.vcov[2, 2])
    np.testing.assert_allclose(np.ravel(eff.indirect_se), [expected], rtol=1e-10)


def test_mediation_effects_tidy_uses_exact_norm_ppf_and_sf():
    eff = MediationEffects(
        exposure_names=["x"],
        mediator_names=["m1"],
        direct=np.array([10.0]),
        direct_se=np.array([1.0]),
        indirect=np.array([[2.0]]),
        indirect_se=np.array([[1.0]]),
        total_indirect=np.array([2.0]),
        total_indirect_se=np.array([1.0]),
        total=np.array([12.0]),
        total_se=np.array([1.0]),
    )
    tidy = eff.to_tidy_df()
    row_direct = tidy[tidy["effect_type"] == "direct"].iloc[0]

    crit = float(stats.norm.ppf(0.975))
    assert row_direct["ci_lower"] == pytest.approx(10.0 - crit, rel=0, abs=1e-12)
    assert row_direct["ci_upper"] == pytest.approx(10.0 + crit, rel=0, abs=1e-12)
    assert abs(row_direct["ci_upper"] - (10.0 + 1.96)) > 1e-5

    # At |z| = 10, 1 - norm.cdf(10) underflows to 0.0, whereas norm.sf(10) stays finite > 0.
    assert np.isfinite(row_direct["p_value"]) and row_direct["p_value"] > 0.0
    assert row_direct["p_value"] == pytest.approx(float(2 * stats.norm.sf(10.0)), rel=1e-12)


class _NoFetchdfCursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def fetchdf(self, *args, **kwargs):
        raise AssertionError(".fetchdf() must not be called in DuckDB mediation")

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class _NoFetchdfConn:
    def __init__(self, conn):
        self._conn = conn

    def execute(self, *args, **kwargs):
        return _NoFetchdfCursor(self._conn.execute(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._conn, name)


@pytest.mark.parametrize(
    "cluster_spec", [{"CRV1": "c1"}, {"CRV1": "c1 + c2"}, {"CRV1": "c1 + C1"}],
)
def test_mediation_cross_meat_sql_matches_numpy_without_fetchdf(cluster_spec):
    rng = np.random.default_rng(413)
    n = 400
    c1 = rng.integers(0, 10, size=n)
    c2 = rng.integers(0, 10, size=n)
    x = rng.normal(size=n)
    u1 = rng.normal(0.0, 0.5, size=10)[c1]
    u2 = rng.normal(0.0, 0.5, size=10)[c2]
    e1 = u1 + u2 + rng.normal(0.0, 0.3, size=n)
    e2 = 0.5 * u1 - 0.5 * u2 + rng.normal(0.0, 0.3, size=n) + 0.5 * e1
    m1 = 0.8 * x + e1
    m2 = -0.4 * x + e2
    y = 0.5 + 0.3 * x + 1.2 * m1 + 0.9 * m2 + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "m1": m1, "m2": m2, "c1": c1, "c2": c2})

    parsed = FormulaParser().parse("y ~ x + via(m1, m2)")
    vcov_spec = VcovSpec.build(cluster_spec)

    def _fit_med(fitter_name: str, guard_fetchdf: bool = False) -> DuckMediation:
        med = DuckMediation(
            db_name=":memory:",
            table_name="data",
            outcome="y",
            exposures=["x"],
            mediators=["m1", "m2"],
            vcov_spec=vcov_spec,
            engine=fitter_name,
            formula=parsed,
            seed=42,
        )
        med.conn.register("data", df)
        if guard_fetchdf:
            med.conn = _NoFetchdfConn(med.conn)
        med.fit(vcov="CRV1")
        return med

    med_np = _fit_med("memory")
    med_db = _fit_med("duckdb", guard_fetchdf=True)

    eff_np = med_np.mediation_results.effects
    eff_db = med_db.mediation_results.effects
    np.testing.assert_allclose(eff_db.total_indirect_se, eff_np.total_indirect_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.total_se, eff_np.total_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.indirect_se, eff_np.indirect_se, rtol=1e-10)
    np.testing.assert_allclose(eff_db.direct_se, eff_np.direct_se, rtol=1e-10)


def test_mediation_se_none_transforms_booleans_and_nested_fe():
    """Mediation supports vcov='none', transforms, bools, and nested FE DOF."""
    rng = np.random.default_rng(23)
    n_units, n_t = 40, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    year = np.tile(np.arange(n_t), n_units)
    x_pos = rng.uniform(0.5, 5.0, size=n)
    flag = rng.integers(0, 2, size=n).astype(bool)
    u_fe = rng.standard_normal(n_units)[unit]
    t_fe = rng.standard_normal(n_t)[year]
    m = 0.8 * np.log(x_pos) + u_fe + t_fe + rng.normal(0.0, 0.2, size=n)
    y = 0.4 * np.log(x_pos) + 1.5 * m + u_fe + t_fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x_pos, "m": m, "flag": flag, "unit": unit, "year": year})

    # vcov="none" must not crash and must populate point-estimate mediation_results
    m_none = ols("y ~ x + via(m)", data=df, vcov="none")
    assert m_none.mediation_results is not None
    assert m_none.mediation_results.effects is not None
    assert m_none.mediation_results.effects.direct_se is None

    # Transforms like log(x) must be applied rather than silently using raw x
    m_log = ols("y ~ log(x) + via(m) | unit + year", data=df, vcov="HC1")
    eff = m_log.mediation_results.effects
    assert eff.exposure_names == ["log(x)"]
    assert abs(eff.direct[0] - 0.4) < 0.15
    assert abs(eff.indirect[0, 0] - 1.2) < 0.2

    # Boolean exposure must work without SQL errors
    m_bool = ols("y ~ flag + via(m)", data=df, vcov="HC1")
    assert m_bool.mediation_results is not None

    # Clustered SE with FE nested in cluster must match DuckFE outcome equation SE
    m_crv = ols("y ~ x + via(m) | unit + year", data=df, vcov={"CRV1": "unit"})
    m_fe = ols("y ~ x + m | unit + year", data=df, vcov={"CRV1": "unit"})
    med_out_se = m_crv.mediation_results.outcome_result.se().to_numpy()
    np.testing.assert_allclose(med_out_se, m_fe.se().to_numpy(), rtol=1e-6)


def test_mediation_cluster_on_covariate_forwards_fe_args_and_unified_api():
    """Mediation clusters on covariate, forwards max_iterations/tolerance, unified API."""
    rng = np.random.default_rng(131)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    c = np.repeat(np.arange(10), 30).astype(float)
    x = rng.standard_normal(n)
    m1 = 0.7 * x + 0.2 * c + rng.normal(0, 0.3, n)
    m2 = -0.4 * x + 0.1 * c + rng.normal(0, 0.3, n)
    y = 1.0 + 0.5 * x + 1.2 * m1 - 0.8 * m2 + 0.3 * c + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "x": x, "c": c, "m1": m1, "m2": m2, "fe": fe})

    for formula in ("y ~ x + c + via(m1, m2)", "y ~ x + c + via(m1, m2) | fe"):
        med = ols(
            formula, data=df, vcov={"CRV1": "c"},
            demean_kwargs=dict(max_iterations=250, tolerance=1e-7),
        )
        assert med.max_iterations == 250
        assert med.tolerance == 1e-7
        assert isinstance(med.summary(), str)
        d = med.as_dict()
        assert "equations" in d and "effects" in d
        assert isinstance(med.tidy(), pd.DataFrame)
        fe_part = " | fe" if " | fe" in formula else ""
        for mname in ("m1", "m2"):
            ols_m = ols(f"{mname} ~ x + c{fe_part}", data=df, vcov={"CRV1": "c"})
            m_res = med.mediation_results.mediator_results[mname]
            np.testing.assert_allclose(m_res.coefficients.ravel(), ols_m.results.coefficients.ravel(), rtol=1e-10)
            np.testing.assert_allclose(m_res.vcov, ols_m.vcov, rtol=1e-10)
