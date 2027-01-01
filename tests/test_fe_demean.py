"""
DuckFE (iterative-demean) coefficient accuracy and VCOV tests.

Coverage
--------
Coef / SE accuracy (vs pyfixest.feols oracle):
  - 2 balance × 2 IV × 2 vcov deep FE tests        → 8 tests
  - 2 FE depths × 1 method shallow smoke tests      → 2 tests
  - 2 merged-FE specs                               → 2 tests

VCOV / inference infrastructure:
  - TestDuckFEVcovParams   — get_vcov_fe_params() one-way, two-way, nested
  - TestEndToEndSEParity   — SE == pyfixest for HC1 / iid / CRV1 (two-way FE)
  - TestCompressionCorrectness — nobs == len(data), compression stability
"""

import logging
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from omnireg import DuckMediation, _core, ols
from tests.helpers import (
    assert_coef_se_close,
    assert_coef_near_true,
    omnireg_coef_se,
    omnireg_vcov,
    make_fe_regression_panel,
    make_unbalanced_panel,
    pyfixest_coef_se,
    pyfixest_vcov,
)


# ── constants ─────────────────────────────────────────────────────────────────

_FE_METHOD = "demean"
_UNBALANCED_DROP_FRAC = 0.25
_UNBALANCED_SEED = 99


# ── data generation ───────────────────────────────────────────────────────────

def _make_balanced_panel() -> pd.DataFrame:
    return make_fe_regression_panel(n_pixels=1000, n_years=10)


def _make_unbalanced_panel(balanced: pd.DataFrame) -> pd.DataFrame:
    return make_unbalanced_panel(
        balanced,
        fe_dims=["pixel_id", "year", "country", "soil_type"],
        drop_frac=_UNBALANCED_DROP_FRAC,
        seed=_UNBALANCED_SEED,
    )


# ── fixtures (module scope for heavy data, class scope for panel_data) ────────

@pytest.fixture(scope="module")
def balanced_df():
    return _make_balanced_panel()


@pytest.fixture(scope="module")
def unbalanced_df(balanced_df):
    return _make_unbalanced_panel(balanced_df)


@pytest.fixture(scope="module")
def balanced_path(balanced_df, tmp_path_factory):
    path = tmp_path_factory.mktemp("fe_demean") / "balanced.parquet"
    balanced_df.to_parquet(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def unbalanced_path(unbalanced_df, tmp_path_factory):
    path = tmp_path_factory.mktemp("fe_demean") / "unbalanced.parquet"
    unbalanced_df.to_parquet(path, index=False)
    return str(path)


@pytest.fixture(scope="class")
def panel_data():
    rng = np.random.default_rng(42)
    n_units, n_periods = 40, 15
    n = n_units * n_periods
    unit = np.repeat(np.arange(n_units), n_periods)
    year = np.tile(np.arange(n_periods), n_units)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    unit_fe = np.repeat(rng.standard_normal(n_units), n_periods)
    year_fe = np.tile(rng.standard_normal(n_periods), n_units)
    y = 1.5*x1 + 0.8*x2 + unit_fe + year_fe + rng.standard_normal(n)*0.5
    return pd.DataFrame({'y': y, 'x1': x1, 'x2': x2,
                         'unit': unit, 'year': year})


# ── shared helpers ────────────────────────────────────────────────────────────

def _fe_cols(depth: int):
    return {1: ["year"], 2: ["country", "year"], 3: ["country", "year", "soil_type"]}[depth]


def _ols(formula, path, vcov, engine="memory", fe_method=_FE_METHOD):
    return ols(formula=formula, data=path, seed=42, compression=5,
                   vcov=vcov, engine=engine, fe_method=fe_method)


def check_fe(df, path, *, engine, has_iv, fe_depth, vcov, panel_balance):
    pf = pytest.importorskip("pyfixest")
    fe_part = " + ".join(_fe_cols(fe_depth))
    f_pf = (f"modis_median ~ exog_control + [ntl_harm ~ rainfall] | {fe_part}"
            if has_iv else f"modis_median ~ ntl_harm + exog_control | {fe_part}")
    fit_pf = pf.feols(f_pf, df, vcov=pyfixest_vcov(vcov))

    if has_iv:
        f_dr = f"modis_median ~ exog_control | {fe_part} | (ntl_harm ~ rainfall)"
    else:
        f_dr = f"modis_median ~ ntl_harm + exog_control | {fe_part}"

    m = _ols(f_dr, path, omnireg_vcov(vcov), engine)
    pf_coef, pf_se = pyfixest_coef_se(fit_pf, "ntl_harm", has_iv)
    dr_coef, dr_se = omnireg_coef_se(m)

    coef_rtol = 5e-3 if has_iv else 1e-3
    se_rtol   = 1e-2 if has_iv else 5e-3
    if panel_balance == "unbalanced":
        coef_rtol *= 1.5
        se_rtol   *= 1.5

    assert_coef_se_close(
        dr_coef,
        pf_coef,
        dr_se,
        pf_se,
        coef_rtol=coef_rtol,
        se_rtol=se_rtol,
        label=f"fe_depth={fe_depth} iv={has_iv} engine={engine} "
        f"fe_method={_FE_METHOD} vcov={vcov} balance={panel_balance}",
    )


def check_merged_fe(df, path, *, engine, dr_fe_part, pf_fe_part, vcov="HC1"):
    pf = pytest.importorskip("pyfixest")
    f_pf   = f"modis_median ~ ntl_harm + exog_control | {pf_fe_part}"
    fit_pf = pf.feols(f_pf, df, vcov=pyfixest_vcov(vcov))

    f_dr = f"modis_median ~ ntl_harm + exog_control | {dr_fe_part}"
    m = _ols(f_dr, path, omnireg_vcov(vcov), engine)
    pf_coef = float(fit_pf.coef().loc["ntl_harm"])
    pf_se   = float(fit_pf.se().loc["ntl_harm"])
    dr_coef, dr_se = omnireg_coef_se(m)

    assert_coef_se_close(
        dr_coef,
        pf_coef,
        dr_se,
        pf_se,
        coef_rtol=1e-3,
        se_rtol=1e-2,
        label=f"merged fe={dr_fe_part!r} fe_method={_FE_METHOD}",
    )


def _fetch_transformed_df(transformer, variables):
    select_parts = [transformer.qident(fe_col) for fe_col in transformer.fe_cols]
    select_parts.append(transformer.transform_query(variables))
    query = (
        f"SELECT {', '.join(select_parts)} "
        f"FROM {transformer.qident(transformer._RESULT_TABLE)}"
    )
    return transformer.conn.execute(query).fetchdf()


def _result_columns(transformer):
    return list(
        transformer.conn.execute(
            f"SELECT column_name FROM (DESCRIBE {transformer.qident(transformer._RESULT_TABLE)})"
        ).fetchdf()["column_name"]
    )


def _max_abs_group_mean(df, fe_cols, variables):
    maxima = {}
    for fe_col in fe_cols:
        grouped = df.groupby(fe_col, dropna=False)[variables].mean().abs()
        maxima[fe_col] = grouped.max().max() if not grouped.empty else 0.0
    return maxima


# ============================================================================
# Coef / SE accuracy tests
# ============================================================================

# 16 deep-FE tests: 2 fitters × 2 balance × 2 IV × 2 vcov (demean only)
@pytest.mark.parametrize("panel_balance", ["balanced", "unbalanced"])
@pytest.mark.parametrize("has_iv", [False, True])
@pytest.mark.parametrize("vcov", ["HC1", "CRV1"])
@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_fe_deep(
    balanced_df, balanced_path, unbalanced_df, unbalanced_path,
    engine, has_iv, vcov, panel_balance,
):
    """3-way FE demean: stresses MAP convergence, panel balance, and both fitters."""
    df   = balanced_df   if panel_balance == "balanced" else unbalanced_df
    path = balanced_path if panel_balance == "balanced" else unbalanced_path
    check_fe(df, path, engine=engine, has_iv=has_iv, fe_depth=3,
             vcov=vcov, panel_balance=panel_balance)


# 2 shallow smoke tests: depth 1 & 2 (demean only)
@pytest.mark.parametrize("fe_depth", [1, 2])
def test_fe_shallow_smoke(balanced_df, balanced_path, fe_depth):
    """Shallow FE smoke: ensures depth-1/2 demean paths aren't broken."""
    check_fe(balanced_df, balanced_path, engine="memory", has_iv=False,
             fe_depth=fe_depth, vcov="HC1", panel_balance="balanced")


# 2 merged-FE tests (demean only)
@pytest.mark.parametrize(
    "dr_fe_part, pf_fe_part",
    [
        ("country^year",            "country:year"),
        ("pixel_id + country^year", "pixel_id + country:year"),
    ],
    ids=["pure_interaction", "additive_plus_interaction"],
)
def test_merged_fe(balanced_df, balanced_path, dr_fe_part, pf_fe_part):
    """Merged FE (demean): pure interaction vs. additive TWFE."""
    check_merged_fe(balanced_df, balanced_path, engine="memory",
                    dr_fe_part=dr_fe_part, pf_fe_part=pf_fe_part)


def test_nested_formula_matches_plain_absorption(balanced_df, balanced_path):
    """Formula-level nesting should preserve estimates relative to plain FE absorption."""
    nested = ols(
        "modis_median ~ ntl_harm + exog_control | pixel_id %in% country + country^year",
        data=balanced_path,
        vcov="HC1",
        fe_method="demean",
        engine="memory",
    )
    plain = ols(
        "modis_median ~ ntl_harm + exog_control | pixel_id + country^year",
        data=balanced_path,
        vcov="HC1",
        fe_method="demean",
        engine="memory",
    )

    nested_summary = nested.tidy().set_index("variable").sort_index()
    plain_summary = plain.tidy().set_index("variable").sort_index()

    np.testing.assert_allclose(
        nested.point_estimate,
        plain.point_estimate,
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        nested_summary["std_error"].values,
        plain_summary["std_error"].values,
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("has_iv", [False, True])
def test_crv1_cluster_not_a_fe_col_with_nested_formula(balanced_path, has_iv, engine):
    """CRV1 on a column that is neither an FE nor a nesting/merged-FE component
    must survive on every engine (regression test: the
    NumPy demeaning used to silently drop the cluster column, causing a
    downstream DuckDB binder error on the internal ``__cluster__`` alias).
    """
    fe_part = "pixel_id %in% country + country^year"
    formula = (
        f"modis_median ~ exog_control | {fe_part} | (ntl_harm ~ rainfall)"
        if has_iv
        else f"modis_median ~ ntl_harm + exog_control | {fe_part}"
    )
    m = ols(
        formula,
        data=balanced_path,
        vcov={"CRV1": "soil_type"},
        fe_method="demean",
        engine=engine,
    )
    se = m.tidy()["std_error"].to_numpy()
    assert np.all(np.isfinite(se))
    assert np.all(se > 0)


def test_fe_demean_raises_clear_error_when_singleton_pruning_removes_all_rows():
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x1": [0.1, 0.2, 0.3],
            "unit": [1, 2, 3],
            "year": [2000, 2001, 2002],
        }
    )

    with pytest.raises(
        ValueError,
        match="No observations remain for estimation after filtering/compression",
    ):
        ols(
            "y ~ x1 | unit + year",
            data=df,
            engine="duckdb",
            fe_method="demean",
            vcov="HC1",
        )


# ============================================================================
# TestDuckFEVcovParams — get_vcov_fe_params() shape for demean models
# ============================================================================

class TestDuckFEVcovParams:
    """Verify get_vcov_fe_params() returns correct values for demean FE structures."""

    def test_oneway_fe_params(self, panel_data):
        model = ols("y ~ x1 + x2 | unit", data=panel_data,
                        vcov="HC1", fe_method="demean", engine="duckdb")
        kfe, nfe, kfenested, nfefullynested = model.get_vcov_fe_params()
        assert nfe == 1
        assert kfe == panel_data['unit'].nunique()  # 40 levels, no subtraction
        assert kfenested == 0
        assert nfefullynested == 0

    def test_twoway_fe_params_crossed(self, panel_data):
        model = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                        vcov="HC1", fe_method="demean", engine="duckdb")
        kfe, nfe, kfenested, nfefullynested = model.get_vcov_fe_params()
        n_units = panel_data['unit'].nunique()   # 40
        n_years = panel_data['year'].nunique()   # 15
        assert nfe == 2
        assert kfe == n_units + n_years
        assert kfenested == 0
        assert nfefullynested == 0

    def test_twoway_fe_params_nested(self):
        """Sub-unit nested within unit: coarser unit FE is redundant."""
        rng = np.random.default_rng(7)
        n_units = 10
        subs_per_unit = 4
        obs_per_sub = 20
        n = n_units * subs_per_unit * obs_per_sub
        unit    = np.repeat(np.arange(n_units), subs_per_unit * obs_per_sub)
        subunit = np.repeat(np.arange(n_units * subs_per_unit), obs_per_sub)
        x1 = rng.standard_normal(n)
        y  = (x1
              + np.repeat(rng.standard_normal(n_units), subs_per_unit * obs_per_sub)
              + np.repeat(rng.standard_normal(n_units * subs_per_unit), obs_per_sub)
              + rng.standard_normal(n) * 0.3)
        df = pd.DataFrame({'y': y, 'x1': x1, 'unit': unit, 'subunit': subunit})

        model = ols("y ~ x1 | unit + subunit", data=df,
                        vcov="HC1", fe_method="demean", engine="duckdb")
        kfe, nfe, kfenested, nfefullynested = model.get_vcov_fe_params()

        assert nfe == 2
        assert kfenested == n_units                    # 10 redundant coarser unit levels
        assert nfefullynested == 1                     # unit fully spanned by subunit
        assert model.vcov_meta["dfk"] == 1 + n_units * subs_per_unit


# ============================================================================
# TestEndToEndSEParity — SE == pyfixest for demean, two-way FE
# ============================================================================

class TestEndToEndSEParity:
    """Numerical SE parity: omnireg (demean) vs pyfixest.feols, two-way FE."""

    @pytest.fixture(autouse=True)
    def _pyfixest(self):
        self._pf = pytest.importorskip("pyfixest")

    def test_coefs_match_pyfixest(self, panel_data):
        pf_fit = self._pf.feols("y ~ x1 + x2 | unit + year",
                                data=panel_data, vcov="HC1")
        pf_coef = np.asarray(pf_fit.coef())
        dr_fit = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                         vcov="HC1", fe_method="demean", engine="duckdb")
        dr_coef = dr_fit.point_estimate
        np.testing.assert_allclose(dr_coef, pf_coef, rtol=1e-4,
            err_msg="Coefficients diverge before SE comparison is meaningful")
        summary = dr_fit.tidy().set_index("variable")
        assert_coef_near_true(
            float(summary.loc["x1", "estimate"]),
            1.5,
            rtol=0.05,
            label="demean x1 vs DGP",
        )
        assert_coef_near_true(
            float(summary.loc["x2", "estimate"]),
            0.8,
            rtol=0.08,
            label="demean x2 vs DGP",
        )

    @pytest.mark.parametrize("pf_vcov,dr_vcov", [
        ("HC1",            "HC1"),
        ("iid",            "iid"),
        # CRV1 with auto SSC: both pyfixest and omnireg use
        # kfixef='nonnested', which subtracts FE levels nested in the cluster
        # (unit FE is nested in the unit cluster → dfk is reduced accordingly).
        ({"CRV1": "unit"}, {"CRV1": "unit"}),
    ])
    def test_se_parity(self, panel_data, pf_vcov, dr_vcov):
        pf_fit = self._pf.feols("y ~ x1 + x2 | unit + year",
                                data=panel_data, vcov=pf_vcov)
        pf_se = np.asarray(pf_fit.se())

        dr_fit = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                         vcov=dr_vcov, fe_method="demean", engine="duckdb")
        dr_se = np.sqrt(np.diag(dr_fit.vcov))

        np.testing.assert_allclose(
            dr_se, pf_se, rtol=1e-3,
            err_msg=f"SE mismatch (demean) for vcov={pf_vcov}: "
                    f"omnireg={dr_se} pyfixest={pf_se}",
        )


# ============================================================================
# TestCompressionCorrectness — nobs and compression (demean)
# ============================================================================

class TestCompressionCorrectness:
    """Verify that strata compression doesn't corrupt N or SE (demean)."""


    def test_compression_se_stability(self, panel_data):
        dr_exact = ols(
            "y ~ x1 + x2 | unit + year", data=panel_data,
            vcov="HC1", fe_method="demean", engine="duckdb",
            compression=None,
        )
        dr_rounded = ols(
            "y ~ x1 + x2 | unit + year", data=panel_data,
            vcov="HC1", fe_method="demean", engine="duckdb",
            compression=5,
        )
        se_exact   = np.sqrt(np.diag(dr_exact.vcov))
        se_rounded = np.sqrt(np.diag(dr_rounded.vcov))

        np.testing.assert_allclose(
            se_rounded, se_exact, rtol=0.01,
            err_msg=(
                "compression=5 caused >1% SE deviation (demean). "
                "Check that rounding affects strata formation only, "
                "not the residual or score computation."
            )
        )

    def test_df_compressed_structure(self, panel_data):
        """After fitting, df_compressed must contain the standard aggregation columns."""
        m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="iid", fe_method="demean", engine="memory",
                    retain_compressed=True)
        for col in ("count", "sum_y", "sum_y_sq"):
            assert col in m.df_compressed.columns, f"Missing column: {col!r}"
        assert m.df_compressed["count"].sum() == len(panel_data)


class TestDuckDBMemoryBehavior:
    """Regression tests for the out-of-core FE path."""

    def test_fe_duckdb_does_not_eagerly_populate_df_compressed(self, panel_data):
        m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="HC1", fe_method="demean", engine="duckdb")
        assert m.point_estimate is not None
        assert m.vcov is not None
        assert m._data_fetched is False
        assert m._df_compressed is None

    def test_fe_duckdb_fit_and_vcov_avoid_fetch_path(self, panel_data):
        with patch.object(
            _core, "fit_arrays",
            side_effect=AssertionError("DuckDB FE path should not fit in memory"),
        ):
            m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                        vcov="HC1", fe_method="demean", engine="duckdb")
        assert m.point_estimate is not None
        assert m.vcov is not None
        assert m._data_fetched is False

    def test_large_fetch_guard_skips_automatic_materialization(self, panel_data):
        from omnireg.estimators import DuckFE
        from omnireg.utils.formula_parser import FormulaParser

        m = DuckFE(
            db_name=":memory:", table_name="panel_tbl", seed=42,
            formula=FormulaParser().parse("y ~ x1 + x2 | unit + year"),
            engine="duckdb", keep_connection_open=True,
        )
        m.conn.register("panel_tbl", panel_data)
        try:
            m.fit(vcov="HC1")
            assert m._data_fetched is False
            assert m._df_compressed is None
            assert len(m.df_compressed) > 0
        finally:
            m.close()

    def test_df_compressed_property_fetches_on_demand(self, panel_data):
        m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="iid", fe_method="demean", engine="duckdb",
                    retain_compressed=True)
        df = m.df_compressed
        assert df is not None
        for col in ("count", "sum_y", "sum_y_sq"):
            assert col in df.columns, f"Missing column: {col!r}"
        assert df["count"].sum() == len(panel_data)

    def test_low_compression_warns_when_compression_unset(self, panel_data, caplog):
        with caplog.at_level(logging.WARNING):
            ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="none", fe_method="demean", engine="duckdb",
                    compression=None)
        assert any("consider setting compression" in r.message for r in caplog.records)

    def test_fe_tuning_knobs_reach_transformer(self, panel_data):
        m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="none", fe_method="demean", engine="duckdb",
                    demean_kwargs=dict(
                        max_iterations=123,
                        tolerance=1e-5,
                        singleton_pruning="one_pass",
                        fe_order="ascending_groups",
                        drop_constant_variables=True,
                    ))
        info = m.as_dict()["estimation_info"]
        assert info["max_iterations"] == 123
        assert info["tolerance"] == pytest.approx(1e-5)
        assert info["singleton_pruning"] == "one_pass"
        assert info["fe_order"] == "ascending_groups"
        assert info["drop_constant_variables"] is True

    def test_compression_minus_one_disables_grouping(self, panel_data):
        m = ols("y ~ x1 + x2 | unit + year", data=panel_data,
                    vcov="none", fe_method="demean", engine="duckdb",
                    compression=-1, retain_compressed=True)
        df = m.df_compressed
        assert m.n_compressed_rows == len(panel_data)
        assert len(df) == len(panel_data)
        assert np.all(df["count"].values == 1)


# ============================================================================
# TestDemeanConvergence — IterativeDemeanTransformer edge cases
# ============================================================================


class TestSingletonRemovalDemean:
    """Verify singleton group removal for DuckFE (demean method)."""

    @pytest.fixture(scope="class")
    @classmethod
    def singleton_path(cls, tmp_path_factory):
        """Balanced panel (6 units × 5 years) plus one singleton unit (99)."""
        rng = np.random.default_rng(13)
        rows = [
            {"unit": u, "year": t,
             "x": float(rng.standard_normal()),
             "y": float(rng.standard_normal())}
            for u in range(6) for t in range(5)
        ]
        rows.append({"unit": 99, "year": 0,
                     "x": float(rng.standard_normal()),
                     "y": float(rng.standard_normal())})
        df = pd.DataFrame(rows)
        path = str(tmp_path_factory.mktemp("demean_singleton") / "data.parquet")
        df.to_parquet(path)
        return path, len(df)  # 31 rows

    def test_removes_singleton_by_default(self, singleton_path):
        path, total = singleton_path
        m = ols("y ~ x | unit", data=path, fe_method="demean",
                    engine="memory", vcov="none")
        assert m.n_obs == total - 1

    def test_keeps_singletons_when_disabled(self, singleton_path):
        path, total = singleton_path
        m = ols("y ~ x | unit", data=path, fe_method="demean",
                    engine="memory", vcov="none", remove_singletons=False)
        assert m.n_obs == total

    def test_nrows_dropped_attribute_is_one(self, singleton_path):
        path, _ = singleton_path
        m = ols("y ~ x | unit", data=path, fe_method="demean",
                    engine="memory", vcov="none")
        assert m.n_rows_dropped_singletons == 1


    def test_estimation_succeeds_after_removal(self, singleton_path):
        path, _ = singleton_path
        m = ols("y ~ x | unit", data=path, fe_method="demean",
                    engine="memory", vcov="HC1")
        assert m.point_estimate is not None
        assert m.vcov is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestObservationCount:
    def test_nobs_is_observation_count_not_strata(self, panel_data):
        model = ols(
            "y ~ x1 + x2 | unit + year", data=panel_data,
            vcov="iid", fe_method="demean", engine="duckdb",
        )
        assert model.nobs == len(panel_data), (
            f"model.nobs={model.nobs} but len(panel_data)={len(panel_data)}; "
            "the compressed row count is used instead of nobs"
        )
        assert model.vcov_meta.get('N', model.nobs) == len(panel_data)


@pytest.mark.parametrize("order", ["firm + industry", "industry + firm"])
def test_fe_nesting_detected_in_either_fe_order(order):
    rng = np.random.default_rng(9)
    firm = np.repeat(np.arange(100), 8)
    industry = (firm % 10)[:]  # each firm maps to one industry; industry is coarser
    year = np.tile(np.arange(8), 100)
    x = rng.normal(size=firm.size)
    y = x + rng.normal(size=firm.size)
    df = pd.DataFrame({"y": y, "x": x, "firm": firm, "industry": industry, "year": year})
    m = ols(f"y ~ x | {order} + year", data=df, vcov="HC1", engine="duckdb")
    k_fe, n_fe, k_nested, n_nested = m.get_vcov_fe_params()
    assert (k_nested, n_nested) == (10, 1)  # industry (10 levels) is spanned by firm
    assert k_fe == 100 + 10 + 8 and n_fe == 3


def test_fe_nesting_reused_across_backends_and_estimators():
    rng = np.random.default_rng(55)
    n_firms, n_years = 60, 6
    firm = np.repeat(np.arange(n_firms), n_years)
    industry = firm // 10  # firm nested in industry
    year = np.tile(np.arange(n_years), n_firms)
    cluster = firm // 15   # firm & industry also nested in cluster
    x = rng.standard_normal(len(firm))
    z = rng.standard_normal(len(firm))
    endog = 0.8 * z + 0.2 * x + rng.standard_normal(len(firm)) * 0.4
    med = 0.6 * x + rng.standard_normal(len(firm)) * 0.4
    y = 1.2 * x + 1.5 * endog + 0.5 * med + 0.1 * firm + 0.2 * year + rng.standard_normal(len(firm))
    df = pd.DataFrame({
        "firm": firm, "industry": industry, "year": year, "cluster": cluster,
        "x": x, "z": z, "endog": endog, "med": med, "y": y,
    })

    # End-to-end DuckFE (both FE orders, both demean backends, clustered and non-clustered)
    for fe_formula in ("firm + industry + year", "year + industry + firm"):
        for se in ("HC1", {"CRV1": "cluster"}):
            m_duck = ols(f"y ~ x | {fe_formula}", data=df, vcov=se, engine="duckdb")
            m_np = ols(f"y ~ x | {fe_formula}", data=df, vcov=se, engine="memory")
            assert m_np.get_vcov_fe_params() == m_duck.get_vcov_fe_params()
            np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # Duck2SLS and DuckMediation count nesting as OLS does
    iv_m = ols("y ~ x | firm + industry + year | (endog ~ z)", data=df, vcov="HC1", engine="memory")
    med_m = DuckMediation(
        db_name=":memory:",
        table_name="med_tbl",
        outcome="y",
        exposures=["x"],
        mediators=["med"],
        fe_cols=["firm", "industry", "year"],
        engine="memory",
        seed=42,
    )
    med_m.conn.register("med_tbl", df)
    med_m.fit(vcov="HC1")
    assert iv_m.point_estimate is not None and med_m.point_estimate is not None
    ols_m = ols("y ~ x | firm + industry + year", data=df, vcov="HC1", engine="memory")
    assert iv_m.get_vcov_fe_params()[1:] == ols_m.get_vcov_fe_params()[1:]
    assert med_m.get_vcov_fe_params()[1:] == ols_m.get_vcov_fe_params()[1:]


def test_bijective_and_3fe_chain():
    rng = np.random.default_rng(61)
    n = 120
    firm = np.repeat(np.arange(30), 4)
    firm_bij = firm + 100
    state = firm // 5
    country = state // 2
    df = pd.DataFrame({
        "firm": firm, "firm_bij": firm_bij, "state": state, "country": country,
        "x": rng.standard_normal(n),
        "y": rng.standard_normal(n) + 0.2 * firm,
    })
    for backend in ("duckdb", "memory"):
        m_bij = ols("y ~ x | firm + firm_bij", data=df, vcov="HC1", engine=backend)
        assert m_bij.get_vcov_fe_params() == (60, 2, 30, 1)

        m_chain = ols("y ~ x | country + state + firm", data=df, vcov="HC1", engine=backend)
        assert m_chain.get_vcov_fe_params() == (39, 3, 9, 2)


def test_nested_fe_dof_subtracts_coarser_parent_and_handles_one_to_one():
    """Nested FE DOF equals finer FE levels, not coarser parent."""
    rng = np.random.default_rng(101)
    n_states, firms_per_state, obs_per_firm = 5, 10, 4
    n = n_states * firms_per_state * obs_per_firm
    state = np.repeat(np.arange(n_states), firms_per_state * obs_per_firm)
    firm = np.repeat(np.arange(n_states * firms_per_state), obs_per_firm)
    x = rng.standard_normal(n)
    y = 2.0 * x + rng.standard_normal(n_states * firms_per_state)[firm] + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"y": y, "x": x, "state": state, "firm": firm, "firm_copy": firm})

    m_nested = ols("y ~ x | state + firm", data=df, vcov="HC1")
    m_fine_only = ols("y ~ x | firm", data=df, vcov="HC1")
    assert m_nested.vcov_meta["dfk"] == 1 + n_states * firms_per_state
    np.testing.assert_allclose(m_nested.se().to_numpy(), m_fine_only.se().to_numpy(), rtol=1e-7)

    # 1-to-1 duplicate FE must subtract only one copy, not both
    m_dup = ols("y ~ x | firm + firm_copy", data=df, vcov="HC1")
    assert m_dup.vcov_meta["dfk"] == 1 + n_states * firms_per_state
    np.testing.assert_allclose(m_dup.se().to_numpy(), m_fine_only.se().to_numpy(), rtol=1e-7)


def test_numpy_demean_validates_nesting_and_handles_nulls():
    """The NumPy backend validates fe_nesting and filters NULLs."""
    bad_df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "unit": [1, 1, 2, 2, 3, 3, 4, 4],
        "region": [10, 20, 10, 20, 10, 20, 10, 20],  # units map to two regions -> not nested
        "year": [2020, 2021, 2020, 2021, 2020, 2021, 2020, 2021],
    })
    with pytest.raises(ValueError, match="not nested"):
        ols("y ~ x | unit %in% region + region^year", data=bad_df, engine="memory")

    null_df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "fe1": [0.0, 0.0, 1.0, 1.0, np.nan],
    })
    for backend in ("memory", "duckdb"):
        m = ols("y ~ x | fe1", data=null_df, vcov="none", engine=backend)
        assert m.n_obs == 4


def test_numpy_demean_converged_flag():
    """The NumPy backend reports converged accurately."""
    rng = np.random.default_rng(151)
    n = 100
    df = pd.DataFrame({
        "y": rng.standard_normal(n),
        "x": rng.standard_normal(n),
        "const_x": np.full(n, 5.0),
        "fe": np.repeat(np.arange(10), 10),
    })

    m = ols(
        "y ~ x | fe", data=df, engine="memory",
        demean_kwargs=dict(max_iterations=1), vcov="HC1",
    )
    assert m.as_dict()["estimation_info"]["converged"] is True


def test_iterative_demean_memory_guard_accounts_for_dense_matrix():
    # R = 1_500 <= 2_000, so R^2 * 16 = 36 MB; under memory_limit='64MB',
    # 0.45 * 64MB (~28.8MB) < 36MB -> must fall back to pcg-sql instead of a solve in memory.
    rng = np.random.default_rng(12)
    # Random periods connect the units well, so that pcg-sql needs few iterations.
    n_u, n_t = 3_000, 1_500
    rows = [(u, t) for u in range(n_u) for t in rng.choice(n_t, 3, replace=False)]
    df = pd.DataFrame(rows, columns=["u", "t"])
    df["x"] = rng.normal(size=len(df))
    df["y"] = 2.0 * df["x"] + 0.01 * df["u"] + 0.02 * df["t"] + rng.normal(0, 0.2, size=len(df))

    for memory_limit, method in (("64MB", "pcg-sql"), ("4GB", "direct")):
        m = ols("y ~ x | u + t", data=df, vcov="HC1", engine="duckdb", memory_limit=memory_limit, resources="off")
        assert m.demean_method == method
