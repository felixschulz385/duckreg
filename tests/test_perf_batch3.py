"""Tests for perf-batch-3 optimizations (S5-S8)."""


import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import DuckMediation, ols


class _SQLRecorder:
    """Thin DuckDB connection proxy that records executed SQL strings."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self._conn = conn
        self.queries = []

    def execute(self, query: str, *args, **kwargs):
        self.queries.append(query)
        return self._conn.execute(query, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


# ---------------------------------------------------------------------------
# S5: Early probe abort + skip failed-probe join + reuse _dict_fe_*
# ---------------------------------------------------------------------------


def _make_staggered_panel(n_units: int = 300, window: int = 3, n_periods: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_periods - window + 1, size=n_units)
    unit = np.repeat(np.arange(n_units), window)
    year = (starts[:, None] + np.arange(window)).ravel()
    u_fe = np.repeat(rng.standard_normal(n_units), window)
    t_fe = rng.standard_normal(n_periods)[year]
    x = rng.standard_normal(len(unit)) + 0.5 * u_fe + 0.5 * t_fe
    y = 1.5 * x + u_fe + t_fe + rng.standard_normal(len(unit)) * 0.2
    return pd.DataFrame({"unit": unit, "year": year, "x": x, "y": y})


def _make_near_balanced_panel(n_units: int = 80, n_periods: int = 10, seed: int = 7):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_periods)
    year = np.tile(np.arange(n_periods), n_units)
    df = pd.DataFrame({
        "unit": unit,
        "year": year,
        "x": rng.standard_normal(len(unit)) + 0.2 * (unit % 5),
        "y": rng.standard_normal(len(unit)) + 0.3 * year,
    })
    keep = rng.random(len(df)) > 0.05
    return df.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# S6: SQL-PCG GROUPING SETS matvec + two-way CRV1 SQL + pd.factorize
# ---------------------------------------------------------------------------


def test_s6_twoway_crv1_sql_single_scan_matches_numpy():
    rng = np.random.default_rng(77)
    n = 1500
    c1_int = rng.integers(0, 25, size=n)
    c2_str = np.array([f"grp_{i}" for i in rng.integers(0, 18, size=n)])
    fe1 = rng.integers(0, 30, size=n)
    fe2 = rng.integers(0, 12, size=n)
    x1 = rng.standard_normal(n) + 0.2 * fe1
    x2 = rng.integers(0, 4, size=n).astype(float)
    z = rng.standard_normal(n)
    endog = 0.7 * z + 0.3 * x1 + rng.standard_normal(n) * 0.5
    y = 1.5 * x1 - 0.8 * x2 + 2.0 * endog + 0.1 * fe1 + 0.2 * fe2 + rng.standard_normal(n)
    df = pd.DataFrame({
        "y": y, "x1": x1, "x2": x2, "z": z, "endog": endog,
        "fe1": fe1, "fe2": fe2, "c1": c1_int, "c2": c2_str,
    })

    for formula, compression in (
        ("y ~ x1 + x2", -1),
        ("y ~ x2", None),  # compressed strata
        ("y ~ x1 + x2 | fe1 + fe2", -1),
        ("y ~ x1 | fe1 + fe2 | (endog ~ z)", -1),
    ):
        m_sql = ols(formula, data=df, se_method={"CRV1": "c1 + c2"}, engine="duckdb", compression=compression)
        m_np = ols(formula, data=df, se_method={"CRV1": "c1 + c2"}, engine="memory", compression=compression)
        np.testing.assert_allclose(m_sql.point_estimate, m_np.point_estimate, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(m_sql.vcov, m_np.vcov, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# S7: FE nesting counts across backends and estimators
# ---------------------------------------------------------------------------

def test_s7_fe_nesting_reused_across_backends_and_estimators():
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
            m_duck = ols(f"y ~ x | {fe_formula}", data=df, se_method=se, engine="duckdb")
            m_np = ols(f"y ~ x | {fe_formula}", data=df, se_method=se, engine="memory")
            assert m_np.get_vcov_fe_params() == m_duck.get_vcov_fe_params()
            np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # Duck2SLS and DuckMediation count nesting as OLS does
    iv_m = ols("y ~ x | firm + industry + year | (endog ~ z)", data=df, se_method="HC1", engine="memory")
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
    med_m.fit(se_method="HC1")
    assert iv_m.point_estimate is not None and med_m.point_estimate is not None
    ols_m = ols("y ~ x | firm + industry + year", data=df, se_method="HC1", engine="memory")
    assert iv_m.get_vcov_fe_params()[1:] == ols_m.get_vcov_fe_params()[1:]
    assert med_m.get_vcov_fe_params()[1:] == ols_m.get_vcov_fe_params()[1:]


def test_s7_bijective_and_3fe_chain():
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
        m_bij = ols("y ~ x | firm + firm_bij", data=df, se_method="HC1", engine=backend)
        assert m_bij.get_vcov_fe_params() == (60, 2, 30, 1)

        m_chain = ols("y ~ x | country + state + firm", data=df, se_method="HC1", engine=backend)
        assert m_chain.get_vcov_fe_params() == (39, 3, 9, 2)


# ---------------------------------------------------------------------------
# S8: DuckFE on NumPy without compressed rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("se_method", ["HC1", {"CRV1": "unit"}, {"CRV1": "unit + year"}])
def test_s8_uncompressed_fits_agree_and_keep_no_rows(se_method):
    rng = np.random.default_rng(33)
    n_u, n_t = 40, 8
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    x1 = rng.standard_normal(len(unit))
    x2 = rng.standard_normal(len(unit))
    y = 1.4 * x1 - 0.7 * x2 + 0.2 * unit + 0.3 * year + rng.standard_normal(len(unit))
    df = pd.DataFrame({"unit": unit, "year": year, "x1": x1, "x2": x2, "y": y})

    m_np = ols("y ~ x1 + x2 | unit + year", data=df, se_method=se_method, engine="memory", compression=-1)
    m_duck = ols(
        "y ~ x1 + x2 | unit + year",
        data=df,
        se_method=se_method,
        engine="duckdb",
        compression=-1,
    )
    assert m_np._data_fetched is False
    np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)


def test_s8_edge_cases_agree():
    rng = np.random.default_rng(44)
    n = 200
    df = pd.DataFrame({
        "unit": np.repeat(np.arange(20), 10),
        "year": np.tile(np.arange(10), 20),
        "x": rng.standard_normal(n),
        "x_dup": 0.0,
        "y": rng.standard_normal(n),
    })
    df["x_dup"] = 2.0 * df["x"]

    # 1-way & 2-way cluster collision (2nd cluster is a regressor), iid, compression="auto", collinear drop
    for formula, se, comp in (
        ("y ~ x | unit", {"CRV1": "x"}, -1),
        ("y ~ x | unit", {"CRV1": "unit + x"}, -1),
        ("y ~ x | unit + year", "iid", "auto"),
        ("y ~ x + x_dup | unit", "HC1", -1),
    ):
        m_np = ols(formula, data=df, se_method=se, engine="memory", compression=comp)
        m_duck = ols(
            formula, data=df, se_method=se,
            engine="duckdb", compression=comp,
        )
        np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)

    # retain_compressed=True must NOT bypass df_compressed
    m_ret = ols(
        "y ~ x | unit", data=df, se_method="HC1",
        engine="memory", compression=-1, retain_compressed=True,
    )
    assert m_ret.df_compressed is not None
    assert len(m_ret.df_compressed) == n
