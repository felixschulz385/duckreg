"""Compressed rows: same results as single rows, when they are used and when they are kept."""

import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from tests.helpers import discrete_frame, standard_errors


ENGINES = ["memory", "duckdb"]


def test_compressed_numpy_se_matches_duckdb_and_uncompressed():
    """Default NumPy path must preserve exact SEs on compressed strata."""
    rng = np.random.default_rng(7)
    n = 1000
    treated = rng.integers(0, 2, size=n).astype(float)
    y = 1.0 + 2.0 * treated + rng.normal(0.0, 1.5, size=n)
    df = pd.DataFrame({"y": y, "treated": treated})

    for vcov in ("HC1", "iid"):
        m_auto = ols("y ~ treated", data=df, vcov=vcov)
        m_duckdb = ols("y ~ treated", data=df, vcov=vcov, engine="duckdb")
        m_uncompressed = ols(
            "y ~ treated", data=df, vcov=vcov, engine="memory", compression=-1
        )
        assert m_auto.resolved_compression is None
        assert m_auto.resolved_engine == "memory"
        assert np.all(m_auto.se().to_numpy() > 0.01)
        np.testing.assert_allclose(m_auto.se().to_numpy(), m_duckdb.se().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(
            m_auto.se().to_numpy(), m_uncompressed.se().to_numpy(), rtol=1e-6
        )


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("vcov", ["HC2", "HC3"])
def test_hc23_compressed_equals_raw_without_warning(engine, vcov, caplog):
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.integers(0, 4, size=n).astype(float)
    y = 1.0 + 0.5 * x + rng.normal(0, 1 + x, size=n)
    df = pd.DataFrame({"y": y, "x": x})
    a = standard_errors(df, vcov=vcov, engine=engine, compression=None)
    b = standard_errors(df, vcov=vcov, engine=engine, compression=-1)
    np.testing.assert_allclose(a, b, rtol=1e-8)
    assert "Approximation" not in caplog.text


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("n", [2_000, 250_000])  # above 200k rows the sample is by block
@pytest.mark.parametrize("formula", ["y ~ log(q) + d", "y ~ I(q == 3) + d", "y ~ q:d"])
def test_discrete_transforms_are_compressed(formula, n, engine):
    df = discrete_frame(n)
    se = {"CRV1": "cl"}
    model = ols(formula, df, vcov=se, engine=engine)
    full = ols(formula, df, vcov=se, engine=engine, compression=-1)
    assert model.resolved_compression is None
    assert model.n_compressed_rows < 400
    np.testing.assert_allclose(model.results.coefficients, full.results.coefficients, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(model.results.std_errors, full.results.std_errors, rtol=1e-10)


@pytest.mark.parametrize("n", [2_000, 250_000])
@pytest.mark.parametrize("formula", ["y ~ log(c) + d", "y ~ I(c * 2) + d", "y ~ c:d"])
def test_continuous_transforms_are_not_compressed(formula, n):
    df = discrete_frame(n)
    df["d"] = 1
    model = ols(formula, df)
    assert model.resolved_compression == -1


def test_auto_compression_samples_post_demeaning_for_fe():
    """Discrete raw treatment becomes continuous after unbalanced TWFE demeaning."""
    rng = np.random.default_rng(107)
    n_u, n_t = 80, 30
    n = n_u * n_t
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    keep = rng.random(n) > 0.25  # unbalanced panel -> distinct demeaned values
    unit, year = unit[keep], year[keep]
    n_kept = len(unit)
    treated = rng.integers(0, 2, size=n_kept).astype(float)
    y = 1.5 * treated + rng.standard_normal(n_u)[unit] + rng.standard_normal(n_t)[year] + rng.normal(0, 0.3, n_kept)
    df = pd.DataFrame({"y": y, "treated": treated, "unit": unit, "year": year})

    m = ols("y ~ treated | unit + year", data=df, vcov="HC1", compression="auto")
    assert m.resolved_compression == -1
    assert m.metadata["compression_sample_ratio"] > 0.75


@pytest.mark.parametrize("formula", ["y ~ x", "y ~ x | f"])
@pytest.mark.parametrize("cluster", ["number", "text", "flag"])
def test_retained_rows_match_between_engines(formula, cluster):
    rng = np.random.default_rng(3)
    k = rng.integers(0, 4, size=200)
    df = pd.DataFrame({
        "y": rng.normal(size=200), "x": rng.integers(0, 3, size=200).astype(float), "f": np.arange(200) % 5,
        "number": k, "text": np.array(["a", "b", "c", "d"])[k], "flag": k > 1,
    })
    rows = []
    for engine in ("memory", "duckdb"):
        fit = ols(formula, df, vcov={"CRV1": cluster}, engine=engine, compression=8, retain_compressed=True)
        rows.append(fit.df_compressed.round(8).sort_values(["x", cluster], ignore_index=True))
    assert set(rows[0][cluster]) == set(df[cluster])
    pd.testing.assert_frame_equal(*rows, check_dtype=False)


def test_retain_compressed():
    rng = np.random.default_rng(15)
    n = 400
    fe = np.repeat(np.arange(20), 20)
    x = rng.normal(size=n)
    g = rng.integers(0, 4, size=n)
    y = 1.0 + 2.0 * x + 0.5 * g + 0.2 * fe + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g, "fe": fe})

    m_ols = ols("y ~ x", data=df, vcov="HC1", engine="duckdb", compression=-1, retain_compressed=True)
    m_fe = ols("y ~ x | fe", data=df, vcov="HC1", engine="duckdb", compression=-1, retain_compressed=True)
    m_cmp = ols("y ~ g", data=df, vcov="HC1", engine="duckdb", compression=None)

    assert len(m_ols.df_compressed) == n
    assert len(m_fe.df_compressed) == n
    assert m_ols.n_obs == m_ols.n_compressed_rows == n
    assert m_fe.n_obs == m_fe.n_compressed_rows == n
    assert m_cmp.n_compressed_rows == 4


@pytest.mark.parametrize("vcov", ["HC1", {"CRV1": "unit"}, {"CRV1": "unit + year"}])
def test_uncompressed_fits_agree_and_keep_no_rows(vcov):
    rng = np.random.default_rng(33)
    n_u, n_t = 40, 8
    unit = np.repeat(np.arange(n_u), n_t)
    year = np.tile(np.arange(n_t), n_u)
    x1 = rng.standard_normal(len(unit))
    x2 = rng.standard_normal(len(unit))
    y = 1.4 * x1 - 0.7 * x2 + 0.2 * unit + 0.3 * year + rng.standard_normal(len(unit))
    df = pd.DataFrame({"unit": unit, "year": year, "x1": x1, "x2": x2, "y": y})

    m_np = ols("y ~ x1 + x2 | unit + year", data=df, vcov=vcov, engine="memory", compression=-1)
    m_duck = ols(
        "y ~ x1 + x2 | unit + year",
        data=df,
        vcov=vcov,
        engine="duckdb",
        compression=-1,
    )
    assert m_np._data_fetched is False
    np.testing.assert_allclose(m_np.point_estimate, m_duck.point_estimate, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_np.vcov, m_duck.vcov, rtol=1e-10, atol=1e-10)
