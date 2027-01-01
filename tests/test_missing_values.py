"""Rows with missing or non-finite values, and samples without rows."""

import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from tests.helpers import fe_frame, transform_frame


ENGINES = ["memory", "duckdb"]


def _frame_nonpositive():
    df = transform_frame()
    df["x0"] = df.x
    df["y0"] = np.exp(df.y / 5)
    df["d"] = df.w
    df.loc[0:9, "x0"] = 0.0
    df.loc[10:14, "x0"] = -1.0
    df.loc[15:21, "y0"] = 0.0
    df.loc[22:24, "d"] = 0.0
    return df


NON_FINITE_CASES = {
    "pooled": "log(y0) ~ log(x0) + z",
    "fe": "log(y0) ~ log(x0) + z | g",
    "iv": "log(y0) ~ z | 0 | (m ~ log(x0))",
    "iv_fe": "log(y0) ~ z | g | (m ~ log(x0))",
    "mediation": "log(y0) ~ log(x0) + z + via(m)",
    "mediation_fe": "log(y0) ~ log(x0) + via(m) | g",
}


def _finite_rows(df):
    return df[(df.x0 > 0) & (df.y0 > 0)].reset_index(drop=True)


def _fit_with_warnings(formula, data, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ols(formula, data, **kwargs)
    return model, [str(w.message) for w in caught if "non-finite" in str(w.message)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", NON_FINITE_CASES)
def test_non_finite_transforms_are_dropped(case, engine, tmp_path):
    df = _frame_nonpositive()
    path = tmp_path / "data.parquet"  # DuckDB once folded isnan() away on parquet scans
    df.to_parquet(path)
    kwargs = dict(engine=engine, vcov="HC1")
    model, messages = _fit_with_warnings(NON_FINITE_CASES[case], str(path), **kwargs)
    hand, none = _fit_with_warnings(NON_FINITE_CASES[case], _finite_rows(df), **kwargs)

    n_bad = len(df) - len(_finite_rows(df))
    assert messages == [
        f"Dropped {n_bad} row(s) with non-finite transformed values "
        "(e.g. log of zero or of a negative number)."
    ]
    assert none == []
    assert model.n_obs == hand.n_obs
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)
    np.testing.assert_allclose(model.results.std_errors, hand.results.std_errors, rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_non_finite_transforms_are_dropped_under_mundlak(engine):
    df = transform_frame().iloc[:400].copy()
    df["g"] = np.repeat(np.arange(40), 10)
    df["x0"] = df.x.where(df.g > 1, 0.0)  # whole groups, so the panel stays balanced
    model, messages = _fit_with_warnings("y ~ log(x0) | g", df, fe_method="mundlak", engine=engine)
    hand, _ = _fit_with_warnings("y ~ log(x0) | g", df[df.x0 > 0], fe_method="mundlak", engine=engine)
    assert len(messages) == 1 and model.n_obs == hand.n_obs == 380
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("formula", ["y ~ x + I(w / d)", "y ~ x + z:log(x0)"])
def test_non_finite_expressions_and_interaction_parts_are_dropped(formula, engine):
    df = _frame_nonpositive()
    model, messages = _fit_with_warnings(formula, df, engine=engine)
    keep = df[df.d != 0] if "I(" in formula else df[df.x0 > 0]
    hand, _ = _fit_with_warnings(formula, keep, engine=engine)
    assert model.n_obs == len(keep) and len(messages) == 1
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)


@pytest.mark.parametrize("formula", ["y ~ x | log(g0)", "y ~ x | log(g0)^t", "y ~ 1 | log(g0) | (x ~ z)"])
def test_non_finite_fixed_effect_levels_are_dropped(formula):
    df = fe_frame()
    df["g0"] = df.g - 2  # -1 and 0 have no logarithm
    model, messages = _fit_with_warnings(formula, df)
    hand, _ = _fit_with_warnings(formula, df[df.g0 > 0])
    assert len(messages) == 1 and f"{(df.g0 <= 0).sum()} row" in messages[0]
    assert model.n_obs == hand.n_obs == (df.g0 > 0).sum()
    np.testing.assert_allclose(model.coef(), hand.coef(), rtol=1e-8)
    np.testing.assert_allclose(model.se(), hand.se(), rtol=1e-8)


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
    for engine in ("memory", "duckdb"):
        m = ols("y ~ x", data=str(path), vcov="iid", engine=engine)
        np.testing.assert_allclose(m.coef().to_numpy(), ref, rtol=1e-8)
        assert m.n_obs == keep.sum()


def test_null_in_external_cluster_col_consistent_across_fitters():
    """NULL in vcov cluster column must be excluded consistently."""
    rng = np.random.default_rng(47)
    n = 120
    c = np.repeat(np.arange(12), 10).astype(float)
    c[:5] = np.nan
    fe = np.repeat(np.arange(6), 20)
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0.0, 0.3, size=n)
    m_var = 0.6 * x + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 1.5 * x + 0.7 * endog + 0.5 * m_var + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "m": m_var, "fe": fe, "c": c})

    for formula in ("y ~ x", "y ~ x | fe", "y ~ x | | (endog ~ z)"):
        m_np = ols(formula, data=df, vcov={"CRV1": "c"}, engine="memory")
        m_db = ols(formula, data=df, vcov={"CRV1": "c"}, engine="duckdb")
        assert m_np.n_obs == m_db.n_obs == n - 5
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-5)

    m_med = ols("y ~ x + via(m)", data=df, vcov={"CRV1": "c"})
    assert m_med.n_obs == n - 5


def test_empty_sample_raises_value_error_for_2sls_and_mediation():
    """Empty sample after subset/NULL filtering raises ValueError, not ZeroDivisionError."""
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0],
        "x": [1.0, 2.0, 3.0, 4.0],
        "m": [0.5, 1.0, 1.5, 2.0],
        "endog": [1.0, 1.5, 2.0, 2.5],
        "z": [0.1, 0.2, 0.3, 0.4],
        "fe": [1, 1, 2, 2],
    })
    for formula in (
        "y ~ x",
        "y ~ x | fe",
        "y ~ x | | (endog ~ z)",
        "y ~ x | fe | (endog ~ z)",
        "y ~ x + via(m)",
        "y ~ x + via(m) | fe",
    ):
        with pytest.raises(ValueError, match="No observations remain"):
            ols(formula, data=df, subset="x > 100")
