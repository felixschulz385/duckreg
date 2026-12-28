"""The border to other languages returns the same numbers as ols(), as plain data only."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from omnireg import ols
from omnireg.bridge import _plain, fit


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(1)
    n = 2_000
    unit, year = rng.integers(0, 40, n), rng.integers(0, 10, n)
    x, z, u = rng.normal(size=(3, n))
    d = z + 0.5 * u + rng.normal(size=n)
    m = 0.6 * x + rng.normal(size=n)
    count = pd.array(rng.integers(0, 5, n), dtype="Int32")
    y = x + 0.5 * d + 0.8 * m + unit / 40 + u
    count[:50] = pd.NA
    return pa.table(dict(y=y, x=x, x2=2 * x, z=z, d=d, m=m, unit=unit, year=year, count=count))


def only_plain(value):
    if type(value) is dict:
        return all(type(k) is str and only_plain(v) for k, v in value.items())
    if type(value) is list:
        return all(map(only_plain, value))
    return value is None or type(value) in (bool, int, float, str)


CLUSTER = {"CRV1": "unit"}


@pytest.mark.parametrize("engine", ["numpy", "duckdb"])
@pytest.mark.parametrize("formula, se_method, estimator", [
    ("y ~ x + d", "HC3", "OLS"),
    ("y ~ x + d", "none", "OLS"),
    ("y ~ x + d | unit + year", {"CRV1": "unit + year"}, "OLS"),
    ("y ~ x | unit | (d ~ z)", CLUSTER, "2SLS"),
    ("y ~ x + via(m) | unit", CLUSTER, "mediation"),
])
def test_same_numbers_as_ols(table, formula, se_method, estimator, engine):
    out = fit(formula, table, se_method=se_method, engine=engine)
    model = ols(formula, table, se_method=se_method, engine=engine)

    assert only_plain(out)
    json.dumps(out)
    assert out["model_spec"]["estimator_type"] == estimator
    assert out["sample_info"]["n_obs"] == model.n_obs
    assert out["warnings"] == []
    coefs = out["coefficients"]
    assert coefs["coef_names"] == list(model.results.coef_names)
    np.testing.assert_allclose(coefs["coefficients"], model.results.coefficients.ravel(), rtol=1e-12)
    if se_method == "none":
        assert "vcov" not in coefs
    else:
        np.testing.assert_allclose(coefs["vcov"], model.results.vcov, rtol=1e-9)
        assert coefs["df_t"] == model.results.df_t
    if estimator == "2SLS":
        np.testing.assert_allclose(out["first_stage"]["d"]["f_statistic"], model.first_stage["d"].f_statistic)
    if estimator == "mediation":
        effects = model.mediation_results.effects.to_tidy_df()
        assert [e["effect_type"] for e in out["effects"]] == effects["effect_type"].tolist()
        np.testing.assert_allclose([e["estimate"] for e in out["effects"]], effects["estimate"])


@pytest.mark.parametrize("engine", ["numpy", "duckdb"])
def test_missing_integers_from_arrow_are_dropped(table, engine):
    out = fit("y ~ x + count", table, engine=engine)
    complete = table.to_pandas().dropna()
    X = np.column_stack([np.ones(len(complete)), complete["x"], complete["count"]])
    assert out["sample_info"]["n_obs"] == len(complete) == 1_950
    np.testing.assert_allclose(out["coefficients"]["coefficients"], np.linalg.lstsq(X, complete["y"], rcond=None)[0])


def test_path_gives_the_same_as_a_table(table, tmp_path):
    pq.write_table(table, tmp_path / "panel.parquet")
    a = fit("y ~ x | unit", str(tmp_path / "panel.parquet"))
    b = fit("y ~ x | unit", table)
    np.testing.assert_allclose(a["coefficients"]["vcov"], b["coefficients"]["vcov"], rtol=1e-9)


def test_warnings_are_returned_not_raised(table, recwarn):
    out = fit("y ~ x + x2", table)
    assert len(out["model_spec"]["dropped_collinear"]) == 1
    assert any("collinear" in w for w in out["warnings"])
    assert len(recwarn) == 0


def test_data_frames_are_refused(table):
    with pytest.raises(TypeError, match="Arrow"):
        fit("y ~ x", table.to_pandas())


def test_unknown_types_do_not_cross():
    assert _plain({"a": (np.int64(1), np.array([1.5, np.nan]).tolist()[0])}) == {"a": [1, 1.5]}
    with pytest.raises(TypeError, match="DataFrame"):
        _plain({"a": pd.DataFrame()})
