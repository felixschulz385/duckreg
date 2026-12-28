import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.engines.array import ArrayEngine


@pytest.fixture
def upgrade_data():
    rng = np.random.default_rng(2026)
    n = 1200
    group = np.repeat(np.arange(120), 10)
    period = np.tile(np.arange(10), 120)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    endog = 0.8 * z + 0.2 * x + rng.normal(size=n)
    y = 1.5 * x + 2.0 * endog + group / 20 + period / 10 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog,
                         "group": group, "period": period})


def test_none_is_strict_and_iv_diagnostics_are_unset(upgrade_data, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("VCOV work must not run")

    monkeypatch.setattr(ArrayEngine, "meat", forbidden)
    model = duckreg(
        "y ~ x | | (endog ~ z)", upgrade_data,
        se_method="none", fitter="numpy", compression=-1,
    )
    assert model.vcov is None
    assert model.results.vcov is None
    assert model.get_first_stage_f_stats() == {"endog": None}
    assert model.first_stage["endog"].f_pvalue is None


def test_resources_close_retention_and_thread_one(upgrade_data):
    model = duckreg("y ~ x", upgrade_data, se_method="none", threads=1, fitter="duckdb")
    assert model._closed and model.conn is None
    assert int(model.metadata["threads"]) == 1
    model.close()
    with pytest.raises(RuntimeError, match="retain_compressed=True"):
        _ = model.df_compressed

    retained = duckreg(
        "y ~ x", upgrade_data, se_method="none", retain_compressed=True
    )
    assert retained._closed
    assert retained.df_compressed is not None


def test_automatic_compression_decisions(upgrade_data):
    categorical = duckreg("y ~ period", upgrade_data, se_method="none")
    continuous = duckreg("y ~ x", upgrade_data, se_method="none")
    assert categorical.resolved_compression is None
    assert continuous.resolved_compression == -1


def test_automatic_numpy_memory_fallback(upgrade_data, monkeypatch):
    expected = duckreg(
        "y ~ x", upgrade_data, se_method="none", fitter="duckdb", compression=-1
    ).point_estimate

    def out_of_memory(self, *args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(ArrayEngine, "gram", out_of_memory)
    actual = duckreg(
        "y ~ x", upgrade_data, se_method="none", fitter="auto", compression=-1
    )
    np.testing.assert_allclose(actual.point_estimate, expected)
    assert actual.resolved_fitter == "duckdb"
    assert actual.metadata["numpy_memory_fallback"] is True


def test_numpy_map_matches_duckdb(upgrade_data):
    kwargs = dict(se_method="HC1", fitter="numpy", compression=-1)
    numpy_model = duckreg(
        "y ~ x | group + period", upgrade_data,
        demean_backend="numpy", **kwargs,
    )
    duckdb_model = duckreg(
        "y ~ x | group + period", upgrade_data,
        demean_backend="duckdb", **kwargs,
    )
    np.testing.assert_allclose(numpy_model.point_estimate, duckdb_model.point_estimate, rtol=1e-8)
    np.testing.assert_allclose(numpy_model.vcov, duckdb_model.vcov, rtol=1e-7)
    assert numpy_model.map_iterations is not None
