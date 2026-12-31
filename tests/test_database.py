"""The user's database stays as it was, and temporary files and memory are released."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.utils.api import _resolve_db_path
from omnireg.utils.formula_parser import FormulaParser
from tests.helpers import transform_frame


ENGINES = ["memory", "duckdb"]


DATABASE_FORMULAS = ["y ~ x", "y ~ x | g", "y ~ x | 0 | (m ~ z)", "y ~ x | g | (m ~ z)", "y ~ x + via(m)"]


USER_TABLES = [
    "demeaned_data", "design_matrix", "iv_compressed",
]


def _user_db(tmp_path):
    path = tmp_path / "user.db"
    with duckdb.connect(str(path)) as con:
        for i, name in enumerate(USER_TABLES):
            con.execute(f"CREATE TABLE {name} AS SELECT {i} AS keep")
    return path


def _assert_untouched(tmp_path, path):
    with duckdb.connect(str(path), read_only=True) as con:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        assert sorted(tables) == sorted(USER_TABLES)
        for i, name in enumerate(USER_TABLES):
            assert con.execute(f"SELECT * FROM {name}").fetchall() == [(i,)]
    assert [p.name for p in tmp_path.iterdir()] == ["user.db"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("formula", DATABASE_FORMULAS)
def test_existing_database_is_untouched(tmp_path, formula, engine):
    df = transform_frame()
    path = _user_db(tmp_path)
    with_db = ols(formula, df, db_name=str(path), engine=engine)
    without = ols(formula, df, engine=engine)
    np.testing.assert_allclose(with_db.results.coefficients, without.results.coefficients)
    _assert_untouched(tmp_path, path)


@pytest.mark.parametrize("formula", [
    "y ~ nope",            # raises while fitting
    "y ~ 1 | g",           # raises in the estimator constructor
])
def test_no_scratch_files_when_the_fit_raises(tmp_path, formula):
    path = _user_db(tmp_path)
    with pytest.raises(Exception):
        ols(formula, transform_frame(), db_name=path)
    _assert_untouched(tmp_path, path)


@pytest.mark.parametrize("formula", DATABASE_FORMULAS)
def test_direct_scratch_names_are_prefixed(tmp_path, formula):
    """Estimator classes work inside the caller's database without touching generic names."""
    from omnireg.estimators import Duck2SLS, DuckFE, DuckMediation, DuckRegression
    from omnireg.core.vcov import VcovSpec
    from omnireg.utils.formula_parser import FormulaParser

    path = _user_db(tmp_path)
    parsed = FormulaParser().parse(formula)
    with duckdb.connect(str(path)) as con:
        df = transform_frame()
        con.execute("CREATE TABLE src AS SELECT * FROM df")
    kwargs = dict(db_name=str(path), table_name="src", formula=parsed)
    spec = VcovSpec.build("HC1", has_fixef=bool(parsed.get_fe_names()), is_iv=parsed.has_instruments())
    if parsed.has_mediators():
        model = DuckMediation(outcome="y", exposures=["x"], mediators=["m"], **kwargs)
    elif parsed.has_instruments():
        model = Duck2SLS(seed=1, vcov_spec=spec, **kwargs)
    else:
        model = (DuckFE if parsed.get_fe_names() else DuckRegression)(seed=1, vcov_spec=spec, **kwargs)
    model.fit(vcov="HC1")
    model.close()
    with duckdb.connect(str(path)) as con:
        con.execute("DROP TABLE src")
    _assert_untouched(tmp_path, path)


def test_missing_database_is_still_created_and_kept(tmp_path):
    path = tmp_path / "new.db"
    ols("y ~ x", transform_frame(), db_name=str(path)).close()
    assert path.exists()


def test_resolve_db_path_defaults_to_memory_and_unique_cache_paths(tmp_path):
    """File inputs default to ':memory:' and cache_dir paths are unique per run."""
    assert _resolve_db_path("panel.parquet", None, None) == ":memory:"
    p1 = _resolve_db_path("panel.parquet", str(tmp_path), None)
    p2 = _resolve_db_path("panel.parquet", str(tmp_path), None)
    assert p1 != p2
    assert Path(p1).parent == tmp_path


def test_direct_duckdb_estimator_closes_connection_and_respects_autofetch_cap(tmp_path):
    """Direct DuckRegression/DuckFE(engine='duckdb') closes conn & respects row cap."""
    from omnireg.estimators import DuckFE, DuckRegression

    rng = np.random.default_rng(67)
    df = pd.DataFrame({
        "y": rng.standard_normal(40),
        "x": rng.standard_normal(40),
        "fe": np.repeat(np.arange(4), 10),
    })
    p = tmp_path / "data.parquet"
    df.to_parquet(p, index=False)
    table = f"read_parquet('{p}')"

    # Direct instantiation with engine="duckdb" must close connection after fit()
    fe_model = DuckFE(
        db_name=":memory:", table_name=table, seed=42,
        formula=FormulaParser().parse("y ~ x | fe"), engine="duckdb",
    )
    fe_model.fit(vcov="HC1")
    assert fe_model.conn is None and fe_model._closed

    # DuckRegression keeps df_compressed lazy when keep_connection_open=True
    reg_model = DuckRegression(
        db_name=":memory:", table_name=table, seed=42,
        formula=FormulaParser().parse("y ~ x"), engine="duckdb",
        keep_connection_open=True,
    )
    try:
        reg_model.fit(vcov="HC1")
        assert reg_model._df_compressed is None
        assert not reg_model._data_fetched
        assert len(reg_model.df_compressed) > 0
    finally:
        reg_model.close()


def test_post_fit_ram_release_and_temp_db_cleanup(tmp_path):
    """Post-fit release, cache_dir cleanup, explicit db_name preserved."""
    rng = np.random.default_rng(208)
    n = 150
    fe = np.repeat(np.arange(10), 15)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    endog = 0.8 * z + 0.2 * x + rng.normal(0, 0.3, size=n)
    m1 = 0.6 * x + rng.normal(0, 0.3, size=n)
    y = 1.2 * endog + 0.5 * x + 0.4 * m1 + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "endog": endog, "m1": m1, "fe": fe})
    pq_path = tmp_path / "panel.parquet"
    df.to_parquet(pq_path)

    # Temp cache_dir DB file is cleaned up on close()
    cache_dir = tmp_path / "cache"
    m_cache = ols("y ~ x | fe", data=pq_path, cache_dir=str(cache_dir))
    assert m_cache._closed is True
    assert list(cache_dir.glob("*.db*")) == []

    # Explicit user db_name is NOT deleted on close()
    explicit_db = tmp_path / "keep_me.db"
    m_explicit = ols("y ~ x | fe", data=pq_path, db_name=str(explicit_db))
    assert m_explicit._closed is True
    assert explicit_db.exists()

    # Post-fit release of working state (retained=False releases df_compressed)
    m_fe = ols("y ~ x | fe", data=df, engine="memory")
    assert m_fe._retained_state is None and m_fe._df_compressed is None
    with pytest.raises(RuntimeError, match="retain_compressed=True"):
        _ = m_fe.df_compressed

    m_med = ols("y ~ x + via(m1) | fe", data=df, engine="duckdb")
    assert m_med._retained_state is None and m_med._df_compressed is None
