"""Regression tests for audit batch v07-1."""
import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg

FITTERS = ["numpy", "duckdb"]


def _frame(n=600, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "g": r.integers(0, 20, n),
        "x": r.uniform(1, 5, n),
        "z": r.normal(size=n),
        "w": r.normal(size=n),
    })
    df["m"] = np.exp(0.2 * df.x + 0.3 * r.normal(size=n))
    df["y"] = 1 + df.x + np.log(df.x) + 0.5 * df.m + df.x * df.z + r.normal(size=n)
    return df


def _ols(y, cols, g=None):
    """lstsq slopes; with groups, within-transformed, else with intercept."""
    X = np.column_stack(cols).astype(float)
    y = np.asarray(y, dtype=float)
    if g is None:
        return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0]
    d = pd.DataFrame(np.c_[y, X])
    d = (d - d.groupby(np.asarray(g)).transform("mean")).to_numpy()
    return np.linalg.lstsq(d[:, 1:], d[:, 0], rcond=None)[0]


def _coefs(model):
    return dict(zip(model.results.coef_names, np.ravel(model.results.coefficients)))


# ---------------------------------------------------------------- F1: terms

F1_CASES = {
    "y ~ x + log(x)": lambda d: [d.x, np.log(d.x)],
    "y ~ log(x+1) + log(x+2)": lambda d: [np.log(d.x + 1), np.log(d.x + 2)],
    "y ~ x:z + log(x):z": lambda d: [d.x * d.z, np.log(d.x) * d.z],
    "y ~ log(x):z + x:z": lambda d: [np.log(d.x) * d.z, d.x * d.z],
    "y ~ x*z + log(x)*z": lambda d: [d.x, d.z, np.log(d.x), d.x * d.z, np.log(d.x) * d.z],
    "y ~ x + x": lambda d: [d.x],
    "y ~ x:z + x:z": lambda d: [d.x * d.z],
}


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("fe", [False, True])
@pytest.mark.parametrize("formula", F1_CASES)
def test_terms_differing_by_transform_are_kept(formula, fe, fitter):
    df = _frame()
    model = duckreg(formula + (" | g" if fe else ""), df, fitter=fitter)
    expected = _ols(df.y, F1_CASES[formula](df), df.g if fe else None)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)
    assert len(set(model.results.coef_names)) == len(expected)


def test_existing_coefficient_names_unchanged():
    df = _frame()
    assert list(_coefs(duckreg("y ~ x:z + log(x)", df))) == ["Intercept", "log(x)", "x_x_z"]
    assert list(_coefs(duckreg("y ~ log(x):z", df))) == ["Intercept", "x_x_z"]


@pytest.mark.parametrize("fitter", FITTERS)
def test_transformed_mediator_of_a_covariate(fitter):
    df = _frame()
    model = duckreg("y ~ m + via(log(m))", df, fitter=fitter)
    eff = model.mediation_results.effects
    a = _ols(np.log(df.m), [df.m])
    b = _ols(df.y, [df.m, np.log(df.m)])
    np.testing.assert_allclose(eff.direct, [b[1]], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(eff.indirect), [a[1] * b[2]], rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("role", ["instrument", "endogenous"])
def test_iv_with_level_and_log_of_one_column(role, fitter):
    df = _frame()
    formula = {
        "instrument": "y ~ x | 0 | (m ~ log(x))",
        "endogenous": "y ~ x | 0 | (log(x) ~ w + z)",
    }[role]
    exog, endog, inst = {
        "instrument": ([df.x], df.m, [np.log(df.x)]),
        "endogenous": ([df.x], np.log(df.x), [df.w, df.z]),
    }[role]
    Z = np.column_stack([np.ones(len(df)), *exog, *inst])
    fitted = Z @ np.linalg.lstsq(Z, endog, rcond=None)[0]
    expected = _ols(df.y, [*exog, fitted])
    model = duckreg(formula, df, fitter=fitter)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)


# ---------------------------------------------------------------- F2: user tables

USER_TABLES = [
    "demeaned_data", "design_matrix", "iv_compressed",
]
F2_FORMULAS = ["y ~ x", "y ~ x | g", "y ~ x | 0 | (m ~ z)", "y ~ x | g | (m ~ z)", "y ~ x + via(m)"]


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


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("formula", F2_FORMULAS)
def test_existing_database_is_untouched(tmp_path, formula, fitter):
    df = _frame()
    path = _user_db(tmp_path)
    with_db = duckreg(formula, df, db_name=str(path), fitter=fitter)
    without = duckreg(formula, df, fitter=fitter)
    np.testing.assert_allclose(with_db.results.coefficients, without.results.coefficients)
    _assert_untouched(tmp_path, path)


@pytest.mark.parametrize("formula", [
    "y ~ nope",            # raises while fitting
    "y ~ 1 | g",           # raises in the estimator constructor
])
def test_no_scratch_files_when_the_fit_raises(tmp_path, formula):
    path = _user_db(tmp_path)
    with pytest.raises(Exception):
        duckreg(formula, _frame(), db_name=path)
    _assert_untouched(tmp_path, path)


@pytest.mark.parametrize("formula", F2_FORMULAS)
def test_direct_scratch_names_are_prefixed(tmp_path, formula):
    """Estimator classes work inside the caller's database without touching generic names."""
    from duckreg.estimators import Duck2SLS, DuckFE, DuckMediation, DuckRegression
    from duckreg.core.vcov import VcovSpec
    from duckreg.utils.formula_parser import FormulaParser

    path = _user_db(tmp_path)
    parsed = FormulaParser().parse(formula)
    with duckdb.connect(str(path)) as con:
        df = _frame()
        con.execute("CREATE TABLE src AS SELECT * FROM df")
    kwargs = dict(db_name=str(path), table_name="src", formula=parsed)
    spec = VcovSpec.build("HC1", has_fixef=bool(parsed.get_fe_names()), is_iv=parsed.has_instruments())
    if parsed.has_mediators():
        model = DuckMediation(outcome="y", exposures=["x"], mediators=["m"], **kwargs)
    elif parsed.has_instruments():
        model = Duck2SLS(seed=1, vcov_spec=spec, **kwargs)
    else:
        model = (DuckFE if parsed.get_fe_names() else DuckRegression)(seed=1, vcov_spec=spec, **kwargs)
    model.fit(se_method="HC1")
    model.close()
    with duckdb.connect(str(path)) as con:
        con.execute("DROP TABLE src")
    _assert_untouched(tmp_path, path)


def test_missing_database_is_still_created_and_kept(tmp_path):
    path = tmp_path / "new.db"
    duckreg("y ~ x", _frame(), db_name=str(path)).close()
    assert path.exists()


# ---------------------------------------------------------------- F3: log of <= 0

def _frame_nonpositive():
    df = _frame()
    df["x0"] = df.x
    df["y0"] = np.exp(df.y / 5)
    df["d"] = df.w
    df.loc[0:9, "x0"] = 0.0
    df.loc[10:14, "x0"] = -1.0
    df.loc[15:21, "y0"] = 0.0
    df.loc[22:24, "d"] = 0.0
    return df


F3_CASES = {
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
        model = duckreg(formula, data, **kwargs)
    return model, [str(w.message) for w in caught if "non-finite" in str(w.message)]


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("backend", FITTERS)
@pytest.mark.parametrize("case", F3_CASES)
def test_non_finite_transforms_are_dropped(case, backend, fitter, tmp_path):
    df = _frame_nonpositive()
    path = tmp_path / "data.parquet"  # DuckDB once folded isnan() away on parquet scans
    df.to_parquet(path)
    kwargs = dict(fitter=fitter, demean_backend=backend, se_method="HC1")
    model, messages = _fit_with_warnings(F3_CASES[case], str(path), **kwargs)
    hand, none = _fit_with_warnings(F3_CASES[case], _finite_rows(df), **kwargs)

    n_bad = len(df) - len(_finite_rows(df))
    assert messages == [
        f"Dropped {n_bad} row(s) with non-finite transformed values "
        "(e.g. log of zero or of a negative number)."
    ]
    assert none == []
    assert model.n_obs == hand.n_obs
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)
    np.testing.assert_allclose(model.results.std_errors, hand.results.std_errors, rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
def test_non_finite_transforms_are_dropped_under_mundlak(fitter):
    df = _frame().iloc[:400].copy()
    df["g"] = np.repeat(np.arange(40), 10)
    df["x0"] = df.x.where(df.g > 1, 0.0)  # whole groups, so the panel stays balanced
    model, messages = _fit_with_warnings("y ~ log(x0) | g", df, fe_method="mundlak", fitter=fitter)
    hand, _ = _fit_with_warnings("y ~ log(x0) | g", df[df.x0 > 0], fe_method="mundlak", fitter=fitter)
    assert len(messages) == 1 and model.n_obs == hand.n_obs == 380
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("formula", ["y ~ x + I(w / d)", "y ~ x + z:log(x0)"])
def test_non_finite_expressions_and_interaction_parts_are_dropped(formula, fitter):
    df = _frame_nonpositive()
    model, messages = _fit_with_warnings(formula, df, fitter=fitter)
    keep = df[df.d != 0] if "I(" in formula else df[df.x0 > 0]
    hand, _ = _fit_with_warnings(formula, keep, fitter=fitter)
    assert model.n_obs == len(keep) and len(messages) == 1
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)
