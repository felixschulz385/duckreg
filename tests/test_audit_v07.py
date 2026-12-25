"""Regression tests for audit batch v07-1."""
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest

from duckreg import duckreg
from duckreg.core.fitters.base import _resolve_vcov_spec
from duckreg.core.vcov import parse_vcov_specification
from duckreg.utils.resources import available_cpus, detect_memory_cap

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


def _ln_zero_raises():
    """DuckDB 1.x raises on ln(0); 2.x returns -inf."""
    try:
        duckdb.sql("SELECT ln(0::DOUBLE)").fetchall()
    except duckdb.Error:
        return True
    return False


LN_ZERO_RAISES = _ln_zero_raises()


def _assert_duckdb_rejects(formula, data, **kwargs):
    with pytest.raises(duckdb.Error):
        duckreg(formula, data, **kwargs)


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
    if LN_ZERO_RAISES:
        return _assert_duckdb_rejects(F3_CASES[case], str(path), **kwargs)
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
    if LN_ZERO_RAISES:
        return _assert_duckdb_rejects("y ~ log(x0) | g", df, fe_method="mundlak", fitter=fitter)
    model, messages = _fit_with_warnings("y ~ log(x0) | g", df, fe_method="mundlak", fitter=fitter)
    hand, _ = _fit_with_warnings("y ~ log(x0) | g", df[df.x0 > 0], fe_method="mundlak", fitter=fitter)
    assert len(messages) == 1 and model.n_obs == hand.n_obs == 380
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("formula", ["y ~ x + I(w / d)", "y ~ x + z:log(x0)"])
def test_non_finite_expressions_and_interaction_parts_are_dropped(formula, fitter):
    df = _frame_nonpositive()
    if LN_ZERO_RAISES and "log(" in formula:
        return _assert_duckdb_rejects(formula, df, fitter=fitter)
    model, messages = _fit_with_warnings(formula, df, fitter=fitter)
    keep = df[df.d != 0] if "I(" in formula else df[df.x0 > 0]
    hand, _ = _fit_with_warnings(formula, keep, fitter=fitter)
    assert model.n_obs == len(keep) and len(messages) == 1
    np.testing.assert_allclose(model.results.coefficients, hand.results.coefficients, rtol=1e-6)


# ---------------------------------------------------------------- F4: Cov(A, B)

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
    small-sample factor, read off duckreg's own per-equation slope variances.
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


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("fe", [False, True])
@pytest.mark.parametrize("clusters", [["g1"], ["g1", "g2"]])
@pytest.mark.parametrize("mediators", [["m1"], ["m1", "m2"]])
def test_clustered_mediation_se_matches_stacked_influence(mediators, clusters, fe, fitter):
    df = _frame_clustered()
    formula = f"y ~ x + via({', '.join(mediators)})" + (" | fe" if fe else "")
    model = duckreg(formula, df, se_method={"CRV1": " + ".join(clusters)}, fitter=fitter)
    eff = model.mediation_results.effects
    indirect, total_indirect, total = _stacked_effects_se(df, mediators, clusters, fe, model)
    np.testing.assert_allclose(np.ravel(eff.indirect_se), indirect, rtol=1e-6)
    np.testing.assert_allclose(eff.total_indirect_se, [total_indirect], rtol=1e-6)
    np.testing.assert_allclose(eff.total_se, [total], rtol=1e-6)


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("se_method", ["iid", "HC1"])
def test_unclustered_mediation_se_has_no_cross_equation_term(se_method, fitter):
    df = _frame_clustered()
    model = duckreg("y ~ x + via(m1)", df, se_method=se_method, fitter=fitter)
    res, eff = model.mediation_results, model.mediation_results.effects
    med, out = res.mediator_results["m1"], res.outcome_result
    a, b = med.coefficients.flat[1], out.coefficients.flat[2]
    expected = np.sqrt(b**2 * med.vcov[1, 1] + a**2 * out.vcov[2, 2])
    np.testing.assert_allclose(np.ravel(eff.indirect_se), [expected], rtol=1e-10)


# ---------------------------------------------------------------- F5: integer products

@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("fe", ["", " | g"])
@pytest.mark.parametrize("formula", ["y ~ big:big2", "y ~ i8*i8b", "y ~ i8^2", "y ~ big^2"])
def test_integer_products_do_not_overflow(formula, fe, fitter):
    r = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({
        "g": r.integers(0, 10, n),
        "big": r.integers(50_000, 100_000, n).astype("int32"),
        "big2": r.integers(50_000, 100_000, n).astype("int32"),
        "i8": r.integers(-120, 120, n).astype("int8"),
        "i8b": r.integers(-120, 120, n).astype("int8"),
        "y": r.normal(size=n),
    })
    wide = df.astype("float64")
    cols = {
        "y ~ big:big2": [wide.big * wide.big2],
        "y ~ i8*i8b": [wide.i8, wide.i8b, wide.i8 * wide.i8b],
        "y ~ i8^2": [wide.i8 ** 2],
        "y ~ big^2": [wide.big ** 2],
    }[formula]
    model = duckreg(formula + fe, df, fitter=fitter)
    got = np.ravel(model.results.coefficients)[0 if fe else 1:]
    expected = _ols(df.y, cols, df.g if fe else None)[0 if fe else 1:]
    np.testing.assert_allclose(got, expected, rtol=1e-6)


# ---------------------------------------------------------------- F6: Slurm memory 0

@pytest.mark.parametrize("env", [
    {"SLURM_MEM_PER_NODE": "0"},
    {"SLURM_MEM_PER_CPU": "0", "SLURM_CPUS_PER_TASK": "4"},
])
def test_slurm_memory_zero_sets_no_cap(env, tmp_path):
    assert detect_memory_cap(str(tmp_path), env) == detect_memory_cap(str(tmp_path), {})


# ---------------------------------------------------------------- F7: inputs

def _write_arrow(df, path, kind):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import feather
    table = pa.Table.from_pandas(df, preserve_index=False)
    if kind == "feather":
        feather.write_feather(table, path)
    else:
        writer = pa.ipc.new_file if kind == "file" else pa.ipc.new_stream
        with writer(str(path), table.schema) as sink:
            sink.write_table(table)


@pytest.mark.parametrize("kind", ["feather", "file", "stream", "relation"])
def test_arrow_files_and_foreign_relations(kind, tmp_path):
    df = _frame()
    if kind == "relation":
        con = duckdb.connect()
        con.register("src", df)
        data = con.sql("SELECT * FROM src")
    else:
        data = tmp_path / ("d.feather" if kind == "feather" else "d.arrow")
        _write_arrow(df, data, kind)
    model = duckreg("y ~ x | g", data)
    expected = duckreg("y ~ x | g", df)
    np.testing.assert_allclose(model.results.coefficients, expected.results.coefficients)
    assert model.n_obs == len(df)
    assert model._source_n_rows == expected._source_n_rows == len(df)  # sizes the resource plan


def test_arrow_file_without_pyarrow_names_the_package(tmp_path, monkeypatch):
    path = tmp_path / "d.arrow"
    path.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match="'pyarrow'"):
        duckreg("y ~ x", path)


# ---------------------------------------------------------------- F9: two-way warning

def _twoway_warns(seed, scale, fitter):
    r = np.random.default_rng(seed)
    n = 60
    df = pd.DataFrame({
        "x": r.normal(size=n) * scale,
        "c1": r.integers(0, 4, n),
        "c2": r.integers(0, 4, n),
        "y": r.normal(size=n),
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        duckreg("y ~ x", df, se_method={"CRV1": "c1 + c2"}, fitter=fitter)
    return any("positive semi-definite" in str(w.message) for w in caught)


@pytest.mark.parametrize("fitter", FITTERS)
def test_twoway_psd_warning_does_not_depend_on_units(fitter):
    seeds = range(30)
    base = [_twoway_warns(s, 1.0, fitter) for s in seeds]
    assert any(base) and not all(base)
    for scale in (1e6, 1e-6):
        assert [_twoway_warns(s, scale, fitter) for s in seeds] == base


# ---------------------------------------------------------------- F12: compression

def _discrete_frame(n, seed=4):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "q": r.integers(1, 6, n),
        "d": r.integers(0, 2, n),
        "c": r.uniform(1, 2, n),
        "cl": r.integers(0, 30, n),
    })
    df["y"] = np.log(df.q) + df.d + r.normal(size=n)
    return df


@pytest.mark.parametrize("fitter", FITTERS)
@pytest.mark.parametrize("n", [2_000, 250_000])  # above 200k rows the sample is by block
@pytest.mark.parametrize("formula", ["y ~ log(q) + d", "y ~ I(q == 3) + d", "y ~ q:d"])
def test_discrete_transforms_are_compressed(formula, n, fitter):
    df = _discrete_frame(n)
    se = {"CRV1": "cl"}
    model = duckreg(formula, df, se_method=se, fitter=fitter)
    full = duckreg(formula, df, se_method=se, fitter=fitter, compression=-1)
    assert model.resolved_compression is None
    assert model.n_compressed_rows < 400
    np.testing.assert_allclose(model.results.coefficients, full.results.coefficients, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(model.results.std_errors, full.results.std_errors, rtol=1e-10)


@pytest.mark.parametrize("n", [2_000, 250_000])
@pytest.mark.parametrize("formula", ["y ~ log(c) + d", "y ~ I(c * 2) + d", "y ~ c:d"])
def test_continuous_transforms_are_not_compressed(formula, n):
    df = _discrete_frame(n)
    df["d"] = 1
    model = duckreg(formula, df)
    assert model.resolved_compression == -1


# ---------------------------------------------------------------- F13: row count threads

def test_available_cpus_respects_slurm():
    assert available_cpus({"SLURM_CPUS_PER_TASK": "1"}) == 1
    assert available_cpus({"SLURM_CPUS_PER_TASK": "100000"}) == available_cpus({})


# ---------------------------------------------------------------- F14: bare CRV1

@pytest.mark.parametrize("se", ["CRV1", {"CRV1": ""}, {"CRV1": "  "}])
@pytest.mark.parametrize("formula", ["y ~ d", "y ~ d | q", "y ~ d + via(c)"])
def test_bare_crv1_is_rejected_with_the_right_form(formula, se):
    with pytest.raises(ValueError, match=r"\{'CRV1': 'cluster_col'\}"):
        duckreg(formula, _discrete_frame(500), se_method=se)


def test_bare_crv1_works_with_a_separate_cluster():
    assert parse_vcov_specification("CRV1", has_cluster_col=True)[3] is None
    assert _resolve_vcov_spec(None, "CRV1", None, has_clusters=True).is_clustered


# ---------------------------------------------------------------------------
# Transformed fixed effects
# ---------------------------------------------------------------------------

def _fe_frame():
    rng = np.random.default_rng(3)
    n = 800
    g, t = rng.integers(1, 9, n), rng.integers(0, 5, n)
    df = pd.DataFrame({"g": g, "t": t, "z": rng.normal(size=n), "m": rng.normal(size=n)})
    df["x"] = df.z + 0.3 * g + rng.normal(size=n)
    df["y"] = df.x + 0.5 * df.m + g + 0.2 * t + rng.normal(size=n)
    return df.assign(lg=np.log(g), big=(g > 3).astype(int), mod=g % 3)


@pytest.mark.parametrize("backend", ["numpy", "duckdb"])
@pytest.mark.parametrize("formula, by_hand", [
    ("y ~ x | log(g)", "y ~ x | lg"),
    ("y ~ x | I(g > 3) + t", "y ~ x | big + t"),
    ("y ~ x | (g > 3)", "y ~ x | big"),
    ("y ~ x | I(g % 3) + t", "y ~ x | mod + t"),
    ("y ~ x | I(g > 3) + g", "y ~ x | big + g"),
    ("y ~ x | t + I(t > 2) + log(g)", "y ~ x | t + lg"),
    ("y ~ 1 | I(g > 3) + g | (x ~ z)", "y ~ 1 | g | (x ~ z)"),
    ("y ~ x + via(m) | log(g) + t", "y ~ x + via(m) | lg + t"),
    ("y ~ x | log(g)^t", "y ~ x | g^t"),
    ("y ~ 1 | log(g)^t | (x ~ z)", "y ~ 1 | g^t | (x ~ z)"),
    ("y ~ x + via(m) | log(g)^t", "y ~ x + via(m) | g^t"),
])
def test_transformed_fixed_effects_match_a_column_made_by_hand(formula, by_hand, backend):
    df = _fe_frame()
    kwargs = dict(fitter=backend, demean_backend=backend, se_method="HC1")
    model, hand = duckreg(formula, df, **kwargs), duckreg(by_hand, df, **kwargs)
    np.testing.assert_allclose(model.coef(), hand.coef(), rtol=1e-8)
    np.testing.assert_allclose(model.se(), hand.se(), rtol=1e-8)


@pytest.mark.parametrize("formula", ["y ~ x | log(g0)", "y ~ x | log(g0)^t", "y ~ 1 | log(g0) | (x ~ z)"])
def test_non_finite_fixed_effect_levels_are_dropped(formula):
    df = _fe_frame()
    df["g0"] = df.g - 2  # -1 and 0 have no logarithm
    if LN_ZERO_RAISES:
        return _assert_duckdb_rejects(formula, df)
    model, messages = _fit_with_warnings(formula, df)
    hand, _ = _fit_with_warnings(formula, df[df.g0 > 0])
    assert len(messages) == 1 and f"{(df.g0 <= 0).sum()} row" in messages[0]
    assert model.n_obs == hand.n_obs == (df.g0 > 0).sum()
    np.testing.assert_allclose(model.coef(), hand.coef(), rtol=1e-8)
    np.testing.assert_allclose(model.se(), hand.se(), rtol=1e-8)


@pytest.mark.parametrize("formula", [
    "y ~ x + i(t)", "y ~ i(t, x)", "y ~ i(t, ref=1)", "y ~ i (t)", "y ~ x*i(t)", "y ~ x:i(t)", "y ~ I(i(t))",
    "y ~ x | i(g)", "y ~ 1 | g | (x ~ i(t))", "y ~ x + via(i(m))",
])
def test_factor_syntax_is_rejected_not_read_as_a_number(formula):
    with pytest.raises(NotImplementedError, match="Factor variables"):
        duckreg(formula, _fe_frame())


def test_capital_i_and_names_ending_in_i_still_work():
    df = _fe_frame().assign(i=lambda d: d.x)
    np.testing.assert_allclose(duckreg("y ~ i + I(t > 2)", df).coef(), duckreg("y ~ x + I(t > 2)", df).coef())
