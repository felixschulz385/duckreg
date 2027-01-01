"""What a formula means: terms, transformations, names and formulas that are errors."""

import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.core.spec import columns, from_formula
from omnireg.utils.formula_parser import FormulaParser
from tests.helpers import fe_frame, lstsq_slopes, transform_frame


ENGINES = ["memory", "duckdb"]


TERM_CASES = {
    "y ~ x + log(x)": lambda d: [d.x, np.log(d.x)],
    "y ~ log(x+1) + log(x+2)": lambda d: [np.log(d.x + 1), np.log(d.x + 2)],
    "y ~ x:z + log(x):z": lambda d: [d.x * d.z, np.log(d.x) * d.z],
    "y ~ log(x):z + x:z": lambda d: [np.log(d.x) * d.z, d.x * d.z],
    "y ~ x*z + log(x)*z": lambda d: [d.x, d.z, np.log(d.x), d.x * d.z, np.log(d.x) * d.z],
    "y ~ x + x": lambda d: [d.x],
    "y ~ x:z + x:z": lambda d: [d.x * d.z],
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fe", [False, True])
@pytest.mark.parametrize("formula", TERM_CASES)
def test_terms_differing_by_transform_are_kept(formula, fe, engine):
    df = transform_frame()
    model = ols(formula + (" | g" if fe else ""), df, engine=engine)
    expected = lstsq_slopes(df.y, TERM_CASES[formula](df), df.g if fe else None)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)
    assert len(set(model.results.coef_names)) == len(expected)


def _coefs(model):
    return dict(zip(model.results.coef_names, np.ravel(model.results.coefficients)))


@pytest.mark.parametrize("engine", ENGINES)
def test_interactions_are_named_as_in_the_formula(engine):
    df = transform_frame()
    assert list(_coefs(ols("y ~ x:z + log(x)", df, engine=engine))) == ["Intercept", "log(x)", "x:z"]
    assert list(_coefs(ols("y ~ x*z + log(x):z", df, engine=engine))) == ["Intercept", "x", "z", "x:z", "log(x):z"]


@pytest.mark.parametrize("engine", ENGINES)
def test_transformed_mediator_of_a_covariate(engine):
    df = transform_frame()
    model = ols("y ~ m + via(log(m))", df, engine=engine)
    eff = model.mediation_results.effects
    a = lstsq_slopes(np.log(df.m), [df.m])
    b = lstsq_slopes(df.y, [df.m, np.log(df.m)])
    np.testing.assert_allclose(eff.direct, [b[1]], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(eff.indirect), [a[1] * b[2]], rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("role", ["instrument", "endogenous"])
def test_iv_with_level_and_log_of_one_column(role, engine):
    df = transform_frame()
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
    expected = lstsq_slopes(df.y, [*exog, fitted])
    model = ols(formula, df, engine=engine)
    np.testing.assert_allclose(np.ravel(model.results.coefficients), expected, rtol=1e-6)


@pytest.mark.parametrize("backend", ["memory", "duckdb"])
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
    df = fe_frame()
    kwargs = dict(engine=backend, vcov="HC1")
    model, hand = ols(formula, df, **kwargs), ols(by_hand, df, **kwargs)
    np.testing.assert_allclose(model.coef(), hand.coef(), rtol=1e-8)
    np.testing.assert_allclose(model.se(), hand.se(), rtol=1e-8)


def test_capital_i_and_names_ending_in_i_still_work():
    df = fe_frame().assign(i=lambda d: d.x)
    np.testing.assert_allclose(ols("y ~ i + I(t > 2)", df).coef(), ols("y ~ x + I(t > 2)", df).coef())


def test_interactions_kept_in_fe_and_duckdb_fitter():
    """x1 * x2 must not be dropped in DuckFE or DuckDB engine."""
    rng = np.random.default_rng(19)
    n_units, n_t = 30, 10
    n = n_units * n_t
    unit = np.repeat(np.arange(n_units), n_t)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    fe = rng.standard_normal(n_units)[unit]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + 2.0 * (x1 * x2) + fe + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit})

    for formula in ("y ~ x1 * x2", "y ~ x1 * x2 | unit"):
        m_np = ols(formula, data=df, vcov="HC1", engine="memory")
        m_db = ols(formula, data=df, vcov="HC1", engine="duckdb")
        assert "x1:x2" in m_np.coef_names_
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_db.se().to_numpy(), m_np.se().to_numpy(), rtol=1e-5)
        assert abs(m_np.coef()["x1:x2"] - 2.0) < 0.15


def test_coef_names_parity_duckdb_vs_numpy():
    """engine='duckdb' and engine='memory' produce identical coef_names_."""
    rng = np.random.default_rng(203)
    n = 200
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "x1": rng.uniform(0.5, 5.0, size=n),
        "x2": rng.normal(size=n),
        "fe": np.repeat(np.arange(10), 20),
    })

    for formula in ("y ~ log(x1) + I(x2^2)", "y ~ log(x1) + I(x2^2) | fe"):
        m_np = ols(formula, data=df, engine="memory")
        m_db = ols(formula, data=df, engine="duckdb")
        assert m_db.coef_names_ == m_np.coef_names_
        np.testing.assert_allclose(m_db.coef().to_numpy(), m_np.coef().to_numpy(), rtol=1e-8)


def test_formula_parser_literals_scinotation_compound_collisions_and_merged_fe():
    """String literals, sci notation, compound transforms, sql_name collisions, JSON merged FE."""
    rng = np.random.default_rng(205)
    n = 120
    df = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.uniform(0.5, 5.0, size=n),
        "x1": rng.uniform(0.5, 3.0, size=n),
        "x2": rng.uniform(0.5, 3.0, size=n),
        "state": rng.choice(["CA", "NY", "TX"], size=n),
        "a": np.where(np.arange(n) < 60, "new_york", "new"),
        "b": np.where(np.arange(n) < 60, "tech", "york_tech"),
    })
    df["y"] = 2.0 * (df["state"] == "CA").astype(float) + 0.5 * np.log(df["x"] + 1e-6) + rng.normal(0, 0.1, size=n)

    # String literal 'CA' must not appear as a source column
    f_lit = FormulaParser().parse("y ~ (state == 'CA') + log(x + 1e-6) + log(x1 + x2)")
    spec_cols = {c for t in from_formula(f_lit, vcov="HC1").exogenous for c in columns(t.expr)}
    assert "CA" not in spec_cols
    assert {"state", "x", "x1", "x2"}.issubset(spec_cols)
    m_lit = ols("y ~ (state == 'CA') + log(x + 1e-6) + log(x1 + x2)", data=df)
    assert np.all(np.isfinite(m_lit.coef().to_numpy()))

    # Colliding expressions must receive distinct sql_names
    f_col = FormulaParser().parse("y ~ I(x + 1) + I(x - 1) + I(x * 2) + I(x / 2)")
    sql_names = f_col.get_covariate_sql_names()
    assert len(sql_names) == len(set(sql_names)) == 4
    m_col = ols("y ~ I(x + 1) + I(x * x)", data=df)
    assert len(m_col.coef()) == 3

    # ("new_york", "tech") and ("new", "york_tech") must remain 2 distinct FE groups
    df_fe = df.copy()
    df_fe["y"] = np.where(df_fe["a"] == "new_york", 100.0, -100.0) + 2.0 * df_fe["x"] + rng.normal(0, 0.1, size=n)
    m_mfe = ols("y ~ x | a^b", data=df_fe, engine="duckdb")
    np.testing.assert_allclose(m_mfe.coef()["x"], 2.0, atol=0.1)


def test_count_column_and_cluster_on_regressor():
    """Regressor named 'count' and clustering on a covariate work cleanly."""
    rng = np.random.default_rng(127)
    n = 300
    fe = np.repeat(np.arange(15), 20)
    cnt = rng.integers(1, 10, size=n).astype(float)
    x1 = rng.standard_normal(n)
    y = 1.0 + 2.0 * cnt + 0.5 * x1 + rng.standard_normal(15)[fe] + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "count": cnt, "x1": x1, "fe": fe})
    df_renamed = df.rename(columns={"count": "cnt_renamed"})

    for formula_c, formula_r in [("y ~ count + x1", "y ~ cnt_renamed + x1"),
                                 ("y ~ count + x1 | fe", "y ~ cnt_renamed + x1 | fe")]:
        for engine in ("memory", "duckdb"):
            mc = ols(formula_c, data=df, vcov="HC1", engine=engine)
            mr = ols(formula_r, data=df_renamed, vcov="HC1", engine=engine)
            assert mc.n_obs == n
            np.testing.assert_allclose(mc.coef().to_numpy(), mr.coef().to_numpy(), rtol=1e-6)
            np.testing.assert_allclose(mc.se().to_numpy(), mr.se().to_numpy(), rtol=1e-6)

    # Clustering on a covariate (both pooled and FE)
    for formula in ("y ~ x1 + count", "y ~ x1 + count | fe"):
        m_np = ols(formula, data=df, vcov={"CRV1": "count"}, engine="memory")
        m_db = ols(formula, data=df, vcov={"CRV1": "count"}, engine="duckdb")
        np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-5)


def test_sql_reserved_keywords_work_across_estimators_and_compression():
    """SQL reserved keywords ('order', 'group') work across OLS, FE, 2SLS, auto-compression."""
    rng = np.random.default_rng(59)
    n_groups, n_t = 20, 10
    n = n_groups * n_t
    grp = np.repeat(np.arange(n_groups), n_t)
    ord_col = rng.standard_normal(n)
    z = rng.standard_normal(n)
    endog = 0.8 * z + 0.3 * ord_col + rng.normal(0.0, 0.3, size=n)
    y = 1.0 + 2.0 * ord_col + 1.5 * endog + rng.standard_normal(n_groups)[grp] + rng.normal(0.0, 0.3, size=n)
    df = pd.DataFrame({"y": y, "order": ord_col, "group": grp, "endog": endog, "z": z})

    for formula in ("y ~ order", "y ~ order | group", "y ~ order | group | (endog ~ z)"):
        for se in ("HC1", {"CRV1": "group"}):
            m_np = ols(formula, data=df, vcov=se, engine="memory", compression="auto")
            m_db = ols(formula, data=df, vcov=se, engine="duckdb", compression="auto")
            np.testing.assert_allclose(m_np.coef().to_numpy(), m_db.coef().to_numpy(), rtol=1e-5)
            np.testing.assert_allclose(m_np.se().to_numpy(), m_db.se().to_numpy(), rtol=1e-4)


def test_sql_reserved_words_across_roles():
    """SQL reserved words ('order', 'group') work as outcome, endog, inst, mediator."""
    rng = np.random.default_rng(204)
    n = 200
    group = rng.normal(size=n)
    x = rng.normal(size=n)
    endog = 0.7 * group + 0.2 * x + rng.normal(0, 0.3, size=n)
    order = 1.5 * endog + 0.5 * x + rng.normal(0, 0.3, size=n)
    df = pd.DataFrame({"order": order, "group": group, "x": x, "endog": endog})

    m_ols = ols("order ~ x + group", data=df, engine="duckdb", vcov="HC1")
    assert "group" in m_ols.coef_names_

    m_iv = ols("order ~ x | | (endog ~ group)", data=df, engine="duckdb", vcov="HC1")
    assert "endog" in m_iv.coef_names_

    m_iv2 = ols("y ~ x | | (order ~ group)", data=df.rename(columns={"endog": "y"}), engine="duckdb")
    assert "order" in m_iv2.coef_names_

    for med_fitter in ("memory", "duckdb"):
        m_med = ols("group ~ x + via(order)", data=df, engine=med_fitter, vcov="HC1")
        assert "order" in m_med.mediation_results.mediator_results


def test_malformed_power_expression_raises_instead_of_hanging():
    """Empty operand around '^' must raise ValueError immediately."""
    parser = FormulaParser()
    for bad in ("y ~ (x^)", "y ~ (^2)"):
        parsed = parser.parse(bad)
        with pytest.raises(ValueError, match="Invalid power expression"):
            from_formula(parsed, vcov="HC1")


def test_formula_parser_rejects_unknown_funcs_and_lags():
    """Reject unknown functions and lags; allow I(x*2) and log/log."""
    parser = FormulaParser()
    with pytest.raises(ValueError, match="Unsupported transform function"):
        parser.parse("y ~ abs(x)")
    with pytest.raises(ValueError, match="Unsupported transform function"):
        parser.parse("y ~ log10(x)")
    with pytest.raises(NotImplementedError, match="Lag/lead"):
        parser.parse("y ~ L.x")

    rng = np.random.default_rng(113)
    n = 200
    x1 = rng.uniform(1.0, 5.0, n)
    x2 = rng.uniform(1.0, 5.0, n)
    y = 1.0 + 2.0 * (x1 * 2.0) + 3.0 * (np.log(x1) / np.log(x2 + 1.0)) + rng.normal(0, 0.05, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    m = ols("y ~ I(x1 * 2) + (log(x1) / log(x2 + 1))", data=df, vcov="HC1")
    assert abs(m.coef().iloc[1] - 2.0) < 0.05
    assert abs(m.coef().iloc[2] - 3.0) < 0.05


def test_multi_outcome_raises_not_implemented():
    """Multi-outcome formulas raise explicitly instead of corrupting output."""
    df = pd.DataFrame({"y1": [1.0, 2.0, 3.0, 4.0], "y2": [2.0, 3.0, 4.0, 5.0], "x": [1.0, 2.0, 1.5, 2.5]})
    with pytest.raises(NotImplementedError, match="Multiple outcome"):
        ols("y1 + y2 ~ x", data=df, vcov="HC1")


def test_combined_via_and_iv_raises_not_implemented():
    """Combining via(...) with IV must raise NotImplementedError."""
    df = pd.DataFrame({
        "y": np.ones(20), "x": np.arange(20, dtype=float),
        "m": np.arange(20, dtype=float), "endog": np.arange(20, dtype=float),
        "z": np.arange(20, dtype=float),
    })
    with pytest.raises(NotImplementedError, match="mediation"):
        ols("y ~ x + via(m) | | (endog ~ z)", data=df)
