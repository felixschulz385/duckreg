"""Lags l(), leads f() and differences d(), against columns built by hand with a merge on (unit, time + k)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols

ENGINES = ["memory", "duckdb"]
PANEL = "~ firm + year"


def make_data(seed=1, n_firms=40, years=12):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"firm": np.repeat(np.arange(n_firms), years), "year": np.tile(np.arange(2000, 2000 + years), n_firms)})
    n = len(df)
    for name in ("x", "z", "w", "m"):
        df[name] = rng.normal(size=n)
    df["x"] += 0.5 * df["w"]
    df["pos"] = rng.uniform(0.5, 3.0, n)
    df["count"] = rng.integers(0, 20, n)
    df["flag"] = rng.random(n) < 0.4
    df["grp"] = rng.choice(["a", "b", "c"], n)
    df["pop"] = rng.integers(1, 5, n)
    df["y"] = df["x"] + 0.3 * df["z"] + df["m"] + rng.normal(size=n)
    # unbalanced with gaps, and shuffled
    return df.sample(frac=0.85, random_state=seed).reset_index(drop=True)


def lag(df, column, k, unit="firm", time="year"):
    """The value of ``column`` at time t - k, by hand."""
    source = df[[unit, time, column]].dropna(subset=[unit, time]).copy()
    source[time] = source[time] + k
    out = df[[unit, time]].merge(source, on=[unit, time], how="left")
    assert len(out) == len(df)
    values = out[column]
    if values.dtype == object:
        values = values.astype(float)
    return values.to_numpy(float)


def by_hand(df):
    df = df.copy()
    for column in ("x", "y", "z", "m", "count", "flag", "pos"):
        for k in range(-2, 4):
            df[f"{column}_{k}"] = lag(df, column, k)
    return df


DF = make_data()
HAND = by_hand(DF)


def same(got, want, names=None):
    assert got.n_obs == want.n_obs
    a, b = got.results, want.results
    if names:
        assert a.coef_names == names
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-8, atol=1e-10)


def hand_name(column, k):
    return f"I({column}_{k})" if k >= 0 else f"I({column}_{k})"


# (formula with lags, the same model on columns built by hand, coefficient names)
CASES = [
    ("y ~ l(x)", "y ~ x_1", ["Intercept", "l(x)"]),
    ("y ~ l(x, 1:3)", "y ~ x_1 + x_2 + x_3", ["Intercept", "l(x, 1)", "l(x, 2)", "l(x, 3)"]),
    ("y ~ l(x, -2:2)", "y ~ x_-2 + x_-1 + x + x_1 + x_2", None),
    ("y ~ l(x, c(1, 3)) + f(x, 2)", "y ~ x_1 + x_3 + x_-2", ["Intercept", "l(x, 1)", "l(x, 3)", "f(x, 2)"]),
    ("y ~ l(x, 0) + f(x) + f(x, -1)", "y ~ x + x_-1 + x_1", ["Intercept", "l(x, 0)", "f(x)", "f(x, -1)"]),
    ("y ~ d(x) + d(z, 2)", "y ~ I(x - x_1) + I(z - z_2)", ["Intercept", "d(x)", "d(z, 2)"]),
    ("y ~ l(count) + d(flag) + l(x, 2)", "y ~ count_1 + I(flag - flag_1) + x_2", None),
    ("l(y) ~ x", "y_1 ~ x", ["Intercept", "x"]),
    ("d(y) ~ l(x) + w | firm + year", "I(y - y_1) ~ x_1 + w | firm + year", ["l(x)", "w"]),
    ("y ~ l(log(pos)) + l(x^2) + l(I(x*z), 2)", "y ~ I(log(pos_1)) + I(x_1^2) + I(x_2 * z_2)",
     ["Intercept", "l(log(pos))", "l(x^2)", "l(I(x*z), 2)"]),
    ("y ~ l(x):w + w*d(z)", "y ~ x_1:w + w*I(z - z_1)", ["Intercept", "w", "d(z)", "l(x):w", "w:d(z)"]),
    ("y ~ i(grp, l(x)) + d(z)", "y ~ i(grp, x_1) + I(z - z_1)", None),
    ("y ~ w + i(grp) + l(x) | firm", "y ~ w + i(grp) + x_1 | firm", None),
    ("y ~ w | firm | d(x) ~ l(z, 1:2)", "y ~ w | firm | I(x - x_1) ~ z_1 + z_2", ["w", "d(x)"]),
    ("y ~ w | l(x) ~ z + l(z)", "y ~ w | x_1 ~ z + z_1", ["Intercept", "w", "l(x)"]),
]


def run_by_hand(formula, **kwargs):
    # `x_-2` is no name in a formula
    data = HAND.rename(columns=lambda c: c.replace("_-", "_m"))
    return ols(formula.replace("_-", "_m"), data, **kwargs)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("formula, hand, names", CASES)
def test_matches_columns_built_by_hand(formula, hand, names, engine):
    got = ols(formula, DF, panel=PANEL, engine=engine)
    same(got, run_by_hand(hand, engine=engine), names)
    assert got.resolved_engine == engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("options", [
    {"vcov": "~ firm + year"}, {"vcov": "iid", "weights": "~ pop"},
    {"weights": "~ pop", "weights_type": "fweights"}, {"compression": -1},
])
def test_options(options, engine):
    got = ols("y ~ l(x, 1:2) | firm", DF, panel=PANEL, engine=engine, **options)
    same(got, ols("y ~ x_1 + x_2 | firm", HAND, engine=engine, **options))


@pytest.mark.parametrize("engine", ENGINES)
def test_mediation(engine):
    got = ols("y ~ l(x) + via(d(m)) | firm", DF, panel=PANEL, engine=engine)
    want = ols("y ~ x_1 + via(I(m - m_1)) | firm", HAND, engine=engine)
    assert got.n_obs == want.n_obs
    a, b = got.mediation_results.effects, want.mediation_results.effects
    assert a.exposure_names == ["l(x)"] and a.mediator_names == ["d(m)"]
    np.testing.assert_allclose(a.indirect, b.indirect, rtol=1e-8)
    np.testing.assert_allclose(a.indirect_se, b.indirect_se, rtol=1e-8)
    assert "Panel    : firm + year" in got.summary()


@pytest.mark.parametrize("engine", ENGINES)
def test_subset_keeps_the_lag_from_outside(engine):
    got = ols("y ~ l(x)", DF, panel=PANEL, subset="~ year >= 2005", engine=engine)
    same(got, ols("y ~ x_1", HAND, subset="~ year >= 2005", engine=engine))
    assert got.n_obs > ols("y ~ l(x)", DF[DF.year >= 2005], panel=PANEL, engine=engine).n_obs


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_values_elsewhere_do_not_remove_the_source(engine):
    df = DF.copy()
    df["extra"] = pd.array(np.where(np.arange(len(df)) % 4 == 0, None, np.arange(len(df)) % 7), dtype="Int64")
    df["xi"] = pd.array(df["count"], dtype="Int64")
    df.loc[::9, "xi"] = pd.NA
    hand = HAND.assign(extra=df["extra"], xi_1=lag(df.assign(xi=df.xi.astype(float)), "xi", 1))
    got = ols("y ~ l(xi) + extra", df, panel=PANEL, engine=engine)
    same(got, ols("y ~ xi_1 + extra", hand, engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_unit_or_time(engine):
    df = DF.astype({"firm": float, "year": float})
    df.loc[::11, "firm"] = np.nan
    df.loc[::13, "year"] = np.nan
    hand = df.assign(x_1=lag(df, "x", 1))
    same(ols("y ~ l(x)", df, panel=PANEL, engine=engine), ols("y ~ x_1", hand, engine=engine))
    # rows without a unit still count where no lag is needed
    assert ols("y ~ x", df, panel=PANEL, engine=engine).n_obs == len(df)


@pytest.mark.parametrize("engine", ENGINES)
def test_text_units_and_names_l_f_d(engine):
    df = DF.rename(columns={"x": "l", "z": "f", "w": "d"}).assign(firm=lambda t: "f" + t.firm.astype(str))
    got = ols("y ~ l(l) + d(f) + d", df, panel=PANEL, engine=engine)
    same(got, ols("y ~ x_1 + I(z - z_1) + w", HAND, engine=engine), ["Intercept", "d", "l(l)", "d(f)"]
         if got.results.coef_names[1] == "d" else ["Intercept", "l(l)", "d(f)", "d"])
    same(ols("y ~ l + f + d", df, panel=PANEL, engine=engine), ols("y ~ x + z + w", HAND, engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_hypothesis_tests_use_the_names(engine):
    fit = ols("y ~ l(x, 1:3) + d(z)", DF, panel=PANEL, engine=engine)
    want = ols("y ~ x_1 + x_2 + x_3 + I(z - z_1)", HAND, engine=engine)
    joint = fit.test("l(x, 1) = 0, l(x, 2) = 0, l(x, 3) = 0")
    other = want.test("x_1 = 0, x_2 = 0, x_3 = 0")
    assert joint.statistic.item() == pytest.approx(other.statistic.item())
    assert fit.test("l(x, 1) = d(z)").estimate.item() == pytest.approx(want.test("x_1 = `z - z_1`").estimate.item())


def test_panel_is_named_in_the_output():
    fit = ols("y ~ l(x)", DF, panel=PANEL)
    assert fit.as_dict()["model_spec"]["panel"] == "firm + year"
    assert "Panel: firm + year" in fit.summary()
    plain = ols("y ~ x", DF)
    assert "panel" not in plain.as_dict()["model_spec"] and "Panel" not in plain.summary()


@pytest.mark.parametrize("source", ["pandas", "arrow", "parquet", "small"])
def test_sources(source, tmp_path):
    pa = pytest.importorskip("pyarrow")
    data, kwargs = DF, {}
    if source == "arrow":
        data = pa.Table.from_pandas(DF)
    elif source == "parquet":
        data = tmp_path / "data.parquet"
        DF.to_parquet(data)
    elif source == "small":
        kwargs = {"memory_limit": "100MB", "engine": "duckdb"}
    same(ols("y ~ l(x, 1:2) | firm", data, panel=PANEL, **kwargs), ols("y ~ x_1 + x_2 | firm", HAND))


@pytest.mark.parametrize("formula", ["y ~ l(x)", "y ~ l(grp)"])
def test_no_temporary_table_is_left(formula, tmp_path):
    import duckdb

    from omnireg import _core
    from omnireg.core.spec import from_formula, to_json
    from omnireg.utils.formula_parser import FormulaParser

    spec = to_json(from_formula(FormulaParser().parse(formula), vcov="iid", panel=PANEL))
    con = duckdb.connect()
    con.register("data", DF)
    try:
        _core.fit(con, "data", spec, "{}")
    except ValueError as error:
        assert "numeric" in str(error)
    assert con.execute("SELECT count(*) FROM duckdb_tables() WHERE temporary").fetchone()[0] == 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("change, formula, kwargs, match", [
    (None, "y ~ l(x)", {"panel": None}, "panel='~ firm \\+ year'"),
    (None, "y ~ l(x)", {"panel": "~ firm"}, "two columns"),
    (None, "y ~ l(x)", {"panel": "firm + year"}, "two columns"),
    (None, "y ~ l(x)", {"panel": "~ firm^grp + year"}, "two columns"),
    (None, "y ~ l(x)", {"panel": "~ firm + nothing"}, "nothing"),
    ("duplicate", "y ~ l(x)", {}, "in several rows"),
    ("fraction", "y ~ l(x)", {}, "whole numbers"),
    ("date", "y ~ l(x)", {}, "whole numbers"),
    ("text", "y ~ l(x)", {}, "whole numbers"),
    ("even", "y ~ d(x)", {}, "no row is left.*d\\(x\\)"),
    (None, "y ~ x | l(w)", {}, "fixed effects"),
    (None, "y ~ x", {"vcov": "~ l(w)"}, "not supported in vcov"),
    (None, "y ~ x", {"weights": "~ l(pop)"}, "not supported in weights"),
    (None, "y ~ x", {"subset": "~ l(x) > 0"}, "not supported in subset"),
    (None, "y ~ x", {"subset": "l(x) > 0"}, "not supported in subset"),
    (None, "l(y, 1:2) ~ x", {}, "only one shift"),
    (None, "y ~ x + via(l(m, 1:2))", {}, "only one shift"),
    (None, "y ~ l(x, 1:2):w", {}, "one shift only"),
    (None, "y ~ l(l(x))", {}, "numeric column or an expression"),
    (None, "y ~ log(l(x))", {}, "inside another expression"),
    (None, "y ~ l(i(grp))", {}, "numeric column or an expression"),
    (None, "y ~ l(abs(x))", {}, "Unsupported transform function"),
    (None, "y ~ l(grp)", {}, "numeric"),
    (None, "y ~ l(x, 1.5)", {}, "whole numbers"),
    (None, "y ~ L.x", {}, "l\\(x\\) for a lag"),
])
def test_errors(change, formula, kwargs, match, engine):
    df = DF
    if change == "duplicate":
        df = pd.concat([DF, DF.iloc[:1]])
    elif change == "fraction":
        df = DF.assign(year=DF.year + 0.5)
    elif change == "date":
        df = DF.assign(year=pd.to_datetime(DF.year, format="%Y"))
    elif change == "text":
        df = DF.assign(year=DF.year.astype(str))
    elif change == "even":
        df = DF.assign(year=DF.year * 2)
    with warnings.catch_warnings(), pytest.raises((ValueError, NotImplementedError), match=match):
        warnings.simplefilter("ignore")
        ols(formula, df, engine=engine, **{"panel": PANEL, **kwargs})


def test_duplicates_do_not_matter_without_a_shift():
    df = pd.concat([DF, DF.iloc[:1]])
    assert ols("y ~ l(x, 0)", df, panel=PANEL).n_obs == len(df)


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_lags_raise_no_warning(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ols("y ~ d(x) + l(log(pos))", DF, panel=PANEL, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_matches_pyfixest(engine):
    pf = pytest.importorskip("pyfixest")
    theirs = pf.feols("y ~ x_1 + x_2 | firm", data=HAND, vcov={"CRV1": "firm"})
    ours = ols("y ~ l(x, 1:2) | firm", DF, panel=PANEL, vcov="~ firm", engine=engine)
    np.testing.assert_allclose(ours.results.coefficients, theirs.coef().to_numpy(), rtol=1e-6)
