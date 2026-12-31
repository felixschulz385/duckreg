"""Factor variables: i(), C() and text columns, against hand-made 0/1 columns and pyfixest."""

import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols

RNG = np.random.default_rng(5)


def _frame(n=1200):
    df = pd.DataFrame({
        "x": RNG.normal(size=n), "z": RNG.normal(size=n), "w": RNG.normal(size=n),
        "firm": RNG.integers(0, 40, n), "year": RNG.integers(1998, 2003, n),
        "region": RNG.choice(["north", "south's", "Übersee", "a::b c", "North"], n),
        "flag": RNG.random(n) < 0.4,
    })
    df["day"] = pd.Timestamp("2020-02-27") + pd.to_timedelta(RNG.integers(0, 4, n), unit="D")
    df["cat"] = pd.Categorical(df.region, categories=[*sorted(df.region.unique()), "unused"])
    df["gappy"] = df.year.where(RNG.random(n) > 0.1).astype(float)
    df["treated"] = (df.firm < 20).astype(int)
    df["event"] = df.year - 2000
    df["d"] = df.z + 0.2 * (df.year - 2000) + df.w + RNG.normal(size=n)
    df["y"] = df.x + df.d + 0.3 * (df.year == 2001) + 0.2 * df.treated * df.event + df.region.str.len() / 9 + df.w
    df["y"] += df.firm / 20 + RNG.normal(size=n)
    return df


DF = _frame()


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    out = tmp_path_factory.mktemp("factor") / "data.parquet"
    DF.drop(columns="cat").to_parquet(out)
    return str(out)


def _by_hand(df, col, levels, label=str, times=None, names=None):
    """0/1 columns d0, d1, ... and the names that the package gives them."""
    out = df.copy()
    for i, level in enumerate(levels):
        out[f"d{i}"] = (df[col] == level).astype(float) * (1 if times is None else df[times])
    suffix = "" if times is None else f":{times}"
    return out, " + ".join(f"d{i}" for i in range(len(levels))), [f"{col}::{label(v)}{suffix}" for v in levels]


def _same(got, want, names, rtol=1e-7):
    assert [n for n in got.coef().index if "::" in n] == names
    np.testing.assert_allclose(got.coef().to_numpy(), want.coef().to_numpy(), rtol=rtol, atol=1e-9)
    np.testing.assert_allclose(got.se().to_numpy(), want.se().to_numpy(), rtol=rtol, atol=1e-9)


YEARS = [1998, 1999, 2000, 2001, 2002]
REGIONS = sorted(DF.region.unique())
CASES = [
    ("i(year)", "year", YEARS[1:], str, None),
    ("C(year)", "year", YEARS[1:], str, None),
    ("i (year, ref = 2000)", "year", [1998, 1999, 2001, 2002], str, None),
    ("i(event, ref=-1)", "event", [-2, 0, 1, 2], str, None),
    ("i(year, z)", "year", YEARS, str, "z"),
    ("i(year, z, ref=2000)", "year", [1998, 1999, 2001, 2002], str, "z"),
    ("i(gappy)", "gappy", YEARS[1:], lambda v: str(int(v)), None),
    ("i(flag)", "flag", [True], lambda v: str(v).lower(), None),
    ("i(flag, ref=true)", "flag", [False], lambda v: str(v).lower(), None),
    ("region", "region", REGIONS[1:], str, None),
    ("i(region, ref='south''s')", "region", [r for r in REGIONS if r != "south's"], str, None),
    ('i(region, ref="a::b c")', "region", [r for r in REGIONS if r != "a::b c"], str, None),
    ("i(day)", "day", sorted(DF.day.unique())[1:], lambda v: str(v)[:10], None),
]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("effects", ["", " | firm"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_matches_columns_made_by_hand(case, effects, engine, path):
    term, col, levels, label, times = case
    data = DF.dropna(subset=[col])
    hand, columns, names = _by_hand(data, col, levels, label, times)
    want = ols(f"y ~ x + {columns} + w{effects}", hand, se_method={"CRV1": "firm"})
    for source in (DF, path):
        got = ols(f"y ~ x + {term} + w{effects}", source, se_method={"CRV1": "firm"}, engine=engine)
        assert got.n_obs == len(data)
        _same(got, want, names)
        assert list(got.coef().index)[-1] == "w" and "x" in got.coef().index[:2]


@pytest.mark.parametrize("engine", ["auto", "memory", "duckdb"])
def test_category_with_an_unused_level(engine):
    hand, columns, names = _by_hand(DF, "cat", REGIONS[1:])
    _same(ols("y ~ x + cat", DF, engine=engine), ols(f"y ~ x + {columns}", hand), names)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_category_of_numbers_is_no_text(engine):
    df = DF.assign(num=pd.Categorical(DF.event * 10))
    got = ols("y ~ x + i(num)", df, engine=engine)
    assert [n for n in got.coef().index if "::" in n] == ["num::-10", "num::0", "num::10", "num::20"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_one_factor_keeps_all_levels_without_a_constant(engine):
    got = ols("y ~ i(year) + region - 1", DF, engine=engine)
    hand, columns, names = _by_hand(DF, "year", YEARS)
    regions = [f"r{i}" for i in range(1, len(REGIONS))]
    for name, region in zip(regions, REGIONS[1:]):
        hand[name] = (hand.region == region).astype(float)
    second = ols(f"y ~ {columns} + {' + '.join(regions)} - 1", hand, engine=engine)
    assert list(got.coef().index) == names + [f"region::{r}" for r in REGIONS[1:]]
    np.testing.assert_allclose(got.coef(), second.coef(), rtol=1e-8)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_levels_come_from_the_rows_of_the_model(engine):
    df = DF.assign(x=DF.x.where(DF.year != 1999))
    got = ols("y ~ x + i(year)", df, subset="year > 1998", engine=engine)
    assert [n for n in got.coef().index if "::" in n] == ["year::2001", "year::2002"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_factor_inside_a_fixed_effect_is_dropped(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = ols("y ~ x + i(treated) | firm", DF, engine=engine)
    assert list(got.coef().index) == ["x"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_mundlak(engine):
    n, t = 60, 5
    df = pd.DataFrame({"unit": np.repeat(np.arange(n), t), "t": np.tile(np.arange(t), n), "x": RNG.normal(size=n * t)})
    df["g"] = RNG.integers(0, 3, n * t)
    df["y"] = df.x + df.g + df.unit / 9 + RNG.normal(size=n * t)
    got = ols("y ~ x + i(g) | unit", df, fe_method="mundlak", engine=engine).coef()
    want = ols("y ~ x + i(g) | unit", df, engine=engine).coef()
    np.testing.assert_allclose(got[want.index], want, rtol=1e-7)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("ours, theirs", [
    ("y ~ x + i(year, ref=2000)", None),
    ("y ~ x + i(year, ref=2000) | firm", None),
    ("y ~ x + i(event, treated, ref=-1) | firm + year", None),
    ("y ~ i(year, ref=2000) | firm | d ~ z", "y ~ i(year, ref=2000) | firm | d ~ z"),
])
def test_matches_pyfixest(ours, theirs, engine):
    pf = pytest.importorskip("pyfixest")
    want = pf.feols(theirs or ours, DF, vcov={"CRV1": "firm"})
    if theirs:
        ours = ours.replace("d ~ z", "(d ~ z)")
    got = ols(ours, DF, se_method={"CRV1": "firm"}, engine=engine)
    # pyfixest may order and name the terms differently
    np.testing.assert_allclose(np.sort(got.coef()), np.sort(want.coef()), rtol=1e-6)
    np.testing.assert_allclose(np.sort(got.se()), np.sort(want.se()), rtol=1e-5)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("term, levels, times", [("i(year)", YEARS[1:], None), ("i(year, z)", YEARS, "z")])
def test_factor_as_instrument(term, levels, times, engine, path):
    hand, columns, names = _by_hand(DF, "year", levels, times=times)
    want = ols(f"y ~ x | firm | (d ~ {columns})", hand, engine=engine)
    for source in (DF, path):
        got = ols(f"y ~ x + region | firm | (d ~ {term})", source, engine=engine)
        assert got.instrument_vars == names
        assert got.exogenous_vars == ["x"] + [f"region::{r}" for r in REGIONS[1:]]
        got = ols(f"y ~ x | firm | (d ~ {term})", source, engine=engine)
        np.testing.assert_allclose(got.coef(), want.coef(), rtol=1e-7)
        np.testing.assert_allclose(got.se(), want.se(), rtol=1e-7)


def test_enough_instruments_is_judged_by_levels():
    with pytest.raises(ValueError, match=r"Number of instruments \(1\)"):
        ols("y ~ 1 | firm | (d + x ~ i(flag))", DF)
    ols("y ~ 1 | firm | (d + x ~ i(year))", DF)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_compressed_rows_have_a_column_per_level(engine):
    got = ols("y ~ i(year) + i(flag)", DF, engine=engine, retain_compressed=True, compression=None)
    assert {"year::1999", "year::2002", "flag::true"} <= set(got.df_compressed.columns)
    assert got.covariates == [*(f"year::{y}" for y in YEARS[1:]), "flag::true"]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("term, message", [
    ("i(year, ref=1900)", "'1900' is not in 'year', which has the levels 1998, 1999"),
    ("i(w)", "whole numbers"),
    ("i(many)", "more than .* coefficients"),
    ("i(one)", "no level besides the reference"),
    ("day", "must be numeric"),
])
def test_wrong_levels(term, message, engine):
    df = DF.assign(many=np.arange(len(DF)), one=1)
    with pytest.raises(ValueError, match=message):
        ols(f"y ~ x + {term}", df, engine=engine)


@pytest.mark.parametrize("formula", [
    "i(year) ~ x", "y ~ x | i(firm)", "y ~ x | C(firm)^year", "y ~ 1 | firm | (i(year) ~ z)", "y ~ x*i(year)",
    "y ~ x:i(year)", "y ~ I(i(year))", "y ~ log(i(year))", "y ~ x + via(i(year))", "y ~ i(year) + via(w)",
    "y ~ i(year, i.region)", "y ~ i(year, region)", "y ~ i(year, bin=2)", "y ~ i(year, ref=c(1998, 1999))",
    "y ~ i(year, i(flag))",
])
def test_unsupported_places_and_arguments(formula):
    with pytest.raises(NotImplementedError):
        ols(formula, DF)


@pytest.mark.parametrize("formula", ["y ~ i()", "y ~ i(year, x, z)", "y ~ i(year + 1)"])
def test_wrong_calls(formula):
    with pytest.raises(ValueError):
        ols(formula, DF)
