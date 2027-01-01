"""``sunab()`` and ``etwfe()``: against the regression on hand-made 0/1 variables, averaged in NumPy."""

import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols

ENGINES = ["memory", "duckdb"]
NEVER = 99


def panel(seed=0, units=60, periods=8, start=2000, cohorts=(2, 4, 5, NEVER), holes=0.1):
    """Staggered treatment in shuffled rows. ``cohorts`` count from the first period."""
    rng = np.random.default_rng(seed)
    unit, time = np.repeat(np.arange(units), periods), np.tile(np.arange(periods), units)
    first = np.asarray(cohorts)[unit % len(cohorts)]
    n = len(unit)
    df = pd.DataFrame({"id": unit, "t": time + start, "g": first + start, "x": rng.normal(size=n)})
    effect = np.where(time >= first, 1 + 0.5 * (time - first) + 0.3 * first, 0)
    df["y"] = df.x + effect + rng.normal(size=units)[unit] + 0.2 * time + rng.normal(size=n)
    df["w"], df["n"] = rng.uniform(0.2, 3, n), rng.integers(1, 4, n)
    df = df[rng.random(n) >= holes]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def by_hand(df, rhs="x", effects=" | id + t", ref=-1, never=NEVER + 2000, weights=None, **kwargs):
    """The regression on 0/1 variables, and a function that averages its coefficients.

    Without ``ref``, only the treated rows have effects, as in ``etwfe()``. The sample must have no
    singletons, so that the cells can be counted here.
    """
    df = df.copy()
    e = df.t - df.g
    cells = sorted({(p, c) for p, c in zip(e[df.g != never], df.g[df.g != never]) if (p >= 0 if ref is None else p != ref)})
    for i, (p, c) in enumerate(cells):
        df[f"c{i}"] = ((e == p) & (df.g == c)).astype(float)
    if weights:
        kwargs["weights"] = f"~ {weights}"
    fit = ols(f"y ~ {rhs} + {' + '.join(f'c{i}' for i in range(len(cells)))}{effects}", df, **kwargs)
    names = list(fit.coef().index)
    rows = [(df[f"c{i}"] * (df[weights] if weights else 1)).sum() for i in range(len(cells))]

    def average(keep):
        a = np.zeros(len(names))
        for i, (cell, n) in enumerate(zip(cells, rows)):
            if keep(*cell) and f"c{i}" in names:  # else collinear
                a[names.index(f"c{i}")] = n
        return a / a.sum()

    return fit, cells, average


def check(got, hand, rtol=1e-7):
    fit, cells, average = hand
    b, v = fit.coef().to_numpy(), fit.vcov
    others = [n for n in fit.coef().index if not (n[0] == "c" and n[1:].isdigit())]
    rows = {n: np.eye(len(b))[list(fit.coef().index).index(n)] for n in others}
    rows |= {
        f"t::{p}": average(lambda e, c: e == p)
        for p in sorted({e for e, _ in cells}) if f"t::{p}" not in got.dropped_collinear
    }
    assert set(got.coef().index) == set(rows)
    a = np.array([rows[n] for n in got.coef().index])
    np.testing.assert_allclose(got.coef().to_numpy(), a @ b, rtol=rtol, atol=1e-9)
    np.testing.assert_allclose(got.vcov, a @ v @ a.T, rtol=rtol, atol=1e-10)
    assert got.results.df_t == fit.results.df_t and got.fit_stats == pytest.approx(fit.fit_stats)

    after = sorted({c for e, c in cells if e >= 0})
    wanted = {"att": [("ATT", average(lambda e, c: e >= 0))],
              "cohort": [(f"cohort::{k}", average(lambda e, c: e >= 0 and c == k)) for k in after]}
    for by, want in wanted.items():
        table = got.aggregate(by)
        assert list(table.variable) == [n for n, _ in want]
        np.testing.assert_allclose(table.estimate, [r @ b for _, r in want], rtol=rtol, atol=1e-9)
        np.testing.assert_allclose(table.std_error, [np.sqrt(r @ v @ r) for _, r in want], rtol=rtol)


DF = panel()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("options", [
    {"vcov": "iid"}, {"vcov": "HC1"}, {"vcov": "~ id"}, {"vcov": "DK(2) ~ t"},
    {"vcov": "~ id", "weights": "w"}, {"weights": "n", "weights_type": "fweights"},
], ids=str)
def test_matches_averages_made_by_hand(options, engine):
    hand = by_hand(DF, **options)
    if "weights" in options:
        options = options | {"weights": f"~ {options['weights']}"}
    check(ols("y ~ x + sunab(g, t) | id + t", DF, engine=engine, **options), hand)


@pytest.mark.parametrize("engine", ENGINES)
def test_other_samples_and_models(engine):
    check(ols("y ~ x + sunab(g, t)", DF, engine=engine), by_hand(DF, effects=""))
    check(ols("y ~ x + sunab(g, t, ref.p = -2) | id + t", DF, engine=engine), by_hand(DF, ref=-2))
    for start in (-5, 20000):
        df = panel(1, start=start)
        check(ols("y ~ x + sunab(g, t) | id + t", df, engine=engine), by_hand(df, never=NEVER + start))
    # the cohort is treated in a year without any row
    df = DF[DF.t != 2004]
    check(ols("y ~ x + sunab(g, t) | id + t", df, engine=engine), by_hand(df))
    # a zero weight, a missing cohort and a missing outcome leave the sample
    df = DF.assign(g=DF.g.astype(float).where(DF.index % 11 > 0), y=DF.y.where(DF.index % 13 > 0))
    check(ols("y ~ x + sunab(g, t) | id + t", df, engine=engine), by_hand(df.dropna().astype({"g": int})))


@pytest.mark.parametrize("engine", ENGINES)
def test_lag_in_the_same_model(engine):
    df = DF.merge(DF.assign(t=DF.t + 1)[["id", "t", "x"]].rename(columns={"x": "before"}), "left", ["id", "t"])
    got = ols("y ~ l(x) + sunab(g, t) | id + t", DF, engine=engine, panel="~ id + t")
    fit, cells, average = by_hand(df.dropna(), rhs="before")
    assert got.coef()["l(x)"] == pytest.approx(fit.coef()["before"])
    assert got.coef()["t::0"] == pytest.approx(average(lambda e, c: e == 0) @ fit.coef().to_numpy())


@pytest.mark.parametrize("engine", ENGINES)
def test_singletons_do_not_count(engine):
    # units seen once, all in the cell of cohort 2002 in its first treated year
    alone = pd.DataFrame({"id": range(1000, 1040), "t": 2002, "g": 2002, "x": 0.5, "y": 7.0, "w": 1.0, "n": 1})
    got = ols("y ~ x + sunab(g, t) | id + t", pd.concat([DF, alone]), engine=engine)
    assert got.n_rows_dropped_singletons == 40
    check(got, by_hand(DF))


@pytest.mark.parametrize("engine", ENGINES)
def test_one_cohort_is_an_event_study(engine):
    df = panel(3, cohorts=(4, NEVER))
    df["treated"], df["event"] = (df.g == 2004).astype(int), df.t - 2004
    got = ols("y ~ x + sunab(g, t) | id + t", df, engine=engine, vcov="~ id")
    want = ols("y ~ x + i(event, treated, ref=-1) | id + t", df, engine=engine, vcov="~ id")
    np.testing.assert_allclose(got.coef().to_numpy(), want.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(got.se().to_numpy(), want.se().to_numpy(), rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_cohorts_treated_from_the_start_leave_the_sample(engine):
    early = panel(4, cohorts=(-3, 0, 2, 4, NEVER))
    with pytest.warns(UserWarning, match="left out the rows of the cohorts 1997, 2000: .*ref.c="):
        got = ols("y ~ x + sunab(g, t) | id + t", early, engine=engine)
    kept = early[early.g > 2000]
    assert got.n_obs == len(kept)
    check(got, by_hand(kept))


@pytest.mark.parametrize("engine", ENGINES)
def test_ref_c_names_the_never_treated(engine):
    zero = DF.assign(g=DF.g.where(DF.g != NEVER + 2000, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = ols("y ~ x + sunab(g, t, ref.c=0) | id + t", zero, engine=engine)
    check(got, by_hand(DF))


@pytest.mark.parametrize("engine", ENGINES)
def test_last_cohort_as_comparison(engine):
    df = panel(5, cohorts=(2, 4, 6))
    with pytest.raises(ValueError, match="no comparison group") as error:
        ols("y ~ x + sunab(g, t) | id + t", df, engine=engine)
    subset = str(error.value).split('subset="')[1].split('"')[0]
    assert subset == "~ t < 2006"
    check(ols("y ~ x + sunab(g, t) | id + t", df, subset=subset, engine=engine), by_hand(df[df.t < 2006], never=2006))


@pytest.mark.parametrize("engine", ENGINES)
def test_collinear_cells(engine):
    # without its reference period, one cell of a cohort is collinear with the effects of its units
    for cohort, alone in [(2004, False), (2002, True)]:
        df = DF[(DF.g != cohort) | (DF.t != cohort - 1)]
        with pytest.warns(UserWarning, match=rf"averages of sunab\(g, t\) leave out the dropped t::-?\d:cohort::{cohort}"):
            got = ols("y ~ x + sunab(g, t) | id + t", df, engine=engine)
        hand = by_hand(df)
        cell, *periods = got.dropped_collinear
        assert periods == ([cell.split(":cohort")[0]] if alone else [])
        check(got, hand)


@pytest.mark.parametrize("engine", ENGINES)
def test_hypotheses(engine):
    fit = ols("y ~ x + sunab(g, t, ref.p = -1) | id + t", DF, engine=engine, vcov="~ id")
    names = [n for n in fit.coef().index if n.startswith("t::")]
    before = [n for n in names if n.startswith("t::-")]
    for text, members in [("sunab(g, t) = 0", names), ("sunab(g,t,ref.p=-1)", names), ("pretrends", before),
                          ("pretrends = 0", before)]:
        got, want = fit.test(text), fit.test(", ".join(f"{n} = 0" for n in members))
        assert got.df1[0] == len(members)
        np.testing.assert_allclose(got.statistic, want.statistic)
    own = ols("y ~ pretrends + sunab(g, t) | id + t", DF.rename(columns={"x": "pretrends"}), engine=engine)
    assert own.test("pretrends").df1[0] == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_results(engine):
    fit = ols("y ~ x + sunab(g, t) | id + t", DF, engine=engine)
    table = fit.aggregate("att")
    assert list(table.columns) == list(fit.tidy().columns)
    assert list(fit.aggregate("period").variable) == [n for n in fit.coef().index if n != "x"]
    assert "cohort::" not in fit.summary()
    with pytest.raises(ValueError, match="'att', 'cohort' or 'period'"):
        fit.aggregate("year")
    with pytest.raises(ValueError, match="needs a model with sunab"):
        ols("y ~ x | id", DF, engine=engine).aggregate()
    plain = ols("y ~ x + sunab(g, t) | id + t", DF, engine=engine, vcov="none")
    np.testing.assert_allclose(plain.coef().to_numpy(), fit.coef().to_numpy())
    assert list(plain.aggregate("att").columns) == ["variable", "estimate"]
    # only a name in front of a bracket is the function
    named = ols("y ~ sunab | id + t", DF.rename(columns={"x": "sunab"}), engine=engine)
    assert list(named.coef().index) == ["sunab"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("term, change, message", [
    ("sunab(g, e)", {"e": DF.t - DF.g}, "calendar time"),
    ("sunab(g, t, ref.p=-40)", {}, "reference period -40"),
    ("sunab(g, t, ref.c=3)", {}, "ref.c=3 is not a value"),
    ("sunab(g, x)", {}, "whole numbers, but 'x'"),
    ("sunab(s, t)", {"s": DF.g.astype(str)}, "whole numbers, but 's'"),
    ("sunab(g, t) + i(e)", {"e": 1}, "no level besides"),
    ("sunab(g, t) + i(t)", {"t": DF.t - 2005, "g": DF.g - 2005}, "two terms"),
])
def test_errors_from_the_data(term, change, message, engine):
    with pytest.raises(ValueError, match=message):
        ols(f"y ~ {term} | id + t", DF.assign(**change), engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_too_many_cells(engine):
    df = panel(7, units=100, periods=25, cohorts=(*range(2, 15), NEVER), holes=0)
    with pytest.raises(ValueError, match="would need 312 coefficients"):
        ols("y ~ sunab(g, t) | id + t", df, engine=engine)
    ols("y ~ sunab(g, t) | id + t", df, subset="~ t < 2015", engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("options", [
    {"vcov": "iid"}, {"vcov": "~ id"}, {"vcov": "DK(2) ~ t"}, {"vcov": "~ id", "weights": "w"},
    {"weights": "n", "weights_type": "fweights"},
], ids=str)
def test_etwfe_matches_averages_made_by_hand(options, engine):
    hand = by_hand(DF, ref=None, **options)
    if "weights" in options:
        options = options | {"weights": f"~ {options['weights']}"}
    got = ols("y ~ x + etwfe(g, t) | id + t", DF, engine=engine, **options)
    check(got, hand)
    effects = [n for n in got.coef().index if n != "x"]
    assert effects == [f"t::{e}" for e in range(6)] == list(got.aggregate("period").variable)
    joint, want = got.test("etwfe(g, t) = 0"), got.test(", ".join(f"{n} = 0" for n in effects))
    np.testing.assert_allclose(joint.statistic, want.statistic)
    assert "pretrends" not in got.results.factor_terms


@pytest.mark.parametrize("engine", ENGINES)
def test_etwfe_is_imputation_in_a_balanced_panel(engine):
    # Borusyak, Jaravel and Spiess: predict the untreated outcome from the untreated rows
    df = panel(8, holes=0).sort_values(["id", "t"])
    treated = (df.t >= df.g).to_numpy()
    dummies = pd.get_dummies(df[["id", "t"]].astype(str), dtype=float).to_numpy()
    b = np.linalg.lstsq(dummies[~treated], df.y[~treated], rcond=None)[0]
    effect = df.y[treated] - dummies[treated] @ b
    got = ols("y ~ etwfe(g, t) | id + t", df, engine=engine)
    want = effect.groupby(df.t[treated] - df.g[treated]).mean()
    np.testing.assert_allclose(got.coef().to_numpy(), want, rtol=1e-8)
    np.testing.assert_allclose(got.aggregate("att").estimate, effect.mean(), rtol=1e-8)
    np.testing.assert_allclose(got.aggregate("cohort").estimate, effect.groupby(df.g[treated]).mean(), rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_etwfe_samples(engine):
    zero = DF.assign(g=DF.g.where(DF.g != NEVER + 2000, 0))
    check(ols("y ~ x + etwfe(g, t, ref.c=0) | id + t", zero, engine=engine), by_hand(DF, ref=None))
    early = panel(4, cohorts=(0, 2, 4, NEVER))
    with pytest.warns(UserWarning, match=r"etwfe\(\) left out the rows of the cohorts 2000"):
        got = ols("y ~ x + etwfe(g, t) | id + t", early, engine=engine)
    check(got, by_hand(early[early.g > 2000], ref=None))
    # without its last untreated period, a cohort still has others to compare with
    df = DF[(DF.g != 2004) | (DF.t != 2003)]
    check(ols("y ~ x + etwfe(g, t) | id + t", df, engine=engine), by_hand(df, ref=None))


@pytest.mark.parametrize("engine", ENGINES)
def test_etwfe_needs_an_untreated_row_in_each_period(engine):
    df = panel(5, cohorts=(2, 4, 6))
    with pytest.raises(ValueError, match=r'no comparison group.*subset="~ t < 2006"'):
        ols("y ~ x + etwfe(g, t) | id + t", df, engine=engine)
    early = df[df.t < 2006]
    check(ols("y ~ x + etwfe(g, t) | id + t", df, subset="~ t < 2006", engine=engine), by_hand(early, ref=None, never=2006))
    never = DF.g == NEVER + 2000
    for gone, subset in [(DF.t >= 2006, "t < 2006"), (DF.t == 2006, "t != 2006")]:
        df = DF[~(never & gone)]
        with pytest.raises(ValueError, match=f'equal to 2006 is treated.*subset="~ {subset}"'):
            ols("y ~ x + etwfe(g, t) | id + t", df, engine=engine)
        check(ols("y ~ x + etwfe(g, t) | id + t", df, subset=f"~ {subset}", engine=engine),
              by_hand(df.query(subset), ref=None))


@pytest.mark.parametrize("formula, message", [
    ("y ~ etwfe(g) | id", r"etwfe\(cohort, time\)"),
    ("y ~ etwfe(g, t, ref.p=-2) | id", "all untreated periods"),
    ("y ~ etwfe(g, t) + sunab(g, t) | id", "one sunab"),
    ("y ~ etwfe(g, t) | id | x ~ w", "in a model with instruments"),
    ("y ~ sunab(g) | id", "names of two columns"),
    ("y ~ sunab(g, log(t)) | id", "names of two columns"),
    ("y ~ sunab(g, t, ref.p='a') | id", "ref.p in .* must be one whole number"),
    ("y ~ sunab(g, t, ref.p=-1.5) | id", "ref.p in .* must be one whole number"),
    ("y ~ sunab(g, t, att=TRUE) | id", "aggregate"),
    ("y ~ sunab(g, t, bin.c=2) | id", "combine the values"),
    ("y ~ sunab(g, t) + sunab(g, t, ref.p=-2) | id", "one sunab"),
    ("y ~ sunab(g, t):x | id", "not supported in an interaction"),
    ("y ~ sunab(g, t)*x | id", "not supported in an interaction"),
    ("sunab(g, t) ~ x | id", "not supported as the outcome"),
    ("y ~ x | sunab(g, t)", "not supported as fixed effects"),
    ("y ~ sunab(g, t) | id | x ~ w", "in a model with instruments"),
    ("y ~ 1 | id | x ~ w + sunab(g, t)", "as an instrument"),
    ("y ~ sunab(g, t) + via(w) | id", "together with mediators"),
])
def test_errors_from_the_formula(formula, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        ols(formula, DF)


def test_not_with_mundlak():
    with pytest.raises((ValueError, NotImplementedError), match="mundlak"):
        ols("y ~ sunab(g, t) | id", panel(holes=0), fe_method="mundlak")


@pytest.mark.parametrize("function", ["sunab", "etwfe"])
@pytest.mark.parametrize("engine", ENGINES)
def test_each_period_needs_a_control_in_the_final_sample(engine, function):
    never = DF.g == NEVER + 2000
    early = DF[~never | (DF.t < 2006)]
    # untreated rows only from units that have no other row
    alone = DF[never & (DF.t >= 2006)]
    alone = alone.assign(id=1000 + np.arange(len(alone)))
    # or untreated rows that a term cannot use
    for df, x in [(early, "x"), (pd.concat([early, alone]), "x"),
                  (DF.assign(p=np.where(never & (DF.t >= 2006), -1, 1 + DF.x**2)), "log(p)")]:
        with pytest.raises(ValueError, match='equal to 2006 is treated.*subset="~ t < 2006"'):
            ols(f"y ~ {x} + {function}(g, t) | id + t", df, engine=engine)
        ols(f"y ~ {x} + {function}(g, t) | id + t", df, engine=engine, subset="~ t < 2006")


@pytest.mark.parametrize("engine", ENGINES)
def test_codes_of_the_never_treated(engine):
    never = DF.g == NEVER + 2000
    with pytest.raises(ValueError, match=r"name it instead, as in ref\.c=0"):
        ols("y ~ sunab(g, t) | id + t", DF.assign(g=DF.g.where(~never, 0)), engine=engine)
    with pytest.raises(ValueError, match="infinite values"):
        ols("y ~ sunab(g, t) | id + t", DF.assign(g=DF.g.astype(float).where(~never, np.inf)), engine=engine)
    # no control is left in any period
    with pytest.raises(ValueError, match="no untreated row is left"):
        ols("y ~ log(p) + sunab(g, t) | id + t", DF.assign(p=np.where(never, -1, 1 + DF.x**2)), engine=engine)
