"""``lp()``: against outcomes and samples made by hand, and against ``pyfixest.lpdid``."""

import numpy as np
import pandas as pd
import pytest

from omnireg import LocalProjections, ols

ENGINES = ["memory", "duckdb"]


def panel(seed=0, units=80, periods=12, holes=0.05):
    """Staggered treatment in shuffled rows; a quarter of the units is never treated."""
    rng = np.random.default_rng(seed)
    unit, time = np.repeat(np.arange(units), periods), np.tile(np.arange(periods), units)
    first = np.array([4, 6, 8, 99])[unit % 4]
    n = len(unit)
    df = pd.DataFrame({"id": unit, "t": time + 2000, "g": np.where(first < 99, first + 2000, 0), "x": rng.normal(size=n)})
    df["treated"] = (time >= first).astype(int)
    df["z"] = rng.normal(size=n)
    df["y"] = df.x + df.treated * (1 + 0.5 * (time - first)) + rng.normal(size=units)[unit] + 0.2 * time + rng.normal(size=n)
    df["w"] = rng.uniform(0.2, 3, n)
    return df[rng.random(n) >= holes].sample(frac=1, random_state=seed).reset_index(drop=True)


DF = panel()


def by_hand(df, h, clean=False):
    """The data with the columns of horizon ``h``."""
    values = df.set_index(["id", "t"])

    def at(column, shift):
        return values[column].reindex(pd.MultiIndex.from_arrays([df.id, df.t + shift])).to_numpy()

    out = df.assign(long=at("y", h) - at("y", -1), lx=at("x", -1), change=df.treated - at("treated", -1))
    if clean:
        out = out[(out.change == 1) | (at("treated", max(h, 0)) == 0)]
    return out


def same(got, want):
    np.testing.assert_allclose(got.coef().to_numpy(), want.coef().to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(got.se().to_numpy(), want.se().to_numpy(), rtol=1e-8)
    assert got.n_obs == want.n_obs


@pytest.mark.parametrize("engine", ENGINES)
def test_every_horizon_matches_the_outcome_made_by_hand(engine):
    options = {"engine": engine, "vcov": "~ id", "weights": "~ w"}
    got = ols("lp(y, -2:3) ~ x + l(x) | id + t", DF, panel="~ id + t", **options)
    assert isinstance(got, LocalProjections) and list(got.fits) == [-2, 0, 1, 2, 3]
    for h, fit in got.fits.items():
        same(fit, ols("long ~ x + lx | id + t", by_hand(DF, h), **options))
    table = got.tidy()
    assert list(table.horizon) == [h for h in got.fits for _ in range(2)]
    assert list(table.columns[1:]) == list(got.fits[0].tidy().columns)
    assert "horizon" in got.summary()
    got.close()


@pytest.mark.parametrize("engine", ENGINES)
def test_instruments(engine):
    got = ols("lp(y, c(0, 2)) ~ 1 | id | x ~ z", DF, panel="~ id + t", engine=engine)
    for h, fit in got.fits.items():
        same(fit, ols("long ~ 1 | id | x ~ z", by_hand(DF, h), engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [int, float, bool])
def test_clean_controls(engine, dtype):
    df = DF.astype({"treated": dtype})
    got = ols("lp(y, -3:4, clean=treated) ~ d(treated) + x | t", df, panel="~ id + t", vcov="~ id",
              subset="~ t != 2007 | x > 0", engine=engine)
    for h, fit in got.fits.items():
        hand = by_hand(DF, h, clean=True)
        same(fit, ols("long ~ change + x | t", hand[(hand.t != 2007) | (hand.x > 0)], vcov="~ id", engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_treatment(engine):
    df = DF.assign(treated=DF.treated.astype(float).where(DF.index % 17 > 0))
    got = ols("lp(y, c(-2, 2), clean=treated) ~ d(treated) | t", df, panel="~ id + t", engine=engine)
    for h, fit in got.fits.items():
        same(fit, ols("long ~ change | t", by_hand(df, h, clean=True), engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_matches_pyfixest_lpdid(engine):
    pf = pytest.importorskip("pyfixest")
    df = panel(3, holes=0)
    want = pf.lpdid(df, yname="y", idname="id", tname="t", gname="g", vcov={"CRV1": "id"},
                    pre_window=-3, post_window=4, never_treated=0, att=False).tidy()
    got = ols("lp(y, -3:4, clean=treated) ~ d(treated) | t", df, panel="~ id + t", vcov="~ id", engine=engine).tidy()
    want = want[want["Std. Error"] > 0]
    np.testing.assert_allclose(got.estimate, want["Estimate"], rtol=1e-6)
    np.testing.assert_allclose(got.std_error, want["Std. Error"], rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_one_horizon_is_an_ordinary_fit(engine):
    got = ols("lp(log(w), 2) ~ x", DF, panel="~ id + t", engine=engine)
    assert got.outcome_vars == ["lp(log(w), 2)"]
    same(got, ols("long ~ x", by_hand(DF.assign(y=np.log(DF.w)), 2), engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_treatment_must_stay(engine):
    formula = "lp(y, 0:1, clean=treated) ~ d(treated) | t"
    back = DF.assign(treated=DF.treated.where((DF.id != 4) | (DF.t != DF.t[DF.id == 4].max()), 0))
    with pytest.raises(ValueError, match="is 0 again for id=4 at t=20"):
        ols(formula, back, panel="~ id + t", engine=engine)
    with pytest.raises(ValueError, match="has the value 2"):
        ols(formula, DF.assign(treated=DF.treated * 2), panel="~ id + t", engine=engine)
    with pytest.raises(ValueError, match="numeric column"):
        ols(formula.replace("d(treated)", "x"), DF.assign(treated="a"), panel="~ id + t", engine=engine)
    with pytest.raises(ValueError, match=r"no row is left.*lp\(y, 40\)"):
        ols("lp(y, 40) ~ x", DF, panel="~ id + t", engine=engine)
    with pytest.raises(ValueError, match=r"^lp\(y, 8, clean=treated\): All regressors"):
        ols("lp(y, 0:9, clean=treated) ~ d(treated) | t", DF, panel="~ id + t", engine=engine)


@pytest.mark.parametrize("formula, error, text", [
    ("lp(y, 0:2) ~ x", ValueError, "needs the panel"),
    ("lp(y, -1) ~ x", ValueError, "always zero"),
    ("lp(y) ~ x", ValueError, "is written lp"),
    ("lp(y, 0:2, control=x) ~ x", ValueError, "is written lp"),
    ("lp(y, 0:2, clean=x + 1) ~ x", ValueError, "is written lp"),
    ("lp(y, 1.5) ~ x", ValueError, "whole numbers"),
    ("lp(y, 0:2) + x ~ z", NotImplementedError, "only outcome"),
    ("y ~ lp(x, 0:2)", NotImplementedError, "only outcome"),
    ("lp(y, 0:2) ~ x + via(z)", NotImplementedError, "via"),
    ("lp(y, 0:2) ~ sunab(g, t)", NotImplementedError, "together with lp"),
])
def test_errors(formula, error, text):
    with pytest.raises(error, match=text):
        ols(formula, DF, panel=None if "panel" in text else "~ id + t")


def test_a_column_called_lp():
    df = DF.rename(columns={"y": "lp"})
    assert ols("lp ~ x", df).coef()["x"] == ols("y ~ x", DF).coef()["x"]


def test_repeated_horizons_count_once():
    df = pd.DataFrame([(i, t) for i in range(20) for t in range(6)], columns=["id", "t"])
    df["x"], df["y"] = np.random.default_rng(0).normal(size=(2, len(df)))
    assert list(ols("lp(y, c(1, 0, 1)) ~ x", df, panel="~ id + t").tidy().horizon.unique()) == [1, 0]
    assert ols("lp(y, c(1, 1)) ~ x", df, panel="~ id + t").n_obs == 80


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_clean_needs_one_of_its_lags_only(engine):
    nan = np.nan
    df = pd.DataFrame([(i, t, ([0, 1, nan] if i < 10 else [nan, 0, 0])[t]) for i in range(20) for t in range(3)],
                      columns=["id", "t", "d"])
    df["x"], df["y"] = np.random.default_rng(0).normal(size=(2, len(df)))
    assert ols("lp(y, 1, clean=d) ~ x", df, panel="~ id + t", engine=engine).n_obs == 20
