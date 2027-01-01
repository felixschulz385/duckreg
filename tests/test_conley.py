"""``dist()`` and ``conley``: against the double sum over all pairs. The R tests compare with fixest."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.core.vcov import VcovTypeNotSupportedError
from tests.test_near import clamp, design, panel, same

ENGINES = ["memory", "duckdb"]


def places(seed=0, **kwargs):
    """The panel of ``test_near``; units 0 and 1 share a place, and some lie across the date line."""
    df = panel(seed, **kwargs)
    rng = np.random.default_rng(seed + 100)
    units = df.id.max() + 1
    lat, lon = rng.uniform(-3, 3, units), 180 + rng.uniform(-3, 3, units)
    lon[lon > 180] -= 360
    lat[1], lon[1] = lat[0], lon[0]
    df["lat"], df["lon"] = lat[df.id], lon[df.id]
    return df


def distance(lat, lon):
    """Great-circle distances in km by the haversine formula."""
    lat, lon = np.radians(lat.to_numpy(float)), np.radians(lon.to_numpy(float))
    a = (np.sin((lat[:, None] - lat) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    return 2 * 6376 * np.arcsin(np.sqrt(a.clip(0, 1)))


def weight(df, factor):
    """w_ij of 'a', 'near(t, 3)' or 'dist(lat, lon, 50)'."""
    if "(" not in factor:
        v = df[factor].to_numpy()
        return (v[:, None] == v).astype(float)
    name, args = factor.rstrip(")").split("(")
    *cols, limit = [a.strip() for a in args.split(",")]
    if name == "dist":
        return (distance(df[cols[0]], df[cols[1]]) <= float(limit)).astype(float)
    t = df[cols[0]].to_numpy(float)
    return (1 - np.abs(t[:, None] - t) / (float(limit) + 1)).clip(0)


def sandwich(df, text, scores, bread, k, X=None, w=None):
    """The variance and G, the smallest number of clusters or periods among the terms without dist()."""
    terms = [[f.strip() for f in term.split("^")] for term in text.removeprefix("~").split("+")]
    pairs = np.max([np.prod([weight(df, f) for f in term], axis=0) for term in terms], axis=0)
    counts = []
    for term in terms:
        near = [f[5:].split(",")[0] for f in term if f.startswith("near")]
        if not any(f.startswith("dist") for f in term):
            counts.append(len(df[near or term].drop_duplicates()))
    n, g = len(df), min(counts, default=None)
    v = bread @ (scores.T @ pairs @ scores) @ bread * (n / (n - k) if g is None else (n - 1) / (n - k) * g / (g - 1))
    return (v if X is None else clamp(v, X, w)), g


def check(df, text, formula="y ~ x", engine="memory", regressors=("x",), effects=(), nested=0, weights=None, **kwargs):
    """``nested``: how many parameters the default does not count, because effects are nested."""
    X, names = design(df, list(regressors), list(effects))
    w = np.ones(len(df)) if weights is None else df[weights].to_numpy() / df[weights].mean()
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    e = df.y.to_numpy() - X @ (bread @ (X.T @ (w * df.y.to_numpy())))
    k = X.shape[1] - nested
    v, g = sandwich(df, text, X * (w * e)[:, None], bread, k, None if effects else X, w)
    keep = [i for i, name in enumerate(names) if name]
    fit = ols(formula, df, vcov=text, engine=engine, weights=weights, **kwargs)
    np.testing.assert_allclose(fit.vcov, v[np.ix_(keep, keep)], rtol=1e-8, atol=1e-12)
    assert fit.vcov_meta["dft"] == (len(df) - k if g is None else g - 1)
    return fit


@pytest.mark.filterwarnings("ignore:.*positive semi-definite")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("km", [1, 150, 400, 30000])
@pytest.mark.parametrize("text", [
    "~ dist(lat, lon, {km})",
    "~ dist(lat, lon, {km})^t",
    "~ id + dist(lat, lon, {km})^t",
    "~ dist(lat, lon, {km})^state + b",
    "~ dist(lat, lon, {km})^near(t, 2)",
    "~ dist(lat, lon, {km})^t + id^near(t, 3)",
    "~ dist(lat, lon, {km})^t + state^near(t, 3) + b",
    "~ dist(lat, lon, {km})^near(t, 2) + state^near(t, 2)",
])
def test_double_sum(text, km, engine):
    check(places(), text.format(km=km), engine=engine)


@pytest.mark.filterwarnings("ignore:.*positive semi-definite")
@pytest.mark.parametrize("engine", ENGINES)
def test_models(engine):
    df = places(1)
    text = "~ dist(lat, lon, 200)"
    check(df, text, "y ~ x + z1", engine, ["x", "z1"])
    check(df, text, "y ~ x | id", engine, effects=["id"])  # all effects count
    check(df, text, "y ~ x | id + t", engine, effects=["id", "t"])
    check(df, text, "y ~ x", engine, weights="w")
    check(df, "~ id + dist(lat, lon, 200)^t", "y ~ x | id", engine, effects=["id"], nested=df.id.nunique() - 1)
    # whole degrees, as integers
    check(df.assign(lat=df.lat.round().astype(int), lon=df.lon.round().astype(int)), text, engine=engine)


@pytest.mark.filterwarnings("ignore:.*positive semi-definite")
@pytest.mark.parametrize("engine", ENGINES)
def test_2sls(engine):
    df, text = places(5), "~ dist(lat, lon, 200)^near(t, 1)"
    Z, X = design(df, ["x", "z1", "z2"], [])[0], design(df, ["x", "d"], [])[0]
    Xhat = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)
    bread = np.linalg.inv(Xhat.T @ Xhat)
    e = df.y.to_numpy() - X @ (bread @ (Xhat.T @ df.y.to_numpy()))
    v, _ = sandwich(df, text, Xhat * e[:, None], bread, 3)
    fit = ols("y ~ x | 0 | d ~ z1 + z2", df, vcov=text, engine=engine)
    np.testing.assert_allclose(fit.vcov, v, rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_equal_formulas(engine):
    df = places(2)
    fit = ols("y ~ x", df, vcov="conley(200) ~ lat + lon", engine=engine)
    same(fit, ols("y ~ x", df, vcov="~ dist(lat, lon, 200)", engine=engine))
    # the whole globe in one degree system or the other
    same(fit, ols("y ~ x", df.assign(lon=df.lon % 360), vcov="conley(200) ~ lat + lon", engine=engine))
    # a place is a cluster if no other one is near
    near, plain = (ols("y ~ x", df, vcov=v, engine=engine, ssc={"k_adj": False, "G_adj": False})
                   for v in ("conley(0.001) ~ lat + lon", "~ lat^lon"))
    np.testing.assert_allclose(near.vcov, plain.vcov, rtol=1e-12)


@pytest.mark.filterwarnings("ignore:.*positive semi-definite")
@pytest.mark.parametrize("engine", ENGINES)
def test_compressed_and_not(engine):
    df = places(3, per_cell=6)
    df["x"] = (df.x > 0).astype(float)
    fits = [check(df, "~ dist(lat, lon, 200)", engine=engine, compression=c) for c in (None, -1)]
    assert fits[0].n_compressed_rows < fits[1].nobs


def test_many_groups():
    """10,000 groups of text."""
    rng = np.random.default_rng(0)
    n = 40_000
    df = pd.DataFrame({"g": rng.integers(0, 10_000, n).astype(str), "lat": rng.uniform(-1, 1, n),
                       "lon": rng.uniform(-1, 1, n), "x": rng.normal(size=n)})
    df["y"] = df.x + rng.normal(size=n)
    fits = [ols("y ~ x", df, vcov="~ g^dist(lat, lon, 50)", engine=e) for e in ENGINES]
    np.testing.assert_allclose(fits[0].vcov, fits[1].vcov, rtol=1e-9)


@pytest.mark.parametrize("engine", ENGINES)
def test_output(engine):
    fit = ols("y ~ x", places(), vcov="conley(200) ~ lat + lon", engine=engine)
    assert "dist(lat, lon, 200)" in fit.summary()
    assert "n_clusters" not in fit.vcov_meta
    assert fit.vcov_meta["formula"] == "~ dist(lat, lon, 200)"


@pytest.mark.parametrize("engine", ENGINES)
def test_ssc(engine):
    df, text = places(), "~ id + dist(lat, lon, 200)^t"
    n, g = len(df), df.id.nunique()
    full = ols("y ~ x", df, vcov=text, engine=engine)
    bare = ols("y ~ x", df, vcov=text, engine=engine, ssc={"k_adj": False, "G_adj": False})
    np.testing.assert_allclose(full.vcov, bare.vcov * (n - 1) / (n - 2) * g / (g - 1), rtol=1e-10)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("change, needle", [
    (lambda df: df.assign(lat=df.lat + 100), "latitude in dist"),
    (lambda df: df.assign(lon=df.lon * 3), "longitude in dist"),
    (lambda df: df.assign(lat="a" + df.lat.astype(str)), "latitude in dist"),
    (lambda df: df.rename(columns={"lat": "lon", "lon": "lat"}), "the order is dist"),
])
def test_values_that_are_no_degrees(engine, change, needle):
    with pytest.raises(ValueError, match=needle):
        ols("y ~ x", change(places()), vcov="conley(50) ~ lat + lon", engine=engine)


@pytest.mark.parametrize("vcov, error, needle", [
    ("conley ~ lat + lon", ValueError, "distance in km"),
    ("conley(50) ~ lat + lon + t", ValueError, "dist"),
    ("~ dist(lat, lon)", ValueError, "distance in km"),
    ("~ dist(lat, lon, 5)^t + dist(lat, lon, 6)", VcovTypeNotSupportedError, "not supported yet"),
])
def test_errors(vcov, error, needle):
    with pytest.raises(error, match=needle):
        ols("y ~ x", places(), vcov=vcov)


@pytest.mark.parametrize("engine", ENGINES)
def test_mediation(engine):
    with pytest.raises(NotImplementedError, match="not supported yet"):
        ols("y ~ x + via(d)", places(), vcov="conley(50) ~ lat + lon", engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_places_are_dropped(engine):
    df = places()
    gaps = df.assign(lat=df.lat.where(df.id != 3))
    fit = ols("y ~ x", gaps, vcov="conley(200) ~ lat + lon", engine=engine)
    same(fit, ols("y ~ x", df[df.id != 3], vcov="conley(200) ~ lat + lon", engine=engine))


@pytest.mark.parametrize("units", [1, 1e6, 1e-6])
@pytest.mark.parametrize("engine", ENGINES)
def test_negative_variance(engine, units):
    """A sharp cutoff can give a negative variance, also with one term: no standard error, and a warning."""
    # three places in a row; only neighbours are near, and the scores of x are 1, -2, 1
    df = pd.DataFrame({"lat": [0.0, 0.0, 0.0, 50.0, 50.0], "lon": [0.0, 1.0, 2.0, 90.0, 92.0],
                       "x": [1.0, 2.0, 1.0, 0.0, 0.0], "y": [1.0, -1.0, 1.0, 0.0, 0.0]})
    df["x"] *= units
    with pytest.warns(UserWarning, match="Conley variance-covariance matrix is not positive semi-definite"):
        fit = ols("y ~ x - 1", df, vcov="conley(120) ~ lat + lon", engine=engine)
    assert np.isnan(fit.vcov).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_no_temporary_table_left(engine):
    con = duckdb.connect()
    con.register("source", places())
    ols("y ~ x | id", con.table("source"), vcov="~ t^dist(lat, lon, 200)", engine=engine)
    with pytest.raises(ValueError):
        ols("y ~ x", con.table("source"), vcov="~ dist(lat, y, -2)", engine=engine)
    assert con.execute("SELECT count(*) FROM duckdb_tables() WHERE temporary").fetchone()[0] == 0


def test_shorthand_takes_no_product():
    with pytest.raises(ValueError, match="conley takes the latitude and the longitude"):
        ols("y ~ x", places(), vcov="conley(50) ~ lat + lon^id")


def test_retained_rows_keep_a_place_called_count():
    df = places().rename(columns={"lat": "count"})
    fit = ols("y ~ x", df, vcov="conley(50) ~ count + lon", engine="duckdb", retain_compressed=True)
    assert set(fit.df_compressed["count"]) == set(df["count"])
