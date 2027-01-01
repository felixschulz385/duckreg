"""``near()``, ``NW`` and ``DK``: against the double sum over all pairs, and against pyfixest."""

import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest

from omnireg import ols
from omnireg.core.vcov import VcovTypeNotSupportedError

ENGINES = ["memory", "duckdb"]


def panel(seed=0, units=12, periods=10, start=0, gap_units=True, gap_all=(), per_cell=1):
    """A shuffled panel. ``gap_units`` drops single unit-periods, ``gap_all`` whole periods."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), periods * per_cell)
    time = np.tile(np.repeat(np.arange(periods), per_cell), units)
    n = len(unit)
    df = pd.DataFrame({"id": unit, "t": time + start, "state": unit % 4, "b": rng.integers(0, 5, n)})
    shock = rng.normal(size=periods)[time]
    df["z1"], df["z2"] = rng.normal(size=n), rng.normal(size=n)
    df["x"] = rng.normal(size=n) + 0.3 * df.z1 + shock
    v = rng.normal(size=n)
    df["d"] = df.z1 + 0.5 * df.z2 + v
    df["y"] = 1 + df.x + 0.5 * df.d + shock + rng.normal(size=units)[unit] + v + rng.normal(size=n)
    df["w"] = rng.uniform(0.2, 3, n)
    df["n"] = rng.integers(1, 4, n)
    if gap_units:
        df = df[rng.random(len(df)) > 0.15]
    df = df[~(df.t - start).isin(gap_all)]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# The definition: M = sum_ij w_ij s_i s_j', with w_ij the largest weight among the terms
# ----------------------------------------------------------------------------------------------

def parse_terms(text):
    """'a^near(t, 3) + b' -> [(['a'], ('t', 3)), (['b'], None)]"""
    out = []
    for term in text.removeprefix("~").split("+"):
        cols, near = [], None
        for factor in term.split("^"):
            factor = factor.strip()
            if factor.startswith("near("):
                time, lag = factor[5:-1].split(",")
                near = (time.strip(), int(lag))
            else:
                cols.append(factor)
        out.append((cols, near))
    return out


def weight_matrix(df, term):
    cols, near = term
    w = np.ones((len(df), len(df)))
    for c in cols:
        v = df[c].to_numpy()
        w *= v[:, None] == v[None, :]
    if near:
        t = df[near[0]].to_numpy().astype(float)
        d = np.abs(t[:, None] - t[None, :])
        w *= np.where(d <= near[1], 1 - d / (near[1] + 1), 0)
    return w


def count(df, term):
    """The number of clusters: periods with near(), else groups."""
    cols, near = term
    return df[near[0]].nunique() if near else len(df[cols].drop_duplicates())


def clamp(v, X, w):
    """Negative eigenvalues become zero, as with two-way clusters: with the regressors centred."""
    means = w @ X / w.sum()
    T = np.eye(len(v))
    T[0, 1:] = means[1:]  # centred intercept = intercept + means' slopes
    values, vectors = np.linalg.eigh(T @ v @ T.T)
    if values.min() >= 0:
        return v
    back = np.linalg.inv(T)
    return back @ (vectors * values.clip(0)) @ vectors.T @ back.T


def sandwich(df, text, scores, bread, k, names, X=None, w=None):
    terms = parse_terms(text)
    weights = np.max([weight_matrix(df, t) for t in terms], axis=0)
    g = min(count(df, t) for t in terms)
    n = len(df)
    v = bread @ (scores.T @ weights @ scores) @ bread * (n - 1) / (n - k) * g / (g - 1)
    keep = [i for i, name in enumerate(names) if name]
    if len(terms) > 1 and X is not None:
        v = clamp(v, X, w)
    return v[np.ix_(keep, keep)], g


def design(df, regressors, effects):
    """Intercept or dummies, then the regressors; ``names`` is None where a column is not reported."""
    if not effects:
        return np.column_stack([np.ones(len(df)), df[regressors]]), ["Intercept", *regressors]
    dummies = [pd.get_dummies(df[e], drop_first=i > 0).to_numpy(float) for i, e in enumerate(effects)]
    return np.column_stack([*dummies, df[regressors]]), [None] * sum(d.shape[1] for d in dummies) + regressors


def n_params(df, text, n_regressors, effects):
    """K of the default ``k_fixef="nonnested"``: terms with near() nest nothing."""
    if not effects:
        return n_regressors + 1
    plain = [cols for cols, near in parse_terms(text) if not near]
    levels = [df[e].nunique() for e in effects]
    nested = [e for e in effects if any((df.groupby(e)[cols].nunique() == 1).all().all() for cols in plain)]
    k = n_regressors + sum(levels) - (len(effects) - 1)
    return k - sum(df[e].nunique() for e in nested) + len(nested)


def expected_ols(df, text, regressors=("x",), effects=(), weights=None):
    regressors = list(regressors)
    if weights == "n":  # frequency weights are repeated rows
        df, weights = df.loc[df.index.repeat(df.n)].reset_index(drop=True), None
    X, names = design(df, regressors, list(effects))
    w = np.ones(len(df)) if weights is None else df[weights].to_numpy() / df[weights].mean()
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    e = df.y.to_numpy() - X @ (bread @ (X.T @ (w * df.y.to_numpy())))
    k = n_params(df, text, len(regressors), list(effects))
    intercept = None if effects else X
    return sandwich(df, text, X * (w * e)[:, None], bread, k, names, intercept, w)


def check(df, text, formula="y ~ x", engine="memory", expected=None, **kwargs):
    v, g = expected_ols(df, text, **(expected or {}))
    fit = ols(formula, df, vcov=text, engine=engine, **kwargs)
    np.testing.assert_allclose(fit.vcov, v, rtol=1e-8, atol=1e-12)
    assert fit.vcov_meta["dft"] == g - 1
    return fit


TEXTS = [
    "~ near(t, {L})",
    "~ id^near(t, {L})",
    "~ id + near(t, {L})",
    "~ id^near(t, {L}) + b^near(t, {L})",
    "~ id + state^near(t, {L})",
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("lag", [0, 1, 3, 25])
@pytest.mark.parametrize("text", TEXTS)
def test_double_sum(text, lag, engine):
    text = text.format(L=lag)
    df = panel()
    # near(t, 0) is t
    fit = ols("y ~ x", df, vcov=text, engine=engine)
    v, g = expected_ols(df, text)
    if lag == 0:  # t is then a cluster like any other, and counts its groups
        g = min(len(df[cols + ([near[0]] if near else [])].drop_duplicates()) for cols, near in parse_terms(text))
        X, _ = design(df, ["x"], [])
        bread = np.linalg.inv(X.T @ X)
        e = df.y.to_numpy() - X @ (bread @ (X.T @ df.y.to_numpy()))
        S = X * e[:, None]
        M = S.T @ np.max([weight_matrix(df, t) for t in parse_terms(text)], axis=0) @ S
        v = bread @ M @ bread * (len(df) - 1) / (len(df) - 2) * g / (g - 1)
        if len(parse_terms(text)) > 1:
            v = clamp(v, X, np.ones(len(df)))
    np.testing.assert_allclose(fit.vcov, v, rtol=1e-8, atol=1e-12)
    assert fit.vcov_meta["dft"] == g - 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("data", [
    dict(gap_units=False),
    dict(gap_all=(3, 4)),
    dict(per_cell=3),
    dict(start=20000, gap_all=(5,)),
    dict(start=-5, per_cell=2),
])
def test_kinds_of_panels(data, engine):
    df = panel(1, **data)
    for text in ["~ near(t, 2)", "~ id^near(t, 2)", "~ id + near(t, 4)"]:
        check(df, text, engine=engine)
    # float times are the same
    check(df.assign(t=df.t.astype(float)), "~ id^near(t, 2)", engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_models(engine):
    df = panel(2)
    text = "~ id^near(t, 2)"
    for dk in [text, "~ near(t, 2)", "~ id + state^near(t, 2)"]:
        check(df, dk, "y ~ x | id", engine, {"effects": ["id"]})
        check(df, dk, "y ~ x | id + t", engine, {"effects": ["id", "t"]})
    check(df, text, engine=engine, expected={"weights": "w"}, weights="~ w")
    check(df, text, engine=engine, expected={"weights": "n"}, weights="~ n", weights_type="fweights")
    check(df, text, "y ~ x | id", engine, {"effects": ["id"], "weights": "w"}, weights="~ w")
    # text units
    named = df.assign(name="u" + df.id.astype(str))
    v, _ = expected_ols(named, "~ name^near(t, 2)")
    np.testing.assert_allclose(ols("y ~ x", named, vcov="~ name^near(t, 2)", engine=engine).vcov, v, rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_lags_and_missing_values(engine):
    df = panel(3)
    df.loc[df.index[::17], "x"] = np.nan
    df["id"] = df.id.astype(float)
    df.loc[df.index[::23], "id"] = np.nan
    df["time"] = df.t.astype(float)
    df.loc[df.index[::29], "time"] = np.nan
    before = df.dropna(subset=["id", "t"]).assign(t_before=lambda d: d.t + 1)[["id", "t_before", "x"]]
    sample = df.merge(before.rename(columns={"t_before": "t", "x": "lx"}), on=["id", "t"], how="left")
    sample = sample.dropna(subset=["x", "lx", "id", "time"]).reset_index(drop=True)
    v, _ = expected_ols(sample, "~ id^near(time, 2)", regressors=["x", "lx"])
    fit = ols("y ~ x + l(x)", df, vcov="~ id^near(time, 2)", panel="~ id + t", engine=engine)
    assert fit.nobs == len(sample)
    np.testing.assert_allclose(fit.vcov, v, rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_compressed_and_not(engine):
    df = panel(4, per_cell=6)
    df["x"] = (df.x > 0).astype(float)
    fits = [check(df, "~ id^near(t, 2)", engine=engine, compression=c) for c in (None, -1)]
    assert fits[0].n_compressed_rows < fits[1].nobs


@pytest.mark.parametrize("engine", ENGINES)
def test_2sls(engine):
    df = panel(5)
    text = "~ id^near(t, 2)"
    for effects in [[], ["id"]]:
        Z, names = design(df, ["x", "z1", "z2"], effects)
        X, xnames = design(df, ["x", "d"], effects)
        on_z = np.linalg.solve(Z.T @ Z, Z.T @ X)
        Xhat = Z @ on_z
        bread = np.linalg.inv(Xhat.T @ Xhat)
        e = df.y.to_numpy() - X @ (bread @ (Xhat.T @ df.y.to_numpy()))
        k = n_params(df, text, 2, effects)
        v, _ = sandwich(df, text, Xhat * e[:, None], bread, k, xnames)
        fit = ols("y ~ x | id | d ~ z1 + z2" if effects else "y ~ x | 0 | d ~ z1 + z2", df,
                  vcov=text, engine=engine)
        np.testing.assert_allclose(fit.vcov, v, rtol=1e-8)
        # first stage and its F
        bz = np.linalg.inv(Z.T @ Z)
        gamma = bz @ (Z.T @ df.d.to_numpy())
        u = df.d.to_numpy() - Z @ gamma
        v1, _ = sandwich(df, text, Z * u[:, None], bz, n_params(df, text, 3, effects), names)
        b = gamma[-2:]
        f = b @ np.linalg.solve(v1[-2:, -2:], b) / 2
        np.testing.assert_allclose(fit.first_stage["d"].vcov, v1, rtol=1e-8)
        assert fit.get_first_stage_f_stats()["d"] == pytest.approx(f, rel=1e-8)


def same(a, b):
    np.testing.assert_allclose(a.vcov, b.vcov, rtol=1e-12)
    assert a.vcov_meta == b.vcov_meta


@pytest.mark.parametrize("engine", ENGINES)
def test_equal_formulas(engine):
    df = panel(6)

    def fit(vcov, **kwargs):
        return ols("y ~ x | id", df, vcov=vcov, engine=engine, **kwargs)

    same(fit("~ near(t, 0)"), fit("~ t"))
    same(fit("~ state^near(t, 0)"), fit("~ state^t"))
    same(fit("~ t + near(t, 2)"), fit("~ near(t, 2)"))
    same(fit("~ id^t + id^near(t, 2)"), fit("~ id^near(t, 2)"))
    same(fit("~ t^near(t, 2)"), fit("~ t"))
    for short, long in [("NW(2) ~ id + t", "~ id^near(t, 2)"), ("DK(2) ~ t", "~ near(t, 2)")]:
        same(fit(short), fit(long))
        same(fit(short[:5].strip(), panel="~ id + t"), fit(long))
        same(fit({short[:5].strip(): short[7:]}), fit(long))
    for name in ["NW", "dk"]:
        rhs = "id + t" if name == "NW" else "t"
        same(fit(name, panel="~ id + t"), fit(f"{name} ~ {rhs}"))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("periods, lag", [(15, 1), (16, 2), (81, 3)])
def test_default_lag(periods, lag, engine):
    df = panel(7, units=5, periods=periods, gap_units=False)
    fit = ols("y ~ x", df, vcov="NW", panel="~ id + t", engine=engine)
    same(fit, ols("y ~ x", df, vcov=f"NW({lag}) ~ id + t", engine=engine))
    assert fit.vcov_meta["formula"] == f"~ id^near(t, {lag})"
    assert fit.vcov_meta["n_periods"] == periods


@pytest.mark.parametrize("engine", ENGINES)
def test_the_sample_decides_the_periods(engine):
    df = panel(8, units=5, periods=16, gap_units=False)
    missing = df.assign(x=df.x.where(df.t != 15))
    for fit in [ols("y ~ x", df, vcov="DK ~ t", subset="t < 15", engine=engine),
                ols("y ~ x", missing, vcov="DK ~ t", engine=engine)]:
        assert fit.vcov_meta["n_periods"] == 15
        assert fit.vcov_meta["formula"] == "~ near(t, 1)"


@pytest.mark.parametrize("engine", ENGINES)
def test_output(engine):
    df = panel(9)
    fit = ols("y ~ x", df, vcov="NW(3) ~ id + t", engine=engine)
    spec = fit.as_dict()["model_spec"]
    assert spec["cluster_col"] == "~ id^near(t, 3)"
    assert spec["n_periods"] == 10
    text = fit.summary()
    assert "Clustering: ~ id^near(t, 3)" in text and "Periods: 10" in text
    plain = ols("y ~ x", df, vcov="~ id", engine=engine)
    assert "n_periods" not in plain.as_dict()["model_spec"] and "Periods" not in plain.summary()
    assert "formula" not in plain.vcov_meta
    # tests and intervals use T - 1 = 9
    assert fit.results.df_t == 9
    assert fit.test("x = 0") is not None
    assert fit.results.to_dict()["ci_lower"][1] < fit.point_estimate.ravel()[1]


@pytest.mark.parametrize("engine", ENGINES)
def test_ssc(engine):
    df = panel(10)
    text = "~ id + near(t, 2)"
    v, g = expected_ols(df, text)
    n = len(df)
    plain = ols("y ~ x", df, vcov=text, engine=engine, ssc={"k_adj": False, "G_adj": False})
    np.testing.assert_allclose(plain.vcov, v * (n - 2) / (n - 1) * (g - 1) / g, rtol=1e-8)
    # conventional: each product its own count, and with near() that is the periods
    own = ols("y ~ x", df, vcov=text, engine=engine, ssc={"G_df": "conventional"})
    X, _ = design(df, ["x"], [])
    bread = np.linalg.inv(X.T @ X)
    S = X * (df.y.to_numpy() - X @ (bread @ (X.T @ df.y.to_numpy())))[:, None]
    units, t = df.id.nunique(), df.t.nunique()
    M = sum(
        sign * count_ / (count_ - 1) * S.T @ weight_matrix(df, term) @ S
        for sign, count_, term in [(1, units, (["id"], None)), (1, t, ([], ("t", 2))), (-1, t, (["id"], ("t", 2)))]
    )
    np.testing.assert_allclose(own.vcov, bread @ M @ bread * (n - 1) / (n - 2), rtol=1e-8)
    # all levels of the fixed effects count, as in fixest
    assert ols("y ~ x | id", df, vcov="DK(2) ~ t", engine=engine).vcov_meta["dfk"] == 1 + df.id.nunique()


def test_against_pyfixest():
    pf = pytest.importorskip("pyfixest")
    df = panel(11, gap_units=False)
    keys = {"panel_id": "id", "time_id": "t"}
    for vcov in ["NW", "DK"]:
        for formula in ["y ~ x", "y ~ x | id"]:
            theirs = pf.feols(formula, df, vcov=vcov, vcov_kwargs={"lag": 2, **keys})
            rhs = "id + t" if vcov == "NW" else "t"
            ours = ols(formula, df, vcov=f"{vcov}(2) ~ {rhs}")
            np.testing.assert_allclose(
                np.sqrt(np.diag(ours.vcov))[-1], theirs.se().loc["x"], rtol=1e-8
            )


@pytest.mark.parametrize("engine", ENGINES)
def test_column_names(engine):
    df = panel(12).rename(columns={"t": "near", "id": "NW"})
    v, _ = expected_ols(df.rename(columns={"near": "t"}), "~ NW^near(t, 2)")
    for vcov in ["~ NW^near(near, 2)", "NW(2) ~ NW + near", "~ `NW`^near(`near`, 2)"]:
        np.testing.assert_allclose(ols("y ~ x", df, vcov=vcov, engine=engine).vcov, v, rtol=1e-8)
    assert ols("y ~ x", df, vcov="~ near", engine=engine).vcov_meta["n_clusters"] == 10
    # the time can also be a regressor
    assert ols("y ~ x + near", df, vcov="DK(1) ~ near", engine=engine).vcov_meta["n_periods"] == 10


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov, error, needle", [
    ("NW", ValueError, "panel="),
    ("DK(3)", ValueError, "panel="),
    ("NW ~ t", ValueError, "DK"),
    ("NW(2) ~ id + t + state", ValueError, "near"),
    ("DK(2) ~ id + t", ValueError, "near"),
    ("~ near(t)", ValueError, "lag"),
    ("~ near(t, -1)", ValueError, "whole number"),
    ("~ near(t, 1.5)", ValueError, "whole number"),
    ("~ near(t, 1) + near(t, 2)", VcovTypeNotSupportedError, "not supported yet"),
    ("~ near(t, 1) + near(b, 1)", VcovTypeNotSupportedError, "not supported yet"),
    ("HC2 ~ near(t, 1)", VcovTypeNotSupportedError, "HC2"),
    ("~ near(half, 1)", ValueError, "whole numbers"),
    ("~ near(name, 1)", ValueError, "whole numbers"),
    ("~ near(flag, 1)", ValueError, "whole numbers"),
    ("~ near(day, 1)", ValueError, "whole numbers"),
    ("~ near(one, 1)", ValueError, "at least 2 periods"),
])
def test_errors(vcov, error, needle, engine):
    df = panel(13)
    df["half"] = df.t / 2
    df["name"] = "p" + df.t.astype(str)
    df["flag"] = df.t > 4
    df["day"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(df.t, "D")
    df["one"] = 1
    with pytest.raises(error, match=needle):
        ols("y ~ x", df, vcov=vcov, engine=engine)


@pytest.mark.parametrize("vcov", ["NW(1) ~ id + t", "DK ~ t", "~ id + near(t, 1)"])
@pytest.mark.parametrize("engine", ENGINES)
def test_mediation(engine, vcov):
    with pytest.raises(NotImplementedError, match="not supported yet"):
        ols("y ~ x + via(d)", panel(14), vcov=vcov, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_warning_without_close_periods(engine):
    df = panel(15)
    df["t"] *= 2
    with pytest.warns(UserWarning, match="at most 1 apart"):
        ols("y ~ x", df, vcov="DK(1) ~ t", engine=engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ols("y ~ x", df, vcov="DK(2) ~ t", engine=engine)
        ols("y ~ x", df, vcov="DK(0) ~ t", engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_no_temporary_table_left(engine):
    con = duckdb.connect()
    con.register("source", panel(16))
    ols("y ~ x | id", con.table("source"), vcov="~ state + id^near(t, 2)", engine=engine)
    with pytest.raises(ValueError):
        ols("y ~ x", con.table("source"), vcov="~ near(y, 2)", engine=engine)
    assert con.execute("SELECT count(*) FROM duckdb_tables() WHERE temporary").fetchone()[0] == 0


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_times_that_are_too_large(engine):
    df = panel(0)
    df["t"] = df.t + 10**15
    with pytest.raises(ValueError, match="below 1e15"):
        ols("y ~ x", df, vcov="DK(2) ~ t", engine=engine)
    with pytest.raises(ValueError, match="below 1e15"):
        ols("y ~ l(x)", df, panel="~ id + t", engine=engine)


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
def test_the_time_of_a_singleton_does_not_matter(engine):
    df = panel(0)
    alone = df.iloc[:1].assign(id=10**6, t=1.5)
    # SQL that only DuckDB reads, so that it hands the rows on
    fit = ols("y ~ x | id", pd.concat([df, alone]), vcov="DK(2) ~ t", engine=engine, subset="round(x) < 99")
    np.testing.assert_allclose(fit.vcov, ols("y ~ x | id", df, vcov="DK(2) ~ t", engine=engine).vcov)
