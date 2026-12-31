"""Weights, `ols(..., weights="~ w", weights_type="aweights" | "fweights")`."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols

ENGINES = ("memory", "duckdb")
MODELS = {
    "ols": "y ~ x + v",
    "no_intercept": "y ~ x + v - 1",
    "fe1": "y ~ x + v | a",
    "fe2": "y ~ x + v | a + f",
    "fe3": "y ~ x + v | a + f + c",
    "iv": "y ~ v | x ~ z + v:z",
    "iv_fe": "y ~ v | a + f | x ~ z + v:z",
    "mediation": "y ~ x + via(m, v)",
    "mediation_fe": "y ~ x + via(m, v) | a",
}
CLUSTERED = ("~ b", "~ b + g")
CASES = [
    (model, vcov) for model, vcov in itertools.product(MODELS, ("iid", "HC1", "HC2", "HC3", *CLUSTERED))
    if vcov not in ("HC2", "HC3") or model in ("ols", "no_intercept", "mediation")
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 500
    d = pd.DataFrame({"a": rng.integers(0, 14, n), "b": rng.integers(0, 12, n), "f": rng.integers(0, 6, n),
                      "c": rng.integers(0, 5, n), "g": rng.integers(0, 15, n), "z": rng.normal(size=n), "v": rng.integers(0, 4, n) / 2})
    by_a, by_b = rng.normal(size=14)[d.a], rng.normal(size=12)[d.b]
    d["x"] = (d.z + by_a + by_b + rng.normal(size=n)).round(1)
    d["m"] = 0.5 * d.x + by_b + rng.normal(size=n)
    d["y"] = 3 + d.x + 0.4 * d.m + by_a * rng.normal(size=n) + by_b + rng.normal(size=n)
    d["w"] = rng.choice([0.3, 0.7, 1.0, 2.5, 4.0], n)
    d["k"] = rng.integers(1, 5, n)
    return d


def _fit(formula, data, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not positive semi-definite.*")
        return ols(formula, data, **kwargs)


def _numbers(fit):
    """Everything a fit reports, except how it was computed."""
    if getattr(fit, "mediation_results", None) is not None:
        effects = fit.mediation_results.effects.to_tidy_df()
        out = [effects["estimate"], effects["std_error"]]
        for eq in (*fit.mediation_results.mediator_results.values(), fit.mediation_results.outcome_result):
            out += [eq.coefficients.ravel(), eq.vcov.ravel(), [eq.df_t], [eq.fit_stats[k] for k in sorted(eq.fit_stats)]]
    else:
        out = [fit.point_estimate, np.ravel(fit.vcov), [fit.results.df_t], [fit.fit_stats[k] for k in sorted(fit.fit_stats)]]
        for first in getattr(fit, "first_stage", {}).values():
            out += [first.results.coefficients.ravel(), first.results.vcov.ravel(), [first.f_statistic]]
    return np.concatenate([np.asarray(v, dtype=float).ravel() for v in [*out, [fit.n_obs]]])


def _same(left, right, rtol=1e-7):
    np.testing.assert_allclose(_numbers(left), _numbers(right), rtol=rtol, atol=1e-10)


# -- frequency weights ---------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model,vcov", CASES)
def test_frequency_weights_are_repeated_rows(data, model, vcov, engine):
    repeated = data.loc[data.index.repeat(data.k)]
    _same(_fit(MODELS[model], data, vcov=vcov, engine=engine, weights="~ k", weights_type="fweights"),
          _fit(MODELS[model], repeated, vcov=vcov, engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_singleton_has_frequency_weight_one(data, engine):
    alone = data.head(3).assign(a=[100, 101, 102], k=[1, 2, 1])
    d = pd.concat([data, alone], ignore_index=True)
    fit = ols("y ~ x | a", d, engine=engine, weights="~ k", weights_type="fweights")
    assert (fit.n_obs, fit.n_rows_dropped_singletons) == (data.k.sum() + 2, 2)
    _same(fit, ols("y ~ x | a", d.loc[d.index.repeat(d.k)], engine=engine))
    # an analytic weight does not change that a level has one row
    assert ols("y ~ x | a", d, engine=engine, weights="~ k").n_rows_dropped_singletons == 3


# -- analytic weights ----------------------------------------------------------


def _dummies(d, effects):
    """Constant and dummies, without the first level of each effect."""
    parts = [np.ones((len(d), 1))]
    parts += [pd.get_dummies(d[e], drop_first=True).to_numpy(dtype=float) for e in effects]
    return np.hstack(parts)


def _reference(d, y, X, Z, vcov, w, n_effects=0):
    """Coefficients and variance of weighted least squares or 2SLS, all columns dense."""
    n, k = X.shape
    first = np.linalg.solve(Z.T @ (w[:, None] * Z), Z.T @ (w[:, None] * X))
    X_hat = Z @ first
    bread = np.linalg.inv(X_hat.T @ (w[:, None] * X_hat))
    beta = bread @ (X_hat.T @ (w * y))
    e = y - X @ beta
    if vcov == "iid":
        return beta, bread * (w * e**2).sum() / (n - k)
    scores = (w * e)[:, None] * X_hat
    if vcov.startswith("HC"):
        h = w * np.einsum("ij,jk,ik->i", X_hat, bread, X_hat)
        scores = scores / (1 - h)[:, None] ** {"HC1": 0, "HC2": 0.5, "HC3": 1}[vcov]
        return beta, bread @ (scores.T @ scores) @ bread * n / (n - k)

    def meat(keys):
        s = pd.DataFrame(scores).groupby([d[c].to_numpy() for c in keys]).sum().to_numpy()
        return s.T @ s

    terms = vcov.strip("~ ").split(" + ")
    total = sum(meat([t]) for t in terms) - (meat(terms) if len(terms) == 2 else 0)
    g = min(d[t].nunique() for t in terms)
    return beta, bread @ total @ bread * (n - 1) / (n - k) * g / (g - 1)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model,vcov,compression", [
    (*c, compression) for c in CASES if "mediation" not in c[0]
    for compression in (("auto",) if "iv" in c[0] else ("auto", None, -1))  # 2SLS never compresses
])
def test_analytic_weights_match_the_closed_form(data, model, vcov, engine, compression):
    effects = {"fe1": "a", "fe2": "af", "fe3": "afc", "iv_fe": "af"}.get(model, "")
    const = np.empty((len(data), 0)) if model == "no_intercept" else _dummies(data, effects)
    x, v, z = (data[[c]].to_numpy() for c in "xvz")
    X = np.hstack([v, x, const]) if "iv" in model else np.hstack([x, v, const])
    Z = np.hstack([v, z, v * z, const]) if "iv" in model else X
    beta, var = _reference(data, data.y.to_numpy(), X, Z, vcov, data.w.to_numpy())
    fit = _fit(MODELS[model], data, vcov=vcov, engine=engine, compression=compression, weights="~ w")
    at = [fit.coef_names_.index(name) for name in (("v", "x") if "iv" in model else ("x", "v"))]
    np.testing.assert_allclose(fit.point_estimate.ravel()[at], beta[:2], rtol=1e-8)
    np.testing.assert_allclose(fit.vcov[np.ix_(at, at)], var[:2, :2], rtol=1e-7)
    if model == "ols":
        np.testing.assert_allclose(fit.vcov[0, 0], var[2, 2], rtol=1e-7)
    assert fit.n_obs == len(data)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("vcov", ["iid", "HC1", "HC3", "~ b"])
def test_mediation_equations_are_weighted_regressions(data, vcov, engine):
    fit = ols("y ~ x + via(m, v)", data, vcov=vcov, engine=engine, weights="~ w").mediation_results
    equations = {**fit.mediator_results, "y": fit.outcome_result}
    for outcome, rhs in {"m": "x", "v": "x", "y": "x + m + v"}.items():
        alone = ols(f"{outcome} ~ {rhs}", data, vcov=vcov, engine=engine, weights="~ w")
        np.testing.assert_allclose(equations[outcome].coefficients.ravel(), alone.point_estimate.ravel(), rtol=1e-9)
        np.testing.assert_allclose(equations[outcome].vcov, alone.vcov, rtol=1e-8)
    # total effect with one linear system: that of the regression without mediators
    total = fit.effects.to_tidy_df().query("effect_type == 'total'")
    alone = ols("y ~ x", data, vcov=vcov, engine=engine, weights="~ w")
    np.testing.assert_allclose(total["estimate"], alone.point_estimate.ravel()[1], rtol=1e-9)
    if vcov == "~ b":  # and with clusters also its variance, but for the parameters that ssc counts
        n = len(data)
        a, b = (ols(f, data, vcov="~ b", weights="~ w", ssc={"k_adj": False}) for f in ("y ~ x + via(m, v)", "y ~ x"))
        se = a.mediation_results.effects.to_tidy_df().query("effect_type == 'total'")["std_error"].item()
        np.testing.assert_allclose(se, np.sqrt(b.vcov[1, 1]), rtol=1e-7)
        assert a.n_obs == n


@pytest.mark.parametrize("engine", ENGINES)
def test_fit_statistics(data, engine):
    n, w, y = len(data), data.w.to_numpy(), data.y.to_numpy()

    def ss(columns):
        root = np.sqrt(w)
        resid = root * y - root[:, None] * columns @ np.linalg.lstsq(root[:, None] * columns, root * y, rcond=None)[0]
        return (resid**2).sum()

    xs = data[["x", "v"]].to_numpy()
    for formula, base in {"y ~ x + v": np.ones((n, 1)), "y ~ x + v | a + f": _dummies(data, "af")}.items():
        stats = ols(formula, data, engine=engine, weights="~ w").fit_stats
        full, k = np.hstack([base, xs]), base.shape[1] + 2
        r2 = 1 - ss(full) / ss(np.ones((n, 1)))
        loglik = (np.log(w).sum() - n * (np.log(2 * np.pi) + 1 - np.log(n) + np.log(ss(full)))) / 2
        expected = {"rmse": np.sqrt(ss(full) / w.sum()), "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k),
                    "loglik": loglik, "aic": 2 * k - 2 * loglik, "bic": np.log(n) * k - 2 * loglik}
        if "|" in formula:
            expected["within_r2"] = 1 - ss(full) / ss(base)
        for name, value in expected.items():
            np.testing.assert_allclose(stats[name], value, rtol=1e-9, err_msg=name)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model", MODELS)
def test_the_unit_of_analytic_weights_does_not_matter(data, model, engine):
    fit = ols(MODELS[model], data, engine=engine, weights="~ w")
    for scale in (1e-8, 1e8):
        _same(ols(MODELS[model], data.assign(w=data.w * scale), engine=engine, weights="~ w"), fit)
    _same(ols(MODELS[model], data.assign(w=7.0), engine=engine, weights="~ w"),
          ols(MODELS[model], data, engine=engine), rtol=1e-8)


@pytest.mark.parametrize("engine", ENGINES)
def test_weights_of_very_different_size(data, engine):
    d = data.assign(w=10 ** np.random.default_rng(1).uniform(-3, 3, len(data)))
    X = np.hstack([d[["x", "v"]].to_numpy(), _dummies(d, "af")])
    beta, var = _reference(d, d.y.to_numpy(), X, X, "HC1", d.w.to_numpy())
    fit = ols("y ~ x + v | a + f", d, engine=engine, weights="~ w")
    np.testing.assert_allclose(fit.point_estimate.ravel(), beta[:2], rtol=1e-6)
    np.testing.assert_allclose(fit.vcov, var[:2, :2], rtol=1e-6)


@pytest.fixture(scope="module")
def many_levels():
    """More levels than the direct solver takes, and an unbalanced design."""
    rng = np.random.default_rng(5)
    n = 30_000
    d = pd.DataFrame({"a": rng.integers(0, 4000, n), "f": rng.integers(0, 2500, n)})
    d["x"] = rng.normal(size=n) + rng.normal(size=4000)[d.a]
    d["y"] = d.x + rng.normal(size=4000)[d.a] + rng.normal(size=2500)[d.f] + rng.normal(size=n)
    d["w"], d["k"] = rng.uniform(0.1, 5, n), rng.integers(1, 4, n)
    return d


@pytest.mark.parametrize("kwargs,method", [
    ({"engine": "memory"}, "pcg-memory"),
    ({"engine": "duckdb"}, "pcg-memory"),
    ({"engine": "duckdb", "memory_limit": "64MB", "threads": 1, "resources": "off"}, "pcg-sql"),
])
def test_iterative_solvers(many_levels, kwargs, method):
    # with at most 2000 levels the direct solver would need too much of the 64 MB
    d = many_levels.assign(f=many_levels.f % 1500) if method == "pcg-sql" else many_levels
    fit = ols("y ~ x | a + f", d, weights="~ w", **kwargs)
    assert fit.demean_method == method
    # weighted least squares is least squares on rows times sqrt(w), here with sparse dummies
    from scipy import sparse
    from scipy.sparse.linalg import lsqr

    kept = d[d.groupby("a").a.transform("size").gt(1) & d.groupby("f").f.transform("size").gt(1)]
    root = sparse.diags(np.sqrt(kept.w.to_numpy()))
    D = root @ sparse.hstack([sparse.csr_matrix(pd.get_dummies(kept[c], sparse=True).sparse.to_coo()) for c in "af"])
    y, x = (root @ kept[c].to_numpy() for c in "yx")
    y, x = (v - D @ lsqr(D, v, atol=1e-13, btol=1e-13, iter_lim=5000)[0] for v in (y, x))
    np.testing.assert_allclose(fit.point_estimate.item(), (x @ y) / (x @ x), rtol=1e-7)

    counted = ols("y ~ x | a + f", d, weights="~ k", weights_type="fweights", **kwargs)
    _same(counted, ols("y ~ x | a + f", d.loc[d.index.repeat(d.k)], engine="memory"), rtol=1e-6)


# -- other packages ------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind,column", [("aweights", "w"), ("fweights", "k")])
@pytest.mark.parametrize("model,vcov", [c for c in CASES if "mediation" not in c[0]])
def test_matches_pyfixest(data, model, vcov, kind, column, engine):
    pf = pytest.importorskip("pyfixest")
    formula = MODELS[model].replace("v:z", "vz")
    d = data.assign(vz=data.v * data.z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = pf.feols(formula, d, vcov={"CRV1": vcov.strip("~ ")} if "~" in vcov else vcov,
                          weights=column, weights_type=kind)
    ours = _fit(formula, d, vcov=vcov, engine=engine, weights=f"~ {column}", weights_type=kind)
    assert ours.n_obs == theirs._N
    np.testing.assert_allclose(ours.coef(), theirs.coef().reindex(ours.coef_names_), rtol=1e-6)
    np.testing.assert_allclose(ours.se(), theirs.se().reindex(ours.coef_names_), rtol=1e-6)


# -- the sample ----------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["aweights", "fweights"])
def test_missing_and_zero_weights(data, kind, engine):
    w = data.k.astype(float)
    w[:5], w[5:12] = np.nan, 0
    # level 99 exists only in rows with a weight of zero; level 98 becomes a singleton
    d = data.assign(k=w)
    d.loc[5:6, "a"], d.loc[[11, 12], "a"] = 99, 98
    for formula in ("y ~ x", "y ~ x | a", "y ~ x + i(a)"):
        with pytest.warns(UserWarning, match=r"Dropped 7 row\(s\) with a weight of zero"):
            fit = ols(formula, d, vcov="~ b", engine=engine, weights="~ k", weights_type=kind)
        _same(fit, ols(formula, d[12:], vcov="~ b", engine=engine, weights="~ k", weights_type=kind))
        assert "a::99" not in fit.coef_names_
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ols("y ~ x", d[12:], engine=engine, weights="~ k", weights_type=kind)


@pytest.mark.parametrize("engine", ENGINES)
def test_wrong_weights(data, engine):
    d = data.assign(bad=data.w.where(data.index != 3, -1.0), text="t", zero=0)

    def error(match, exception=ValueError, formula="y ~ x", **kwargs):
        with pytest.raises(exception, match=match):
            ols(formula, d, engine=engine, **kwargs)

    error(r"'bad' are negative in 1 row", weights="~ bad")
    error("whole numbers, but 'w' has decimals", weights="~ w", weights_type="fweights")
    error("'text' must be numeric", weights="~ text")
    error("mundlak.*does not support weights", weights="~ w", formula="y ~ x | a", fe_method="mundlak")
    error("weights_type must be", weights="~ w", weights_type="pweights")
    error("weights must be text", TypeError, weights=d.w)
    for text in ("~ w + k", "~ w | a", "y ~ w", "~ i(k)", "~ 1", "~ w:k", ""):
        error("weights must be one numeric column", weights=text)
    error("No observations", weights="~ zero")


@pytest.mark.parametrize("engine", ENGINES)
def test_transformed_weights_and_other_roles(data, engine):
    d = data.assign(p=np.exp(data.w), lw=data.w)
    plain = ols("y ~ x", d, engine=engine, weights="~ lw")
    _same(ols("y ~ x", d, engine=engine, weights="~ log(p)"), plain)
    _same(ols("y ~ x", d, engine=engine, weights="lw"), plain)
    # the same column as weight and as regressor, outcome, effect or cluster
    for formula, copied, vcov, vcov_copied in (
        ("y ~ x + k", "y ~ x + k2", "HC1", "HC1"), ("k ~ x | a + f", "k2 ~ x | a + f", "HC1", "HC1"),
        ("y ~ x | k + a", "y ~ x | k2 + a", "HC1", "HC1"), ("y ~ x + k | a", "y ~ x + k2 | a", "~ k", "~ k2"),
    ):
        for kind in ("aweights", "fweights"):
            _same(ols(formula, d, vcov=vcov, engine=engine, weights="~ k", weights_type=kind),
                  ols(copied, d.assign(k2=d.k), vcov=vcov_copied, engine=engine, weights="~ k", weights_type=kind))


@pytest.mark.parametrize("engine", ["auto", *ENGINES])
def test_sources_and_subset(data, engine, tmp_path):
    pa = pytest.importorskip("pyarrow")
    data.to_parquet(tmp_path / "d.parquet")
    data.to_csv(tmp_path / "d.csv", index=False)
    for kind in ("aweights", "fweights"):
        options = dict(vcov="~ b", weights="~ k", weights_type=kind, engine=engine)
        expected = ols("y ~ x | a", data[data.f > 1], **options)
        sources = (data, data.astype({"k": "Int64"}), pa.Table.from_pandas(data), tmp_path / "d.parquet", tmp_path / "d.csv")
        for source in sources:
            _same(ols("y ~ x | a", source, subset="~ f > 1", **options), expected)


# -- output --------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind,column", [("aweights", "w"), ("fweights", "k")])
def test_compressed_rows(data, kind, column, engine):
    rows = {}
    for compression in (None, 0, -1):
        fit = ols("y ~ v", data, vcov="~ b", engine=engine, compression=compression, retain_compressed=True,
                  weights=f"~ {column}", weights_type=kind)
        df = rows[compression] = fit.df_compressed
        assert df["count"].sum() == fit.n_obs
        w = df["weight"] if kind == "aweights" else 1.0
        total = data[column] @ data.y if kind == "fweights" else data.w @ data.y
        np.testing.assert_allclose((w * df["sum_y"]).sum(), total, rtol=1e-9)
        square = data[column] @ data.y**2
        np.testing.assert_allclose((w * df["sum_y_sq"]).sum(), square, rtol=1e-9)
        assert len(df) == fit.n_compressed_rows
    assert len(rows[None]) == len(data.groupby(["v", "b", column])) < len(rows[-1]) == len(data)
    if kind == "aweights":
        np.testing.assert_allclose(sorted(rows[0]["weight"].unique()), sorted(data.w.unique()), rtol=1e-12)


@pytest.mark.parametrize("model", ["ols", "fe1", "iv", "mediation"])
def test_weights_are_shown(data, model):
    fit = ols(MODELS[model], data, weights="~ w")
    spec = fit.as_dict()["model_spec"]
    assert (spec["weights"], spec["weights_type"]) == ("w", "aweights")
    assert "w (aweights)" in fit.summary()
    without = ols(MODELS[model], data)
    assert "weights" not in without.as_dict()["model_spec"] and "Weights" not in without.summary()
