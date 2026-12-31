"""The small-sample correction, `ols(..., ssc={...})`."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from omnireg import ols

ENGINES = ("memory", "duckdb")
MODELS = {
    "ols": "y ~ x + w",
    "fe": "y ~ x + w | a + f",
    "iv": "y ~ w | a | x ~ z",
    "mediation": "y ~ x + via(m, w) | a",
}
CHOICES = [
    dict(zip(("k_adj", "k_fixef", "G_adj", "G_df"), values))
    for values in itertools.product((True, False), ("nonnested", "full", "none"), (True, False), ("min", "conventional"))
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 400
    d = pd.DataFrame({"a": rng.integers(0, 14, n), "b": rng.integers(0, 9, n), "f": rng.integers(0, 6, n),
                      "z": rng.normal(size=n), "w": rng.normal(size=n)})
    by_a, by_b = rng.normal(size=14)[d.a], rng.normal(size=9)[d.b]
    d["x"] = d.z + by_a + by_b + rng.normal(size=n)
    d["m"] = 0.5 * d.x + by_b + rng.normal(size=n)
    d["y"] = d.x + 0.4 * d.m + by_a * rng.normal(size=n) + by_b + rng.normal(size=n)
    return d


def _variances(formula, data, vcov, engine, **ssc):
    fit = ols(formula, data, vcov=vcov, engine=engine, ssc=ssc)
    if "via" not in formula:
        return np.asarray(fit.vcov)
    return fit.mediation_results.effects.to_tidy_df()["std_error"].to_numpy() ** 2


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model", MODELS)
def test_factors_of_one_way_clustering(data, model, engine):
    def var(**ssc):
        return _variances(MODELS[model], data, "~ b", engine, **{"k_adj": False, "G_adj": False, **ssc})

    plain, g = var(), data.b.nunique()
    np.testing.assert_allclose(var(G_adj=True), plain * g / (g - 1), rtol=1e-9)
    np.testing.assert_allclose(var(G_adj=True, G_df="conventional"), plain * g / (g - 1), rtol=1e-9)
    if model in ("ols", "fe"):
        n, k = len(data), 3 if model == "ols" else 2
        levels = 0 if model == "ols" else 14 + 6 - 1
        np.testing.assert_allclose(var(k_adj=True), plain * (n - 1) / (n - k - levels), rtol=1e-9)
        np.testing.assert_allclose(var(k_adj=True, k_fixef="none"), plain * (n - 1) / (n - k), rtol=1e-9)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model", MODELS)
def test_conventional_g_df_gives_each_product_its_own_factor(data, model, engine):
    def var(vcov, **ssc):
        return _variances(MODELS[model], data, vcov, engine, k_adj=False, **ssc)

    both = var("~ a + b", G_df="conventional")
    np.testing.assert_allclose(both, var("~ a") + var("~ b") - var("~ a^b"), rtol=1e-8)
    assert not np.allclose(both, var("~ a + b"), rtol=1e-4)


def test_nested_effects_count_only_with_full(data):
    def var(**ssc):
        return _variances("y ~ x | a", data, "~ a", "memory", G_adj=False, **ssc)[0, 0]

    n, plain = len(data), var(k_adj=False)
    for k_fixef, k in (("nonnested", 1 + 1), ("full", 1 + 14), ("none", 1)):
        assert var(k_fixef=k_fixef) == pytest.approx(plain * (n - 1) / (n - k), rel=1e-9)


@pytest.mark.parametrize("vcov", ["iid", "HC1", "~ a", {"CRV1": "a + b"}])
@pytest.mark.parametrize("model", ["ols", "fe", "iv"])
def test_every_choice_matches_pyfixest(data, model, vcov):
    pf = pytest.importorskip("pyfixest")
    theirs = vcov if isinstance(vcov, dict) else {"~ a": {"CRV1": "a"}}.get(vcov, vcov)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ssc in CHOICES:
            ref = pf.feols(MODELS[model], data, vcov=theirs, ssc=pf.ssc(**ssc))
            fit = ols(MODELS[model], data, vcov=vcov, ssc=ssc).tidy().set_index("variable")
            expected = ref.tidy().loc[fit.index]
            np.testing.assert_allclose(fit["std_error"], expected["Std. Error"], rtol=1e-6, err_msg=str(ssc))
            np.testing.assert_allclose(fit["p_value"], expected["Pr(>|t|)"], rtol=1e-5, atol=1e-12, err_msg=str(ssc))


@pytest.mark.parametrize("bad, message", [
    ({"kadj": False}, "unknown field `kadj`, expected one of `k_adj`"),
    ({"k_fixef": "some"}, "unknown variant `some`"),
    ({"G_adj": "no"}, "expected a boolean"),
    ("none", "invalid ssc"),
])
def test_wrong_input_is_an_error(data, bad, message):
    with pytest.raises(ValueError, match=message):
        ols("y ~ x", data, ssc=bad)
