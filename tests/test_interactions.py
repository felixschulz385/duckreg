"""Interactions of three and more variables, and the IV part without parentheses."""

import json

import numpy as np
import pandas as pd
import pytest

from omnireg import _core, ols

ENGINES = ["memory", "duckdb"]


def _frame(n=1500):
    rng = np.random.default_rng(11)
    df = pd.DataFrame({name: rng.normal(size=n) for name in "xzwv"})
    df["f"] = rng.integers(0, 30, n)
    df["d"] = df.z + 0.5 * df.z * df.w + df.v + rng.normal(size=n)
    df["y"] = df.x + df.d + 0.4 * df.x * df.z * df.w + df.v + df.f / 20 + rng.normal(size=n)
    df.loc[:20, "w"] = np.nan
    return df


DF = _frame()


def _by_hand(formula, products, **kwargs):
    """Fit with the products as columns p0, p1, ..., which stand for {0}, {1}, ... in the formula."""
    hand = DF.copy()
    for i, factors in enumerate(products):
        hand[f"p{i}"] = np.prod([np.exp(DF.x) if f == "exp(x)" else DF[f] for f in factors.split(":")], axis=0)
    return ols(formula.format(*(f"p{i}" for i in range(len(products)))), hand, **kwargs)


def _same(got, want):
    np.testing.assert_allclose(got.coef(), want.coef(), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(got.se(), want.se(), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fe", ["", " | f"])
@pytest.mark.parametrize("term, main, products", [
    ("x:z:w", [], ["x:z:w"]),
    ("x*z*w", ["x", "z", "w"], ["x:z", "x:w", "z:w", "x:z:w"]),
    ("x*z:w", ["x"], ["z:w", "x:z:w"]),
    ("exp(x):z:w:v", [], ["exp(x):z:w:v"]),
    ("x*z + z:x + w:z:x + x:z:w", ["x", "z"], ["x:z", "w:z:x"]),  # the order does not make a new term
])
def test_products_of_columns(term, main, products, fe, engine):
    got = ols(f"y ~ {term}{fe}", DF, engine=engine)
    columns = " + ".join(main + [f"{{{i}}}" for i in range(len(products))])
    assert [n for n in got.coef().index if n != "Intercept"] == main + products
    _same(got, _by_hand(f"y ~ {columns}{fe}", products, engine=engine))


@pytest.mark.parametrize("engine", ENGINES)
def test_iv_part_without_parentheses(engine):
    want = ols("y ~ x | f | (d ~ z + w)", DF, engine=engine)
    _same(ols("y ~ x | f | d ~ z + w", DF, engine=engine), want)
    want = ols("y ~ x | 0 | (d ~ z)", DF, engine=engine)
    for formula in ("y ~ x | 0 | d ~ z", "y ~ x | d ~ z", "y ~ x | (d ~ z)"):
        got = ols(formula, DF, engine=engine)
        assert (got.endogenous_vars, got.instrument_vars) == (["d"], ["z"])
        _same(got, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_interactions_in_the_iv_part(engine):
    got = ols("y ~ x | f | d ~ z*w", DF, engine=engine)
    assert got.instrument_vars == ["z", "w", "z:w"]
    _same(got, _by_hand("y ~ x | f | d ~ z + w + {0}", ["z:w"], engine=engine))
    # x:d is endogenous, so it is no control
    got = ols("y ~ x + x:d | f | d + d:x ~ z + z:x", DF, engine=engine)
    assert got.exogenous_vars == ["x"]
    assert got.endogenous_vars == ["d", "d:x"]
    _same(got, _by_hand("y ~ x | f | d + {0} ~ z + {1}", ["d:x", "z:x"], engine=engine))


@pytest.mark.parametrize("ours, theirs", [
    ("y ~ x*z*w", None),
    ("y ~ x:z:w + v | f", None),
    ("y ~ x*z*w | f | d ~ v", None),
    ("y ~ x | d ~ z", "y ~ x | 0 | d ~ z"),
])
def test_matches_pyfixest(ours, theirs):
    pf = pytest.importorskip("pyfixest")
    want = pf.feols(theirs or ours, DF, vcov="HC1")
    got = ols(ours, DF, se_method="HC1")
    # pyfixest may order the terms differently
    np.testing.assert_allclose(np.sort(got.coef()), np.sort(want.coef()), rtol=1e-6)
    np.testing.assert_allclose(np.sort(got.se()), np.sort(want.se()), rtol=1e-5)


@pytest.mark.parametrize("formula, message", [
    ("y ~ x:z:", "both sides"),
    ("y ~ x**z", "both sides"),
    ("y ~ x:x", "appears twice"),
    ("y ~ x*z:x", "appears twice"),
    ("y ~ " + "*".join(f"x{i}" for i in range(11)), "at most 10"),
    ("y ~ x | f | d ~ z ~ w", "IV part"),
    ("y ~ x | f | d", "IV part"),
    ("y ~ x | f | d ~", "requires both"),
    ("y ~ x | f | d*x ~ z", r"Number of instruments \(1\)"),
])
def test_unclear_formulas_raise(formula, message):
    with pytest.raises(ValueError, match=message):
        _core.parse_formula(formula)


def test_order_of_terms_is_that_of_r():
    names = [i["name"] for i in json.loads(_core.parse_formula("y ~ a*b*c*d"))["interactions"]]
    assert names == "a:b a:c b:c a:d b:d c:d a:b:c a:b:d a:c:d b:c:d a:b:c:d".split()
