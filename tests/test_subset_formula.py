"""``subset`` as a formula, against rows selected in pandas."""

import numpy as np
import pandas as pd
import pytest

from omnireg import ols


def _data(n=400):
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    z[::17] = np.nan
    return pd.DataFrame({
        "x": x, "z": z, "y": x + rng.normal(size=n), "year": rng.integers(1998, 2004, n),
        "state": rng.choice(["CA", "NY", "it's"], n), "treated": rng.random(n) < 0.4,
        "f": rng.integers(0, 9, n), "my.var": rng.integers(0, 3, n), "class": rng.integers(0, 3, n),
        "a b": rng.integers(0, 3, n),
    })


DF = _data()
CASES = [
    ("~ year >= 2000", DF.year >= 2000),
    ('~ year >= 2000 & state != "CA" | x > 1', (DF.year >= 2000) & (DF.state != "CA") | (DF.x > 1)),
    ("~ year >= 2000 and not state == 'CA'", (DF.year >= 2000) & (DF.state != "CA")),
    ("~ year %in% c(1999, 2001)", DF.year.isin([1999, 2001])),
    ("~ !(state %in% c('CA', \"it's\"))", DF.state == "NY"),
    ("~ state %in% 'it\\'s'", DF.state == "it's"),
    ("~ x * 2 %in% c(-1, 2)", None),  # binds more tightly than *, as in R: x * (2 %in% c(-1, 2))
    ("~ treated", DF.treated),
    ("~ !treated & x > 0", ~DF.treated & (DF.x > 0)),
    ("~ treated == TRUE", DF.treated),
    ("~ treated == False", ~DF.treated),
    ("~ my.var == 1 & class < 2 & `a b` > 0", (DF["my.var"] == 1) & (DF["class"] < 2) & (DF["a b"] > 0)),
    ("~ -x^2 > -1", DF.x**2 < 1),
    ("~ log(year) > 7.6", np.log(DF.year) > 7.6),  # the natural logarithm, unlike log() in SQL
    ("~ z > 0", DF.z > 0),
    ("~ !(z > 0)", DF.z <= 0),  # a comparison with a missing value stays missing
    ("~ z > 0 |\n x > 0", (DF.z > 0) | (DF.x > 0)),
]


@pytest.mark.parametrize("engine", ["memory", "duckdb"])
@pytest.mark.parametrize("subset, rows", CASES)
def test_same_as_selected_rows(subset, rows, engine):
    rows = DF.x != 0 if rows is None else rows
    for formula in ("y ~ x", "y ~ x | f"):
        got = ols(formula, DF, subset=subset, engine=engine)
        want = ols(formula, DF[rows], engine=engine)
        assert got.n_obs == want.n_obs < len(DF) or rows.all()
        np.testing.assert_allclose(got.point_estimate, want.point_estimate, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(got.vcov, want.vcov, rtol=1e-7, atol=1e-12)


def test_long_list():
    values = ", ".join(map(str, range(2000, 5000)))
    assert ols("y ~ x", DF, subset=f"~ year %in% c({values})").n_obs == (DF.year >= 2000).sum()


@pytest.mark.parametrize("subset", [
    "~", "~ year = 2000", "~ year BETWEEN 1 AND 2", "~ year IN (1, 2)", "~ x %in% c()", "~ x %in% c(z, 1)",
    "~ is.na(z)", "~ 1 < x < 2", "~ x > 1 && z > 1", "~ x > 1, z > 1", "~ x ~ z", "~ state == 'CA",
    "~ year %in% 2000:2003", "~ x -- 1 >",
])
def test_unreadable_formula_is_an_error(subset):
    with pytest.raises(ValueError, match="cannot read the subset formula"):
        ols("y ~ x", DF, subset=subset)


def test_missing_column():
    with pytest.raises(Exception, match="cutoff"):
        ols("y ~ x", DF, subset="~ year > cutoff")
