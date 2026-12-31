import dataclasses

import pytest

from omnireg.core.spec import ModelSpec, SampleSpec, Term, columns, from_formula, from_json, to_json
from omnireg.utils.formula_parser import FormulaParser


def spec(formula, **kwargs):
    return from_formula(FormulaParser().parse(formula), vcov=kwargs.pop("vcov", "HC1"), **kwargs)


def col(name):
    return ("col", name)


def num(value):
    return ("num", value)


def test_formula_parts_and_names():
    s = spec("y ~ x + log(x + 1) + x:z + 0 | f + a^b | (d ~ z1 + z2)", vcov="CRV1 ~ g + a_b")
    assert [t.name for t in s.outcomes] == ["y"]
    assert [t.name for t in s.exogenous] == ["x", "log(x+1.0)", "x:z"]
    assert s.exogenous[1].expr == ("log", ("+", col("x"), num(1.0)))
    assert s.exogenous[2].expr == ("*", col("x"), col("z"))
    assert [t.name for t in s.endogenous] == ["d"]
    assert [t.name for t in s.instruments] == ["z1", "z2"]
    assert s.effects == (Term("f", col("f")), Term("a_b", ("cell", col("a"), col("b"))))
    assert s.clusters == (Term("g", col("g")), Term("a_b", col("a_b")))
    assert s.dependence == (("g",), ("a_b",))
    assert not s.intercept and s.vcov == "CRV1"


def test_merged_cluster_mediators_and_intercept():
    s = spec("y ~ 1 + x + via(m)", vcov="~ a^b")
    assert [t.name for t in s.exogenous] == ["x"] and s.intercept
    assert s.mediators == (Term("m", col("m")),)
    assert s.clusters == (Term("a", col("a")), Term("b", col("b")))
    assert s.dependence == (("a", "b"),)


def test_names_equal_the_display_names():
    parsed = FormulaParser().parse("y ~ I(x^2) + (q == 3) + exp(x - 2) + x*log(z)")
    names = [t.name for t in from_formula(parsed, vcov="iid").exogenous]
    expected = [v.display_name for v in parsed.covariates] + [i.name for i in parsed.interactions]
    assert names == expected


@pytest.mark.parametrize("text, expr", [
    ("x^2", ("^", col("x"), num(2))),
    ("-x^2", ("neg", ("^", col("x"), num(2)))),
    ("2^3^2", ("^", num(2), ("^", num(3), num(2)))),
    ("x / 2.5 - z", ("-", ("/", col("x"), num(2.5)), col("z"))),
    ("log1p(x) + sqrt(z)", ("+", ("log1p", col("x")), ("sqrt", col("z")))),
    ("LOG(x)", ("log", col("x"))),
    ("q != 3 and not c == 'a'", ("and", ("!=", col("q"), num(3)), ("not", ("==", col("c"), ("str", "a"))))),
    ("c == 'a^b'", ("==", col("c"), ("str", "a^b"))),
    ("x >= 1e3 or x < -1", ("or", (">=", col("x"), num(1000.0)), ("<", col("x"), ("neg", num(1))))),
    ("ﬁ + 1", ("+", col("ﬁ"), num(1))),  # Rust keeps NFKC-normalised names as columns
])
def test_expression_text_becomes_nodes(text, expr):
    assert spec(f"y ~ I({text})").exogenous[0].expr == expr


@pytest.mark.parametrize("text", [
    "q = 3", "c LIKE 'a%'", "q IN (1, 2)", "CAST(x AS INTEGER)", "x % 2", "x // 2", "a & b", "a | b",
    "1 < x < 2", 'c == "a"', "c == 'it''s'", "c == 'a' 'b'", "true", "x > null", "d < current_date",
    "a AND b", "a.b + 1", "abs(x)", "x == True", "x > 0x10", "x - -1 --1", "x # 2", "log(x, 2)",
])
def test_anything_else_stays_sql(text):
    node = spec("y ~ x", subset=text).sample.where
    assert node == ("sql", text)


def test_sql_node_of_a_term_holds_translated_text_and_columns():
    assert spec("y ~ I(x % 2 == 1)").exogenous[0].expr == ("sql", "x % 2 = 1", "x")
    assert spec("y ~ I(a % 2 + b)").exogenous[0].expr == ("sql", "a % 2 + b", "a", "b")
    assert spec("y ~ I(c == 'CA' and x % 2 == 1)").exogenous[0].expr == ("sql", "c = 'CA' and x % 2 = 1", "c", "x")


def test_subset():
    assert spec("y ~ x").sample == SampleSpec(None, "iterative")
    s = spec("y ~ x", subset="x^2 > 1", singletons="one_pass")
    assert s.sample == SampleSpec((">", ("^", col("x"), num(2)), num(1)), "one_pass")
    # raw SQL in subset: log() is base 10 there, so it must not become the natural log
    assert spec("y ~ x", subset="log(x) > 1").sample.where == ("sql", "log(x) > 1")
    assert spec("y ~ log(x)").exogenous[0].expr == ("log", col("x"))
    # minus in front of power and power chains stay SQL in subset only
    for expr in ("-x^2 > 0", "-x^2", "2^3^2 > 1", "2^3^2", "2^-x^2 > 0", "-(x+1)^2 > 0", "x^(x+1)^2 > 1"):
        assert spec("y ~ x", subset=expr).sample.where == ("sql", expr)
    assert spec("y ~ I(-x^2)").exogenous[0].expr == ("neg", ("^", col("x"), num(2)))
    assert spec("y ~ I(2^3^2)").exogenous[0].expr == ("^", num(2), ("^", num(3), num(2)))


def test_declared_nesting():
    s = spec("y ~ x | city %in% state + year")
    assert s.effects == (Term("city", col("city")), Term("year", col("year")))
    assert s.nested == (("city", Term("state", col("state"))),)


def test_columns():
    assert list(columns(("cell", col("a"), ("+", col("b"), num(1))))) == ["a", "b"]
    assert list(columns(("sql", "a + 1"))) == []
    assert list(columns(("sql", "a + b % 2", "a", "b"))) == ["a", "b"]


def test_json_round_trip_is_exact():
    s = spec("y ~ log(x + 0.1) + I(c == 'ü \"') + I(x % 2 == 1) | city %in% state + a^b | (d ~ z)",
             vcov="~ g", subset="x > 9007199254740993")
    s = dataclasses.replace(s, intercept=False, exogenous=(*s.exogenous, Term("t", num(0.1 + 0.2))))
    back = from_json(to_json(s))
    assert back == s and isinstance(back, ModelSpec)
    assert back.sample.where[2][1] == 9007199254740993
    assert to_json(back) == to_json(s)


@pytest.mark.parametrize("expr", [
    ("median", ("col", "x")), ("+", ("col", "x")), ("log", ("col", "x"), ("num", 1)), ("col", 1),
    ("num", "1"), ("num", True), ("num", float("inf")), ("cell",), (), "x", (["col"], "x"),
    ("neg", ("foo", 1)), ("sql",), ("sql", 1), ("sql", "x", 1),
])
def test_unknown_nodes_are_rejected(expr):
    with pytest.raises(ValueError):
        Term("t", expr)


def test_unknown_nodes_are_rejected_from_json():
    text = to_json(spec("y ~ x")).replace('["col", "x"]', '["median", ["col", "x"]]')
    with pytest.raises(ValueError):
        from_json(text)


def test_other_validation():
    with pytest.raises(ValueError):
        SampleSpec(singletons="all")
    with pytest.raises(ValueError):
        ModelSpec(outcomes=["y"])
    with pytest.raises(ValueError):
        ModelSpec(outcomes=[Term("y", col("y"))], nested=[("city", "state")])
