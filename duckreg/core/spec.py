"""Model description: plain data that says what to estimate. Internal."""

import ast
import json
import math
import re
from dataclasses import asdict, dataclass

from ..utils.formula_parser import _SQL_RESERVED_WORDS

Expr = tuple  # nested, e.g. ("log", ("+", ("col", "x"), ("num", 1.0)))

_LEAVES = {"col": str, "str": str, "sql": str, "num": (int, float)}
_ARITY = {
    **dict.fromkeys(["+", "-", "*", "/", "^", "==", "!=", "<", "<=", ">", ">=", "and", "or"], 2),
    **dict.fromkeys(["neg", "not", "log", "log1p", "exp", "sqrt"], 1),
}


def _check(expr) -> Expr:
    if not isinstance(expr, (tuple, list)) or not expr or not isinstance(expr[0], str):
        raise ValueError(f"not an expression node: {expr!r}")
    op, *args = expr
    if op == "sql":
        if not args or not all(isinstance(a, str) for a in args):
            raise ValueError(f"bad {op!r} node: {expr!r}")
        return tuple(expr)
    if op in _LEAVES:
        if (len(args) != 1 or not isinstance(args[0], _LEAVES[op]) or isinstance(args[0], bool)
                or (isinstance(args[0], float) and not math.isfinite(args[0]))):
            raise ValueError(f"bad {op!r} node: {expr!r}")
        return (op, args[0])
    if not (args if op == "cell" else len(args) == _ARITY.get(op)):
        raise ValueError(f"unknown node or wrong number of arguments: {expr!r}")
    return (op, *map(_check, args))


def columns(expr):
    """Source columns an expression reads. Those inside ``sql`` text are only the listed ones."""
    if expr[0] == "col":
        yield expr[1]
    elif expr[0] == "sql":
        yield from expr[2:]
    elif expr[0] not in _LEAVES:
        for arg in expr[1:]:
            yield from columns(arg)


@dataclass(frozen=True)
class Term:
    name: str  # coefficient or column label shown to the user
    expr: Expr

    def __post_init__(self):
        object.__setattr__(self, "expr", _check(self.expr))


@dataclass(frozen=True)
class SampleSpec:
    where: Expr | None = None
    singletons: str = "iterative"

    def __post_init__(self):
        if self.singletons not in ("iterative", "one_pass", "keep"):
            raise ValueError(f"singletons must be iterative, one_pass or keep, got {self.singletons!r}")
        if self.where is not None:
            object.__setattr__(self, "where", _check(self.where))


_TERM_FIELDS = ("outcomes", "exogenous", "endogenous", "instruments", "mediators", "effects", "clusters")


@dataclass(frozen=True)
class ModelSpec:
    outcomes: tuple
    exogenous: tuple = ()
    endogenous: tuple = ()
    instruments: tuple = ()
    mediators: tuple = ()
    effects: tuple = ()
    clusters: tuple = ()
    nested: tuple = ()
    intercept: bool = True
    vcov: str = "HC1"
    sample: SampleSpec = SampleSpec()

    def __post_init__(self):
        for field in _TERM_FIELDS:
            terms = tuple(getattr(self, field))
            if not all(isinstance(t, Term) for t in terms):
                raise ValueError(f"{field} must hold Term objects")
            object.__setattr__(self, field, terms)
        nested = tuple(
            (c, p) for item in self.nested
            for c, p in (item,)
        ) if all(isinstance(item, (tuple, list)) and len(item) == 2 for item in self.nested) else None
        if nested is None or not all(isinstance(c, str) and isinstance(p, Term) for c, p in nested):
            raise ValueError("nested must hold (child_name, Term) pairs")
        object.__setattr__(self, "nested", nested)


def to_json(spec: ModelSpec) -> str:
    return json.dumps(asdict(spec), allow_nan=False)


def from_json(text: str) -> ModelSpec:
    data = json.loads(text)
    for field in _TERM_FIELDS:
        data[field] = [Term(**t) for t in data[field]]
    data["nested"] = [(c, Term(**p)) for c, p in data.get("nested", ())]
    data["sample"] = SampleSpec(**data["sample"])
    return ModelSpec(**data)


# -- expression text -----------------------------------------------------------

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^",
           ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
# names SQL reads as keywords or values rather than columns
_KEYWORDS = _SQL_RESERVED_WORDS | {"CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP",
                                   "LOCALTIME", "LOCALTIMESTAMP", "CURRENT_USER", "USER"}
_NUMBER = re.compile(r"(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


class _Unsupported(Exception):
    pass


def _parse(text: str, sql: str, is_subset: bool = False) -> Expr:
    """Whitelisted Python syntax becomes nodes; anything else stays SQL text."""
    if "#" in text or "--" in text:  # a comment in one language, an operator in the other
        return ("sql", sql)
    source = re.sub(r"'[^']*'|\^", lambda m: "**" if m[0] == "^" else m[0], text).strip()

    def walk(node):
        segment = ast.get_source_segment(source, node)
        match node:
            # the segment test rejects identifiers Python normalises (NFKC)
            case ast.Name(id=name) if segment == name and name.upper() not in _KEYWORDS:
                return ("col", name)
            # rejects double quotes, escapes and '' (all mean something else in SQL)
            case ast.Constant(value=str(value)) if segment == f"'{value}'" and not {"'", "\\"} & set(value):
                return ("str", value)
            case ast.Constant(value=int() | float() as value) if _NUMBER.fullmatch(segment) and math.isfinite(value):
                return ("num", value)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
                if is_subset and isinstance(op, ast.Pow) and (
                    (isinstance(left, ast.BinOp) and isinstance(left.op, ast.Pow)
                     and not ast.get_source_segment(source, left).startswith("("))
                    or (isinstance(right, ast.BinOp) and isinstance(right.op, ast.Pow)
                        and not ast.get_source_segment(source, right).startswith("("))
                ):
                    raise _Unsupported
                return (_BINARY[type(op)], walk(left), walk(right))
            case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in _BINARY:
                return (_BINARY[type(op)], walk(left), walk(right))
            case ast.UnaryOp(op=ast.USub(), operand=arg):
                if is_subset and isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Pow) \
                        and not ast.get_source_segment(source, arg).startswith("("):
                    raise _Unsupported
                return ("neg", walk(arg))
            case ast.UnaryOp(op=ast.Not(), operand=arg):
                return ("not", walk(arg))
            case ast.BoolOp(op=op, values=values):
                out = walk(values[0])
                for value in values[1:]:
                    out = ("and" if isinstance(op, ast.And) else "or", out, walk(value))
                return out
            case ast.Call(func=ast.Name(id=func), args=[arg], keywords=[]) \
                    if func.lower() in ("log", "log1p", "exp", "sqrt"):
                # subset is raw DuckDB SQL, where log() is base 10
                if is_subset and func.lower() == "log":
                    raise _Unsupported
                return (func.lower(), walk(arg))
        raise _Unsupported

    try:
        return walk(ast.parse(source, mode="eval").body)
    except (SyntaxError, ValueError, RecursionError, _Unsupported):
        return ("sql", sql)


def _variable(var, formula=None) -> Term:
    if var.is_expr():
        expr = _parse(var.name, var.get_sql_expression())
        if expr[0] == "sql" and formula is not None:
            cols = set()
            formula._collect_source_columns(var, cols)
            expr = ("sql", expr[1], *sorted(cols))
        return Term(var.display_name, expr)
    expr = ("col", var.name)
    if var.transform.value != "none":
        if var.transform_shift:
            expr = ("+", expr, ("num", var.transform_shift))
        expr = (var.transform.value, expr)
    return Term(var.display_name, expr)


def from_formula(formula, *, vcov: str, clusters=(), subset: str | None = None,
                 singletons: str = "iterative") -> ModelSpec:
    """Build a ModelSpec from a parsed ``Formula``; ``clusters`` are column or merged-effect names."""
    merged = {m.name: Term(m.name, ("cell", *(_variable(c, formula).expr for c in m.components)))
              for m in formula.merged_fes}

    def cluster(name):
        if "^" in name:
            parts = [p.strip() for p in name.split("^")]
            return Term("_".join(parts), ("cell", *(("col", p) for p in parts)))
        return merged.get(name) or Term(name, ("col", name))

    endogenous = {v.name for v in formula.endogenous}
    exogenous = [_variable(v, formula) for v in formula.covariates
                 if not v.is_intercept() and v.name not in endogenous]
    exogenous += [Term(i.name, ("*", _variable(i.var1, formula).expr, _variable(i.var2, formula).expr))
                  for i in formula.interactions]
    fe_by_sql = {v.sql_name: v.display_name for v in formula.fixed_effects}
    nested = tuple(
        (fe_by_sql.get(n.child_sql_name, n.child_name), Term(n.parent_name, ("col", n.parent_name)))
        for n in formula.nested_fes
    )
    return ModelSpec(
        outcomes=[_variable(v, formula) for v in formula.outcomes],
        exogenous=exogenous,
        endogenous=[_variable(v, formula) for v in formula.endogenous],
        instruments=[_variable(v, formula) for v in formula.instruments],
        mediators=[_variable(v, formula) for v in formula.mediators],
        effects=[*(_variable(v, formula) for v in formula.fixed_effects), *merged.values()],
        clusters=[cluster(c) for c in clusters],
        nested=nested,
        intercept=formula.has_intercept,
        vcov=vcov,
        sample=SampleSpec(_parse(subset, subset, is_subset=True) if subset else None, singletons),
    )
