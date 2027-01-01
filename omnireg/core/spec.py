"""Model description: plain data that says what to estimate. Internal."""

import json
import math
from dataclasses import asdict, dataclass

from .. import _core
from .vcov import SSCConfig

Expr = tuple  # nested, e.g. ("log", ("+", ("col", "x"), ("num", 1.0)))

_LEAVES = {"col": str, "str": str, "sql": str, "num": (int, float), "shift": str, "sunab": str}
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
    if op == "shift":  # the column this many periods earlier
        if len(args) != 2 or not isinstance(args[0], str) or type(args[1]) is not int:
            raise ValueError(f"bad {op!r} node: {expr!r}")
        return tuple(expr)
    if op == "sunab":  # cohort, time, reference period (None for etwfe), reference cohort or None
        cohort, time, ref_p, ref_c = args
        if not (isinstance(cohort, str) and isinstance(time, str) and all(
                ref is None or type(ref) is int for ref in (ref_p, ref_c))):
            raise ValueError(f"bad {op!r} node: {expr!r}")
        return tuple(expr)
    if op == "factor":  # column, reference level, name and expression of the numeric variable
        column, reference, name, by = args
        if not isinstance(column, str) or (name is None) != (by is None):
            raise ValueError(f"bad {op!r} node: {expr!r}")
        return (op, column, reference, name, None if by is None else _check(by))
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
    if expr[0] in ("col", "shift"):
        yield expr[1]
    elif expr[0] == "sunab":
        yield from expr[1:3]
    elif expr[0] == "sql":
        yield from expr[2:]
    elif expr[0] == "factor":
        yield expr[1]
        if expr[4] is not None:
            yield from columns(expr[4])
    elif expr[0] not in _LEAVES:
        for arg in expr[1:]:
            yield from columns(arg)


def shifts(spec: "ModelSpec") -> set:
    """The distinct (column, k) lags and leads of a model."""
    def walk(expr):
        if expr[0] == "shift":
            yield expr[1:]
        elif expr[0] == "factor":
            if expr[4] is not None:
                yield from walk(expr[4])
        elif expr[0] not in _LEAVES:
            for arg in expr[1:]:
                yield from walk(arg)

    numeric = (*spec.outcomes, *spec.exogenous, *spec.endogenous, *spec.instruments, *spec.mediators)
    return {s for t in numeric for s in walk(t.expr) if s[1]}


def has_sql(expr) -> bool:
    if expr[0] == "factor":
        return expr[4] is not None and has_sql(expr[4])
    return expr[0] == "sql" or expr[0] not in _LEAVES and any(map(has_sql, expr[1:]))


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


@dataclass(frozen=True)
class WeightSpec:
    term: Term
    type: str  # "aweights" (analytic) or "fweights" (frequency)


@dataclass(frozen=True)
class PanelSpec:
    unit: str
    time: str


@dataclass(frozen=True)
class NearSpec:
    time: str
    lag: int | None  # None: the default, from the number of periods
    terms: tuple  # indices of the terms in ``dependence`` with near()


@dataclass(frozen=True)
class DistSpec:
    lat: str
    lon: str
    km: float
    terms: tuple  # indices of the terms in ``dependence`` with dist()


@dataclass(frozen=True)
class LpSpec:
    horizons: tuple  # of the outcome ``lp(y, horizons)``, one per outcome
    clean: str | None  # 0/1 column of ``clean=``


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
    dependence: tuple = ()
    nested: tuple = ()
    intercept: bool = True
    vcov: str = "HC1"
    ssc: SSCConfig = SSCConfig()
    weights: WeightSpec | None = None
    sample: SampleSpec = SampleSpec()
    panel: PanelSpec | None = None
    near: NearSpec | None = None
    dist: DistSpec | None = None
    lp: LpSpec | None = None

    def __post_init__(self):
        for field in _TERM_FIELDS:
            terms = tuple(getattr(self, field))
            if not all(isinstance(t, Term) for t in terms):
                raise ValueError(f"{field} must hold Term objects")
            object.__setattr__(self, field, terms)
        may_be_empty = {i for weight in (self.near, self.dist) if weight for i in weight.terms}
        if not all(
            isinstance(t, (tuple, list)) and (t or i in may_be_empty) and all(isinstance(c, str) for c in t)
            for i, t in enumerate(self.dependence)
        ):
            raise ValueError("dependence must hold non-empty sequences of cluster names")
        object.__setattr__(self, "dependence", tuple(tuple(t) for t in self.dependence))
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
    if "dependence" not in data:
        data["dependence"] = [(t.name,) for t in data["clusters"]]
    data["nested"] = [(c, Term(**p)) for c, p in data.get("nested", ())]
    data["ssc"] = SSCConfig(**data.get("ssc", {}))
    if data.get("weights"):
        data["weights"] = WeightSpec(Term(**data["weights"]["term"]), data["weights"]["type"])
    data["sample"] = SampleSpec(**data["sample"])
    if data.get("panel"):
        data["panel"] = PanelSpec(**data["panel"])
    if data.get("dist"):
        data["dist"] = DistSpec(**data["dist"] | {"terms": tuple(data["dist"]["terms"])})
    if data.get("near"):
        data["near"] = NearSpec(data["near"]["time"], data["near"]["lag"], tuple(data["near"]["terms"]))
    if data.get("lp"):
        data["lp"] = LpSpec(tuple(data["lp"]["horizons"]), data["lp"]["clean"])
    return ModelSpec(**data)


def from_formula(formula, *, vcov: str, subset: str | None = None,
                 singletons: str = "iterative", weights: str | None = None,
                 weights_type: str = "aweights", panel: str | None = None) -> ModelSpec:
    """Build a ModelSpec from a parsed ``Formula``."""
    options = json.dumps({
        "vcov": vcov,
        "subset": subset,
        "singletons": singletons,
        "weights": weights,
        "weights_type": weights_type,
        "panel": panel,
    })
    return from_json(_core.model_spec(formula.raw_formula, options))
