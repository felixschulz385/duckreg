"""Thin Python record and quoting helpers backed by ``omnireg._core.parse_formula``."""

import json
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

from .. import _core


class TransformType(Enum):
    """Supported transformation functions."""

    NONE = "none"
    LOG = "log"
    LOG1P = "log1p"
    EXP = "exp"
    SQRT = "sqrt"


_SQL_RESERVED_WORDS = frozenset({
    "SELECT", "FROM", "WHERE", "GROUP", "ORDER", "BY", "AS", "AND", "OR",
    "NOT", "NULL", "TRUE", "FALSE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER",
    "ON", "IN", "IS", "LIKE", "BETWEEN", "CASE", "WHEN", "THEN", "ELSE", "END",
    "HAVING", "LIMIT", "OFFSET", "UNION", "ALL", "DISTINCT", "CREATE", "TABLE",
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "INDEX", "VIEW", "WITH",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "CAST",
})


def needs_quoting(name: str) -> bool:
    """Return whether *name* must be double-quoted as a SQL identifier."""
    if not name or name[0].isdigit():
        return True
    if any(not (ch.isalnum() or ch == "_") for ch in name):
        return True
    return name.upper() in _SQL_RESERVED_WORDS


def quote_identifier(name: str) -> str:
    """Quote an identifier with double quotes when needed for SQL safety."""
    if name.startswith('"') and name.endswith('"'):
        return name
    if needs_quoting(name):
        return f'"{name.replace(chr(34), chr(34) * 2)}"'
    return name


@dataclass(frozen=True)
class Variable:
    """Immutable representation of a parsed variable."""

    name: str
    transform: TransformType = TransformType.NONE
    transform_shift: float = 0.0
    display_name: Optional[str] = None
    sql_name: Optional[str] = None
    is_expression: bool = False

    def is_intercept(self) -> bool:
        """Check if this variable represents an intercept (constant 1)."""
        return self.name == "_intercept"

    def is_expr(self) -> bool:
        """True when this variable is a parenthesised SQL expression."""
        return self.is_expression or self.name.startswith("(")


@dataclass(frozen=True)
class Interaction:
    """Immutable representation of an interaction term."""

    name: str
    sql_name: str
    components: Tuple[Variable, ...]


@dataclass(frozen=True)
class MergedFixedEffect:
    """Immutable representation of a merged fixed effect."""

    name: str
    sql_name: str
    components: Tuple[Variable, ...]


@dataclass(frozen=True)
class NestedFixedEffect:
    """Immutable representation of a declared FE nesting relation."""

    child_name: str
    child_sql_name: str
    parent_name: str
    parent_sql_name: str


@dataclass(frozen=True)
class Formula:
    """Immutable representation of a parsed regression formula."""

    outcomes: Tuple[Variable, ...]
    covariates: Tuple[Variable, ...]
    interactions: Tuple[Interaction, ...]
    fixed_effects: Tuple[Variable, ...]
    merged_fes: Tuple[MergedFixedEffect, ...]
    cluster: Optional[Variable]
    raw_formula: str
    endogenous: Tuple[Variable, ...] = ()
    instruments: Tuple[Variable, ...] = ()
    mediators: Tuple[Variable, ...] = ()
    nested_fes: Tuple[NestedFixedEffect, ...] = ()
    has_intercept: bool = True
    horizons: Tuple[int, ...] = ()  # of the outcome ``lp(y, horizons)``

    def get_outcome_names(self) -> List[str]:
        return [var.name for var in self.outcomes]

    def get_outcome_sql_names(self) -> List[str]:
        return [var.sql_name for var in self.outcomes]

    def get_covariate_names(self) -> List[str]:
        return [var.name for var in self.covariates] + [i.name for i in self.interactions]

    def get_covariate_sql_names(self) -> List[str]:
        return [var.sql_name for var in self.covariates] + [i.sql_name for i in self.interactions]

    def get_fe_names(self) -> List[str]:
        return [var.name for var in self.fixed_effects] + [mfe.name for mfe in self.merged_fes]

    def get_fe_sql_names(self) -> List[str]:
        return [var.sql_name for var in self.fixed_effects] + [mfe.sql_name for mfe in self.merged_fes]

    def get_endogenous_names(self) -> List[str]:
        return [var.name for var in self.endogenous]

    def get_endogenous_display_names(self) -> List[str]:
        return [var.display_name for var in self.endogenous]

    def get_instrument_names(self) -> List[str]:
        return [var.name for var in self.instruments]

    def get_instrument_display_names(self) -> List[str]:
        return [var.display_name for var in self.instruments]

    def has_instruments(self) -> bool:
        return len(self.instruments) > 0

    def has_mediators(self) -> bool:
        return len(self.mediators) > 0


def _decode_var(d: dict) -> Variable:
    return Variable(
        name=d["name"],
        display_name=d["display_name"],
        sql_name=d["sql_name"],
        transform=TransformType(d["transform"]),
        transform_shift=d["transform_shift"],
        is_expression=d["is_expression"],
    )


class FormulaParser:
    """Thin wrapper around ``omnireg._core.parse_formula``."""

    def parse(self, formula: str) -> Formula:
        """Parse a fixest/lfe-style formula string via the Rust core."""
        data = json.loads(_core.parse_formula(formula))
        return Formula(
            outcomes=tuple(_decode_var(v) for v in data["outcomes"]),
            covariates=tuple(_decode_var(v) for v in data["covariates"]),
            interactions=tuple(
                Interaction(
                    name=i["name"],
                    sql_name=i["sql_name"],
                    components=tuple(_decode_var(c) for c in i["components"]),
                )
                for i in data["interactions"]
            ),
            fixed_effects=tuple(_decode_var(v) for v in data["fixed_effects"]),
            merged_fes=tuple(
                MergedFixedEffect(
                    name=m["name"],
                    sql_name=m["sql_name"],
                    components=tuple(_decode_var(c) for c in m["components"]),
                )
                for m in data["merged_fes"]
            ),
            cluster=None,
            raw_formula=formula,
            endogenous=tuple(_decode_var(v) for v in data["endogenous"]),
            instruments=tuple(_decode_var(v) for v in data["instruments"]),
            mediators=tuple(_decode_var(v) for v in data["mediators"]),
            nested_fes=tuple(NestedFixedEffect(**n) for n in data["nested_fes"]),
            has_intercept=data["has_intercept"],
            horizons=tuple((data.get("lp") or {}).get("horizons", ())),
        )
