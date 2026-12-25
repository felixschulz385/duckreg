"""
Formula parsing with clean abstractions following software engineering principles.
"""

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Set
from enum import Enum
import re
import logging

logger = logging.getLogger(__name__)

_FORMULA_IDENTITY_FUNCTIONS = frozenset({"i"})


class VariableRole(Enum):
    """Role of a variable in the regression formula"""
    OUTCOME = "outcome"
    COVARIATE = "covariate"
    FIXED_EFFECT = "fixed_effect"
    CLUSTER = "cluster"
    ENDOGENOUS = "endogenous"
    INSTRUMENT = "instrument"


class TransformType(Enum):
    """Supported transformation functions"""
    NONE = "none"
    LOG = "log"
    LOG1P = "log1p"
    EXP = "exp"
    SQRT = "sqrt"
    
    def to_sql(self, expr: str) -> str:
        """Convert transformation to SQL expression"""
        sql_funcs = {
            TransformType.LOG: f"LN({expr})",
            TransformType.LOG1P: f"LN({expr} + 1)",
            TransformType.EXP: f"EXP({expr})",
            TransformType.SQRT: f"SQRT({expr})",
        }
        return sql_funcs.get(self, expr)


_TRANSFORM_NAME_MAP = {transform.value.lower(): transform for transform in TransformType if transform != TransformType.NONE}
_FORMULA_FUNCTION_NAMES = frozenset(_TRANSFORM_NAME_MAP) | _FORMULA_IDENTITY_FUNCTIONS


# ============================================================================
# Centralized Quoting Logic
# ============================================================================

# SQL reserved words that require quoting
_SQL_RESERVED_WORDS = frozenset({
    'SELECT', 'FROM', 'WHERE', 'GROUP', 'ORDER', 'BY', 'AS', 'AND', 'OR', 
    'NOT', 'NULL', 'TRUE', 'FALSE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER',
    'ON', 'IN', 'IS', 'LIKE', 'BETWEEN', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END',
    'HAVING', 'LIMIT', 'OFFSET', 'UNION', 'ALL', 'DISTINCT', 'CREATE', 'TABLE',
    'INSERT', 'UPDATE', 'DELETE', 'DROP', 'ALTER', 'INDEX', 'VIEW', 'WITH',
    'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'CAST', 'AS'
})


def needs_quoting(name: str) -> bool:
    """
    Check if a column/identifier name needs to be quoted in SQL.
    
    Returns True if the name:
    - Contains special characters (not alphanumeric or underscore)
    - Starts with a digit
    - Is a SQL reserved word
    - Contains spaces, parentheses, operators, etc.
    
    Args:
        name: The identifier name to check
        
    Returns:
        True if quoting is needed, False otherwise
    """
    if not name:
        return True
    
    # Check for numeric names or names starting with digit
    if name.isdigit() or name[0].isdigit():
        return True
    
    # Check if it's a valid Python identifier (alphanumeric + underscore, not starting with digit)
    # This catches most special characters
    if not name.replace('_', '').replace('.', 'x').isalnum():
        return True
    
    # More thorough check for special characters
    for char in name:
        if not (char.isalnum() or char == '_'):
            return True
    
    # Check for SQL reserved words (case-insensitive)
    if name.upper() in _SQL_RESERVED_WORDS:
        return True
    
    return False


def quote_identifier(name: str) -> str:
    """
    Quote an identifier if needed for SQL safety.
    
    Args:
        name: The identifier name to potentially quote
        
    Returns:
        The name, quoted with double quotes if necessary
    """
    # If already quoted, return as-is
    if name.startswith('"') and name.endswith('"'):
        return name
    
    if needs_quoting(name):
        # Escape any existing double quotes by doubling them
        escaped = name.replace('"', '""')
        return f'"{escaped}"'
    return name


def cast_if_boolean(expr: str, col_name: str, boolean_cols: Set[str]) -> str:
    """
    Cast expression to SMALLINT if the column is boolean.
    
    Args:
        expr: The SQL expression
        col_name: The column name to check
        boolean_cols: Set of known boolean column names
        
    Returns:
        The expression, wrapped in CAST if boolean
    """
    if boolean_cols and col_name in boolean_cols:
        return f"CAST({expr} AS SMALLINT)"
    return expr


# Keep backward-compatible aliases with underscore prefix
_needs_quoting = needs_quoting
_quote_identifier = quote_identifier
_cast_if_boolean = cast_if_boolean


def _normalize_variable_name(name: str) -> str:
    """Normalize variable name, converting special cases like '1' to '_intercept'"""
    if name == '1':
        return '_intercept'
    return name


def _make_sql_safe_name(name: str) -> str:
    """Convert a variable name/expression to a SQL-safe identifier.

    Removes special characters, replaces spaces/operators with underscores.
    Examples:
        'log(x+0.01)' -> 'log_x_0_01'
        'L.gdp' -> 'L_gdp'
        '(col == 190)' -> 'col_eq_190'
        '(col != 0)' -> 'col_ne_0'
    """
    if name == '_intercept':
        return '_intercept'

    safe = name
    # Handle multi-char comparison operators first (order matters)
    safe = safe.replace('!=', '_ne_').replace('>=', '_gte_').replace('<=', '_lte_')
    safe = safe.replace('==', '_eq_')
    # Single-char operators
    safe = safe.replace('>', '_gt_').replace('<', '_lt_')
    safe = safe.replace('=', '_eq_').replace('!', '_not_')
    # Structural / arithmetic characters
    safe = safe.replace('(', '_').replace(')', '_').replace('+', '_').replace('-', '_')
    safe = safe.replace('*', '_').replace(':', '_').replace('.', '_').replace(' ', '_')
    safe = safe.replace('^', '_pow_')
    safe = safe.replace('/', '_').replace(',', '_').replace(';', '_')
    safe = safe.replace('&', '_and_').replace('|', '_or_')
    
    # Remove consecutive underscores
    while '__' in safe:
        safe = safe.replace('__', '_')
    safe = safe.strip('_')

    # Ensure it doesn't start with a digit
    if safe and safe[0].isdigit():
        safe = 'x_' + safe

    return safe


# Regex used to extract plain column names from parenthesised expressions
_EXPR_COLUMN_RE = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b')
_BOOLEAN_EXPR_RE = re.compile(
    r'(==|!=|<=|>=|(?<!:):(?!=)|(?<![<>=!])<(?![<>=])|(?<![<>=!])>(?![<>=])|\bIS\b|\bIN\b|\bLIKE\b|\bBETWEEN\b)',
    re.IGNORECASE,
)


def _is_boolean_expression(expr: str) -> bool:
    """Return whether *expr* is expected to evaluate to a boolean."""
    return bool(_BOOLEAN_EXPR_RE.search(expr))


def _translate_formula_expression_to_sql(expr: str) -> str:
    """Translate formula expression syntax into DuckDB SQL."""
    sql = _translate_supported_functions(expr)
    sql = re.sub(r'(?<![!<>=])={2}(?!=)', '=', sql)
    while '^' in sql:
        sql = _replace_power_operator(sql)
    return sql


def _translate_supported_functions(expr: str) -> str:
    """Translate supported formula functions inside a larger expression."""
    parts: List[str] = []
    i = 0
    n = len(expr)

    while i < n:
        char = expr[i]
        if char.isalpha() or char == '_':
            start = i
            i += 1
            while i < n and (expr[i].isalnum() or expr[i] == '_'):
                i += 1
            func_name = expr[start:i]
            j = i
            while j < n and expr[j].isspace():
                j += 1
            if j < n and expr[j] == '(':
                close_idx = _find_matching_paren(expr, j)
                if close_idx != -1 and func_name.lower() in _FORMULA_FUNCTION_NAMES:
                    inner_sql = _translate_formula_expression_to_sql(expr[j + 1:close_idx])
                    parts.append(_formula_function_to_sql(func_name, inner_sql))
                    i = close_idx + 1
                    continue
            parts.append(expr[start:i])
            continue

        parts.append(char)
        i += 1

    return ''.join(parts)


def _formula_function_to_sql(func_name: str, inner_sql: str) -> str:
    """Translate a supported formula function call to SQL."""
    lower_name = func_name.lower()
    if lower_name in _FORMULA_IDENTITY_FUNCTIONS:
        return f"({inner_sql})"

    transform = _TRANSFORM_NAME_MAP.get(lower_name)
    if transform is None:
        return f"{func_name}({inner_sql})"
    return transform.to_sql(f"({inner_sql})")


def _find_matching_paren(expr: str, open_idx: int) -> int:
    """Return the matching closing-paren index for ``expr[open_idx]``."""
    depth = 0
    for idx in range(open_idx, len(expr)):
        if expr[idx] == '(':
            depth += 1
        elif expr[idx] == ')':
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _replace_power_operator(expr: str) -> str:
    """Replace the next ``^`` infix power operator with ``POW(left, right)``."""
    idx = expr.find('^')
    if idx == -1:
        return expr

    left_start = _find_power_operand_start(expr, idx - 1)
    right_end = _find_power_operand_end(expr, idx + 1)

    left = expr[left_start:idx].strip()
    right = expr[idx + 1:right_end].strip()
    if not left or not right:
        raise ValueError(f"Invalid power expression: {expr!r}")

    return f"{expr[:left_start]}POW({left}, {right}){expr[right_end:]}"


def _find_power_operand_start(expr: str, pos: int) -> int:
    """Find the start index of the left operand for a ``^`` operator."""
    while pos >= 0 and expr[pos].isspace():
        pos -= 1
    if pos < 0:
        return 0

    if expr[pos] == ')':
        depth = 1
        pos -= 1
        while pos >= 0 and depth > 0:
            if expr[pos] == ')':
                depth += 1
            elif expr[pos] == '(':
                depth -= 1
            pos -= 1
        start = pos + 1
        while start > 0 and (expr[start - 1].isalnum() or expr[start - 1] in '._'):
            start -= 1
        return start

    while pos >= 0 and (expr[pos].isalnum() or expr[pos] in '._'):
        pos -= 1
    if pos >= 0 and expr[pos] == '-' and (pos == 0 or expr[pos - 1] in ' (*/+-,'):
        pos -= 1
    return pos + 1


def _find_power_operand_end(expr: str, pos: int) -> int:
    """Find the end index of the right operand for a ``^`` operator."""
    n = len(expr)
    while pos < n and expr[pos].isspace():
        pos += 1
    if pos >= n:
        return n

    if expr[pos] == '-':
        pos += 1
        while pos < n and expr[pos].isspace():
            pos += 1
        if pos >= n:
            return n

    if expr[pos] == '(':
        depth = 1
        pos += 1
        while pos < n and depth > 0:
            if expr[pos] == '(':
                depth += 1
            elif expr[pos] == ')':
                depth -= 1
            pos += 1
        return pos

    while pos < n and (expr[pos].isalnum() or expr[pos] in '._'):
        pos += 1
    return pos


@dataclass(frozen=True)
class Variable:
    """Immutable representation of a parsed variable"""
    name: str
    role: VariableRole
    transform: TransformType = TransformType.NONE
    transform_shift: float = 0.0
    display_name: Optional[str] = None
    sql_name: Optional[str] = None  # Clean SQL-safe identifier
    is_expression: bool = False
    expression_is_boolean: bool = False
    
    def __post_init__(self):
        # Build display name from transform info
        if self.display_name is None:
            # For parenthesised expressions like (col == 190), use the
            # SQL-safe alias (e.g. col_eq_190) as the display/coefficient name.
            if self.name.startswith('('):
                object.__setattr__(self, 'display_name', _make_sql_safe_name(self.name))
            else:
                display = self.name
                if self.transform != TransformType.NONE:
                    if self.transform_shift != 0:
                        sign = '+' if self.transform_shift > 0 else ''
                        display = f"{self.transform.value}({self.name}{sign}{self.transform_shift})"
                    else:
                        display = f"{self.transform.value}({self.name})"
                object.__setattr__(self, 'display_name', display)
        
        # Generate SQL-safe name if not provided
        if self.sql_name is None:
            object.__setattr__(self, 'sql_name', _make_sql_safe_name(self.display_name))
    
    def is_intercept(self) -> bool:
        """Check if this variable represents an intercept (constant 1)"""
        return self.name == '_intercept'
    
    def is_expr(self) -> bool:
        """True when this variable is a parenthesised SQL expression, e.g. ``(col == 190)``."""
        return self.is_expression or self.name.startswith('(')

    def get_sql_expression(self) -> str:
        """Generate SQL expression for this variable"""
        # Special case for intercept
        if self.is_intercept():
            return "1"

        # Parenthesised boolean / arithmetic expressions — return as-is after
        # converting Python == to SQL = (DuckDB accepts == but = is safer).
        if self.is_expr():
            return _translate_formula_expression_to_sql(self.name)

        # Build base expression with proper quoting
        base_expr = quote_identifier(self.name)
        
        # Apply transformation if needed
        if self.transform == TransformType.NONE:
            return base_expr

        inner = base_expr
        if self.transform_shift != 0:
            inner = f"({base_expr} + {self.transform_shift})"
        return self.transform.to_sql(inner)
    
    def get_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause fragment: expression AS sql_name"""
        expr = self.get_sql_expression()
        if self.is_expr() and self.expression_is_boolean:
            # Boolean expression result: always cast to SMALLINT so it can
            # be used directly as a numeric covariate in regressions.
            expr = f"CAST({expr} AS SMALLINT)"
        else:
            expr = cast_if_boolean(expr, self.name, boolean_cols or set())
        return f"{expr} AS {quote_identifier(self.sql_name)}"

    def needs_select_alias(self) -> bool:
        """Whether this variable must be materialised before alias-based use."""
        return self.is_expression or self.transform != TransformType.NONE


def _term_key(var: Variable) -> Tuple:
    """Identity of a term: column, transform, shift (``x`` and ``log(x)`` differ)."""
    return (var.name, var.transform, var.transform_shift, var.is_expr())


@dataclass(frozen=True)
class Interaction:
    """Immutable representation of an interaction term"""
    var1: Variable
    var2: Variable
    name: str
    sql_name: str  # Clean SQL-safe identifier
    include_main_effects: bool = True

    def get_sql_expression(self, boolean_cols: Set[str] = None) -> str:
        """Generate SQL expression for interaction term."""
        boolean_cols = boolean_cols or set()

        def _component_expr(var: Variable) -> str:
            expr = var.get_sql_expression()
            if var.is_expr() and var.expression_is_boolean:
                return f"CAST({expr} AS SMALLINT)"
            return cast_if_boolean(expr, var.name, boolean_cols)

        expr1 = _component_expr(self.var1)
        expr2 = _component_expr(self.var2)
        # DOUBLE: integer products overflow (INT32 * INT32, TINYINT * TINYINT)
        return f"(CAST(({expr1}) AS DOUBLE) * CAST(({expr2}) AS DOUBLE))"
    
    def get_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause fragment: expression AS sql_name"""
        expr = self.get_sql_expression(boolean_cols)
        return f"{expr} AS {quote_identifier(self.sql_name)}"


@dataclass(frozen=True)
class MergedFixedEffect:
    """Immutable representation of a merged fixed effect"""
    name: str
    sql_name: str  # Clean SQL-safe identifier
    components: Tuple[Variable, ...]
    use_numeric_merge: bool = False
    
    _NUMERIC_MULTIPLIER = 1_000_000_000  # Constant for numeric merge
    
    def get_sql_expression(self, boolean_cols: Set[str] = None) -> str:
        """Generate SQL expression for merged FE (without alias)"""
        if self.use_numeric_merge and len(self.components) == 2:
            comp_exprs = [f"CAST({c.get_sql_expression()} AS BIGINT)" for c in self.components]
            return f"({comp_exprs[0]} * {self._NUMERIC_MULTIPLIER} + {comp_exprs[1]})"
        
        comp_exprs = [f"CAST({c.get_sql_expression()} AS VARCHAR)" for c in self.components]
        return f"to_json([{', '.join(comp_exprs)}])"
    
    def get_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause fragment: expression AS sql_name"""
        return f"{self.get_sql_expression(boolean_cols)} AS {quote_identifier(self.sql_name)}"

    def get_source_column_names(self) -> List[str]:
        """Get the actual source column names (for NULL checks)"""
        return [comp.name for comp in self.components]


@dataclass(frozen=True)
class NestedFixedEffect:
    """Immutable representation of a declared FE nesting relation."""
    child_name: str
    child_sql_name: str
    parent_name: str
    parent_sql_name: str


@dataclass(frozen=True)
class Formula:
    """Immutable representation of a parsed regression formula"""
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
    
    # -------------------------------------------------------------------------
    # Generic lookup helper
    # -------------------------------------------------------------------------
    
    def _find_in_tuple(self, items: tuple, name: str):
        """Generic lookup by name in a tuple of objects with .name attribute"""
        return next((item for item in items if item.name == name), None)
    
    # -------------------------------------------------------------------------
    # Basic name getters - return raw names for internal use
    # -------------------------------------------------------------------------
    
    def get_outcome_names(self) -> List[str]:
        """Get raw outcome variable names for internal logic"""
        return [var.name for var in self.outcomes]
    
    def get_outcome_display_names(self) -> List[str]:
        """Get display names for outcome variables (for user-facing output)"""
        return [var.display_name for var in self.outcomes]
    
    def get_outcome_sql_names(self) -> List[str]:
        """Get SQL-safe names for outcome variables (for SQL aliases)"""
        return [var.sql_name for var in self.outcomes]
    
    def get_covariate_names(self) -> List[str]:
        """Get all covariate names (raw) including interactions"""
        return [var.name for var in self.covariates] + [i.name for i in self.interactions]
    
    def get_covariate_display_names(self) -> List[str]:
        """Get all covariate display names including interactions"""
        return [var.display_name for var in self.covariates] + [i.name for i in self.interactions]
    
    def get_covariate_sql_names(self) -> List[str]:
        """Get all covariate SQL-safe names including interactions"""
        return [var.sql_name for var in self.covariates] + [i.sql_name for i in self.interactions]
    
    def get_simple_covariate_names(self) -> List[str]:
        """Get only simple covariate names (raw, no interactions)"""
        return [var.name for var in self.covariates]
    
    def get_simple_covariate_display_names(self) -> List[str]:
        """Get only simple covariate display names (no interactions)"""
        return [var.display_name for var in self.covariates]
    
    def get_simple_covariate_sql_names(self) -> List[str]:
        """Get only simple covariate SQL-safe names (no interactions)"""
        return [var.sql_name for var in self.covariates]
    
    def get_fe_names(self) -> List[str]:
        """Get all FE names (raw) including merged FEs"""
        return [var.name for var in self.fixed_effects] + [mfe.name for mfe in self.merged_fes]
    
    def get_fe_display_names(self) -> List[str]:
        """Get all FE display names including merged FEs"""
        return [var.display_name for var in self.fixed_effects] + [mfe.name for mfe in self.merged_fes]
    
    def get_fe_sql_names(self) -> List[str]:
        """Get all FE SQL-safe names including merged FEs"""
        return [var.sql_name for var in self.fixed_effects] + [mfe.sql_name for mfe in self.merged_fes]

    def get_fe_nesting(self) -> List[NestedFixedEffect]:
        """Return declared FE nesting metadata."""
        return list(self.nested_fes)

    def get_nesting_source_columns(self) -> List[str]:
        """Return raw source columns referenced by FE nesting metadata."""
        names: List[str] = []
        seen = set()
        for nesting in self.nested_fes:
            if nesting.parent_name not in seen:
                names.append(nesting.parent_name)
                seen.add(nesting.parent_name)
        return names

    def get_merged_fe_component_map(self) -> Dict[str, Tuple[str, ...]]:
        """Return ``{merged_fe_sql_name: component_sql_names}``."""
        return {
            mfe.sql_name: tuple(comp.sql_name for comp in mfe.components)
            for mfe in self.merged_fes
        }

    def get_fe_dependency_sql_names(self) -> List[str]:
        """Return SQL names needed for FE nesting validation/decomposition."""
        names = []
        seen = set(
            self.get_fe_sql_names()
            + self.get_outcome_sql_names()
            + self.get_covariate_sql_names()
            + [var.sql_name for var in self.endogenous]
            + [var.sql_name for var in self.instruments]
            + [var.sql_name for var in self.mediators]
        )

        for mfe in self.merged_fes:
            for comp in mfe.components:
                if comp.sql_name not in seen:
                    names.append(comp.sql_name)
                    seen.add(comp.sql_name)

        for nesting in self.nested_fes:
            if nesting.parent_sql_name not in seen:
                names.append(nesting.parent_sql_name)
                seen.add(nesting.parent_sql_name)

        return names

    def get_fe_dependency_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT fragments for raw FE dependency columns."""
        boolean_cols = boolean_cols or set()
        parts = []
        seen = set(
            self.get_fe_sql_names()
            + self.get_outcome_sql_names()
            + self.get_covariate_sql_names()
            + [var.sql_name for var in self.endogenous]
            + [var.sql_name for var in self.instruments]
            + [var.sql_name for var in self.mediators]
        )

        for mfe in self.merged_fes:
            for comp in mfe.components:
                if comp.sql_name in seen:
                    continue
                expr = cast_if_boolean(comp.get_sql_expression(), comp.name, boolean_cols)
                parts.append(f"{expr} AS {quote_identifier(comp.sql_name)}")
                seen.add(comp.sql_name)

        for nesting in self.nested_fes:
            if nesting.parent_sql_name in seen:
                continue
            expr = cast_if_boolean(
                quote_identifier(nesting.parent_name),
                nesting.parent_name,
                boolean_cols,
            )
            parts.append(f"{expr} AS {quote_identifier(nesting.parent_sql_name)}")
            seen.add(nesting.parent_sql_name)

        return self._join_select_parts(parts)
    
    def get_endogenous_names(self) -> List[str]:
        """Get names (raw) of endogenous variables"""
        return [var.name for var in self.endogenous]
    
    def get_endogenous_display_names(self) -> List[str]:
        """Get display names of endogenous variables"""
        return [var.display_name for var in self.endogenous]
    
    def get_instrument_names(self) -> List[str]:
        """Get names (raw) of instrumental variables"""
        return [var.name for var in self.instruments]
    
    def get_instrument_display_names(self) -> List[str]:
        """Get display names of instrumental variables"""
        return [var.display_name for var in self.instruments]
    
    def get_exogenous_covariate_names(self) -> List[str]:
        """Get covariate names (raw) excluding endogenous variables"""
        endogenous_names = set(self.get_endogenous_names())
        return [name for name in self.get_covariate_names() if name not in endogenous_names]
    
    def has_instruments(self) -> bool:
        """Check if formula has instrumental variables"""
        return len(self.instruments) > 0

    def get_mediator_names(self) -> List[str]:
        """Get raw mediator variable names (from via(...) syntax)"""
        return [var.name for var in self.mediators]

    def get_mediator_display_names(self) -> List[str]:
        """Get display names for mediator variables"""
        return [var.display_name for var in self.mediators]

    def has_mediators(self) -> bool:
        """Check if formula contains mediator variables (via(...) syntax)"""
        return len(self.mediators) > 0

    # -------------------------------------------------------------------------
    # Lookup methods (using generic helper)
    # -------------------------------------------------------------------------
    
    def get_interaction_by_name(self, name: str) -> Optional[Interaction]:
        return self._find_in_tuple(self.interactions, name)
    
    def get_merged_fe_by_name(self, name: str) -> Optional[MergedFixedEffect]:
        return self._find_in_tuple(self.merged_fes, name)
    
    def get_covariate_by_name(self, name: str) -> Optional[Variable]:
        return self._find_in_tuple(self.covariates, name)
    
    def get_fe_by_name(self, name: str) -> Optional[Variable]:
        return self._find_in_tuple(self.fixed_effects, name)
    
    # -------------------------------------------------------------------------
    # Source column methods (for NULL checks in WHERE clause)
    # -------------------------------------------------------------------------
    
    def _collect_source_columns(self, var: Variable, cols: Set[str]) -> None:
        """Extract underlying source column names from a Variable into *cols*."""
        if var.is_intercept():
            return
        if var.is_expr():
            # Strip single-quoted SQL string literals so values like 'CA' aren't treated as columns.
            stripped = re.sub(r"'(?:''|[^'])*'", " ", var.name)
            for ident in _EXPR_COLUMN_RE.findall(stripped):
                if (
                    ident.upper() not in _SQL_RESERVED_WORDS
                    and ident.lower() not in _FORMULA_FUNCTION_NAMES
                ):
                    cols.add(ident)
        else:
            cols.add(var.name)

    def get_source_columns_for_null_check(self) -> List[str]:
        """Get all source column names needed for NULL checking."""
        cols: Set[str] = set()

        for var_list in (self.outcomes, self.covariates, self.fixed_effects,
                         self.endogenous, self.instruments, self.mediators):
            for var in var_list:
                self._collect_source_columns(var, cols)

        for interaction in self.interactions:
            for comp in (interaction.var1, interaction.var2):
                self._collect_source_columns(comp, cols)

        for mfe in self.merged_fes:
            for comp in mfe.components:
                self._collect_source_columns(comp, cols)

        for parent_name in self.get_nesting_source_columns():
            cols.add(parent_name)

        return list(cols)

    def get_finite_checks(self) -> List[str]:
        """Finiteness predicates for transformed and numeric-expression terms.

        ``ln(0)`` and friends give -inf/NaN, which the raw-column checks miss.
        """
        terms = [*self.outcomes, *self.covariates, *self.endogenous,
                 *self.instruments, *self.mediators]
        terms += [c for i in self.interactions for c in (i.var1, i.var2)]
        return list(dict.fromkeys(
            f"isfinite(CAST(({var.get_sql_expression()}) AS DOUBLE))"
            for var in terms
            if not var.is_intercept() and (
                var.transform != TransformType.NONE
                or (var.is_expr() and not var.expression_is_boolean)
            )
        ))

    def get_expression_null_checks(self) -> List[str]:
        """Get NULL-check predicates for SQL expression terms."""
        checks = []
        for var_list in (self.outcomes, self.covariates, self.fixed_effects, self.endogenous, self.instruments):
            for var in var_list:
                if var.is_expression:
                    checks.append(f"({var.get_sql_expression()}) IS NOT NULL")
        return checks
    
    # -------------------------------------------------------------------------
    # SQL generation methods
    # -------------------------------------------------------------------------
    
    def _join_select_parts(self, parts: List[str]) -> str:
        """Join non-empty SELECT parts with comma"""
        return ", ".join(p for p in parts if p)
    
    def get_outcomes_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause for outcome variables"""
        return self._join_select_parts([
            var.get_select_sql(boolean_cols)
            for var in self.outcomes
        ])
    
    def get_covariates_select_sql(self, boolean_cols: Set[str] = None,
                                  include_interactions: bool = True) -> str:
        """Generate SELECT clause for covariates (optionally including interactions)"""
        boolean_cols = boolean_cols or set()
        parts = [var.get_select_sql(boolean_cols) for var in self.covariates]
        
        if include_interactions:
            parts.extend(i.get_select_sql(boolean_cols) for i in self.interactions)
        
        return self._join_select_parts(parts)
    
    def get_fe_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause for fixed effects (including merged FEs)"""
        boolean_cols = boolean_cols or set()
        parts = []
        
        for var in self.fixed_effects:
            expr = cast_if_boolean(var.get_sql_expression(), var.name, boolean_cols)
            alias = quote_identifier(var.sql_name) if var.needs_select_alias() else quote_identifier(var.name)
            parts.append(f"{expr} AS {alias}")
        
        parts.extend(mfe.get_select_sql(boolean_cols) for mfe in self.merged_fes)
        return self._join_select_parts(parts)
    
    def get_cluster_select_sql(self, boolean_cols: Set[str] = None,
                               alias: str = "__cluster__",
                               fallback_fe: Optional[str] = None) -> str:
        """Generate SELECT clause for cluster variable."""
        boolean_cols = boolean_cols or set()
        col = fallback_fe
        if col is None or not alias:
            return ""
        
        expr = cast_if_boolean(quote_identifier(col), col, boolean_cols)
        return f"{expr} AS {quote_identifier(alias)}"
    
    def get_where_clause_sql(self, user_subset: Optional[str] = None) -> str:
        """Generate complete WHERE clause with NULL check and optional user subset"""
        cols = self.get_source_columns_for_null_check()
        # Use column names as strings in COLUMNS() function
        null_checks = []
        if cols:
            null_checks.append(f"COLUMNS([{', '.join(repr(c) for c in cols)}]) IS NOT NULL")
        null_checks.extend(self.get_expression_null_checks())
        null_check = " AND ".join(null_checks) if null_checks else "1=1"
        
        if user_subset:
            return f"WHERE {null_check} AND ({user_subset})"
        return f"WHERE {null_check}"
    
    # -------------------------------------------------------------------------
    # Expression lookup methods
    # -------------------------------------------------------------------------
    
    def get_covariate_expression(self, cov_name: str,
                                 boolean_cols: Set[str] = None) -> str:
        """Get SQL expression for a covariate by name (handles interactions)"""
        boolean_cols = boolean_cols or set()
        
        interaction = self.get_interaction_by_name(cov_name)
        if interaction:
            return interaction.get_sql_expression(boolean_cols)
        
        cov_var = self.get_covariate_by_name(cov_name)
        if cov_var:
            expr = cov_var.get_sql_expression()
            return cast_if_boolean(expr, cov_var.name, boolean_cols)
        
        # Fallback: return quoted name
        return quote_identifier(cov_name)
    
    def get_fe_expression(self, fe_name: str, boolean_cols: Set[str] = None) -> str:
        """Get SQL expression for an FE by name (handles merged FEs)"""
        boolean_cols = boolean_cols or set()
        
        mfe = self.get_merged_fe_by_name(fe_name)
        if mfe:
            return mfe.get_sql_expression(boolean_cols)
        
        fe_var = self.get_fe_by_name(fe_name)
        if fe_var:
            expr = fe_var.get_sql_expression()
            return cast_if_boolean(expr, fe_var.name, boolean_cols)
        
        # Fallback: return quoted name
        return quote_identifier(fe_name)
    
    def get_instruments_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause for instrumental variables"""
        return self._join_select_parts([
            var.get_select_sql(boolean_cols)
            for var in self.instruments
        ])
    
    def get_endogenous_select_sql(self, boolean_cols: Set[str] = None) -> str:
        """Generate SELECT clause for endogenous variables"""
        return self._join_select_parts([
            var.get_select_sql(boolean_cols)
            for var in self.endogenous
        ])


class FormulaParser:
    """Parser for lfe-style regression formulas"""
    
    _TRANSFORM_PATTERN = re.compile(r'^(\w+)\((.*)\)$')
    _LAG_LEAD_PATTERN = re.compile(r'^(L|F)(\d*)\.(.+)$')
    _SHIFT_PATTERN = re.compile(r'^(.+?)\s*([+\-])\s*(\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?|\.\d+(?:[eE][+\-]?\d+)?)$')
    _SIMPLE_IDENTIFIER_PATTERN = re.compile(r'^[A-Za-z_][A-Za-z0-9_\.]*$')
    _TRAILING_MINUS_ONE_RE = re.compile(
        r'(?<![0-9.][eE])-\s*1(?![A-Za-z0-9_.])\s*$'
    )

    @classmethod
    def _strip_trailing_minus_one(cls, term: str) -> Tuple[str, bool]:
        """Strip trailing top-level '- 1' outside parentheses from *term*."""
        cleaned = term.strip()
        stripped_any = False
        while cleaned:
            match = cls._TRAILING_MINUS_ONE_RE.search(cleaned)
            if match is None:
                break
            depth = 0
            for ch in cleaned[:match.start()]:
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
            if depth != 0:
                break
            cleaned = cleaned[:match.start()].strip()
            stripped_any = True
        return cleaned, stripped_any

    def _strip_no_intercept(self, cov_string: str) -> Tuple[str, bool]:
        """Strip explicit intercept suppression ('0', '- 1') and return (cleaned, has_intercept)."""
        has_intercept = True
        kept_terms: List[str] = []
        for raw_term in self._split_terms(cov_string):
            term = raw_term.strip()
            if not term:
                continue
            stripped, stripped_minus_one = self._strip_trailing_minus_one(term)
            if stripped_minus_one:
                has_intercept = False
                if stripped not in ("", "0", "1"):
                    kept_terms.append(stripped)
            elif term == "0":
                has_intercept = False
            elif term == "1":
                has_intercept = True
                kept_terms.append("1")
            else:
                kept_terms.append(term)

        if not has_intercept:
            kept_terms = [t for t in kept_terms if t != "1"]

        return " + ".join(kept_terms), has_intercept
    
    def parse(self, formula: str) -> Formula:
        """Parse a formula string into a Formula object.

        Supported format (fixest/lfe-style)::

            "y ~ x1 + x2 | fe1 + fe2 | (endog ~ inst1 + inst2)"

        """
        logger.debug(f"Parsing formula: {formula}")
        
        if "~" not in formula:
            raise ValueError("Formula must contain '~' separator")
        
        lhs, rhs = formula.split("~", 1)
        outcomes = self._parse_variable_list(lhs.strip(), VariableRole.OUTCOME)
        
        parts = [p.strip() for p in rhs.split("|")]
        if len(parts) > 4:
            raise ValueError("Formula can have at most 4 parts separated by |")
        
        has_intercept = True
        cov_string = parts[0]
        if cov_string:
            cov_string, has_intercept = self._strip_no_intercept(cov_string)
        covariates, interactions, mediators = (
            self._parse_covariates_with_interactions(cov_string) if cov_string else ([], [], [])
        )
        if len(parts) > 1 and parts[1].strip() != "0":
            fixed_effects, merged_fes, nested_fes = self._parse_fixed_effects(parts[1])
        else:
            fixed_effects, merged_fes, nested_fes = ([], [], [])
        
        # Parse instrumental variables (3rd pipe segment)
        endogenous, instruments = [], []
        if len(parts) > 2 and parts[2].strip() not in ("", "0"):
            endogenous, instruments = self._parse_instruments(parts[2])

        if (
            not has_intercept
            and not covariates
            and not interactions
            and not endogenous
            and not fixed_effects
            and not merged_fes
        ):
            raise ValueError("Formula has no regressors and no intercept.")
        
        cluster = None
        if len(parts) > 3 and parts[3].strip() not in ("", "0"):
            raise ValueError(
                "Cluster variables are no longer supported in the 4th pipe segment. "
                "Use se_method={'CRV1': 'cluster_var'} instead."
            )
        
        formula_obj = Formula(
            outcomes=tuple(outcomes),
            covariates=tuple(covariates),
            interactions=tuple(interactions),
            fixed_effects=tuple(fixed_effects),
            merged_fes=tuple(merged_fes),
            cluster=cluster,
            raw_formula=formula,
            endogenous=tuple(endogenous),
            instruments=tuple(instruments),
            mediators=tuple(mediators),
            nested_fes=tuple(nested_fes),
            has_intercept=has_intercept,
        )
        return self._deduplicate_sql_names(formula_obj)

    @staticmethod
    def _deduplicate_sql_names(formula: Formula) -> Formula:
        """Ensure distinct formula terms never collide on sql_name."""
        assigned_sql: Dict[Tuple, str] = {}
        used_sql_names: Set[str] = set()

        def _alloc(key: Tuple, base_sql_name: str) -> str:
            if key in assigned_sql:
                return assigned_sql[key]
            candidate = base_sql_name
            suffix = 2
            while candidate in used_sql_names:
                candidate = f"{base_sql_name}_{suffix}"
                suffix += 1
            assigned_sql[key] = candidate
            used_sql_names.add(candidate)
            return candidate

        def _dedup_var(var: Variable) -> Variable:
            key = ("var", *_term_key(var))
            new_sql = _alloc(key, var.sql_name)
            return var if new_sql == var.sql_name else replace(var, sql_name=new_sql)

        def _dedup_interaction(inter: Interaction) -> Interaction:
            var1 = _dedup_var(inter.var1)
            var2 = _dedup_var(inter.var2)
            base_sql = f"{var1.sql_name}_x_{var2.sql_name}"
            new_sql = _alloc(("inter", inter.name), base_sql)
            return replace(inter, var1=var1, var2=var2, sql_name=new_sql)

        def _dedup_mfe(mfe: MergedFixedEffect) -> MergedFixedEffect:
            comps = tuple(_dedup_var(c) for c in mfe.components)
            base_sql = "_".join(c.sql_name for c in comps)
            new_sql = _alloc(("mfe", mfe.name), base_sql)
            return replace(mfe, components=comps, sql_name=new_sql)

        outcomes = tuple(_dedup_var(v) for v in formula.outcomes)
        covariates = tuple(_dedup_var(v) for v in formula.covariates)
        interactions = tuple(_dedup_interaction(i) for i in formula.interactions)
        fixed_effects = tuple(_dedup_var(v) for v in formula.fixed_effects)
        merged_fes = tuple(_dedup_mfe(m) for m in formula.merged_fes)
        endogenous = tuple(_dedup_var(v) for v in formula.endogenous)
        instruments = tuple(_dedup_var(v) for v in formula.instruments)
        mediators = tuple(_dedup_var(v) for v in formula.mediators)

        nested_fes = tuple(
            replace(
                n,
                child_sql_name=_alloc(
                    ("var", n.child_name, TransformType.NONE, 0.0, n.child_name.startswith("(")),
                    n.child_sql_name,
                ),
                parent_sql_name=_alloc(
                    ("var", n.parent_name, TransformType.NONE, 0.0, n.parent_name.startswith("(")),
                    n.parent_sql_name,
                ),
            )
            for n in formula.nested_fes
        )

        return replace(
            formula,
            outcomes=outcomes,
            covariates=covariates,
            interactions=interactions,
            fixed_effects=fixed_effects,
            merged_fes=merged_fes,
            endogenous=endogenous,
            instruments=instruments,
            mediators=mediators,
            nested_fes=nested_fes,
        )
    
    def _split_terms(self, expr: str) -> List[str]:
        """Split expression on + but only outside parentheses"""
        terms, current, depth = [], [], 0
        
        for char in expr:
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            
            if char == '+' and depth == 0:
                if current:
                    terms.append(''.join(current).strip())
                    current = []
            else:
                current.append(char)
        
        if current:
            terms.append(''.join(current).strip())
        return terms
    
    def _parse_variable_list(self, var_string: str, role: VariableRole) -> List[Variable]:
        """Parse a list of simple variables"""
        return [self._parse_single_variable(term.strip(), role) 
                for term in self._split_terms(var_string) if term.strip()]
    
    # Pattern that matches via(M1, M2, ...) — the mediation marker
    _VIA_PATTERN = re.compile(r'^via\s*\((.+)\)$', re.IGNORECASE)

    def _parse_covariates_with_interactions(
        self, cov_string: str
    ) -> Tuple[List[Variable], List[Interaction], List[Variable]]:
        """Parse covariates including interaction terms and optional via(...) mediators.

        Returns
        -------
        (covariates, interactions, mediators)
            *mediators* collects variables inside ``via(M1, M2, ...)``; these
            are **excluded** from *covariates*.  Everything else is parsed as
            before.
        """
        covariates, interactions, mediators = [], [], []
        seen_terms: set = set()
        seen_interactions: set = set()

        def _add(var: Variable, target: List[Variable]) -> None:
            if _term_key(var) not in seen_terms:
                target.append(var)
                seen_terms.add(_term_key(var))

        for term in self._split_terms(cov_string):
            term = term.strip()
            if not term:
                continue

            # ── via(M1, M2, ...) mediator marker ─────────────────────
            via_match = self._VIA_PATTERN.match(term)
            if via_match:
                inner = via_match.group(1)
                # Split on commas that are NOT inside nested parentheses so
                # that expressions like (lccs_class == 190) are kept intact.
                for med_name in self._split_comma_aware(inner):
                    _add(self._parse_single_variable(med_name, VariableRole.COVARIATE), mediators)
                continue

            # ── interaction terms ─────────────────────────────────────
            interaction_sep = self._find_interaction_separator(term)

            if interaction_sep:
                sep, include_main = interaction_sep
                parts = self._split_top_level(term, sep)
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise ValueError(
                        f"Only 2-way interactions are supported; got {term!r}"
                    )
                var1 = self._parse_single_variable(parts[0], VariableRole.COVARIATE)
                var2 = self._parse_single_variable(parts[1], VariableRole.COVARIATE)

                if include_main:
                    for var in (var1, var2):
                        _add(var, covariates)

                pair = (_term_key(var1), _term_key(var2))
                if pair in seen_interactions:
                    continue
                seen_interactions.add(pair)

                interaction_name = f"{var1.name}_x_{var2.name}"
                interaction_sql_name = f"{var1.sql_name}_x_{var2.sql_name}"
                interactions.append(Interaction(
                    var1, var2, interaction_name, interaction_sql_name, include_main
                ))
            else:
                _add(self._parse_single_variable(term, VariableRole.COVARIATE), covariates)

        return covariates, self._unique_interaction_names(interactions), mediators

    @staticmethod
    def _unique_interaction_names(interactions: List[Interaction]) -> List[Interaction]:
        """Spell out transforms where ``<column>_x_<column>`` would name two terms."""
        shared = Counter(i.name for i in interactions)
        used: Set[str] = set()
        result = []
        for inter in interactions:
            base = inter.name
            if shared[base] > 1:
                base = f"{inter.var1.display_name}_x_{inter.var2.display_name}"
            name, suffix = base, 2
            while name in used:
                name, suffix = f"{base}_{suffix}", suffix + 1
            used.add(name)
            result.append(replace(inter, name=name))
        return result
    
    @staticmethod
    def _split_top_level(s: str, sep: str) -> List[str]:
        """Split *s* on single-char *sep* outside parentheses (ignoring '::')."""
        parts, current, depth = [], [], 0
        n = len(s)
        i = 0
        while i < n:
            char = s[i]
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            if (
                depth == 0
                and char == sep
                and not (sep == ':' and ((i + 1 < n and s[i + 1] == ':') or (i > 0 and s[i - 1] == ':')))
            ):
                parts.append(''.join(current).strip())
                current = []
            else:
                current.append(char)
            i += 1
        parts.append(''.join(current).strip())
        return parts

    @staticmethod
    def _split_comma_aware(s: str) -> List[str]:
        """Split *s* on commas that are not inside any parentheses."""
        return [p for p in FormulaParser._split_top_level(s, ',') if p]

    def _find_interaction_separator(self, term: str) -> Optional[Tuple[str, bool]]:
        """Find top-level interaction separator (* or :) outside parentheses."""
        depth = 0
        colon_found = False
        n = len(term)
        for i, char in enumerate(term):
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
            elif depth == 0:
                if char == '*':
                    return ('*', True)
                if char == ':' and not (
                    (i + 1 < n and term[i + 1] == ':')
                    or (i > 0 and term[i - 1] == ':')
                ):
                    colon_found = True
        return (':', False) if colon_found else None
    
    def _parse_fixed_effects(
        self,
        fe_string: str,
    ) -> Tuple[List[Variable], List[MergedFixedEffect], List[NestedFixedEffect]]:
        """Parse fixed effects including merged FEs"""
        fixed_effects, merged_fes, nested_fes = [], [], []
        
        for term in self._split_terms(fe_string):
            term = term.strip()
            if not term:
                continue

            if "%in%" in term:
                parts = [p.strip() for p in term.split("%in%")]
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    raise ValueError(
                        "Nested FE syntax must be exactly 'child %in% parent'. "
                        f"Got: {term!r}"
                    )
                child = self._parse_single_variable(parts[0], VariableRole.FIXED_EFFECT)
                parent = self._parse_single_variable(parts[1], VariableRole.FIXED_EFFECT)
                fixed_effects.append(child)
                nested_fes.append(
                    NestedFixedEffect(
                        child_name=child.name,
                        child_sql_name=child.sql_name,
                        parent_name=parent.name,
                        parent_sql_name=parent.sql_name,
                    )
                )
                continue

            if '*' in term:
                raise ValueError(
                    "Merged FE syntax in the FE segment now uses '^' instead of '*'. "
                    f"Replace {term!r} with {term.replace('*', '^')!r}."
                )

            if '^' in term:
                parts = [p.strip() for p in term.split('^')]
                components = tuple(self._parse_single_variable(p, VariableRole.FIXED_EFFECT) for p in parts)
                merged_name = '_'.join(c.name for c in components)
                merged_sql_name = '_'.join(c.sql_name for c in components)
                merged_fes.append(MergedFixedEffect(
                    name=merged_name,
                    sql_name=merged_sql_name,
                    components=components,
                    # Default to VARCHAR (safe).  Call resolve_numeric_merge()
                    # with a live DuckDB connection to upgrade 2-component merged
                    # FEs whose columns are actually integer types.
                    use_numeric_merge=False,
                ))
            else:
                fixed_effects.append(self._parse_single_variable(term, VariableRole.FIXED_EFFECT))
        
        return fixed_effects, merged_fes, nested_fes
    
    def _parse_single_variable(self, term: str, role: VariableRole) -> Variable:
        """Parse a single variable term"""
        term_no_lag = self._parse_lag_lead(term)
        
        match = self._TRANSFORM_PATTERN.match(term_no_lag)
        if match and _find_matching_paren(term_no_lag, len(match.group(1))) == len(term_no_lag) - 1:
            raw_func = match.group(1)
            func_name = raw_func.upper()
            inner_expr = match.group(2).strip()
            if func_name == "I":
                return self._make_expression_variable(inner_expr, role)

            if func_name not in TransformType.__members__ or func_name == "NONE":
                raise ValueError(
                    f"Unsupported transform function {raw_func!r} in formula term {term!r}. "
                    "Supported functions: log, log1p, exp, sqrt, I."
                )
            var_name, shift = self._parse_inner_expression(inner_expr)
            var_name = _normalize_variable_name(var_name)
            if self._is_sql_expression(var_name):
                return self._make_expression_variable(term_no_lag, role)
            return Variable(
                name=var_name,
                role=role,
                transform=TransformType[func_name],
                transform_shift=shift,
            )
        
        # Normalize variable name (e.g., '1' -> '_intercept')
        normalized_name = _normalize_variable_name(term_no_lag)
        if self._is_sql_expression(normalized_name):
            return self._make_expression_variable(normalized_name, role)
        return Variable(name=normalized_name, role=role)

    def _make_expression_variable(
        self,
        expr: str,
        role: VariableRole,
    ) -> Variable:
        """Build a parsed numeric or boolean expression variable."""
        normalized_expr = expr.strip()
        return Variable(
            name=normalized_expr,
            role=role,
            display_name=normalized_expr,
            sql_name=_make_sql_safe_name(normalized_expr),
            is_expression=True,
            expression_is_boolean=_is_boolean_expression(normalized_expr),
        )

    def _is_sql_expression(self, term: str) -> bool:
        """Return True for formula terms that are SQL expressions, not columns."""
        if term in ("_intercept", "1"):
            return False
        return self._SIMPLE_IDENTIFIER_PATTERN.match(term) is None
    
    def _parse_lag_lead(self, term: str) -> str:
        """Reject unsupported lag/lead prefix syntax clearly."""
        match = self._LAG_LEAD_PATTERN.match(term)
        if match:
            raise NotImplementedError(
                f"Lag/lead syntax ({term!r}) is not supported. "
                "Pre-compute lagged or lead columns in your dataset before calling duckreg."
            )
        return term
    
    def _parse_inner_expression(self, expr: str) -> Tuple[str, float]:
        """Parse inner expression of transformation"""
        match = self._SHIFT_PATTERN.match(expr)
        if match:
            var = match.group(1).strip()
            value = float(match.group(3))
            return var, value if match.group(2) == '+' else -value
        return expr, 0.0
    
    def _parse_instruments(self, iv_string: str) -> Tuple[List[Variable], List[Variable]]:
        """Parse instrumental variables specification.

        Preferred fixest-style format::

            (endog ~ inst1 + inst2)
            (endog1 + endog2 ~ inst1 + inst2 + inst3)
        """
        iv_string = iv_string.strip()

        # ── New fixest-style: (endog ~ instruments) ──────────────────────────
        if iv_string.startswith("(") and iv_string.endswith(")"):
            inner = iv_string[1:-1].strip()
            if "~" in inner:
                endog_part, inst_part = inner.split("~", 1)
                endog_part = endog_part.strip()
                inst_part  = inst_part.strip()
                if not endog_part or not inst_part:
                    raise ValueError(
                        "IV specification requires both endogenous variables and "
                        f"instruments.  Got: {iv_string!r}"
                    )
                endogenous  = self._parse_variable_list(endog_part, VariableRole.ENDOGENOUS)
                instruments = self._parse_variable_list(inst_part, VariableRole.INSTRUMENT)
                if len(instruments) < len(endogenous):
                    raise ValueError(
                        f"Number of instruments ({len(instruments)}) must be at least "
                        f"equal to number of endogenous variables ({len(endogenous)})"
                    )
                return endogenous, instruments

        raise ValueError(
            "IV specification must use fixest-style syntax '(endog ~ inst1 + inst2)' "
            f"in the 3rd pipe segment. Got: {iv_string!r}"
        )
    
    @staticmethod
    def resolve_numeric_merge(formula: "Formula", conn, table_name: str) -> "Formula":
        """Return a *new* Formula with ``use_numeric_merge`` set correctly.

        For each :class:`MergedFixedEffect` with exactly two components, query
        ``table_name`` to determine whether every component column is an
        integer type.  If so, set ``use_numeric_merge=True`` on that object
        and emit a WARNING if any component value could cause the packed
        expression ``a * 1_000_000_000 + b`` to overflow BIGINT.

        Non-2-component merged FEs are left unchanged (VARCHAR concatenation).

        Parameters
        ----------
        formula : Formula
            Parsed formula (output of :meth:`parse`).
        conn : duckdb.DuckDBPyConnection
            Active DuckDB connection used to inspect column types and ranges.
        table_name : str
            Source table/view against which the formula is evaluated.

        Returns
        -------
        Formula
            A new (frozen) Formula with updated ``merged_fes`` tuple.
        """
        from dataclasses import replace as _dc_replace

        if not formula.merged_fes:
            return formula

        # Integer type families recognised as safe for the BIGINT merge path.
        _NUMERIC_TYPES = {
            'INTEGER', 'INT', 'SIGNED', 'INT4', 'INT2', 'INT1',
            'BIGINT', 'INT8', 'LONG',
            'SMALLINT', 'SHORT',
            'TINYINT', 'INT1',
            'HUGEINT', 'INT16',
            'UBIGINT', 'UINTEGER', 'UINT4', 'USMALLINT', 'UTINYINT',
            'UHUGEINT',
        }
        _OVERFLOW_THRESHOLD = 1_000_000_000  # multiplier used in get_sql_expression
        source_relation_sql = f"SELECT * FROM {table_name}"

        # Get column types from the source table in one round-trip.
        try:
            type_rows = conn.execute(f"DESCRIBE {source_relation_sql}").fetchall()
            # DESCRIBE returns (column_name, column_type, ...).  Normalise by
            # stripping any parameterisation (e.g. "DECIMAL(10,2)" → "DECIMAL").
            col_type: Dict[str, str] = {
                row[0]: row[1].upper().split("(")[0].strip()
                for row in type_rows
            }
        except Exception as exc:
            logger.debug(f"resolve_numeric_merge: could not DESCRIBE {source_relation_sql}: {exc}")
            return formula  # safe fallback — keep VARCHAR

        new_mfes: List["MergedFixedEffect"] = []
        for mfe in formula.merged_fes:
            if len(mfe.components) != 2:
                new_mfes.append(mfe)
                continue

            # Check that every component column is an integer type.
            all_numeric = all(
                col_type.get(comp.name, "") in _NUMERIC_TYPES
                for comp in mfe.components
            )

            if not all_numeric:
                new_mfes.append(mfe)
                continue

            # Check exact full-table bounds so a * 1e9 + b cannot collide or overflow BIGINT.
            # Requiring 0 <= b < 1e9 and |a| <= _MAX_FIRST guarantees a bijection in signed INT64.
            _MAX_FIRST = (2**63 - 1 - _OVERFLOW_THRESHOLD) // _OVERFLOW_THRESHOLD
            q_a = quote_identifier(mfe.components[0].name)
            q_b = quote_identifier(mfe.components[1].name)
            use_numeric = False
            try:
                rows = conn.execute(
                    f"SELECT MIN(CAST({q_a} AS BIGINT)), MAX(CAST({q_a} AS BIGINT)), "
                    f"MIN(CAST({q_b} AS BIGINT)), MAX(CAST({q_b} AS BIGINT)) "
                    f"FROM {table_name}"
                ).fetchall()
                bounds = rows[0] if rows else None
                if bounds is not None and all(v is not None for v in bounds):
                    min_a, max_a, min_b, max_b = bounds
                    if (
                        max(abs(min_a), abs(max_a)) <= _MAX_FIRST
                        and min_b >= 0
                        and max_b < _OVERFLOW_THRESHOLD
                    ):
                        use_numeric = True
                    else:
                        logger.warning(
                            "Merged FE '%s' bounds exceed safe numeric packing "
                            "(a in [%s, %s], b in [%s, %s]); falling back to VARCHAR merge.",
                            mfe.name, min_a, max_a, min_b, max_b,
                        )
            except Exception as exc:
                logger.debug(
                    "resolve_numeric_merge: bounds check failed for '%s': %s — using VARCHAR merge.",
                    mfe.name, exc,
                )

            new_mfes.append(_dc_replace(mfe, use_numeric_merge=use_numeric))

        return _dc_replace(formula, merged_fes=tuple(new_mfes))
