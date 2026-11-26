"""
SQL expression builders for DuckDB queries.

Organization:
-------------
1. Expression Builders: Pure, small functions that build SQL expression strings
2. Query Builders: Functions that return complete SQL statements

This module is a *pure string-production* module: no function here accepts a
``duckdb.DuckDBPyConnection`` or calls ``.execute()``.  All execution helpers
that were previously in "Section 3" have been moved to ``suffstats.py``.

This is the single source of truth for all SQL string construction.

API Design Principles:
----------------------
- All query builders accept consistent signatures:
  (table_name, cols..., weight_col, where_clause, add_intercept)
- All functions have type annotations and input validation
- Column ordering is explicit and documented
"""

import numpy as np
import logging
from typing import List, Optional, Tuple, Set

logger = logging.getLogger(__name__)


def _quote_col(col: str) -> str:
    """Quote a SQL column identifier, leaving the literal intercept '1' unquoted."""
    if col == "1":
        return "1"
    from ..utils.formula_parser import quote_identifier
    return quote_identifier(col)


# ============================================================================
# SECTION 1: Expression Builders (Pure, Atom-Level)
# ============================================================================
# These functions build SQL expression strings without side effects.
# They are small, composable, and have no database dependencies.

def build_round_expr(
    expr: str,
    alias: str,
    round_strata: Optional[int]
) -> Tuple[str, str]:
    """
    Build expression with optional rounding for data compression.
    
    Pure function: no side effects, no database access.
    
    Parameters
    ----------
    expr : str
        SQL expression to round
    alias : str
        Column alias for SELECT clause (will be quoted if needed)
    round_strata : int, optional
        Number of decimals to round to. If None, no rounding.
        
    Returns
    -------
    Tuple[str, str]
        (select_expr with quoted alias, group_by_expr without alias)
        
    Examples
    --------
    >>> build_round_expr("price * 1.1", "adj_price", 2)
    ('ROUND(price * 1.1, 2) AS "adj_price"', 'ROUND(price * 1.1, 2)')
    >>> build_round_expr("price", "price", None)
    ('price AS "price"', 'price')
        
    Raises
    ------
    ValueError
        If expr or alias is empty
    """
    from ..utils.formula_parser import quote_identifier
    
    if not expr or not expr.strip():
        raise ValueError("expr cannot be empty")
    if not alias or not alias.strip():
        raise ValueError("alias cannot be empty")
    
    # Quote alias to handle special characters and reserved words
    quoted_alias = quote_identifier(alias)
    
    if round_strata is not None:
        if not isinstance(round_strata, int) or round_strata < 0:
            raise ValueError(f"round_strata must be a non-negative integer, got: {round_strata}")
        round_expr = f"ROUND({expr}, {round_strata})"
        return f"{round_expr} AS {quoted_alias}", round_expr
    return f"{expr} AS {quoted_alias}", expr


def build_residual_expr(
    theta: np.ndarray,
    x_cols: List[str],
    y_col: str,
    weight_col: str
) -> str:
    """
    Build SQL expression for residuals: (y/weight) - X @ theta.
    
    Pure function: computes expression string from coefficients.
    Uses full precision (17 decimals) to avoid numerical errors.
    
    Parameters
    ----------
    theta : np.ndarray
        Coefficient vector (k,)
    x_cols : List[str]
        X column names (k,). Must match length of theta.
    y_col : str
        Y column name (typically in sum_y format)
    weight_col : str
        Weight column name
        
    Returns
    -------
    str
        SQL expression for residuals
        
    Raises
    ------
    ValueError
        If theta and x_cols have mismatched lengths or are empty
        
    Examples
    --------
    >>> theta = np.array([1.5, 2.0])
    >>> build_residual_expr(theta, ["x1", "x2"], "sum_y", "count")
    '((sum_y / count) - ((1.5e+00) * (x1) + (2.0e+00) * (x2)))'
    """
    if len(theta) == 0:
        raise ValueError("theta cannot be empty")
    if len(x_cols) == 0:
        raise ValueError("x_cols cannot be empty")
    if len(theta) != len(x_cols):
        raise ValueError(
            f"theta length ({len(theta)}) must match x_cols length ({len(x_cols)})"
        )
    if not y_col or not y_col.strip():
        raise ValueError("y_col cannot be empty")
    if not weight_col or not weight_col.strip():
        raise ValueError("weight_col cannot be empty")
    
    # Format theta with full precision, locale-neutral
    theta_terms = " + ".join([
        f"({theta[i]:.17e}) * ({_quote_col(col)})"
        for i, col in enumerate(x_cols)
    ])
    return f"(({_quote_col(y_col)} / {_quote_col(weight_col)}) - ({theta_terms}))"


# ============================================================================
# SECTION 2: Query Builders (Full SQL Statements)
# ============================================================================
# These functions return complete SQL queries with consistent signatures.
# Standard parameters: table_name, cols, weight_col, where_clause, add_intercept

def build_agg_columns(
    outcome_vars: List,
    boolean_cols: Set[str],
    unit_col: Optional[str]
) -> List[str]:
    """
    Build aggregation column expressions for outcomes.
    
    Creates COUNT(*), SUM(y), and SUM(y²) columns for each outcome variable.
    This is used for data compression and sufficient statistics computation.
    
    Parameters
    ----------
    outcome_vars : List
        List of Variable objects representing outcomes (must have sql_name attribute)
    boolean_cols : Set[str]
        Set of boolean column names (for casting to INT)
    unit_col : str, optional
        Unit column for panel data transformations
        
    Returns
    -------
    List[str]
        List of SQL aggregation expressions in order:
        ['COUNT(*) as count', 'SUM(y1) as sum_y1', 'SUM(y1²) as sum_y1_sq', ...]
        
    Raises
    ------
    ValueError
        If outcome_vars is empty
        
    Examples
    --------
    >>> # Assuming Variable objects with sql_name attributes
    >>> agg_cols = build_agg_columns(outcomes, {"employed"}, "country")
    >>> agg_cols[0]
    'COUNT(*) as count'
    """
    if not outcome_vars:
        raise ValueError("outcome_vars cannot be empty")
    
    from ..utils.formula_parser import cast_if_boolean, quote_identifier
    
    agg_parts = ["COUNT(*) as count"]
    for var in outcome_vars:
        col_expr = var.get_sql_expression(unit_col, 'year')
        col_expr = cast_if_boolean(col_expr, var.name, boolean_cols)
        agg_parts.append(f"SUM({col_expr}) as {quote_identifier(f'sum_{var.sql_name}')}")
        agg_parts.append(f"SUM(({col_expr}) * ({col_expr})) as {quote_identifier(f'sum_{var.sql_name}_sq')}")
    return agg_parts


def build_strata_select_sql(
    formula,
    strata_cols: List[str],
    boolean_cols: Set[str],
    unit_col: Optional[str],
    round_strata: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    """
    Build SELECT and GROUP BY parts for strata columns.
    
    Handles interactions, merged FEs, and optional rounding for compression.
    This function looks up Variable objects from the formula to get proper
    SQL expressions and aliases.
    
    Parameters
    ----------
    formula : FormulaParser
        Parsed formula object with variable lookup methods
    strata_cols : List[str]
        Raw column names for strata (covariates + FEs)
    boolean_cols : Set[str]
        Boolean columns requiring casting to INT
    unit_col : str, optional
        Unit column for panel transformations
    round_strata : int, optional
        Decimals for rounding (compression)
        
    Returns
    -------
    Tuple[List[str], List[str]]
        (select_expressions, group_by_expressions)
        
        Column ordering matches strata_cols input order.
        
    Raises
    ------
    ValueError
        If strata_cols is empty or formula is None
        
    Examples
    --------
    >>> select_parts, group_parts = build_strata_select_sql(
    ...     formula, ["age", "region"], boolean_cols, None, 2
    ... )
    >>> select_parts[0]
    'ROUND(age, 2) AS age'
    >>> group_parts[0]
    'ROUND(age, 2)'
    """
    if formula is None:
        raise ValueError("formula cannot be None")
    if not strata_cols:
        raise ValueError("strata_cols cannot be empty")
    
    from ..utils.formula_parser import cast_if_boolean, _make_sql_safe_name, quote_identifier
    
    select_parts, group_by_parts = [], []
    
    for col_name in strata_cols:
        # Try to find Variable object
        var = (formula.get_covariate_by_name(col_name) or 
               formula.get_fe_by_name(col_name))
        
        if var:
            if var.is_expr() and var.expression_is_boolean:
                # Parenthesised boolean / arithmetic expression: cast to SMALLINT
                # and never apply ROUND (booleans are discrete; ROUND fails on them).
                col_expr = f"CAST({var.get_sql_expression(unit_col, 'year')} AS SMALLINT)"
                select_expr = f"{col_expr} AS {var.sql_name}"
                group_expr = col_expr
            else:
                col_expr = var.get_sql_expression(unit_col, 'year')
                col_expr = cast_if_boolean(col_expr, var.name, boolean_cols)
                select_expr, group_expr = build_round_expr(col_expr, var.sql_name, round_strata)
        else:
            # Handle interactions or merged FEs
            interaction = formula.get_interaction_by_name(col_name)
            if interaction:
                col_expr = interaction.get_sql_expression(unit_col, 'year', boolean_cols)
                select_expr, group_expr = build_round_expr(col_expr, interaction.sql_name, round_strata)
            else:
                mfe = formula.get_merged_fe_by_name(col_name)
                if mfe:
                    col_expr = mfe.get_sql_expression(boolean_cols)
                    select_expr, group_expr = build_round_expr(col_expr, mfe.sql_name, round_strata)
                else:
                    # Fallback: raw column
                    col_expr = formula.get_covariate_expression(col_name, unit_col, 'year', boolean_cols)
                    if col_expr == quote_identifier(col_name) or col_expr == col_name:
                        col_expr = formula.get_fe_expression(col_name, boolean_cols)
                    safe_name = _make_sql_safe_name(col_name)
                    select_expr, group_expr = build_round_expr(col_expr, safe_name, round_strata)
        
        select_parts.append(select_expr)
        group_by_parts.append(group_expr)
    
    return select_parts, group_by_parts


def build_cross_xtz_query(
    table_name: str,
    x_cols: List[str],
    z_cols: List[str],
    weight_col: str = "count",
    where_clause: str = "",
    add_intercept: bool = False
) -> str:
    """
    Build SQL query for X'Z and Z'Z computation (for IV estimation).
    
    Returns both tXZ (k_x x k_z) and tZZ (k_z x k_z) in one query for efficiency.
    Z'Z is symmetric, so only upper triangle is computed.
    """
    from ..utils.formula_parser import quote_identifier
    
    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    if not x_cols:
        raise ValueError("x_cols cannot be empty")
    if not z_cols:
        raise ValueError("z_cols cannot be empty")
    if not weight_col or not weight_col.strip():
        raise ValueError("weight_col cannot be empty")
    
    quoted_table = quote_identifier(table_name)
    quoted_weight = quote_identifier(weight_col)
    
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    all_z_cols = ["1"] + [_quote_col(c) for c in z_cols] if add_intercept else [_quote_col(c) for c in z_cols]
    
    k_z = len(all_z_cols)
    parts = []
    
    for i, x_col in enumerate(all_x_cols):
        for j, z_col in enumerate(all_z_cols):
            parts.append(
                f"SUM(({x_col}) * ({z_col}) * {quoted_weight}) AS txz_{i}_{j}"
            )
    
    for i in range(k_z):
        for j in range(i, k_z):
            parts.append(
                f"SUM(({all_z_cols[i]}) * ({all_z_cols[j]}) * {quoted_weight}) AS tzz_{i}_{j}"
            )
    
    parts.append(f"SUM({quoted_weight}) AS n_obs")
    
    return f"""
    SELECT {', '.join(parts)}
    FROM {quoted_table}
    {where_clause}
    """


def build_meat_query(
    table_name: str,
    x_cols: List[str],
    residual_expr: str,
    weight_col: str = "count",
    where_clause: str = "",
    add_intercept: bool = False,
    row_scale_expr: Optional[str] = None,
) -> str:
    """Build SQL query for meat matrix: sum_i weight_i * (X_i * resid_i)^2."""
    from ..utils.formula_parser import quote_identifier

    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    if not x_cols and not add_intercept:
        raise ValueError("x_cols cannot be empty if add_intercept is False")
    if not residual_expr or not residual_expr.strip():
        raise ValueError("residual_expr cannot be empty")
    if not weight_col or not weight_col.strip():
        raise ValueError("weight_col cannot be empty")
    
    quoted_table = quote_identifier(table_name)
    quoted_weight = quote_identifier(weight_col)
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    k = len(all_x_cols)
    meat_parts = []
    
    scale_suffix = f" * ({row_scale_expr})" if row_scale_expr else ""
    for i in range(k):
        for j in range(i, k):
            col_i = f"CAST(({all_x_cols[i]}) AS DOUBLE)"
            col_j = f"CAST(({all_x_cols[j]}) AS DOUBLE)"
            meat_parts.append(
                f"SUM({col_i} * {col_j} * "
                f"POW(CAST(({residual_expr}) AS DOUBLE), 2) * ({quoted_weight}){scale_suffix}) AS meat_{i}_{j}"
            )
    
    return f"""
    SELECT {', '.join(meat_parts)}
    FROM {quoted_table}
    {where_clause}
    """


def build_exact_meat_query(
    table_name: str,
    x_cols: List[str],
    theta: np.ndarray,
    sum_y_col: str,
    sum_y_sq_col: str,
    weight_col: str = "count",
    where_clause: str = "",
    add_intercept: bool = False,
    row_scale_expr: Optional[str] = None,
) -> str:
    """Build SQL query for exact meat matrix using stored per-stratum sum-of-squares."""
    from ..utils.formula_parser import quote_identifier

    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    if not x_cols and not add_intercept:
        raise ValueError("x_cols cannot be empty if add_intercept is False")
    if theta is None or len(theta) == 0:
        raise ValueError("theta cannot be empty")
    if not sum_y_col or not sum_y_sq_col:
        raise ValueError("sum_y_col and sum_y_sq_col cannot be empty")

    quoted_table = quote_identifier(table_name)
    quoted_weight = quote_identifier(weight_col)
    quoted_sum_y = quote_identifier(sum_y_col)
    quoted_sum_y_sq = quote_identifier(sum_y_sq_col)
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    k = len(all_x_cols)

    if len(theta) != k:
        raise ValueError(
            f"theta length ({len(theta)}) must match number of columns ({k})"
        )

    fitted_terms = " + ".join(
        [f"({theta[i]:.17e}) * ({col})" for i, col in enumerate(all_x_cols)]
    )
    fitted_expr = f"({fitted_terms})"

    exact_ss = (
        f"({quoted_sum_y_sq} - 2.0 * {fitted_expr} * {quoted_sum_y} "
        f"+ {quoted_weight} * POW({fitted_expr}, 2))"
    )

    scale_suffix = f" * ({row_scale_expr})" if row_scale_expr else ""
    meat_parts = []
    for i in range(k):
        for j in range(i, k):
            meat_parts.append(
                f"SUM(({all_x_cols[i]}) * ({all_x_cols[j]}) * {exact_ss}{scale_suffix}) AS meat_{i}_{j}"
            )

    return f"""
    SELECT {', '.join(meat_parts)}
    FROM {quoted_table}
    {where_clause}
    """


def build_cluster_scores_query(
    table_name: str,
    x_cols: List[str],
    residual_expr: str,
    weight_col: str,
    cluster_col: str,
    where_clause: str = "",
    add_intercept: bool = False
) -> str:
    """Build SQL query for cluster-aggregated scores."""
    from ..utils.formula_parser import quote_identifier

    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    if not x_cols and not add_intercept:
        raise ValueError("x_cols cannot be empty if add_intercept is False")
    if not residual_expr or not residual_expr.strip():
        raise ValueError("residual_expr cannot be empty")
    if not weight_col or not weight_col.strip():
        raise ValueError("weight_col cannot be empty")
    if not cluster_col or not cluster_col.strip():
        raise ValueError("cluster_col cannot be empty")
    
    quoted_table = quote_identifier(table_name)
    quoted_weight = quote_identifier(weight_col)
    quoted_cluster = quote_identifier(cluster_col)
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    score_cols = [
        f"SUM(({col}) * {residual_expr} * {quoted_weight}) AS score_{i}"
        for i, col in enumerate(all_x_cols)
    ]
    
    return f"""
    SELECT {quoted_cluster}, {', '.join(score_cols)}
    FROM {quoted_table}
    {where_clause}
    GROUP BY {quoted_cluster}
    """


def build_leverage_expr(
    x_cols: List[str],
    XtX_inv: np.ndarray,
    add_intercept: bool = False,
) -> str:
    """Build SQL expression for leverage values: h_ii = x_i' (X'X)^{-1} x_i."""
    if not x_cols and not add_intercept:
        raise ValueError("x_cols cannot be empty if add_intercept is False")
    if XtX_inv is None:
        raise ValueError("XtX_inv cannot be None")

    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    k = len(all_x_cols)

    if XtX_inv.shape != (k, k):
        raise ValueError(
            f"XtX_inv shape {XtX_inv.shape} doesn't match x_cols length {k}"
        )

    h_terms = [
        f"({all_x_cols[j]}) * ({XtX_inv[j, l]:.17e}) * ({all_x_cols[l]})"
        for j in range(k)
        for l in range(k)
    ]
    return " + ".join(h_terms)


def build_leverage_query(
    table_name: str,
    x_cols: List[str],
    XtX_inv: np.ndarray,
    where_clause: str = "",
    add_intercept: bool = False
) -> str:
    """Build SQL query for leverage values: h_ii = x_i' (X'X)^{-1} x_i."""
    from ..utils.formula_parser import quote_identifier

    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    h_expr = build_leverage_expr(x_cols, XtX_inv, add_intercept=add_intercept)
    
    return f"""
    SELECT {h_expr} AS leverage
    FROM {quote_identifier(table_name)}
    {where_clause}
    """


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    # Expression Builders
    'build_round_expr',
    'build_residual_expr',
    'build_leverage_expr',

    # Query Builders
    'build_agg_columns',
    'build_strata_select_sql',
    'build_cross_xtz_query',
    'build_meat_query',
    'build_exact_meat_query',
    'build_cluster_scores_query',
    'build_leverage_query',
]
