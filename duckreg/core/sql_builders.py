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
from typing import List, Optional, Sequence, Set, Tuple, Union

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
    weight_col: str = "count",
) -> List[str]:
    """
    Build aggregation column expressions for outcomes.
    
    Creates COUNT(*), SUM(y), SUM(y²) and the within-stratum SS columns for each outcome variable.
    This is used for data compression and sufficient statistics computation.
    """
    if not outcome_vars:
        raise ValueError("outcome_vars cannot be empty")
    
    from ..utils.formula_parser import cast_if_boolean, quote_identifier
    
    agg_parts = [f"COUNT(*) as {quote_identifier(weight_col)}"]
    for var in outcome_vars:
        col_expr = var.get_sql_expression()
        col_expr = cast_if_boolean(col_expr, var.name, boolean_cols)
        agg_parts.append(f"SUM({col_expr}) as {quote_identifier(f'sum_{var.sql_name}')}")
        agg_parts.append(
            f"SUM(CAST(({col_expr}) AS DOUBLE) * CAST(({col_expr}) AS DOUBLE)) "
            f"as {quote_identifier(f'sum_{var.sql_name}_sq')}"
        )
        # Within-stratum sum of squared deviations. VAR_POP is computed stably, unlike
        # sum(y^2) - sum(y)^2/n, which loses all precision when mean(y) >> sd(y).
        agg_parts.append(
            f"COUNT(*) * VAR_POP(CAST(({col_expr}) AS DOUBLE)) "
            f"as {quote_identifier(f'sum_{var.sql_name}_wss')}"
        )
    return agg_parts


def build_strata_select_sql(
    formula,
    strata_cols: List[str],
    boolean_cols: Set[str],
    round_strata: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    """
    Build SELECT and GROUP BY parts for strata columns.
    
    Handles interactions, merged FEs, and optional rounding for compression.
    This function looks up Variable objects from the formula to get proper
    SQL expressions and aliases.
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
                col_expr = f"CAST({var.get_sql_expression()} AS SMALLINT)"
                select_expr = f"{col_expr} AS {quote_identifier(var.sql_name)}"
                group_expr = col_expr
            else:
                col_expr = var.get_sql_expression()
                col_expr = cast_if_boolean(col_expr, var.name, boolean_cols)
                select_expr, group_expr = build_round_expr(col_expr, var.sql_name, round_strata)
        else:
            # Handle interactions or merged FEs
            interaction = formula.get_interaction_by_name(col_name)
            if interaction:
                col_expr = interaction.get_sql_expression(boolean_cols)
                select_expr, group_expr = build_round_expr(col_expr, interaction.sql_name, round_strata)
            else:
                mfe = formula.get_merged_fe_by_name(col_name)
                if mfe:
                    col_expr = mfe.get_sql_expression(boolean_cols)
                    select_expr, group_expr = build_round_expr(col_expr, mfe.sql_name, round_strata)
                else:
                    # Fallback: raw column
                    col_expr = formula.get_covariate_expression(col_name, boolean_cols)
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
                f"SUM(CAST(({x_col}) AS DOUBLE) * CAST(({z_col}) AS DOUBLE) * CAST({quoted_weight} AS DOUBLE)) AS txz_{i}_{j}"
            )
    
    for i in range(k_z):
        for j in range(i, k_z):
            parts.append(
                f"SUM(CAST(({all_z_cols[i]}) AS DOUBLE) * CAST(({all_z_cols[j]}) AS DOUBLE) * CAST({quoted_weight} AS DOUBLE)) AS tzz_{i}_{j}"
            )
    
    parts.append(f"SUM({quoted_weight}) AS n_obs")
    
    return f"""
    SELECT {', '.join(parts)}
    FROM {quoted_table}
    {where_clause}
    """


def _flat_meat_query(
    table_name: str,
    x_cols: List[str],
    row_weight_expr: str,
    where_clause: str,
    add_intercept: bool,
) -> str:
    """Meat ``sum_g x_g x_g' * w_g`` with the per-row weight expression built once.

    The weight expression (fitted values, leverages) is evaluated in a subquery, so
    the SQL text grows as O(k^2) instead of repeating it inside every one of the
    k(k+1)/2 SUM terms.
    """
    from ..utils.formula_parser import quote_identifier

    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    k = len(all_x_cols)
    inner = ", ".join(
        [f"CAST(({c}) AS DOUBLE) AS __x{i}" for i, c in enumerate(all_x_cols)]
        + [f"CAST(({row_weight_expr}) AS DOUBLE) AS __w"]
    )
    meat_parts = [
        f"SUM(__x{i} * __x{j} * __w) AS meat_{i}_{j}"
        for i in range(k) for j in range(i, k)
    ]
    return f"""
    SELECT {', '.join(meat_parts)}
    FROM (SELECT {inner} FROM {quote_identifier(table_name)} {where_clause}) _m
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

    scale = f" * ({row_scale_expr})" if row_scale_expr else ""
    row_weight = (
        f"POW(CAST(({residual_expr}) AS DOUBLE), 2) * ({quote_identifier(weight_col)}){scale}"
    )
    return _flat_meat_query(table_name, x_cols, row_weight, where_clause, add_intercept)


def build_within_ss_expr(
    sum_y_col: str,
    weight_col: str = "count",
    within_ss_col: Optional[str] = None,
    sum_y_sq_col: Optional[str] = None,
) -> Optional[str]:
    """SQL for the within-stratum sum of squared deviations of y, or None if unavailable.

    Prefers the stable ``within_ss_col`` (``COUNT*VAR_POP``). Falls back to
    ``sum(y^2) - sum(y)^2/n``, which cancels badly when mean(y) >> sd(y); that
    fallback exists only for tables compressed without the within-SS column.
    """
    if within_ss_col:
        return f"CAST({_quote_col(within_ss_col)} AS DOUBLE)"
    if sum_y_sq_col:
        q_y, q_w = _quote_col(sum_y_col), _quote_col(weight_col)
        return (
            f"CASE WHEN {q_w} = 1 THEN 0.0 ELSE GREATEST(CAST({_quote_col(sum_y_sq_col)} AS DOUBLE)"
            f" - POW(CAST({q_y} AS DOUBLE), 2) / CAST({q_w} AS DOUBLE), 0.0) END"
        )
    return None


def build_exact_stratum_ss_expr(
    theta: np.ndarray,
    x_cols: List[str],
    sum_y_col: str,
    sum_y_sq_col: Optional[str] = None,
    weight_col: str = "count",
    add_intercept: bool = False,
    within_ss_col: Optional[str] = None,
) -> str:
    """Per-stratum residual SS: within-stratum SS + n * (ybar - x'theta)^2."""
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    if len(theta) != len(all_x_cols):
        raise ValueError(
            f"theta length ({len(theta)}) must match number of columns ({len(all_x_cols)})"
        )
    within = build_within_ss_expr(sum_y_col, weight_col, within_ss_col, sum_y_sq_col)
    if within is None:
        raise ValueError("within_ss_col or sum_y_sq_col is required")
    fitted_expr = "(" + " + ".join(
        f"({theta[i]:.17e}) * ({col})" for i, col in enumerate(all_x_cols)
    ) + ")"
    q_y, q_w = _quote_col(sum_y_col), _quote_col(weight_col)
    return (
        f"({within} + CAST({q_w} AS DOUBLE) * "
        f"POW((CAST({q_y} AS DOUBLE) / CAST({q_w} AS DOUBLE)) - {fitted_expr}, 2))"
    )


def build_exact_meat_query(
    table_name: str,
    x_cols: List[str],
    theta: np.ndarray,
    sum_y_col: str,
    sum_y_sq_col: Optional[str] = None,
    weight_col: str = "count",
    where_clause: str = "",
    add_intercept: bool = False,
    row_scale_expr: Optional[str] = None,
    within_ss_col: Optional[str] = None,
) -> str:
    """Build SQL query for exact meat matrix using per-stratum within-SS."""
    if not table_name or not table_name.strip():
        raise ValueError("table_name cannot be empty")
    if not x_cols and not add_intercept:
        raise ValueError("x_cols cannot be empty if add_intercept is False")
    if theta is None or len(theta) == 0:
        raise ValueError("theta cannot be empty")
    if not sum_y_col or not (sum_y_sq_col or within_ss_col):
        raise ValueError("sum_y_col and sum_y_sq_col (or within_ss_col) cannot be empty")

    exact_ss = build_exact_stratum_ss_expr(
        theta=theta, x_cols=x_cols, sum_y_col=sum_y_col, sum_y_sq_col=sum_y_sq_col,
        weight_col=weight_col, add_intercept=add_intercept, within_ss_col=within_ss_col,
    )
    scale = f" * ({row_scale_expr})" if row_scale_expr else ""
    return _flat_meat_query(table_name, x_cols, f"{exact_ss}{scale}", where_clause, add_intercept)


def build_cluster_scores_query(
    table_name: str,
    x_cols: List[str],
    residual_expr: str,
    weight_col: str,
    cluster_col: Union[str, Sequence[str]],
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
    cluster_cols = [cluster_col] if isinstance(cluster_col, str) else list(cluster_col)
    if not cluster_cols or any(not c or not str(c).strip() for c in cluster_cols):
        raise ValueError("cluster_col cannot be empty")
    
    quoted_table = quote_identifier(table_name)
    quoted_weight = quote_identifier(weight_col)
    quoted_clusters = ", ".join(quote_identifier(c) for c in cluster_cols)
    all_x_cols = ["1"] + [_quote_col(c) for c in x_cols] if add_intercept else [_quote_col(c) for c in x_cols]
    score_cols = [
        f"SUM(({col}) * {residual_expr} * {quoted_weight}) AS score_{i}"
        for i, col in enumerate(all_x_cols)
    ]
    
    return f"""
    SELECT {quoted_clusters}, {', '.join(score_cols)}
    FROM {quoted_table}
    {where_clause}
    GROUP BY {quoted_clusters}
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
    'build_exact_stratum_ss_expr',
    'build_within_ss_expr',
    'build_cluster_scores_query',
]
