"""
Residual-based aggregate computation for variance estimation.

Provides unified interface for computing RSS, scores, meat matrices,
cluster scores, and leverages in both numpy and SQL backends.

Weight Convention (Frequency Weights):
--------------------------------------
- weights[i] = count of observations represented by row i
- For compressed/aggregated data, weights are strata counts
- Residuals: residual_i = (y_i / weight_i) - X_i @ theta
  (per-observation residual for stratum i; identical for all obs in the stratum)
- Cluster scores: score_i = X_i * (residual_i * weight_i)
  (sum of per-observation scores within the stratum; correct for CRV aggregation)
- Meat (HC-type): meat = sum_i weight_i * (X_i * residual_i)(X_i * residual_i)^T
  computed as (X * u * sqrt(n))^T @ (X * u * sqrt(n)), giving the n_i factor.
- RSS: sum((residual_i * sqrt(weight_i))^2)
  (weighted sum of squared residuals)

This ensures that aggregated/compressed data and original observation-level
data produce identical statistical results (within numerical precision).
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, List, Sequence, Tuple, Union
import duckdb

from .sql_builders import (
    _quote_col,
    build_residual_expr,
    build_meat_query,
    build_exact_stratum_ss_expr,
    build_exact_meat_query,
    build_cluster_scores_query,
    build_leverage_expr,
)

logger = logging.getLogger(__name__)


def stratum_within_ss(
    y_mean: np.ndarray,
    weights: np.ndarray,
    within_ss: Optional[np.ndarray] = None,
    sum_y_sq: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Per-stratum sum of squared deviations of y around its stratum mean.

    Prefers the stable ``within_ss`` column. ``sum_y_sq - n*ybar^2`` is the
    fallback for data compressed without it and cancels when mean(y) >> sd(y).
    Returns None when neither is available.
    """
    if within_ss is not None:
        return np.asarray(within_ss, dtype=np.float64).reshape(-1)
    if sum_y_sq is not None:
        sq = np.asarray(sum_y_sq, dtype=np.float64).reshape(-1)
        return np.maximum(0.0, sq - weights * (np.asarray(y_mean).reshape(-1) ** 2))
    return None


def _unpack_symmetric_meat(values, k: int) -> np.ndarray:
    """Reconstruct a symmetric (k, k) matrix from upper-triangle row values."""
    meat = np.zeros((k, k))
    idx = 0
    for i in range(k):
        for j in range(i, k):
            val = values[idx] if values[idx] is not None else 0.0
            meat[i, j] = val
            meat[j, i] = val
            idx += 1
    return meat


def compute_residual_aggregates_numpy(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    residuals: Optional[np.ndarray] = None,
    cluster_ids: Optional[np.ndarray] = None,
    XtX_inv: Optional[np.ndarray] = None,
    compute_rss: bool = True,
    compute_scores: bool = False,
    compute_meat: bool = False,
    compute_cluster_scores: bool = False,
    Z: Optional[np.ndarray] = None,
    is_iv: bool = False,
    sum_y_sq: Optional[np.ndarray] = None,
    hc_type: Optional[str] = None,
    within_ss: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Numpy backend for residual aggregates computation.
    
    Weight convention: weights[i] = count of observations in stratum i
    - residuals: (y[i]/weights[i]) - X[i] @ theta
    - scores: X[i] * (residuals[i] * weights[i])
    - RSS: sum((residuals[i] * sqrt(weights[i]))^2)
    
    Parameters
    ----------
    theta : np.ndarray
        Coefficient estimates (k,)
    X : np.ndarray
        Design matrix (n, k)
    y : np.ndarray
        Response vector (n,)
    weights : np.ndarray
        Frequency weights (n,)
    residuals : np.ndarray, optional
        Pre-computed residuals (n,). If None, computed as y - X @ theta
    cluster_ids : np.ndarray, optional
        Cluster identifiers (n,), required for compute_cluster_scores
    XtX_inv : np.ndarray, optional
        (X'X)^{-1} matrix (k, k), used for HC2/HC3 leverage scaling
    Z : np.ndarray, optional
        Instrument matrix (n, m) for IV regressions. When provided with is_iv=True,
        scores will be computed as Z * residuals instead of X * residuals.
    is_iv : bool
        Whether this is an IV regression. If True and Z is provided, uses Z for scores.
    compute_* : bool
        Flags for which quantities to compute
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with requested quantities
    """
    result = {}
    
    # Compute or use provided residuals
    y_flat = y.flatten()
    if residuals is None:
        residuals = (y_flat - X @ theta)
    else:
        residuals = residuals.flatten()

    # Exact per-stratum residual SS when compressed strata carry within-stratum SS:
    #   ss_g = sum_{i in g} (y_i - y_bar_g)^2 + n_g * (y_bar_g - x_g @ theta)^2
    stratum_ss = (residuals ** 2) * weights
    if not is_iv:
        within = stratum_within_ss(y_flat, weights, within_ss, sum_y_sq)
        if within is not None:
            stratum_ss = within + stratum_ss

    # RSS: exact sum of squared residuals across all observations
    if compute_rss:
        result['rss'] = float(np.sum(stratum_ss))
    
    # Scores / meat / cluster-scores all use the same score_matrix (Z for IV, X for OLS).
    score_matrix = None
    if compute_scores or compute_meat or compute_cluster_scores:
        score_matrix = Z if (is_iv and Z is not None) else X

    # Individual scores: x_i * u_i * n_i  (sum within a cluster = cluster score)
    if compute_scores or compute_cluster_scores:
        scores = score_matrix * (residuals * weights).reshape(-1, 1)
        if compute_scores:
            result['scores'] = scores

    # Meat: sum_g X_g' X_g * ss_g  (HC2/HC3: ss_g / (1-h_g) or / (1-h_g)^2).
    # x is constant within a stratum, so stratum leverage is each member's leverage.
    if compute_meat:
        meat_ss = stratum_ss
        if hc_type in ("HC2", "HC3") and XtX_inv is not None and not is_iv:
            denom = np.maximum(1.0 - np.sum((X @ XtX_inv) * X, axis=1), 1e-10)
            meat_ss = stratum_ss / (denom if hc_type == "HC2" else denom ** 2)
        meat_scores = score_matrix * np.sqrt(meat_ss).reshape(-1, 1)
        result['meat'] = meat_scores.T @ meat_scores

    # Cluster scores
    if compute_cluster_scores:
        if cluster_ids is None:
            raise ValueError("cluster_ids required for compute_cluster_scores")
        # Import here to avoid circular dependency
        from .vcov import compute_cluster_scores as _compute_cluster_scores, _cluster_pair_ids
        if isinstance(cluster_ids, (list, tuple)) and len(cluster_ids) == 2:
            ids1, ids2 = cluster_ids
            twoway = True
        elif isinstance(cluster_ids, np.ndarray) and cluster_ids.ndim == 2 and cluster_ids.shape[1] == 2:
            ids1, ids2 = cluster_ids[:, 0], cluster_ids[:, 1]
            twoway = True
        else:
            twoway = False

        if twoway:
            cs1, g1 = _compute_cluster_scores(scores, ids1, sort=False)
            cs2, g2 = _compute_cluster_scores(scores, ids2, sort=False)
            cs12, g12 = _compute_cluster_scores(scores, _cluster_pair_ids(ids1, ids2), sort=False)
            result['cluster_scores_twoway'] = [(cs1, g1), (cs2, g2), (cs12, g12)]
            result['n_clusters'] = min(g1, g2)
        else:
            cluster_scores_arr, G = _compute_cluster_scores(scores, cluster_ids, sort=False)
            result['cluster_scores'] = cluster_scores_arr
            result['n_clusters'] = G
    
    return result


def _sql_cluster_meat_for_group(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    cols_for_scores: List[str],
    residual_expr: str,
    weight_col: str,
    group_cols: Sequence[str],
    where_clause: str,
    add_intercept: bool,
    k_scores: int,
) -> Tuple[np.ndarray, int]:
    """Compute one cluster meat matrix and cluster count via DuckDB SQL."""
    cluster_scores_query = build_cluster_scores_query(
        table_name, cols_for_scores, residual_expr, weight_col, list(group_cols), where_clause, add_intercept
    )
    meat_parts = [
        f"SUM(score_{i} * score_{j}) AS meat_{i}_{j}"
        for i in range(k_scores)
        for j in range(i, k_scores)
    ]
    query = f"""
    WITH scores AS ({cluster_scores_query})
    SELECT COUNT(*) AS n_clusters, {', '.join(meat_parts)}
    FROM scores
    """
    row = conn.execute(query).fetchone()
    n_clusters = int(row[0]) if row and row[0] is not None else 0
    meat = _unpack_symmetric_meat(row[1:], k_scores) if row else np.zeros((k_scores, k_scores))
    return meat, n_clusters


def _sql_twoway_cluster_meat(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    cols_for_scores: List[str],
    residual_expr: str,
    weight_col: str,
    c1: str,
    c2: str,
    where_clause: str,
    add_intercept: bool,
    k_scores: int,
) -> Tuple[Tuple[np.ndarray, int], Tuple[np.ndarray, int], Tuple[np.ndarray, int]]:
    """Compute (m1, g1), (m2, g2), (m12, g12) in a single scan via GROUPING SETS."""
    from ..utils.formula_parser import quote_identifier

    if not cols_for_scores and not add_intercept:
        raise ValueError("cols_for_scores cannot be empty if add_intercept is False")

    if c1.casefold() == c2.casefold():
        m, g = _sql_cluster_meat_for_group(
            conn, table_name, cols_for_scores, residual_expr, weight_col,
            [c1], where_clause, add_intercept, k_scores,
        )
        return (m, g), (m.copy(), g), (m.copy(), g)

    q_table = quote_identifier(table_name)
    q_weight = quote_identifier(weight_col)
    q_c1 = quote_identifier(c1)
    q_c2 = quote_identifier(c2)
    all_x_cols = (
        ["1"] + [_quote_col(c) for c in cols_for_scores]
        if add_intercept
        else [_quote_col(c) for c in cols_for_scores]
    )
    score_cols = [
        f"SUM(({col}) * {residual_expr} * {q_weight}) AS score_{i}"
        for i, col in enumerate(all_x_cols)
    ]
    meat_parts = [
        f"SUM(score_{i} * score_{j}) AS meat_{i}_{j}"
        for i in range(k_scores)
        for j in range(i, k_scores)
    ]
    # DuckDB GROUPING(c1, c2): 0=(c1, c2), 1=(c1), 2=(c2).
    query = f"""
    WITH scores AS (
        SELECT GROUPING({q_c1}, {q_c2}) AS _gid,
               {', '.join(score_cols)}
        FROM {q_table}
        {where_clause}
        GROUP BY GROUPING SETS (({q_c1}), ({q_c2}), ({q_c1}, {q_c2}))
    )
    SELECT _gid, COUNT(*) AS n_clusters, {', '.join(meat_parts)}
    FROM scores
    GROUP BY _gid
    """
    by_gid = {
        gid: (np.zeros((k_scores, k_scores)), 0)
        for gid in (0, 1, 2)
    }
    for row in conn.execute(query).fetchall():
        gid = int(row[0])
        g_count = int(row[1]) if row[1] is not None else 0
        meat = _unpack_symmetric_meat(row[2:], k_scores)
        by_gid[gid] = (meat, g_count)
    return by_gid[1], by_gid[2], by_gid[0]


def compute_residual_aggregates_sql(
    theta: np.ndarray,
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    x_cols: List[str],
    y_col: str,
    weight_col: str,
    cluster_col: Union[str, Sequence[str], None] = None,
    add_intercept: bool = True,
    residual_x_cols: Optional[List[str]] = None,
    XtX_inv: Optional[np.ndarray] = None,
    compute_rss: bool = True,
    compute_meat: bool = False,
    compute_cluster_meat: bool = False,
    where_clause: str = "",
    z_cols: Optional[List[str]] = None,
    is_iv: bool = False,
    sum_y_sq_col: Optional[str] = None,
    hc_type: Optional[str] = None,
    within_ss_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    SQL backend for residual aggregates computation.
    
    Embeds theta and XtX_inv (when needed) into SQL queries with full precision.
    
    Weight convention: weights[i] = count of observations in stratum i
    - residuals: (y[i]/weights[i]) - X[i] @ theta
    - scores: X[i] * (residuals[i] * weights[i])
    - RSS: sum((residuals[i] * sqrt(weights[i]))^2)
    
    Parameters
    ----------
    theta : np.ndarray
        Coefficient estimates (k,)
    conn : duckdb.DuckDBPyConnection
        Active DuckDB connection
    table_name : str
        Source table name
    x_cols : List[str]
        X column names
    y_col : str
        Y column name (sum_y format)
    weight_col : str
        Weight column name
    cluster_col : str, optional
        Cluster column, required for compute_cluster_meat
    add_intercept : bool
        Whether to include intercept
    residual_x_cols : List[str], optional
        Alternative X columns for residual computation.
        If provided, must match length of x_cols (+1 if add_intercept).
    XtX_inv : np.ndarray, optional
        (X'X)^{-1} matrix, used for HC2/HC3 leverage scaling
    compute_* : bool
        Flags for which quantities to compute
    where_clause : str, optional
        WHERE clause (including 'WHERE')
    z_cols : List[str], optional
        Instrument column names (excludes intercept) for IV regressions.
        When provided with is_iv=True, scores/meat/cluster_scores will be
        computed using Z instead of X.
    is_iv : bool
        Whether this is an IV regression. If True and z_cols is provided,
        uses Z for scores/meat/cluster_scores.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with requested quantities
    """
    result = {}
    
    # Build column lists
    if add_intercept:
        all_x_cols = ["1"] + x_cols
    else:
        all_x_cols = x_cols
    
    # Determine X columns for residual computation
    if residual_x_cols is not None:
        expected_len = len(x_cols) + (1 if add_intercept else 0)
        residual_len = len(residual_x_cols) + (1 if add_intercept else 0)
        if residual_len != expected_len:
            logger.warning(
                f"residual_x_cols length mismatch: expected {expected_len}, "
                f"got {residual_len}. Using x_cols for residuals."
            )
            residual_x_for_expr = all_x_cols
        else:
            residual_x_for_expr = ["1"] + residual_x_cols if add_intercept else residual_x_cols
    else:
        residual_x_for_expr = all_x_cols
    
    # Build residual expression
    residual_expr = build_residual_expr(theta, residual_x_for_expr, y_col, weight_col)
    
    k = len(all_x_cols)
    
    # Determine which columns to use for scores/meat/cluster_scores
    # For IV: use Z (instruments), for OLS: use X (regressors)
    if is_iv and z_cols is not None:
        score_cols_list = ["1"] + z_cols if add_intercept else z_cols
        k_scores = len(score_cols_list)
    else:
        score_cols_list = all_x_cols
        k_scores = k
    
    from ..utils.formula_parser import quote_identifier

    q_table = quote_identifier(table_name)
    q_weight = quote_identifier(weight_col)

    # RSS
    if compute_rss:
        if (within_ss_col or sum_y_sq_col) and not is_iv:
            rss_x_cols = residual_x_for_expr[1:] if add_intercept else residual_x_for_expr
            exact_ss = build_exact_stratum_ss_expr(
                theta=theta,
                x_cols=rss_x_cols,
                sum_y_col=y_col,
                sum_y_sq_col=sum_y_sq_col,
                weight_col=weight_col,
                add_intercept=add_intercept,
                within_ss_col=within_ss_col,
            )
            rss_query = f"""
            SELECT SUM({exact_ss}) AS rss
            FROM {q_table}
            {where_clause}
            """
        else:
            rss_query = f"""
            SELECT SUM(POW({residual_expr}, 2) * {q_weight}) AS rss
            FROM {q_table}
            {where_clause}
            """
        result['rss'] = float(conn.execute(rss_query).fetchone()[0])
    
    # Cluster meat (out-of-core CRV: aggregates G x k -> k x k inside DuckDB)
    if compute_cluster_meat:
        if cluster_col is None:
            raise ValueError("cluster_col required for compute_cluster_meat")
        cluster_cols = [cluster_col] if isinstance(cluster_col, str) else list(cluster_col)
        if not cluster_cols:
            raise ValueError("cluster_col required for compute_cluster_meat")
        if len(cluster_cols) > 2:
            raise ValueError(f"At most 2 cluster columns are supported, got {cluster_cols}")
        cols_for_scores = z_cols if (is_iv and z_cols is not None) else x_cols
        if len(cluster_cols) == 1:
            meat, n_clusters = _sql_cluster_meat_for_group(
                conn, table_name, cols_for_scores, residual_expr, weight_col,
                cluster_cols, where_clause, add_intercept, k_scores,
            )
            result['meat'] = meat
            result['n_clusters'] = n_clusters
        else:
            c1, c2 = cluster_cols
            (m1, g1), (m2, g2), (m12, g12) = _sql_twoway_cluster_meat(
                conn, table_name, cols_for_scores, residual_expr, weight_col,
                c1, c2, where_clause, add_intercept, k_scores,
            )
            result['meat_twoway'] = [(m1, g1), (m2, g2), (m12, g12)]
            result['n_clusters'] = min(g1, g2)

    elif compute_meat:
        # Use z_cols for IV, x_cols for OLS
        cols_for_scores = z_cols if (is_iv and z_cols is not None) else x_cols

        row_scale_expr = None
        if hc_type in ("HC2", "HC3") and XtX_inv is not None and not is_iv:
            h_expr = build_leverage_expr(x_cols, XtX_inv, add_intercept=add_intercept)
            denom = f"GREATEST(1.0 - ({h_expr}), 1e-10)"
            row_scale_expr = f"(1.0 / {denom})" if hc_type == "HC2" else f"(1.0 / POW({denom}, 2))"

        # When sum_y_sq_col is available and not IV, use exact meat formula that
        # accounts for within-stratum y variation under grouped compression.
        if (within_ss_col or sum_y_sq_col) and not is_iv:
            query = build_exact_meat_query(
                table_name=table_name,
                x_cols=cols_for_scores,
                theta=theta,
                sum_y_col=y_col,
                sum_y_sq_col=sum_y_sq_col,
                weight_col=weight_col,
                where_clause=where_clause,
                add_intercept=add_intercept,
                row_scale_expr=row_scale_expr,
                within_ss_col=within_ss_col,
            )
        else:
            # Note: build_meat_query expects cols without intercept and add_intercept parameter
            query = build_meat_query(
                table_name, cols_for_scores, residual_expr, weight_col, where_clause, add_intercept,
                row_scale_expr=row_scale_expr,
            )
        
        meat_result = conn.execute(query).fetchone()
        result['meat'] = _unpack_symmetric_meat(meat_result, k_scores)

    return result
