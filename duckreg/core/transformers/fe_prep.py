"""Fixed-effects preparation helpers: nesting detection, singleton pruning, and backend routing."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from ..session import duckdb_memory_budget
from ...utils.formula_parser import quote_identifier

logger = logging.getLogger(__name__)


def compute_fe_nesting_for_table(
    conn: Optional[duckdb.DuckDBPyConnection],
    table_name: str,
    fe_cols: List[str],
    cluster_col: Any = None,
    level_counts: Optional[Dict[str, int]] = None,
    precomputed_fe_nested: Optional[set] = None,
) -> Tuple[int, int]:
    """Detect redundant FE dimensions (coarser parent spanned by finer FE, or FE nested in cluster)."""
    if not fe_cols or conn is None:
        return 0, 0

    k_fe_nested = 0
    n_fe_fully_nested = 0
    already_nested = set()
    levels = level_counts or {}

    if len(fe_cols) >= 2:
        if precomputed_fe_nested is not None and all(fe in levels for fe in fe_cols):
            for i, fe in enumerate(fe_cols):
                if fe in precomputed_fe_nested:
                    already_nested.add(i)
                    n_fe_fully_nested += 1
                    k_fe_nested += int(levels[fe])
        else:
            for i, fe_b in enumerate(fe_cols):
                if i in already_nested:
                    continue
                fe_b_sql = quote_identifier(fe_b)
                for j, fe_a in enumerate(fe_cols):
                    if i == j or j in already_nested:
                        continue
                    if levels.get(fe_a, 0) > levels.get(fe_b, float("inf")):
                        continue
                    fe_a_sql = quote_identifier(fe_a)
                    row = conn.execute(f"""
                        SELECT MAX(cnt) AS max_a_per_b,
                               COUNT(DISTINCT a_val) AS n_levels_a
                        FROM (
                            SELECT {fe_b_sql},
                                   COUNT(DISTINCT {fe_a_sql}) AS cnt,
                                   MIN({fe_a_sql}) AS a_val
                            FROM {table_name}
                            GROUP BY {fe_b_sql}
                        ) t
                    """).fetchone()
                    if row is not None and row[0] == 1:
                        already_nested.add(j)
                        n_fe_fully_nested += 1
                        k_fe_nested += int(row[1]) if row[1] is not None else 0

    cluster_cols = (
        [cluster_col] if isinstance(cluster_col, str)
        else list(cluster_col or [])
    )
    if cluster_cols:
        for i, fe_b in enumerate(fe_cols):
            if i in already_nested:
                continue
            fe_b_sql = quote_identifier(fe_b)
            for c_col in cluster_cols:
                cluster_sql = quote_identifier(c_col)
                row = conn.execute(f"""
                    SELECT MAX(cnt) AS max_c_per_b,
                           COUNT(DISTINCT {fe_b_sql}) AS n_levels_b
                    FROM (
                        SELECT {fe_b_sql}, COUNT(DISTINCT {cluster_sql}) AS cnt
                        FROM {table_name}
                        GROUP BY {fe_b_sql}
                    ) t
                """).fetchone()
                if row is not None and row[0] == 1:
                    already_nested.add(i)
                    n_fe_fully_nested += 1
                    k_fe_nested += int(row[1]) if row[1] is not None else 0
                    break

    return k_fe_nested, n_fe_fully_nested


def remove_singleton_observations(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    fe_col_sql_names: List[str],
    singleton_pruning: str = "iterative",
) -> int:
    """Prune singleton FE groups in *table_name*; return number of dropped rows."""
    if not fe_col_sql_names:
        return 0

    logger.debug("Removing singleton FE observations from %d FE groups", len(fe_col_sql_names))
    rows_before = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    prev_rows = rows_before

    while prev_rows > 0:
        for fe_sql in fe_col_sql_names:
            q_fe = quote_identifier(fe_sql)
            conn.execute(f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT *
            FROM {table_name}
            ANTI JOIN (
                SELECT {q_fe}
                FROM {table_name}
                GROUP BY {q_fe}
                HAVING COUNT(*) < 2
            ) singletons
            USING ({q_fe})
            """)
        curr_rows = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        if (
            curr_rows == prev_rows
            or len(fe_col_sql_names) == 1
            or singleton_pruning == "one_pass"
        ):
            prev_rows = curr_rows
            break
        prev_rows = curr_rows

    dropped = rows_before - prev_rows
    logger.debug("After singleton removal: %d observations (%d rows removed)", prev_rows, dropped)
    return dropped


def resolve_demean_backend(
    conn: duckdb.DuckDBPyConnection,
    source_table: str,
    fe_sql_names: List[str],
    n_var_cols: int,
    demean_backend: str = "auto",
    where_clause: str = "",
    n_rows: Optional[int] = None,
) -> Tuple[str, Optional[int]]:
    """Choose 'numpy' or 'duckdb' demean backend and return projected memory bytes."""
    if demean_backend != "auto":
        return demean_backend, None

    if n_rows is None:
        try:
            n_rows = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM {source_table} {where_clause}"
                ).fetchone()[0]
            )
        except Exception:
            return "duckdb", None

    fe_bytes = 8 * len(fe_sql_names)
    if fe_sql_names:
        try:
            col_types = {
                row[0]: str(row[1]).upper()
                for row in conn.execute(
                    f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {source_table})"
                ).fetchall()
            }
            fe_bytes = sum(
                64
                if any(
                    t in col_types.get(fe, "")
                    for t in ("VARCHAR", "CHAR", "TEXT", "STRING", "JSON", "BLOB")
                )
                else 8
                for fe in fe_sql_names
            )
        except Exception:
            fe_bytes = 64 * len(fe_sql_names)

    row_bytes = max(8, 8 * n_var_cols + fe_bytes)
    projected = 3 * int(n_rows) * row_bytes
    backend = "numpy" if projected < min(2 * 1024**3, duckdb_memory_budget(conn)) else "duckdb"
    return backend, projected


def build_demean_transformer(
    conn: duckdb.DuckDBPyConnection,
    source_table: str,
    fe_sql_names: List[str],
    n_var_cols: int,
    demean_backend: str = "auto",
    cluster_col: Optional[str] = None,
    remove_singletons: bool = True,
    fe_nesting: Optional[List] = None,
    carry_cols: Optional[List[str]] = None,
    merged_fe_component_map: Optional[Dict] = None,
    where_clause: str = "",
    n_rows: Optional[int] = None,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
    singleton_pruning: str = "iterative",
    fe_order: str = "input",
    drop_constant_variables: bool = False,
) -> Tuple[Any, str, Optional[int]]:
    """Resolve demean backend and instantiate the matching FE transformer."""
    backend, projected = resolve_demean_backend(
        conn=conn,
        source_table=source_table,
        fe_sql_names=fe_sql_names,
        n_var_cols=n_var_cols,
        demean_backend=demean_backend,
        where_clause=where_clause,
        n_rows=n_rows,
    )
    common = dict(
        conn=conn,
        table_name=source_table,
        fe_cols=fe_sql_names,
        cluster_col=cluster_col,
        remove_singletons=remove_singletons,
        fe_nesting=fe_nesting,
        carry_cols=carry_cols,
        merged_fe_component_map=merged_fe_component_map or {},
        max_iterations=max_iterations,
        tolerance=tolerance,
        singleton_pruning=singleton_pruning,
        fe_order=fe_order,
        drop_constant_variables=drop_constant_variables,
    )
    if backend == "numpy":
        from .numpy_demean import NumpyDemeanTransformer
        return NumpyDemeanTransformer(**common), backend, projected
    from .iterative_demean import IterativeDemeanTransformer
    return IterativeDemeanTransformer(**common), backend, projected
