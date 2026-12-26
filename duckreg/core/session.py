"""DuckDB connection, resource budget, and scratch-object lifecycle helpers."""

import logging
import resource
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import duckdb

logger = logging.getLogger(__name__)

DEFAULT_SCRATCH_OBJECTS = (
    "_duckreg_demeaned_data",
    "_mundlak_design",
    "_mundlak_filtered",
    "_numpy_demeaned_data",
    "_iv_staging_base",
    "_iv_staging",
    "_duckfe_staging",
    "_demeaned_staging",
    "_demeaned_staging_fit",
    "_mediation_demeaned",
    "_mediation_fit",
    "_duckreg_iv_compressed",
    "_resid_store",
    "_singleton_work",
    "_singleton_next",
    "_fs_view",
    "_fs_demean_view",
    "_fs_collin_view",
)


def open_connection(
    db_name: str, config: Optional[Dict[str, Any]] = None
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection configured for streaming analytical scans."""
    conn = duckdb.connect(db_name)
    # Row order is never relied on (fetches use ORDER BY / explicit codes); lets staging and
    # window operators stream instead of buffering. User config below may override.
    conn.execute("SET preserve_insertion_order = false")
    if config:
        for key, value in config.items():
            conn.execute(f"SET {key} = '{value}'")
    return conn


def cleanup_internal_objects(
    conn: Optional[duckdb.DuckDBPyConnection],
    extra_names: Iterable[Optional[str]] = (),
) -> None:
    """Drop internal scratch views and tables before closing a connection."""
    if conn is None:
        return
    names = set(DEFAULT_SCRATCH_OBJECTS) | {n for n in extra_names if n}
    for name in names:
        for kind in ("VIEW", "TABLE"):
            try:
                conn.execute(f'DROP {kind} IF EXISTS "{name}"')
            except Exception:
                pass


def remove_db_files(db_name: str) -> None:
    """Delete a scratch database with its WAL and spill directory."""
    for suffix in ("", ".wal"):
        try:
            Path(f"{db_name}{suffix}").unlink(missing_ok=True)
        except OSError:
            pass
    shutil.rmtree(f"{db_name}.tmp", ignore_errors=True)


def close_estimator_resources(
    conn: Optional[duckdb.DuckDBPyConnection],
    db_name: Optional[str],
    cleanup_db: bool,
    keep_connection_open: bool,
    cleanup_temp_dir: Optional[str],
    extra_names: Iterable[Optional[str]] = (),
) -> None:
    """Drop scratch tables, close *conn*, and remove auto-created db/spill files."""
    if conn is not None:
        try:
            cleanup_internal_objects(conn, extra_names=extra_names)
        finally:
            conn.close()
    if (
        cleanup_db
        and not keep_connection_open
        and db_name
        and db_name != ":memory:"
    ):
        remove_db_files(db_name)
    if cleanup_temp_dir and not keep_connection_open:
        shutil.rmtree(cleanup_temp_dir, ignore_errors=True)


def duckdb_memory_budget(conn: Optional[duckdb.DuckDBPyConnection]) -> int:
    """Return forty percent of DuckDB's effective memory limit in bytes."""
    import re

    try:
        raw = conn.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        units = {
            "B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
            "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4,
        }
        parts = str(raw).upper().replace(" ", "").rstrip("B")
        match = re.fullmatch(r"([0-9.]+)([KMGT]?I?)", parts)
        if match:
            suffix = (match.group(2) + "B") if match.group(2) else "B"
            return int(float(match.group(1)) * units[suffix] * 0.4)
    except Exception:
        pass
    return 2 * 1024**3


def log_memory_state(
    conn: Optional[duckdb.DuckDBPyConnection], tag: str, log: logging.Logger
) -> None:
    """DEBUG-only: log process RSS plus DuckDB memory and temporary spill size."""
    if not log.isEnabledFor(logging.DEBUG) or conn is None:
        return
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            2**20 if sys.platform == "darwin" else 1024
        )
        mem = conn.execute("SELECT coalesce(sum(memory_usage_bytes),0) FROM duckdb_memory()").fetchone()[0]
        tmp = conn.execute("SELECT coalesce(sum(size),0) FROM duckdb_temporary_files()").fetchone()[0]
        log.debug(
            "state[%s]: peak_rss=%.0fMB duckdb_mem=%.0fMB spill=%.0fMB",
            tag, rss, mem / 2**20, tmp / 2**20,
        )
    except Exception as exc:
        log.debug("state[%s]: unavailable (%s)", tag, exc)


def sample_distinct_ratio(
    conn: duckdb.DuckDBPyConnection,
    sample_source: str,
    keys: Iterable[str],
    where: str,
    seed: int,
    n_rows: Optional[int] = None,
) -> float:
    """Return distinct-key ratio on a deterministic sample (block-level above 200k rows).

    *keys* are SQL expressions.
    """
    if n_rows is not None and n_rows <= 0:
        return 0.0

    keys = list(keys)
    aliases = [f"__k{i}" for i in range(len(keys))]
    projection = ", ".join(f"{key} AS {alias}" for key, alias in zip(keys, aliases))
    distinct = ", ".join(aliases)

    def _run_sample(proj_sql: str, from_sql: str, sample_clause: str):
        query = f"""
            SELECT COUNT(*) AS distinct_n, COALESCE(SUM(c), 0) AS sample_n
            FROM (
                SELECT COUNT(*) AS c
                FROM (
                    SELECT {proj_sql} FROM {from_sql}
                    {sample_clause}
                ) _s
                GROUP BY {distinct}
            ) _g
        """
        return conn.execute(query).fetchall()[0]

    try:
        if n_rows is not None and n_rows > 200_000:
            pct = min(100.0, max(0.001, 100.0 * 60_000.0 / float(n_rows)))
            distinct_n, sample_n = _run_sample(
                projection,
                f"{sample_source} {where}",
                f"USING SAMPLE system({pct:.6f} PERCENT) REPEATABLE ({int(seed)}) LIMIT 50000",
            )
            if sample_n < 1000:
                if where:
                    proj_f = ", ".join(aliases)
                    from_f = f"(SELECT {projection} FROM {sample_source} {where}) _f"
                else:
                    proj_f, from_f = projection, sample_source
                distinct_n, sample_n = _run_sample(
                    proj_f,
                    from_f,
                    f"USING SAMPLE reservoir(20000 ROWS) REPEATABLE ({int(seed)})",
                )
        else:
            distinct_n, sample_n = _run_sample(
                projection,
                f"{sample_source} {where}",
                f"USING SAMPLE reservoir(100000 ROWS) REPEATABLE ({int(seed)})",
            )
        return float(distinct_n) / sample_n if sample_n else 0.0
    except Exception as exc:
        logger.debug("Compression sample failed, assuming no duplicates: %s", exc)
        return 1.0


def build_where_clause_sql(
    formula: Any,
    user_subset: Optional[str],
    float_cols: Iterable[str],
    eff_clusters: Iterable[str],
) -> str:
    """Build SQL WHERE clause with NULL checks, isfinite checks, subset, and cluster filters."""
    from ..utils.formula_parser import quote_identifier

    if formula is not None:
        where = formula.get_where_clause_sql(user_subset)
    else:
        where = f"WHERE ({user_subset})" if user_subset else ""

    # isfinite, not NOT isnan: DuckDB 2.0.1 folds isnan() to false on parquet scans.
    nan_checks = [f"isfinite({quote_identifier(c)})" for c in sorted(float_cols)]
    if nan_checks and where:
        where = f"{where} AND {' AND '.join(nan_checks)}"

    merged_names = (
        {mfe.sql_name for mfe in formula.merged_fes}
        | {mfe.name for mfe in formula.merged_fes}
        if formula is not None
        else set()
    )
    for eff_cluster in eff_clusters:
        if eff_cluster and eff_cluster not in merged_names:
            cluster_check = f"{quote_identifier(eff_cluster)} IS NOT NULL"
            where = f"{where} AND {cluster_check}" if where else f"WHERE {cluster_check}"
    return where


def get_column_names_by_type(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    candidates: Iterable[str],
    sql_types: Iterable[str],
) -> set:
    """Return subset of *candidates* whose DuckDB column_type is in *sql_types*."""
    cols = list(dict.fromkeys(candidates))
    if not cols or conn is None:
        return set()
    cols_sql = ", ".join(f"'{c}'" for c in cols)
    types_sql = ", ".join(f"'{t}'" for t in sql_types)
    rows = conn.execute(
        f"SELECT column_name FROM (DESCRIBE SELECT * FROM {table_name}) "
        f"WHERE column_name IN ({cols_sql}) AND column_type IN ({types_sql})"
    ).fetchall()
    return {r[0] for r in rows}


def resolve_auto_compression(estimator: Any) -> None:
    """Resolve ``compression='auto'`` from a bounded 100k-row deterministic sample."""
    from ..utils.formula_parser import quote_identifier
    from .sql_builders import build_strata_select_sql

    if estimator.compression != "auto":
        estimator.resolved_compression = estimator.compression
        return
    if not getattr(estimator, "_supports_compression", True):
        estimator.compression = estimator.resolved_compression = -1
        estimator.round_strata = None
        return
    formula = getattr(estimator, "formula", None) or getattr(estimator, "_formula", None)
    result_table = getattr(estimator, "_result_table", None)
    transformer = getattr(estimator, "_transformer", None)
    eff_clusters = getattr(estimator, "_effective_cluster_cols", []) or []

    if result_table is not None and transformer is not None and formula is not None:
        rhs_sql = [
            v.sql_name for v in formula.covariates if not v.is_intercept()
        ] + [i.sql_name for i in formula.interactions]
        keys = [transformer.residual_column_name(c) for c in rhs_sql]
        keys.extend(getattr(transformer, "extra_regressors", []) or [])
        for idx, c in enumerate(eff_clusters):
            keys.append(getattr(transformer, "cluster_col", c) if idx == 0 else c)
        keys = [quote_identifier(k) for k in keys]
        sample_source, where = result_table, ""
        t_n_obs = getattr(transformer, "_n_obs", None)
        n_rows = int(t_n_obs) if t_n_obs is not None else None
    else:
        # The expressions compress_data groups by: a transform has no column of its own
        terms = (
            [v.sql_name for v in formula.covariates if not v.is_intercept()]
            + [i.sql_name for i in formula.interactions]
            if formula is not None
            else []
        )
        keys = (
            build_strata_select_sql(formula, terms, estimator._get_boolean_columns())[1]
            if terms else []
        )
        keys.extend(quote_identifier(c) for c in eff_clusters)
        sample_source = estimator.table_name
        where = estimator._build_where_clause(getattr(estimator, "subset", None))
        src_n_rows = getattr(estimator, "_source_n_rows", None)
        n_rows = int(src_n_rows) if src_n_rows is not None else None

    if not keys:
        resolved, ratio = None, 0.0
    else:
        ratio = sample_distinct_ratio(
            estimator.conn, sample_source, keys, where, int(estimator.seed), n_rows=n_rows
        )
        resolved = None if ratio <= 0.75 else -1
    estimator.compression = estimator.resolved_compression = resolved
    estimator.round_strata = None
    estimator.metadata["compression_sample_ratio"] = ratio


def release_post_fit_state(estimator: Any, transformer: Any, log: logging.Logger) -> None:
    """Record session settings, retain compressed data only if requested, and free working arrays."""
    for setting in ("threads", "memory_limit", "max_temp_directory_size"):
        try:
            estimator.metadata[setting] = estimator.conn.execute(
                f"SELECT current_setting('{setting}')"
            ).fetchone()[0]
        except Exception:
            pass
    if estimator.retain_compressed:
        try:
            if hasattr(estimator, "_ensure_data_fetched"):
                try:
                    estimator._ensure_data_fetched(force=True)
                except TypeError:
                    estimator._ensure_data_fetched()
            elif hasattr(type(estimator), "df_compressed"):
                _ = estimator.df_compressed
        except Exception as exc:
            log.debug("No materialized compressed relation to retain: %s", exc)
    elif hasattr(estimator, "_df_compressed"):
        estimator._df_compressed = None
        estimator._data_fetched = False
    if transformer is not None and hasattr(transformer, "_frame"):
        transformer._frame = None
    eq_data = getattr(estimator, "_eq_data", None)
    if isinstance(eq_data, dict):
        for eq in eq_data.values():
            if isinstance(eq, dict):
                eq["X"] = eq["y"] = eq["cluster_ids"] = None
    if not estimator.retain_compressed:
        estimator._release_numpy_state()
    for name in ("_y", "_X_fitted", "_X_actual", "_Z", "_weights", "_cluster_ids"):
        if hasattr(estimator, name):
            setattr(estimator, name, None)
