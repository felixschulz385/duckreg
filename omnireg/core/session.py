"""DuckDB connection, resource budget, and scratch-object lifecycle helpers."""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import duckdb

logger = logging.getLogger(__name__)

DEFAULT_SCRATCH_OBJECTS = (
    "_omnireg_demeaned_data",
    "_resid_store",
    "_singleton_work",
    "_singleton_next",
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
) -> None:
    """Drop internal scratch views and tables before closing a connection."""
    if conn is None:
        return
    for name in DEFAULT_SCRATCH_OBJECTS:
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
) -> None:
    """Drop scratch tables, close *conn*, and remove auto-created db/spill files."""
    if conn is not None:
        try:
            cleanup_internal_objects(conn)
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


def duckdb_memory_budget(limit) -> int:
    """Forty percent of DuckDB's memory limit in bytes; *limit* is a connection or a text like ``"8GB"``."""
    import re

    try:
        raw = limit if isinstance(limit, str) else limit.execute(
            "SELECT current_setting('memory_limit')"
        ).fetchone()[0]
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
