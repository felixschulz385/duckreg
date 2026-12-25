"""API configuration and utility functions"""
from pathlib import Path
from typing import Any, Optional, Tuple
import hashlib
import os
import uuid


class FEMethod:
    """Fixed effects handling methods."""
    DEMEAN = "demean"
    MUNDLAK = "mundlak"
    AUTO = "auto"


# ============================================================================
# File Format Configuration
# ============================================================================

# Glob extensions that map to DuckDB reader functions
_FILE_READERS = {
    ".parquet": "read_parquet",
    ".parquet.gz": "read_parquet",
    ".csv": "read_csv_auto",
    ".csv.gz": "read_csv_auto",
    ".tsv": "read_csv_auto",
    ".tsv.gz": "read_csv_auto",
    ".json": "read_json_auto",
    ".ndjson": "read_json_auto",
    ".jsonl": "read_json_auto",
}

# Read with pyarrow: DuckDB has no reader for these
_ARROW_SUFFIXES = (".arrow", ".feather")

# Name used when an in-memory object is registered as a DuckDB view
_DUCKDB_VIEW_NAME = "_duckreg_data"


# ============================================================================
# Data Source Utilities
# ============================================================================


def _resolve_table_name(data_path: Path) -> str:
    """Create a DuckDB table/scan expression from a file-system path.

    Supports single files and directories (glob-scanned as parquet).
    """
    if data_path.is_file():
        # Match on the *full* suffix chain (e.g. '.csv.gz')
        name = data_path.name.lower()
        reader = None
        for ext, fn in _FILE_READERS.items():
            if name.endswith(ext):
                reader = fn
                break
        if reader is None:
            supported = [*_FILE_READERS, *_ARROW_SUFFIXES]
            raise ValueError(
                f"Unsupported file format: '{data_path.suffix}'. "
                f"Supported extensions: {supported}"
            )
        escaped_path = str(data_path).replace("'", "''")
        return f"{reader}('{escaped_path}')"
    elif data_path.is_dir():
        escaped_path = str(data_path).replace("'", "''")
        return f"read_parquet('{escaped_path}/**/*.parquet')"
    raise ValueError(f"Data path not found: {data_path}")


def _require_pyarrow(what: str):
    try:
        import pyarrow
    except ImportError as exc:
        raise ImportError(f"{what} requires the optional package 'pyarrow'.") from exc
    return pyarrow


def _read_arrow_file(path: Path) -> Any:
    """Load a Feather or Arrow IPC (file or stream format) file as an Arrow table."""
    pa = _require_pyarrow(f"Reading {path.suffix} files")
    if path.suffix.lower() == ".feather":
        from pyarrow import feather
        return feather.read_table(path, memory_map=True)
    source = pa.memory_map(str(path))
    try:
        return pa.ipc.open_file(source).read_all()
    except pa.ArrowInvalid:
        source.seek(0)
        return pa.ipc.open_stream(source).read_all()


def _resolve_db_path(data: str, cache_dir: Optional[str], db_name: Optional[str]) -> str:
    """Resolve a DuckDB database path from file-based inputs.

    Defaults to ``':memory:'`` so parallel runs on the same file never hit
    DuckDB file-lock contention and read-only data directories work out of the
    box.  When ``cache_dir`` is given explicitly, creates a unique per-run
    database path inside it.
    """
    if db_name is not None:
        db_path = Path(db_name)
        db_path.parent.mkdir(exist_ok=True, parents=True)
        return str(db_path)

    if cache_dir is None:
        return ":memory:"

    data_path = Path(data).resolve()
    resolved_cache = Path(cache_dir)
    resolved_cache.mkdir(exist_ok=True, parents=True)
    return _scratch_db_path(resolved_cache, str(data_path))


def _scratch_db_path(directory: Path, key: str) -> str:
    """Unique per-run database path inside *directory*."""
    key_hash = hashlib.md5(key.encode()).hexdigest()[:8]
    run_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    return str(directory / f"duckreg_{key_hash}_{run_id}.db")


def _resolve_data_source(
    data: Any,
    cache_dir: Optional[str] = None,
    db_name: Optional[str] = None,
) -> Tuple[str, str, Any]:
    """Unified data-source resolver.

    Accepts file paths (str/Path), in-memory DataFrames (pandas, Polars,
    PyArrow), and any other object that DuckDB can register as a view.

    Returns
    -------
    db_path : str
        DuckDB database path.  ``':memory:'`` for non-file sources unless
        *db_name* is provided.
    table_name : str
        SQL expression or view name used to reference the data inside DuckDB.
    obj_to_register : object or None
        When not ``None`` the caller must register this object in the DuckDB
        connection under *_DUCKDB_VIEW_NAME* before querying.
    """
    # ---- pandas DataFrame ---------------------------------------------------
    try:
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            db_path = db_name or ":memory:"
            return db_path, _DUCKDB_VIEW_NAME, data
    except ImportError:
        pass

    # ---- PyArrow Table / RecordBatch ----------------------------------------
    try:
        import pyarrow as pa
        if isinstance(data, (pa.Table, pa.RecordBatch)):
            db_path = db_name or ":memory:"
            return db_path, _DUCKDB_VIEW_NAME, data
    except ImportError:
        pass

    # ---- Polars DataFrame ---------------------------------------------------
    try:
        import polars as pl
        if isinstance(data, pl.DataFrame):
            db_path = db_name or ":memory:"
            return db_path, _DUCKDB_VIEW_NAME, data
    except ImportError:
        pass

    # ---- DuckDB relation (already tied to a connection) ---------------------
    try:
        import duckdb
        if isinstance(data, duckdb.DuckDBPyRelation):
            # A relation belongs to its own connection: copy it out once.
            _require_pyarrow("Passing a DuckDB relation")
            db_path = db_name or ":memory:"
            return db_path, _DUCKDB_VIEW_NAME, data.to_arrow_table()
    except ImportError:
        pass

    # ---- File/directory path (str or pathlib.Path) --------------------------
    if isinstance(data, (str, Path)):
        data_str = str(data)
        resolved_db = _resolve_db_path(data_str, cache_dir, db_name)
        path = Path(data_str).resolve()
        if path.suffix.lower() in _ARROW_SUFFIXES and path.is_file():
            return resolved_db, _DUCKDB_VIEW_NAME, _read_arrow_file(path)
        table_ref = _resolve_table_name(path)
        return resolved_db, table_ref, None

    raise TypeError(
        f"Unsupported data type: {type(data)!r}.  "
        "Pass a file path (str/Path), pandas/Polars/PyArrow DataFrame, "
        "or a DuckDB relation."
    )
