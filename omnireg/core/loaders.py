"""Loaders: bring one source into one engine. Internal.

A loader is registered for a (source type, target type) pair. ``load`` takes the
direct loader if there is one, else goes through Arrow: source to ``ArrowSource``,
then ``ArrowSource`` to the engine.

A loader raises ``NotImplementedError`` for data it cannot reproduce exactly as
DuckDB reads them. The caller then lets DuckDB read the source.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

VIEW_NAME = "_omnireg_data"  # an in-memory table inside DuckDB


class ArrayEngine:
    """Target of a loader that returns a dict of NumPy or pandas columns."""


@dataclass(frozen=True, eq=False)
class FrameSource:
    data: Any  # pandas or Polars


@dataclass(frozen=True, eq=False)
class ArrowSource:
    data: Any  # pyarrow.Table


@dataclass(frozen=True)
class ParquetSource:
    path: Path  # a file, or a directory searched for *.parquet
    sql: str

    def files(self):
        if self.path.is_file():
            return [self.path]
        found = sorted(self.path.glob("**/*.parquet"))
        # DuckDB has its own rules for hidden files, links and partition columns (year=2020/)
        parts = {part for p in found for part in p.relative_to(self.path).parts}
        if not found or any(part.startswith(".") or "=" in part for part in parts) \
                or any(p.is_symlink() for p in self.path.glob("**/*")):
            raise NotImplementedError("DuckDB reads this directory")
        return found


@dataclass(frozen=True)
class ScanSource:
    sql: str  # anything only DuckDB reads: CSV, JSON, a table


_LOADERS = {}


def register_loader(source_type, target_type):
    """Register ``loader(source, engine, columns)``, which returns what the engine reads.

    With ``ArrowSource`` as target it returns an ``ArrowSource`` and gets no engine.
    ``columns=None`` means all columns.
    """
    def register(loader):
        _LOADERS[source_type, target_type] = loader
        return loader
    return register


def load(source, engine, columns=None):
    direct = _LOADERS.get((type(source), type(engine)))
    if direct:
        return direct(source, engine, columns)
    to_arrow = _LOADERS.get((type(source), ArrowSource))
    from_arrow = _LOADERS.get((ArrowSource, type(engine)))
    if to_arrow and from_arrow:
        return from_arrow(to_arrow(source, None, columns), engine, columns)
    raise NotImplementedError(f"no loader from {type(source).__name__} to {type(engine).__name__}")


def make_source(table_name, obj, data):
    """Source for what ``_resolve_data_source`` returned for ``data``."""
    if obj is not None:
        if not type(obj).__module__.startswith("pyarrow"):
            return FrameSource(obj)
        import pyarrow as pa
        # DuckDB 1.1 can scan a RecordBatch only once
        return ArrowSource(obj if isinstance(obj, pa.Table) else pa.Table.from_batches([obj]))
    path = Path(data)
    if path.is_dir() or path.name.lower().endswith(".parquet"):
        return ParquetSource(path.resolve(), table_name)
    return ScanSource(table_name)


def row_count(source):
    """Rows without reading the data, or None."""
    if isinstance(source, (FrameSource, ArrowSource)):
        return len(source.data) if isinstance(source, FrameSource) else source.data.num_rows
    if isinstance(source, ParquetSource):
        try:
            import pyarrow.parquet as pq
            return sum(pq.read_metadata(f).num_rows for f in source.files())
        except Exception:
            return None
    return None


# -- names and types -----------------------------------------------------------


def _check_names(available, wanted):
    """DuckDB ignores case and renames duplicates; only names free of that are read directly."""
    folded = [str(name).casefold() for name in available]
    for name in wanted:
        if name not in available or folded.count(name.casefold()) != 1:
            raise NotImplementedError(f"column {name!r} needs DuckDB's name matching")


_NULLABLE = (pd.StringDtype, pd.BooleanDtype, pd.Float32Dtype, pd.Float64Dtype, pd.Int8Dtype, pd.Int16Dtype,
             pd.Int32Dtype, pd.Int64Dtype, pd.UInt8Dtype, pd.UInt16Dtype, pd.UInt32Dtype)


def _read_only(array):
    view = array.view()
    view.flags.writeable = False  # the memory may be the user's
    return view


def _pandas_column(series):
    dtype = series.dtype
    if isinstance(dtype, np.dtype):
        if dtype.kind in "bi" or dtype in (np.float32, np.float64, np.uint8, np.uint16, np.uint32):
            return _read_only(series.to_numpy())
        if dtype == object and pd.api.types.infer_dtype(series, skipna=True) == "string":
            return series
    elif isinstance(dtype, pd.CategoricalDtype):
        if pd.api.types.infer_dtype(dtype.categories, skipna=False) == "string":
            return series
    elif isinstance(dtype, _NULLABLE):
        return series
    raise NotImplementedError(f"DuckDB reads columns of type {dtype}")


def _arrow_types():
    import pyarrow as pa

    # nullable pandas types keep integers with missing values exact
    return {pa.bool_(): pd.BooleanDtype(), pa.float32(): None, pa.float64(): None,
            pa.int8(): pd.Int8Dtype(), pa.int16(): pd.Int16Dtype(), pa.int32(): pd.Int32Dtype(),
            pa.int64(): pd.Int64Dtype(), pa.uint8(): pd.UInt8Dtype(), pa.uint16(): pd.UInt16Dtype(),
            pa.uint32(): pd.UInt32Dtype(), pa.string(): None, pa.large_string(): None}


def _check_arrow_type(dtype):
    import pyarrow as pa

    value = dtype.value_type if pa.types.is_dictionary(dtype) else dtype
    if value not in _arrow_types() or (value is not dtype and _arrow_types()[value] is not None):
        raise NotImplementedError(f"DuckDB reads columns of type {dtype}")


def _arrow_column(column):
    import pyarrow as pa

    types = _arrow_types()
    if pa.types.is_floating(column.type) or (types.get(column.type) is not None and not column.null_count):
        return _read_only(column.to_numpy())  # a missing float becomes NaN
    return column.to_pandas(types_mapper=types.get)


# -- loaders -------------------------------------------------------------------


@register_loader(FrameSource, ArrowSource)
def _frame_to_arrow(source, _, columns):
    import pyarrow as pa

    if isinstance(source.data, pd.DataFrame):
        return ArrowSource(pa.Table.from_pandas(source.data, columns=columns, preserve_index=False))
    data = source.data
    if columns is not None:
        _check_names(data.columns, columns)
        data = data.select(columns)
    return ArrowSource(data.to_arrow())


@register_loader(ParquetSource, ArrowSource)
def _parquet_to_arrow(source, _, columns):
    import pyarrow as pa
    import pyarrow.parquet as pq

    return ArrowSource(pa.concat_tables([pq.ParquetFile(f).read(columns=columns) for f in source.files()]))


@register_loader(FrameSource, ArrayEngine)
def _frame_to_arrays(source, engine, columns):
    if not isinstance(source.data, pd.DataFrame):
        return load(_frame_to_arrow(source, None, columns), engine, columns)
    _check_names(list(source.data.columns), columns)
    return {name: _pandas_column(source.data[name]) for name in columns}


@register_loader(ArrowSource, ArrayEngine)
def _arrow_to_arrays(source, engine, columns):
    table = source.data
    _check_names(table.column_names, columns)
    for name in columns:
        _check_arrow_type(table.schema.field(name).type)
    return {name: _arrow_column(table.column(name)) for name in columns}


@register_loader(ParquetSource, ArrayEngine)
def _parquet_to_arrays(source, engine, columns):
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = [pq.ParquetFile(f) for f in source.files()]
    schema = files[0].schema_arrow
    if any(not f.schema_arrow.equals(schema) for f in files[1:]):
        raise NotImplementedError("DuckDB reads files with different columns")
    _check_names(schema.names, columns)
    for name in columns:
        _check_arrow_type(schema.field(name).type)
    # one column at a time: about half the peak memory of one read
    return {name: _arrow_column(pa.concat_tables([f.read(columns=[name]) for f in files]).column(0))
            for name in columns}


@register_loader(FrameSource, duckdb.DuckDBPyConnection)
@register_loader(ArrowSource, duckdb.DuckDBPyConnection)
def _table_to_duckdb(source, conn, columns):
    conn.register(VIEW_NAME, source.data)
    return VIEW_NAME


@register_loader(ParquetSource, duckdb.DuckDBPyConnection)
@register_loader(ScanSource, duckdb.DuckDBPyConnection)
def _scan_to_duckdb(source, conn, columns):
    return source.sql
