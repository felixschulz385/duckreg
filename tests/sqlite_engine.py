"""SQLite as an engine, for the tests only: it shows that the shared SQL runs on another database."""

import math
import sqlite3

import numpy as np
import pandas as pd

from duckreg.core import loaders
from duckreg.core.engines.duckdb_engine import SQLEngine, _quote


def _function(f):
    def call(*args):
        if any(a is None for a in args):
            return None
        try:
            return f(*args)
        except OverflowError:
            return math.inf
        except ValueError:  # outside the domain
            return None
    return call


class _CovarPop:
    def __init__(self):
        self.n, self.mx, self.my, self.c = 0, 0.0, 0.0, 0.0

    def step(self, x, y=None):
        y = x if y is None else y
        self.n += 1
        dx = x - self.mx
        self.mx += dx / self.n
        self.my += (y - self.my) / self.n
        self.c += dx * (y - self.my)

    def finalize(self):
        return self.c / self.n if self.n else None


class _Result:
    def __init__(self, cursor):
        self._names = [d[0] for d in cursor.description or ()]
        # DuckDB answers a DELETE with one row, the number of deleted rows
        self._rows = cursor.fetchall() if self._names else [(cursor.rowcount,)]

    def fetchall(self):
        return self._rows

    def fetchnumpy(self):
        columns = zip(*self._rows) if self._rows else [()] * len(self._names)
        return {name: np.array(values) for name, values in zip(self._names, columns)}


class SQLiteConnection:
    """The few methods of a DuckDB connection that ``SQLEngine`` uses."""

    def __init__(self):
        self.inner = sqlite3.connect(":memory:", isolation_level=None)
        for name, n, f in (("ln", 1, math.log), ("exp", 1, math.exp), ("sqrt", 1, math.sqrt), ("pow", 2, math.pow),
                           ("greatest", 2, max), ("isfinite", 1, math.isfinite)):
            self.inner.create_function(name, n, _function(f), deterministic=True)
        self.inner.create_aggregate("var_pop", 1, _CovarPop)
        self.inner.create_aggregate("covar_pop", 2, _CovarPop)

    def execute(self, query):
        return _Result(self.inner.execute(query))

    def write(self, name, columns):
        """Create a table from a dict of lists. SQLite has no booleans and no dates: 0/1 and ISO text."""
        def plain(value):
            if value is None or isinstance(value, (int, float, str)):
                return int(value) if isinstance(value, bool) else value
            return str(value)

        self.inner.execute(f"CREATE TEMP TABLE {name} ({', '.join(map(_quote, columns))})")
        self.inner.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns))})",
                               zip(*([plain(v) for v in values] for values in columns.values())))

    def register(self, name, data):
        self.write(name, {c: data[c].tolist() for c in data})

    def unregister(self, name):
        self.inner.execute(f"DROP TABLE {name}")

    def close(self):
        self.inner.close()


class SQLiteEngine(SQLEngine):
    def _cell(self, parts):
        return " || ',' || ".join(f"quote({p})" for p in parts)

    def _types(self, query):
        # values have types in SQLite, columns do not
        names = [d[0] for d in self.conn.inner.execute(f"SELECT * FROM ({query}) LIMIT 0").description]
        found = self._rows(f"SELECT {', '.join(f'group_concat(DISTINCT typeof({_quote(n)}))' for n in names)} "
                           f"FROM ({query})")[0]
        return {name: "VARCHAR" if "text" in (types or "") else "BIGINT" if types == "integer" else "DOUBLE"
                for name, types in zip(names, found)}


@loaders.register_loader(loaders.ArrowSource, SQLiteEngine)
def _arrow_to_sqlite(source, engine, columns):
    name = engine._name()
    engine.conn.write(name, source.data.to_pydict())
    return name
