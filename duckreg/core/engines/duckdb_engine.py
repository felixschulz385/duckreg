"""DuckDB engine. A frame is a TEMP table with positional columns:
``k{i}`` identity, ``v{i}`` value and, if compressed, ``n`` and ``w{i}_{j}``.
"""

import re
import uuid
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ..spec import columns
from .contract import INTERCEPT, Frame, Gram, LevelTable, Meat, check_scores, check_tables

_NUMERIC = re.compile(r"BOOLEAN|U?(TINY|SMALL|BIG|HUGE)?INT(EGER)?|FLOAT|DOUBLE|DECIMAL\(.*\)")
_NAN = "CAST('nan' AS DOUBLE)"
_DOMAIN = {"log": "CASE WHEN {a} > 0 THEN ln({a}) END", "log1p": "CASE WHEN {a} > -1 THEN ln(1 + {a}) END",
           "sqrt": "CASE WHEN {a} >= 0 THEN sqrt({a}) END", "exp": "exp({a})", "neg": "(-{a})"}


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _literal(value):
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, int):
        return str(value)
    return f"CAST('{float(value)!r}' AS DOUBLE)"  # a plain 1.5 would be a DECIMAL


def _sql(expr):
    op, *args = expr
    if op == "col":
        return _quote(args[0])
    if op in ("num", "str"):
        return _literal(args[0])
    if op == "sql":
        return f"({args[0]})"
    parts = [_sql(a) for a in args]
    if op == "cell":
        any_null = " OR ".join(f"{p} IS NULL" for p in parts)
        fields = ", ".join(f"f{i} := {p}" for i, p in enumerate(parts))
        return f"CASE WHEN {any_null} THEN NULL ELSE struct_pack({fields}) END"
    if op == "not":
        return f"(NOT {parts[0]})"
    if op in ("==", "!=", "<", "<=", ">", ">=", "and", "or"):
        symbol = {"==": "=", "!=": "<>"}.get(op, op)
        return f"({parts[0]} {symbol} {parts[1]})"
    a, *rest = [f"CAST({p} AS DOUBLE)" for p in parts]
    if op in _DOMAIN:
        out = _DOMAIN[op].format(a=a)
    elif op == "^":
        out = f"pow({a}, {rest[0]})"
    elif op == "/":
        out = f"CASE WHEN {rest[0]} <> 0 THEN {a} / {rest[0]} END"
    else:
        out = f"({a} {op} {rest[0]})"
    return f"NULLIF({out}, {_NAN})"  # NaN is a value in DuckDB, missing in the contract


class _DuckFrame(Frame):
    def __init__(self, table, cols, n_obs, numeric, position, off=None, keys=None):
        super().__init__(cols, n_obs, numeric, keys)
        self.table, self.position, self.off = table, position, off or {}

    def k(self, name):
        return f"k{self.position[name]}"

    def v(self, name):
        return f"v{self.position[name]}"

    def centred(self, name, center=0.0):
        if name == INTERCEPT:
            return f"(1 - {_literal(center)})"
        return f"({self.v(name)} - {_literal(float(center - self.off.get(name, 0.0)))})"

    def weight(self):
        return "1" if self.keys is None else "n"

    def within(self, a, b):
        """SQL for the within-pattern sum of the two columns' deviations, or None."""
        if self.keys is None or a in self.keys or b in self.keys:
            return None
        i, j = sorted((self.position[a], self.position[b]))
        return f"w{i}_{j}"


class DuckDBEngine:
    capabilities = frozenset({"compress", "sql"})

    def __init__(self, conn):
        self.conn = conn  # not owned

    @staticmethod
    def _name():
        return f"_duckreg_{uuid.uuid4().hex}"

    def _rows(self, query):
        return self.conn.execute(query).fetchall()

    def _create(self, query):
        table = self._name()
        self.conn.execute(f"CREATE TEMP TABLE {table} AS {query}")
        return table

    @contextmanager
    def _registered(self, data):
        name = self._name()
        self.conn.register(name, data)
        try:
            yield name
        finally:
            self.conn.unregister(name)

    def prepare(self, relation, terms, sample, effects=()):
        by_name = {}
        for term in terms:
            if term.name == INTERCEPT or by_name.setdefault(term.name, term.expr) != term.expr:
                raise ValueError(f"term name {term.name!r} is reserved or used for two expressions")
        source = _quote(relation)
        floats = [row[0] for row in self._rows(f"DESCRIBE SELECT * FROM {source}")
                  if row[1] in ("FLOAT", "DOUBLE")]
        if floats:  # also for sql text, which reads the source columns directly
            clean = ", ".join(f"NULLIF({_quote(c)}, {_NAN}) AS {_quote(c)}" for c in floats)
            source = f"(SELECT * REPLACE ({clean}) FROM {source})"
        where = [f"{_quote(c)} IS NOT NULL" for c in dict.fromkeys(
            c for expr in by_name.values() for c in columns(expr))]
        if sample.where is not None:
            where.append(_sql(sample.where))
        where = f" WHERE {' AND '.join(where)}" if where else ""
        selected = ", ".join(f"{_sql(e)} AS k{i}" for i, e in enumerate(by_name.values()))
        evaluated = f"SELECT {selected} FROM {source}{where}"
        types = [row[1] for row in self._rows(f"DESCRIBE {evaluated}")]
        position = {name: i for i, name in enumerate(by_name)}
        numeric = {name for name, i in position.items() if _NUMERIC.fullmatch(types[i])}
        keep = [f"k{i} IS NOT NULL" for i in position.values()]
        keep += [f"isfinite(CAST(k{position[name]} AS DOUBLE))" for name in numeric]
        values = "".join(f", CAST(k{position[c]} AS DOUBLE) AS v{position[c]}" for c in by_name if c in numeric)
        table = self._create(f"SELECT *{values} FROM ({evaluated}) WHERE {' AND '.join(keep)}")
        try:
            frame = _DuckFrame(table, by_name, 0, numeric, position)
            if effects and sample.singletons != "keep":
                frame.need(effects)
                removed = 1
                while removed:
                    removed = 0
                    for effect in effects:
                        k = frame.k(effect)
                        removed += self._rows(f"DELETE FROM {table} WHERE {k} IN "
                                              f"(SELECT {k} FROM {table} GROUP BY {k} HAVING COUNT(*) < 2)")[0][0]
                    if sample.singletons == "one_pass":
                        break
            frame.n_obs = self._rows(f"SELECT COUNT(*) FROM {table}")[0][0]
            return frame
        except Exception:
            self.conn.execute(f"DROP TABLE IF EXISTS {table}")
            raise

    def compress(self, frame, keys, cols):
        if frame.keys is not None:
            raise ValueError("the frame is already compressed")
        keys = tuple(dict.fromkeys(keys))
        cols = sorted((c for c in dict.fromkeys(cols) if c not in keys), key=frame.position.get)
        frame.need(keys)
        frame.need(cols, numeric=True)
        groups = [frame.k(k) for k in keys] + [frame.v(k) for k in keys if k in frame.numeric]
        by = ", ".join(groups)
        over = f"PARTITION BY {by}" if by else ""
        off = {}
        if cols:
            means = self._rows(f"SELECT {', '.join(f'AVG({frame.v(c)})' for c in cols)} FROM {frame.table}")[0]
            off = {c: m or 0.0 for c, m in zip(cols, means)}
        # offset first: group means of small numbers keep their precision
        z = [f"{frame.v(c)} - {_literal(off[c])} AS {frame.v(c)}" for c in cols]
        inner = f"SELECT {', '.join([*groups, *z]) or '1 AS _'} FROM {frame.table}"
        group_means = [f"AVG({frame.v(c)}) OVER ({over}) AS m{frame.position[c]}" for c in cols]
        middle = f"SELECT *{''.join(', ' + m for m in group_means)} FROM ({inner})"
        select = [*groups, "COUNT(*) AS n", *(f"AVG({frame.v(c)}) AS {frame.v(c)}" for c in cols)]
        for a, ca in enumerate(cols):
            for cb in cols[a:]:
                i, j = frame.position[ca], frame.position[cb]
                select.append(f"SUM((v{i} - m{i}) * (v{j} - m{j})) AS w{i}_{j}")
        group = f"GROUP BY {by}" if by else ""
        table = self._create(f"SELECT {', '.join(select)} FROM ({middle}) {group} HAVING COUNT(*) > 0")
        total = {c: off[c] + frame.off.get(c, 0.0) for c in cols}
        return _DuckFrame(table, (*keys, *cols), frame.n_obs, {*cols, *keys} & frame.numeric,
                          frame.position, total, keys)

    def gram(self, frame, cols):
        frame.need(cols, numeric=True)
        n, k = frame.n_obs, len(cols)
        if not n or not k:
            return Gram(n, np.full(k, np.nan), np.zeros((k, k)))
        w, v = frame.weight(), [frame.v(c) for c in cols]
        mean = np.array(self._rows(
            f"SELECT {', '.join(f'SUM({w} * {x})' for x in v)} FROM {frame.table}")[0]) / n
        d = [f"({x} - {_literal(float(m))})" for x, m in zip(v, mean)]
        pairs = [(i, j) for i in range(k) for j in range(i, k)]
        select = [f"SUM({w} * {x})" for x in d]
        for i, j in pairs:
            within = frame.within(cols[i], cols[j])
            select.append(f"SUM({w} * {d[i]} * {d[j]}{'' if within is None else ' + ' + within})")
        row = np.array(self._rows(f"SELECT {', '.join(select)} FROM {frame.table}")[0], dtype=float)
        rest, cross = row[:k], np.empty((k, k))  # rest corrects the rounding of the mean
        for (i, j), value in zip(pairs, row[k:]):
            cross[i, j] = cross[j, i] = value - rest[i] * rest[j] / n
        means = mean + rest / n + np.array([frame.off.get(c, 0.0) for c in cols])
        return Gram(n, means, cross)

    def group_sum(self, frame, keys, cols):
        frame.need(keys, key=True)
        frame.need(cols, numeric=True)
        w = frame.weight()
        # the rank of a key among its distinct values is the same on every frame of one prepare
        select = [f"dense_rank() OVER (ORDER BY {frame.k(k)}) - 1 AS l{i}" for i, k in enumerate(keys)]
        select.append(f"CAST(COALESCE(SUM({w}), 0) AS BIGINT) AS n")
        for j, c in enumerate(cols):
            off = _literal(float(frame.off.get(c, 0.0)))
            select.append(f"COALESCE(SUM({w} * {frame.v(c)}), 0) + COALESCE(SUM({w}), 0) * {off} AS s{j}")
        group = f" GROUP BY {', '.join(frame.k(k) for k in keys)}" if keys else ""
        out = self.conn.execute(f"SELECT {', '.join(select)} FROM {frame.table}{group}").fetchnumpy()
        n = np.asarray(out["n"], dtype=np.int64)
        values = np.zeros((len(n), len(cols)))
        for j in range(len(cols)):
            values[:, j] = out[f"s{j}"]
        levels = tuple(np.asarray(out[f"l{i}"], dtype=np.int64) for i in range(len(keys)))
        return LevelTable(tuple(keys), levels, n, values)

    def subtract(self, frame, cols, tables):
        check_tables(frame, cols, tables)
        joins, terms, names = [], {c: "" for c in cols}, []
        try:
            for t, table in enumerate(tables):
                if not table.keys:
                    if not len(table.values) and frame.n_obs:
                        raise ValueError("the table has no row to subtract")
                    for j, c in enumerate(cols):
                        terms[c] += f" - {_literal(float(table.values[0, j]))}" if len(table.values) else ""
                    continue
                data = pd.DataFrame({**{f"l{i}": lv for i, lv in enumerate(table.levels)},
                                     **{f"s{j}": table.values[:, j] for j in range(len(cols))}})
                name = self._name()
                self.conn.register(name, data)
                names.append(name)
                match, own = [], []
                for i, key in enumerate(table.keys):
                    k, m = frame.k(key), f"m{t}_{i}"
                    own.append(f"LEFT JOIN (SELECT {k} AS x, dense_rank() OVER (ORDER BY {k}) - 1 AS c "
                               f"FROM (SELECT DISTINCT {k} FROM {frame.table})) {m} ON f.{k} = {m}.x")
                    match.append(f"g{t}.l{i} = {m}.c")
                own.append(f"LEFT JOIN {name} g{t} ON {' AND '.join(match)}")
                if self._rows(f"SELECT COUNT(*) FROM {frame.table} f {' '.join(own)} WHERE g{t}.l0 IS NULL")[0][0]:
                    raise ValueError(f"a level of {table.keys} is missing from the table")
                joins += own
                for j, c in enumerate(cols):
                    terms[c] += f" - g{t}.s{j}"
            changed = ", ".join(f"f.{frame.v(c)}{terms[c]} AS {frame.v(c)}" for c in cols)
            replace = f" REPLACE ({changed})" if cols else ""
            # the outer SELECT keeps only the frame's own columns
            table = self._create(f"SELECT f.*{replace} FROM {frame.table} f {' '.join(joins)}")
        finally:
            for name in names:
                self.conn.unregister(name)
        return _DuckFrame(table, frame.cols, frame.n_obs, frame.numeric, frame.position)

    def meat(self, frame, left, right=None, by=()):
        right = left if right is None else right
        check_scores(frame, (left, right), by)

        def side(scores):
            s = [frame.centred(c, scores.centers.get(c, 0.0)) for c in scores.cols]
            e = " + ".join(f"{_literal(float(b))} * {frame.centred(c, scores.centers.get(c, 0.0))}"
                           for c, b in scores.resid.items()) or "0"
            f = "1"
            if scores.leverage is not None:
                h = " + ".join(f"{_literal(float(scores.leverage[i, j]))} * {a} * {b}"
                               for i, a in enumerate(s) for j, b in enumerate(s))
                f = f"pow(greatest(1 - ({h}), {_literal(1e-10)}), {_literal(-float(scores.power))})"
            return s, f"({e})", f

        (s1, e1, f1), (s2, e2, f2) = side(left), side(right)
        w = frame.weight()
        a = [f"a{i}" for i in range(len(s1))]
        b = [f"b{j}" for j in range(len(s2))]
        if not by:
            within = [f"{_literal(float(x * y))} * {frame.within(c, d)}"
                      for c, x in left.resid.items() if c != INTERCEPT
                      for d, y in right.resid.items() if d != INTERCEPT and frame.within(c, d)]
            q = f"({' + '.join([f'{w} * {e1} * {e2}', *within])}) * {f1} * {f2} AS q"
            inner = [f"{s} AS {n}" for s, n in zip([*s1, *s2], [*a, *b])] + [q]
            outer = [f"SUM({i} * {j} * q)" for i in a for j in b]
            query = f"SELECT {', '.join(outer)} FROM (SELECT {', '.join(inner)} FROM {frame.table})"
            row, groups = self._rows(query)[0], frame.n_obs
        else:
            inner = [f"SUM({s} * {w} * {e1} * {f1}) AS {n}" for s, n in zip(s1, a)]
            inner += [f"SUM({s} * {w} * {e2} * {f2}) AS {n}" for s, n in zip(s2, b)]
            outer = [f"SUM({i} * {j})" for i in a for j in b] + ["COUNT(*)"]
            query = (f"SELECT {', '.join(outer)} FROM (SELECT {', '.join(inner)} FROM {frame.table} "
                     f"GROUP BY {', '.join(frame.k(k) for k in by)})")
            *row, groups = self._rows(query)[0]
        matrix = np.array([0.0 if x is None else x for x in row]).reshape(len(a), len(b))
        return Meat(matrix, int(groups))

    def drop(self, frame):
        self.conn.execute(f"DROP TABLE IF EXISTS {frame.table}")
