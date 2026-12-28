"""SQL engines: the portable part, and DuckDB on top of it. A frame is a TEMP VIEW or
TEMP TABLE with positional columns:
``k{i}`` identity, ``v{i}`` value and, if compressed, ``n`` and ``w{i}_{j}``.
"""

import re
import uuid
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ..spec import Term, columns
from ..transformers.iterative_demean import IterativeDemeanTransformer
from .contract import INTERCEPT, Absorbed, Frame, Gram, LevelTable, Meat, check_scores, check_tables

_NUMERIC = re.compile(r"BOOLEAN|U?(TINY|SMALL|BIG|HUGE)?INT(EGER)?|FLOAT|DOUBLE|DECIMAL\(.*\)")
_NAN = "CAST('nan' AS DOUBLE)"
_DOMAIN = {"log": "CASE WHEN {a} > 0 THEN ln({a}) END", "log1p": "CASE WHEN {a} > -1 THEN ln(1 + {a}) END",
           "sqrt": "CASE WHEN {a} >= 0 THEN sqrt({a}) END", "exp": "exp({a})", "neg": "(-{a})"}


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _source_relation_sql(relation: str) -> str:
    stripped = relation.strip()
    if "(" in stripped or stripped.startswith('"'):
        return relation
    if any(char.isspace() for char in stripped):
        return _quote(stripped)
    return relation


def _literal(value):
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, int):
        return str(value)
    return f"CAST('{float(value)!r}' AS DOUBLE)"  # a plain 1.5 would be a DECIMAL


def _has_sql(expr) -> bool:
    if expr[0] == "sql":
        return True
    if expr[0] in ("col", "num", "str"):
        return False
    return any(_has_sql(a) for a in expr[1:])


def _has_expr(expr) -> bool:
    if expr[0] in ("col", "num", "str"):
        return False
    if expr[0] == "cell":
        return any(_has_expr(a) for a in expr[1:])
    return True


def _struct(parts):
    fields = ", ".join(f"f{i} := {p}" for i, p in enumerate(parts))
    return f"struct_pack({fields})"


def _sql(expr, cell=_struct, nan=_NAN):
    """SQL text of an expression; ``cell`` and ``nan`` are the parts that differ by database."""
    op, *args = expr
    if op == "col":
        return _quote(args[0])
    if op in ("num", "str"):
        return _literal(args[0])
    if op == "sql":
        return f"({args[0]})"
    parts = [_sql(a, cell, nan) for a in args]
    if op == "cell":
        any_null = " OR ".join(f"{p} IS NULL" for p in parts)
        return f"CASE WHEN {any_null} THEN NULL ELSE {cell(parts)} END"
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
    return f"NULLIF({out}, {nan})" if nan else out  # NaN is a value in DuckDB, missing in the contract


class _SQLFrame(Frame):
    def __init__(self, conn, table, cols, n_obs, numeric, position, k_col, v_col,
                 off=None, keys=None, group_keys=(), dropped=None,
                 is_view=False, cells=None, moved=frozenset(), n_patterns=None):
        super().__init__(cols, n_obs, numeric, keys, group_keys, dropped)
        self._conn = conn
        self.table = table
        self.position = dict(position)
        self.k_col = dict(k_col)
        self.v_col = dict(v_col)
        self.off = off or {}
        self.is_view = is_view
        self.cells = dict(cells or {})
        self.moved = frozenset(moved)
        self._n_patterns = n_patterns

    @property
    def n_obs(self):
        if self._n_obs is None:
            q = (f"SELECT COALESCE(SUM(n), 0) FROM {self.table}"
                 if self.keys is not None else f"SELECT COUNT(*) FROM {self.table}")
            self._n_obs = int(self._conn.execute(q).fetchall()[0][0])
        return self._n_obs

    @property
    def n_patterns(self):
        if self.keys is None:
            return self.n_obs
        if self._n_patterns is None:
            self._n_patterns = int(self._conn.execute(f"SELECT COUNT(*) FROM {self.table}").fetchall()[0][0])
        return self._n_patterns

    def k(self, name):
        return self.k_col[name]

    def v(self, name):
        if name in self.v_col:
            return self.v_col[name]
        return f"CAST({self.k_col[name]} AS DOUBLE)"

    def centred(self, name, center=0.0):
        if name == INTERCEPT:
            return "1" if center == 0.0 else f"(1 - {_literal(center)})"
        shift = float(center - self.off.get(name, 0.0))
        if shift == 0.0:
            return self.v(name)
        return f"({self.v(name)} - {_literal(shift)})"

    def weight(self):
        return "1" if self.keys is None else "n"

    def within(self, a, b):
        """SQL for the within-pattern sum of the two columns' deviations, or None."""
        if self.keys is None or a in self.keys or b in self.keys:
            return None
        i, j = sorted((self.position[a], self.position[b]))
        return f"w{i}_{j}"


class SQLEngine:
    """The contract in portable SQL. ``conn`` offers ``execute``, ``register`` and ``unregister``
    like a DuckDB connection. The database needs window functions, ``var_pop``, ``covar_pop``,
    ``greatest``, ``isfinite``, ``ln``, ``exp``, ``sqrt`` and ``pow``.
    """

    capabilities = frozenset({"compress", "sql"})
    nan = None  # SQL text for NaN, if the database has it as a value
    grouping_sets = False

    def _cell(self, parts):
        """One key from several non-missing ones."""
        raise NotImplementedError

    def _types(self, query):
        """Column name to DuckDB type name."""
        raise NotImplementedError

    def _nan_to_null(self, source, cols):
        """``source`` with NaN in ``cols`` made NULL; called only if ``nan`` is set."""
        raise NotImplementedError

    def _expr(self, expr):
        return _sql(expr, self._cell, self.nan)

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

    def prepare(self, relation, terms, sample, effects=(), keys=()):
        by_name = {}
        for term in terms:
            if term.name == INTERCEPT or by_name.setdefault(term.name, term.expr) != term.expr:
                raise ValueError(f"term name {term.name!r} is reserved or used for two expressions")
        effects = tuple(dict.fromkeys(effects))
        keys = tuple(dict.fromkeys(keys))
        group_keys = frozenset(effects) | frozenset(keys)
        for name in group_keys:
            if name not in by_name:
                raise ValueError(f"no column {name!r} in terms")

        source = _source_relation_sql(relation)
        source_types = self._types(f"SELECT * FROM {source}")
        floats = {col for col, dtype in source_types.items() if dtype in ("FLOAT", "DOUBLE")}
        term_cols = list(dict.fromkeys(c for expr in by_name.values() for c in columns(expr)))
        where_cols = set(columns(sample.where)) if sample.where is not None else set()
        has_sql = (sample.where is not None and _has_sql(sample.where)) or any(
            _has_sql(e) for e in by_name.values()
        )
        nullif_floats = floats if has_sql else (floats & (where_cols - set(term_cols)))
        if nullif_floats and self.nan:  # NaN stays missing even in Parquet scans
            source = self._nan_to_null(source, nullif_floats)

        where_parts = [
            f"isfinite({_quote(c)})" if c in floats else f"{_quote(c)} IS NOT NULL"
            for c in term_cols
        ]
        if sample.where is not None:
            where_parts.append(self._expr(sample.where))
        base_where = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        position = {name: i for i, name in enumerate(by_name)}

        if by_name and all(e[0] == "col" and e[1] in source_types for e in by_name.values()):
            # Fast flat path for plain column selections: avoids nested subqueries and duplicate checks.
            numeric = {name for name, e in by_name.items() if _NUMERIC.fullmatch(source_types[e[1]])}
            k_col, v_col, proj_parts = {}, {}, []
            for name, i in position.items():
                cname = by_name[name][1]
                qcol = _quote(cname)
                if name in numeric and name not in group_keys:
                    v_col[name] = f"v{i}"
                    proj_parts.append(f"{qcol} AS v{i}" if source_types[cname] == "DOUBLE"
                                      else f"CAST({qcol} AS DOUBLE) AS v{i}")
                else:
                    k_col[name] = f"k{i}"
                    proj_parts.append(f"{qcol} AS k{i}")
            nonfinite = 0
            query = f"SELECT {', '.join(proj_parts)} FROM {source}{base_where}"
        else:
            selected = ", ".join(f"{self._expr(e)} AS c{i}" for i, e in enumerate(by_name.values()))
            evaluated = (f"SELECT {selected} FROM {source}{base_where}" if selected
                         else f"SELECT 1 AS _empty FROM {source}{base_where}")
            types = list(self._types(evaluated).values()) if selected else []
            numeric = {name for name, i in position.items() if _NUMERIC.fullmatch(types[i])}

            k_col, v_col, proj_parts, keep_parts = {}, {}, [], []
            for name, i in position.items():
                if name in numeric and name not in group_keys:
                    v_col[name] = f"v{i}"
                    proj_parts.append(f"CAST(c{i} AS DOUBLE) AS v{i}")
                else:
                    k_col[name] = f"k{i}"
                    proj_parts.append(f"c{i} AS k{i}")
                if name in numeric:
                    keep_parts.append(f"(c{i} IS NOT NULL AND isfinite(CAST(c{i} AS DOUBLE)))")
                else:
                    keep_parts.append(f"c{i} IS NOT NULL")

            expr_terms = [
                name for name in by_name
                if (name in numeric or by_name[name][0] == "cell") and _has_expr(by_name[name])
            ]
            nonfinite = 0
            if expr_terms:
                nf_cond = " AND ".join(
                    f"(c{position[n]} IS NOT NULL AND isfinite(CAST(c{position[n]} AS DOUBLE)))"
                    if n in numeric
                    else f"c{position[n]} IS NOT NULL"
                    for n in expr_terms
                )
                nonfinite = int(self._rows(f"SELECT COUNT(*) FROM ({evaluated}) _e WHERE NOT ({nf_cond})")[0][0])

            proj = ", ".join(proj_parts) if proj_parts else "1 AS _empty"
            keep_sql = f" WHERE {' AND '.join(keep_parts)}" if keep_parts else ""
            query = f"SELECT {proj} FROM ({evaluated}) _e{keep_sql}"
        cells = {name: expr for name, expr in by_name.items() if expr[0] == "cell"}

        obj_name = self._name()
        has_singletons = bool(effects and sample.singletons != "keep")
        singletons_dropped = 0
        try:
            if not has_singletons:
                self.conn.execute(f"CREATE TEMP VIEW {obj_name} AS {query}")
                return _SQLFrame(
                    self.conn, obj_name, by_name, None, numeric, position, k_col, v_col,
                    group_keys=group_keys, dropped={"nonfinite": nonfinite, "singletons": 0},
                    is_view=True, cells=cells,
                )
            self.conn.execute(f"CREATE TEMP TABLE {obj_name} AS {query}")
            cond = " OR ".join(
                f"{k_col[e]} IN (SELECT {k_col[e]} FROM {obj_name} GROUP BY {k_col[e]} HAVING COUNT(*) < 2)"
                for e in effects
            )
            while True:
                removed = int(self._rows(f"DELETE FROM {obj_name} WHERE {cond}")[0][0])
                singletons_dropped += removed
                if sample.singletons == "one_pass" or removed == 0:
                    break
            return _SQLFrame(
                self.conn, obj_name, by_name, None, numeric, position, k_col, v_col,
                group_keys=group_keys, dropped={"nonfinite": nonfinite, "singletons": singletons_dropped},
                is_view=False, cells=cells,
            )
        except Exception:
            self.conn.execute(f"DROP {'TABLE' if has_singletons else 'VIEW'} IF EXISTS {obj_name}")
            raise

    def compress(self, frame, keys, cols, by=(), digits=None):
        if frame.keys is not None:
            raise ValueError("the frame is already compressed")
        keys = tuple(dict.fromkeys(keys))
        by = tuple(dict.fromkeys(by))
        cols = sorted((c for c in dict.fromkeys(cols) if c not in keys), key=frame.position.get)
        frame.need(keys, numeric=True)
        frame.need(by, group=True)
        frame.need(cols, numeric=True)
        if digits is not None and (isinstance(digits, bool) or not isinstance(digits, int)):
            raise ValueError(f"digits must be an int or None, got {digits!r}")

        off = {}
        if cols:
            means = self._rows(
                f"SELECT {', '.join(f'AVG(_s{i})' for i in range(len(cols)))} FROM ("
                f"SELECT {', '.join(f'{frame.v(c)} AS _s{i}' for i, c in enumerate(cols))} "
                f"FROM {frame.table} LIMIT 2048)"
            )[0]
            off = {c: float(m) if m is not None else 0.0 for c, m in zip(cols, means)}

        k_col, v_col, group_exprs, select = {}, {}, [], []
        for b in by:
            pos = frame.position[b]
            k_col[b] = f"k{pos}"
            group_exprs.append(frame.k(b))
            select.append(f"{frame.k(b)} AS k{pos}")
        for k in keys:
            pos = frame.position[k]
            v_col[k] = f"v{pos}"
            k_expr = f"(ROUND({frame.v(k)}, {digits}) + 0.0)" if digits is not None else frame.v(k)
            group_exprs.append(k_expr)
            select.append(f"{k_expr} AS v{pos}")
        select.append("COUNT(*) AS n")
        for c in cols:
            pos = frame.position[c]
            v_col[c] = f"v{pos}"
            z = f"({frame.v(c)} - {_literal(off[c])})"
            select.append(f"AVG({z}) AS v{pos}")
        for a, ca in enumerate(cols):
            za = f"({frame.v(ca)} - {_literal(off[ca])})"
            for cb in cols[a:]:
                i, j = frame.position[ca], frame.position[cb]
                zb = f"({frame.v(cb)} - {_literal(off[cb])})"
                cov = f"VAR_POP({za})" if i == j else f"COVAR_POP({za}, {zb})"
                select.append(f"COUNT(*) * {cov} AS w{i}_{j}")

        group = f"GROUP BY {', '.join(group_exprs)}" if group_exprs else ""
        table = self._create(f"SELECT {', '.join(select)} FROM {frame.table} {group} HAVING COUNT(*) > 0")
        n_patterns = None
        try:
            if frame._n_obs is None:
                row = self._rows(f"SELECT COUNT(*), COALESCE(SUM(n), 0) FROM {table}")[0]
                n_patterns = int(row[0])
                frame._n_obs = int(row[1])
        except Exception:
            self.conn.execute(f"DROP TABLE IF EXISTS {table}")
            raise
        out_cols = tuple(dict.fromkeys((*keys, *by, *cols)))
        total = {c: off[c] + frame.off.get(c, 0.0) for c in cols}
        return _SQLFrame(
            self.conn, table, out_cols, frame.n_obs, frozenset((*keys, *cols)) & frame.numeric,
            frame.position, k_col, v_col, off=total, keys=keys, group_keys=frozenset(by),
            dropped=frame.dropped, is_view=False, n_patterns=n_patterns,
        )

    def gram(self, frame, cols):
        frame.need(cols, numeric=True)
        k = len(cols)
        if not k:
            n = frame.n_obs
            return Gram(n, np.empty(0), np.empty((0, 0)))

        w = frame.weight()
        v = [frame.v(c) for c in cols]
        n_expr = "COUNT(*)" if frame.keys is None else "COALESCE(SUM(n), 0)"
        pairs = [(i, j) for i in range(k) for j in range(i, k)]
        within_cols = [i for i in range(k) if frame.within(cols[i], cols[i]) is not None]

        select = [n_expr]
        select += [f"SUM({w} * {x})" for x in v]
        select += [f"MIN({x})" for x in v]
        select += [f"MAX({x})" for x in v]
        for i, j in pairs:
            within = frame.within(cols[i], cols[j])
            select.append(f"SUM({w} * {v[i]} * {v[j]}{'' if within is None else ' + ' + within})")
        for i in within_cols:
            select.append(f"SUM({frame.within(cols[i], cols[i])})")

        row = self._rows(f"SELECT {', '.join(select)} FROM {frame.table}")[0]
        n = int(row[0] or 0)
        frame._n_obs = n
        if not n:
            return Gram(0, np.full(k, np.nan), np.zeros((k, k)))

        sums = np.array(row[1:1 + k], dtype=float)
        mins = np.array(row[1 + k:1 + 2 * k], dtype=float)
        maxs = np.array(row[1 + 2 * k:1 + 3 * k], dtype=float)
        raw_vals = row[1 + 3 * k:1 + 3 * k + len(pairs)]
        within_diags = dict(zip(within_cols, row[1 + 3 * k + len(pairs):]))

        raw_cross = np.empty((k, k), dtype=float)
        for (i, j), val in zip(pairs, raw_vals):
            raw_cross[i, j] = raw_cross[j, i] = float(val)

        mean = sums / n
        is_const = [(mins[i] == maxs[i]) and (within_diags.get(i, 0.0) == 0.0) for i in range(k)]
        diag_raw = np.diag(raw_cross)
        need_centered = any(
            not is_const[i] and diag_raw[i] > 0.0 and n * (mean[i] ** 2) > 0.99 * diag_raw[i]
            for i in range(k)
        )

        if not need_centered:
            cross = raw_cross - n * np.outer(mean, mean)
            means = mean + np.array([frame.off.get(c, 0.0) for c in cols])
        else:
            d = [f"({x} - {_literal(float(m))})" for x, m in zip(v, mean)]
            sel2 = [f"SUM({w} * {x})" for x in d]
            for i, j in pairs:
                within = frame.within(cols[i], cols[j])
                sel2.append(f"SUM({w} * {d[i]} * {d[j]}{'' if within is None else ' + ' + within})")
            row2 = np.array(self._rows(f"SELECT {', '.join(sel2)} FROM {frame.table}")[0], dtype=float)
            rest = row2[:k]
            cross = np.empty((k, k), dtype=float)
            for (i, j), val in zip(pairs, row2[k:]):
                cross[i, j] = cross[j, i] = val - rest[i] * rest[j] / n
            means = mean + rest / n + np.array([frame.off.get(c, 0.0) for c in cols])

        for i in range(k):
            if is_const[i]:
                cross[i, :] = 0.0
                cross[:, i] = 0.0
        return Gram(n, means, cross)

    def count_groups(self, frame, keys) -> int:
        frame.need(keys, group=True)
        if not keys:
            return 1 if frame.n_obs else 0
        cols = ", ".join(frame.k(k) for k in keys)
        return int(self._rows(f"SELECT COUNT(*) FROM (SELECT 1 FROM {frame.table} GROUP BY {cols}) _g")[0][0])

    def group_sum(self, frame, keys, cols):
        frame.need(keys, group=True)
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

            new_v_col = dict(frame.v_col)
            changed = {}
            for c in cols:
                v_name = f"v{frame.position[c]}"
                base_expr = f"f.{frame.v_col[c]}" if c in frame.v_col else f"CAST(f.{frame.k(c)} AS DOUBLE)"
                expr = f"{base_expr}{terms[c]}"
                if c not in frame.v_col:
                    # numeric key modified for the first time: add v{i}, keeping k{i} intact
                    new_v_col[c] = v_name
                changed[new_v_col[c]] = expr
            select = [f"{changed.get(name, f'f.{name}')} AS {name}"
                      for name in dict.fromkeys((*frame.k_col.values(), *new_v_col.values()))]
            table = self._create(f"SELECT {', '.join(select)} FROM {frame.table} f {' '.join(joins)}")
        finally:
            for name in names:
                self.conn.unregister(name)
        return _SQLFrame(
            self.conn, table, frame.cols, frame._n_obs, frame.numeric, frame.position,
            frame.k_col, new_v_col, group_keys=frame.group_keys, dropped=frame.dropped, is_view=False,
            cells=frame.cells, moved=frame.moved | (set(cols) & frame.group_keys),
        )

    def meat(self, frame, left, right=None, by=((),)):
        same_side = right is None
        right = left if right is None else right
        by = check_scores(frame, (left, right), by)
        if not by:
            return ()

        def side(scores):
            s = [frame.centred(c, scores.centers.get(c, 0.0)) for c in scores.cols]
            e = " + ".join(f"{_literal(float(b))} * {frame.centred(c, scores.centers.get(c, 0.0))}"
                           for c, b in scores.resid.items()) or "0"
            f = "1"
            if scores.leverage is not None:
                # nested sums: one flat sum of k^2 terms exceeds DuckDB's expression depth limit
                h = " + ".join(
                    f"{a} * (" + " + ".join(f"{_literal(float(scores.leverage[i, j]))} * {b}"
                                            for j, b in enumerate(s)) + ")"
                    for i, a in enumerate(s))
                f = f"pow(greatest(1 - ({h}), {_literal(1e-10)}), {_literal(-float(scores.power))})"
            return s, f"({e})", f

        (s1, e1, f1), (s2, e2, f2) = side(left), side(right)
        w = frame.weight()
        a = [f"a{i}" for i in range(len(s1))]
        b = a if same_side else [f"b{j}" for j in range(len(s2))]

        def prod(*parts):
            non_one = [p for p in parts if p != "1"]
            return " * ".join(non_one) if non_one else "1"

        def ungrouped():
            within = [f"{_literal(float(x * y))} * {frame.within(c, d)}"
                      for c, x in left.resid.items() if c != INTERCEPT
                      for d, y in right.resid.items() if d != INTERCEPT and frame.within(c, d)]
            if f1 != "1" or f2 != "1" or within:
                inner = [f"{s} AS {n}" for s, n in zip(s1, a)]
                if not same_side:
                    inner += [f"{s} AS {n}" for s, n in zip(s2, b)]
                base_direct = prod(w, e1, e1 if same_side else e2)
                q_direct = f"({' + '.join([base_direct, *within])})" if within else base_direct
                inner.append(f"{prod(q_direct, f1, f2)} AS q")
            else:
                # Precompute e1/e2 once per row when no leverage or within-pattern terms exist
                inner = [f"{s} AS {n}" for s, n in zip(s1, a)]
                if not same_side:
                    inner += [f"{s} AS {n}" for s, n in zip(s2, b)]
                inner.append(f"{prod(w, e1, e1 if same_side else e2)} AS q")

            if same_side:
                pairs = [(i, j) for i in range(len(a)) for j in range(i, len(a))]
                outer = [f"SUM({a[i]} * {a[j]} * q)" for i, j in pairs]
            else:
                outer = [f"SUM({i} * {j} * q)" for i in a for j in b]
            if frame._n_obs is None:
                n_expr = "COUNT(*)" if frame.keys is None else "COALESCE(SUM(n), 0)"
                inner_n = "" if frame.keys is None else ", n"
                query = f"SELECT {n_expr}, {', '.join(outer)} FROM (SELECT {', '.join(inner)}{inner_n} FROM {frame.table})"
                row = self._rows(query)[0]
                frame._n_obs = int(row[0] or 0)
                vals = row[1:]
            else:
                query = f"SELECT {', '.join(outer)} FROM (SELECT {', '.join(inner)} FROM {frame.table})"
                vals = self._rows(query)[0]
            if same_side:
                mat = np.zeros((len(a), len(a)), dtype=float)
                for (i, j), v in zip(pairs, vals):
                    mat[i, j] = mat[j, i] = 0.0 if v is None else float(v)
            else:
                mat = np.array([0.0 if x is None else x for x in vals], dtype=float).reshape(len(a), len(b))
            return Meat(mat, frame.n_obs)

        def grouped_many(groupings):
            unique_sets = list(dict.fromkeys(frozenset(g) for g in groupings))
            if len(unique_sets) > 1 and not self.grouping_sets:
                return {s: m for g in groupings for s, m in grouped_many([g]).items()}
            all_keys = list(dict.fromkeys(k for g in groupings for k in g))
            k_cols = [frame.k(k) for k in all_keys]
            if f1 == "1" and f2 == "1":
                s1_names = [f"_s1_{i}" for i in range(len(s1))]
                s2_names = s1_names if same_side else [f"_s2_{j}" for j in range(len(s2))]
                sub_proj = [f"{kc} AS _k{i}" for i, kc in enumerate(k_cols)]
                sub_proj += [f"{s} AS {sn}" for s, sn in zip(s1, s1_names)]
                if not same_side:
                    sub_proj += [f"{s} AS {sn}" for s, sn in zip(s2, s2_names)]
                sub_proj.append(f"{prod(w, e1)} AS _we1")
                if not same_side:
                    sub_proj.append(f"{prod(w, e2)} AS _we2")
                k_refs = [f"_k{i}" for i in range(len(k_cols))]
                inner = [f"SUM({sn} * _we1) AS {an}" for sn, an in zip(s1_names, a)]
                if not same_side:
                    inner += [f"SUM({sn} * _we2) AS {bn}" for sn, bn in zip(s2_names, b)]
                src_sql = f"(SELECT {', '.join(sub_proj)} FROM {frame.table})"
            else:
                k_refs = k_cols
                inner = [f"SUM({prod(s, w, e1, f1)}) AS {n}" for s, n in zip(s1, a)]
                if not same_side:
                    inner += [f"SUM({prod(s, w, e2, f2)}) AS {n}" for s, n in zip(s2, b)]
                src_sql = frame.table

            if same_side:
                pairs = [(i, j) for i in range(len(a)) for j in range(i, len(a))]
                outer = [f"SUM({a[i]} * {a[j]})" for i, j in pairs]
            else:
                outer = [f"SUM({i} * {j})" for i in a for j in b]

            def unpack(vals):
                if same_side:
                    mat = np.zeros((len(a), len(a)), dtype=float)
                    for (i, j), v in zip(pairs, vals):
                        mat[i, j] = mat[j, i] = 0.0 if v is None else float(v)
                    return mat
                return np.array([0.0 if x is None else x for x in vals], dtype=float).reshape(len(a), len(b))

            if len(unique_sets) == 1:
                gcols = ", ".join(k_refs[all_keys.index(k)] for k in next(iter(unique_sets)))
                query = (f"SELECT COUNT(*), {', '.join(outer)} FROM ("
                         f"SELECT {', '.join(inner)} FROM {src_sql} GROUP BY {gcols})")
                row = self._rows(query)[0]
                return {next(iter(unique_sets)): Meat(unpack(row[1:]), int(row[0] or 0))}

            gsets_sql = ", ".join(
                f"({', '.join(k_refs[all_keys.index(k)] for k in all_keys if k in s)})" for s in unique_sets
            )
            query = (
                f"WITH scores AS ("
                f"SELECT GROUPING({', '.join(k_refs)}) AS _gid, {', '.join(inner)} "
                f"FROM {src_sql} GROUP BY GROUPING SETS ({gsets_sql})"
                f") SELECT _gid, COUNT(*), {', '.join(outer)} FROM scores GROUP BY _gid"
            )
            by_gid = {
                sum(1 << (len(all_keys) - 1 - idx) for idx, k in enumerate(all_keys) if k not in s): s
                for s in unique_sets
            }
            res = {s: Meat(np.zeros((len(a), len(b)), dtype=float), 0) for s in unique_sets}
            for row in self._rows(query):
                s = by_gid[int(row[0])]
                res[s] = Meat(unpack(row[2:]), int(row[1] or 0))
            return res

        non_empty = [tuple(dict.fromkeys(g)) for g in by if g]
        grouped_res = grouped_many(non_empty) if non_empty else {}
        empty_res = ungrouped() if any(not g for g in by) else None
        return tuple(empty_res if not g else grouped_res[frozenset(g)] for g in by)

    def patterns(self, frame) -> dict:
        select = ["CAST(1 AS BIGINT) AS _p_n" if frame.keys is None else "CAST(n AS BIGINT) AS _p_n"]
        val_aliases = {}
        for i, c in enumerate(frame.cols):
            alias = f"_p_v{i}"
            val_aliases[c] = alias
            expr = frame.centred(c, 0.0) if c in frame.numeric else frame.k(c)
            select.append(f"{expr} AS {alias}")
        by_aliases = {}
        sorted_by = sorted(frame.group_keys)
        for i, b in enumerate(sorted_by):
            alias = f"_p_b{i}"
            by_aliases[b] = alias
            select.append(f"{frame.k(b)} AS {alias}")
        keys_set = set(frame.keys or ())
        within_cols = [c for c in frame.numeric if c not in keys_set]
        within_aliases = {}
        for i, c in enumerate(within_cols):
            alias = f"_p_w{i}"
            within_aliases[c] = alias
            w_expr = frame.within(c, c)
            select.append(f"{'CAST(0.0 AS DOUBLE)' if w_expr is None else f'CAST({w_expr} AS DOUBLE)'} AS {alias}")
        out = self.conn.execute(f"SELECT {', '.join(select)} FROM {frame.table}").fetchnumpy()
        return {
            "n": np.asarray(out["_p_n"], dtype=np.int64),
            "values": {c: np.asarray(out[val_aliases[c]]) for c in frame.cols},
            "by": {b: np.asarray(out[by_aliases[b]]) for b in sorted_by},
            "within": {c: np.asarray(out[within_aliases[c]], dtype=np.float64) for c in within_cols},
        }

    def drop(self, frame):
        kind = "VIEW" if frame.is_view else "TABLE"
        self.conn.execute(f"DROP {kind} IF EXISTS {frame.table}")


class DuckDBEngine(SQLEngine):
    capabilities = SQLEngine.capabilities | {"absorb"}
    nan = _NAN
    grouping_sets = True
    _cell = staticmethod(_struct)

    def _types(self, query):
        return {row[0]: row[1] for row in self._rows(f"DESCRIBE {query}")}

    def _nan_to_null(self, source, cols):
        clean = ", ".join(f"NULLIF({_quote(c)}, {_NAN}) AS {_quote(c)}" for c in cols)
        return f"(SELECT * REPLACE ({clean}) FROM {source})"

    def fetch(self, frame):
        if frame.keys is not None:
            raise ValueError("cannot fetch a compressed frame")
        taken = set(frame.cols)
        seen_lower = set()
        select_parts = []
        plain_terms = []
        col_types = {}
        if any(name in frame.k_col and name not in frame.cells for name in frame.cols):
            col_types = {row[0]: row[1] for row in self._rows(f"DESCRIBE {frame.table}")}

        def _fresh(base: str) -> str:
            alias = base
            while alias in taken or alias.casefold() in seen_lower:
                alias = f"_{alias}"
            taken.add(alias)
            seen_lower.add(alias.casefold())
            return alias

        def unpack_cell(expr, src_prefix, idx):
            if expr[0] != "cell":
                alias = _fresh(f"_cell_{idx}_{len(select_parts)}")
                select_parts.append(f"{src_prefix} AS {_quote(alias)}")
                return ("col", alias)
            return ("cell", *(unpack_cell(arg, f"{src_prefix}.f{p}", idx) for p, arg in enumerate(expr[1:])))

        def unpack_struct(src_prefix, idx):
            # Unpack DuckDB STRUCT(f0 T0, f1 T1, ...) produced by upstream cell columns (e.g. Mundlak).
            n_fields = len(self._rows(f"DESCRIBE SELECT UNNEST({src_prefix}) FROM {frame.table}"))
            parts = []
            for p in range(n_fields):
                alias = _fresh(f"_cell_{idx}_{len(select_parts)}")
                select_parts.append(f"{src_prefix}.f{p} AS {_quote(alias)}")
                parts.append(("col", alias))
            return ("cell", *parts)

        for idx, name in enumerate(frame.cols):
            src = frame.k(name) if (name in frame.k_col and name not in frame.moved) else frame.v(name)
            if name in frame.cells:
                plain_terms.append(Term(name, unpack_cell(frame.cells[name], src, idx)))
            elif name in frame.k_col and name not in frame.moved and col_types.get(src, "").upper().startswith("STRUCT("):
                plain_terms.append(Term(name, unpack_struct(src, idx)))
            else:
                alias = name if name.casefold() not in seen_lower else _fresh(f"_f{idx}")
                taken.add(alias)
                seen_lower.add(alias.casefold())
                select_parts.append(f"{src} AS {_quote(alias)}")
                plain_terms.append(Term(name, ("col", alias)))
        if not select_parts:
            return {}, []
        data = self.conn.execute(f"SELECT {', '.join(select_parts)} FROM {frame.table}").fetchnumpy()
        return data, plain_terms

    def absorb(
        self,
        frame,
        effects,
        cols,
        *,
        max_iterations=1000,
        tolerance=1e-8,
        order="input",
        drop_constant=False,
    ):
        transformer = None
        try:
            if frame.keys is not None:
                raise ValueError("cannot absorb on a compressed frame")
            effects = tuple(dict.fromkeys(effects))
            cols = tuple(dict.fromkeys(cols))
            frame.need(effects, group=True)
            frame.need(cols, numeric=True)
            fe_sql = [frame.k(e) for e in effects]
            var_sql = [frame.v_col[c] if c in frame.v_col else frame.k(c) for c in cols]
            carry_sql = []
            for c in frame.cols:
                if c in effects:
                    continue
                if c in cols:
                    if c in frame.group_keys:
                        carry_sql.append(frame.k(c))
                elif c in frame.k_col:
                    carry_sql.append(frame.k(c))
                else:
                    carry_sql.append(frame.v_col[c])
            transformer = IterativeDemeanTransformer(
                conn=self.conn,
                table_name=frame.table,
                fe_cols=fe_sql,
                remove_singletons=False,
                carry_cols=carry_sql,
                max_iterations=max_iterations,
                tolerance=tolerance,
                fe_order=order,
                drop_constant_variables=drop_constant,
                prepared=True,
                on_source_copied=lambda: self.drop(frame),
            )
            result_table = transformer.fit_transform(var_sql)
            k_to_term = {frame.k(e): e for e in effects}
            levels = {
                e: int(transformer._fe_level_counts.get(frame.k(e), 0))
                for e in effects
            }
            redundant = frozenset(
                k_to_term[k_name]
                for k_name in (transformer._nested_fe_parents or ())
                if k_name in k_to_term
            )
            ss_before = {
                c: float(transformer.pre_demean_ss.get(v_sql, 0.0))
                for c, v_sql in zip(cols, var_sql)
            }
            new_v_col = dict(frame.v_col)
            for c, v_sql in zip(cols, var_sql):
                new_v_col[c] = transformer.residual_column_name(v_sql)
            out = _SQLFrame(
                self.conn, result_table, frame.cols, transformer.n_obs, frame.numeric,
                frame.position, frame.k_col, new_v_col, group_keys=frame.group_keys,
                dropped=frame.dropped, is_view=False, cells=frame.cells,
                moved=frame.moved | (set(cols) & frame.group_keys),
            )
            return Absorbed(
                out, levels, redundant, ss_before,
                int(transformer.n_iterations or 0), transformer.demean_method,
                bool(transformer.converged),
            )
        except Exception:
            if transformer is not None:
                transformer._drop_tables_if_exist(
                    [*transformer._known_tables(), transformer._RESULT_TABLE]
                )
            raise
        finally:
            self.drop(frame)
