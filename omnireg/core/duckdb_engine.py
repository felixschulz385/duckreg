"""DuckDB evaluates the terms of a model, for fits in memory whose source it has to read."""

import re
import uuid
from dataclasses import dataclass

from .spec import Term, columns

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


def _sql(expr):
    """SQL text of an expression."""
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
        return f"CASE WHEN {any_null} THEN NULL ELSE {_struct(parts)} END"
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
    return f"NULLIF({out}, {_NAN})"  # NaN is a value in DuckDB, missing here


@dataclass(frozen=True)
class Frame:
    """A TEMP VIEW with one column per term: ``k{i}`` in its own type, or ``v{i}`` as a number."""

    table: str
    terms: dict  # name to expression
    k_col: dict
    v_col: dict
    n_nonfinite: int


class DuckDBEngine:
    def __init__(self, conn):
        self.conn = conn  # not owned

    def _rows(self, query):
        return self.conn.execute(query).fetchall()

    def _types(self, query):
        return {row[0]: row[1] for row in self._rows(f"DESCRIBE {query}")}

    def _nan_to_null(self, source, cols):
        clean = ", ".join(f"NULLIF({_quote(c)}, {_NAN}) AS {_quote(c)}" for c in cols)
        return f"(SELECT * REPLACE ({clean}) FROM {source})"

    def prepare(self, relation, terms, where, keys=()) -> Frame:
        """Evaluate ``terms`` on the rows where ``where`` is true (three-valued logic), every source
        column of a term is present (and finite if float), and every numeric term is finite.

        ``keys`` are the names of terms that group rows; they keep their type.
        """
        by_name = {}
        for term in terms:
            if by_name.setdefault(term.name, term.expr) != term.expr:
                raise ValueError(f"term name {term.name!r} is used for two expressions")

        source = _source_relation_sql(relation)
        source_types = self._types(f"SELECT * FROM {source}")
        floats = {col for col, dtype in source_types.items() if dtype in ("FLOAT", "DOUBLE")}
        term_cols = list(dict.fromkeys(c for expr in by_name.values() for c in columns(expr)))
        where_cols = set(columns(where)) if where is not None else set()
        has_sql = (where is not None and _has_sql(where)) or any(
            _has_sql(e) for e in by_name.values()
        )
        nullif_floats = floats if has_sql else (floats & (where_cols - set(term_cols)))
        if nullif_floats:  # NaN stays missing even in Parquet scans
            source = self._nan_to_null(source, nullif_floats)

        where_parts = [
            f"isfinite({_quote(c)})" if c in floats else f"{_quote(c)} IS NOT NULL"
            for c in term_cols
        ]
        if where is not None:
            where_parts.append(_sql(where))
        base_where = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        position = {name: i for i, name in enumerate(by_name)}

        if by_name and all(e[0] == "col" and e[1] in source_types for e in by_name.values()):
            # Fast flat path for plain column selections: avoids nested subqueries and duplicate checks.
            numeric = {name for name, e in by_name.items() if _NUMERIC.fullmatch(source_types[e[1]])}
            k_col, v_col, proj_parts = {}, {}, []
            for name, i in position.items():
                cname = by_name[name][1]
                qcol = _quote(cname)
                if name in numeric and name not in keys:
                    v_col[name] = f"v{i}"
                    proj_parts.append(f"{qcol} AS v{i}" if source_types[cname] == "DOUBLE"
                                      else f"CAST({qcol} AS DOUBLE) AS v{i}")
                else:
                    k_col[name] = f"k{i}"
                    proj_parts.append(f"{qcol} AS k{i}")
            nonfinite = 0
            query = f"SELECT {', '.join(proj_parts)} FROM {source}{base_where}"
        else:
            selected = ", ".join(f"{_sql(e)} AS c{i}" for i, e in enumerate(by_name.values()))
            evaluated = (f"SELECT {selected} FROM {source}{base_where}" if selected
                         else f"SELECT 1 AS _empty FROM {source}{base_where}")
            types = list(self._types(evaluated).values()) if selected else []
            numeric = {name for name, i in position.items() if _NUMERIC.fullmatch(types[i])}

            k_col, v_col, proj_parts, keep_parts = {}, {}, [], []
            for name, i in position.items():
                if name in numeric and name not in keys:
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

        view = f"_omnireg_{uuid.uuid4().hex}"
        self.conn.execute(f"CREATE TEMP VIEW {view} AS {query}")
        return Frame(view, by_name, k_col, v_col, nonfinite)

    def count(self, frame) -> int:
        return int(self._rows(f"SELECT COUNT(*) FROM {frame.table}")[0][0])

    def drop(self, frame):
        """Free a frame; may be called twice."""
        self.conn.execute(f"DROP VIEW IF EXISTS {frame.table}")

    def fetch(self, frame):
        """(columns as arrays, terms that read them), with each merged key split into its parts."""
        taken = set(frame.terms)
        seen_lower = set()
        select_parts = []
        plain_terms = []
        col_types = {}
        if any(expr[0] != "cell" for name, expr in frame.terms.items() if name in frame.k_col):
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
            # a STRUCT column of the source
            fields = self._types(f"SELECT UNNEST({src_prefix}) FROM {frame.table}")
            parts = []
            for field in fields:
                alias = _fresh(f"_cell_{idx}_{len(select_parts)}")
                select_parts.append(f"{src_prefix}.{_quote(field)} AS {_quote(alias)}")
                parts.append(("col", alias))
            return ("cell", *parts)

        for idx, name in enumerate(frame.terms):
            src = frame.k_col.get(name) or frame.v_col[name]
            if frame.terms[name][0] == "cell":
                plain_terms.append(Term(name, unpack_cell(frame.terms[name], src, idx)))
            elif name in frame.k_col and col_types.get(src, "").upper().startswith("STRUCT("):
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
