"""NumPy engine; grouping by ``pandas.factorize``."""

import operator

import numpy as np
import pandas as pd

from ..spec import columns
from ..transformers.numpy_demean import absorb_arrays
from .contract import INTERCEPT, Absorbed, Frame, Gram, LevelTable, Meat, check_scores, check_tables

_ARITHMETIC = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power}
_COMPARE = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
            ">": operator.gt, ">=": operator.ge}
_DOMAIN = {"log": (np.log, lambda a: a > 0), "log1p": (np.log1p, lambda a: a > -1),
           "sqrt": (np.sqrt, lambda a: a >= 0), "exp": (np.exp, lambda a: True)}


def _combine(codes):
    """One dense group id per distinct combination of integer code arrays."""
    ids = np.asarray(codes[0], dtype=np.int64)
    for other in codes[1:]:
        ids = pd.factorize(ids * (int(other.max(initial=0)) + 1) + other)[0]
    return ids


def _column(data):
    """A source column as (plain NumPy array, missing mask)."""
    if type(data) is np.ndarray and data.dtype != object:
        if data.dtype.kind == "f":
            return data, ~np.isfinite(data)
        if data.dtype.kind in "biu":
            return data, np.zeros(len(data), dtype=bool)
        if data.dtype.kind == "M":
            return data, np.isnat(data)
    series = pd.Series(data)
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
    missing = series.isna().to_numpy()
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and series.dtype.kind in "biuf":
        return series.to_numpy(series.dtype.numpy_dtype, na_value=0), missing
    values = series.to_numpy()
    if values.dtype == object:
        kind = pd.api.types.infer_dtype(values, skipna=True)
        target = {"integer": np.int64, "boolean": bool, "floating": float, "decimal": float,
                  "mixed-integer-float": float, "date": "datetime64[us]", "datetime": "datetime64[us]"}.get(kind)
        if target:
            out = np.zeros(len(values), dtype=target)
            out[~missing] = values[~missing].astype(target)
            values = out
    return values, missing


def _number(values):
    if values.dtype.kind not in "biuf":
        raise TypeError("arithmetic needs numeric columns")
    return values.astype(np.float64)


def _round(values, digits):
    """Round half away from zero like DuckDB's ROUND (NumPy rounds half to even).

    Decimals that binary floats cannot hold exactly, such as 2.65, may still differ:
    DuckDB 1.1 scales first as here, DuckDB 2 rounds the exact binary value.
    """
    scale = 10.0 ** digits
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = values * scale
        whole = np.trunc(scaled)
        whole += np.where(np.abs(scaled - whole) >= 0.5, np.sign(scaled), 0.0)
        out = whole / scale + 0.0  # no negative zero
    return np.where(np.isfinite(out), out, values)


def _keep_rows(raw, x, keep):
    """Filter both dicts in place; a float column is one array in both and stays one."""
    for name in raw:
        shared = x.get(name) is raw[name]
        raw[name] = raw[name][keep]
        if name in x:
            x[name] = raw[name] if shared else x[name][keep]


def _has_expr(expr) -> bool:
    if expr[0] in ("col", "num", "str"):
        return False
    if expr[0] == "cell":
        return any(_has_expr(a) for a in expr[1:])
    return True


def _evaluate(expr, relation, n):
    """(values, missing) of an expression over ``n`` rows."""
    op, *args = expr
    if op == "col":
        return _column(relation[args[0]])
    if op in ("num", "str"):
        return np.full(n, args[0], dtype=object if op == "str" else None), np.zeros(n, bool)
    if op == "sql":
        raise NotImplementedError(f"this engine cannot evaluate SQL text: {args[0]!r}")
    values, masks = zip(*(_evaluate(a, relation, n) for a in args))
    missing = np.logical_or.reduce(masks)
    if op == "cell":
        ids = _combine([pd.factorize(v)[0] for v in values])
        return ids.astype(object), missing  # object: a group key, never a number
    if op in _COMPARE:
        a, b = (v[~missing] for v in values)
        if a.dtype.kind == "M" or b.dtype.kind == "M":
            a, b = a.astype("datetime64[us]"), b.astype("datetime64[us]")
        elif a.size and (a.dtype.kind in "biuf") != (b.dtype.kind in "biuf"):
            raise TypeError(f"cannot compare a number with text ({op})")
        result = np.zeros(n, bool)
        result[~missing] = _COMPARE[op](a, b)
        return result, missing
    if op in ("and", "or", "not"):
        truth = [_number(v) != 0 for v in values]
        if op == "not":
            return ~truth[0], missing
        # three-valued logic: a known False settles "and", a known True settles "or"
        settles = op == "or"
        settled = np.logical_or.reduce([(t == settles) & ~m for t, m in zip(truth, masks)])
        return (settled if settles else ~settled), missing & ~settled
    values = [_number(v) for v in values]
    with np.errstate(all="ignore"):
        if op in _DOMAIN:
            function, domain = _DOMAIN[op]
            missing = missing | ~np.asarray(domain(values[0]))
            result = function(values[0])
        elif op == "neg":
            result = -values[0]
        else:
            if op == "/":
                missing = missing | (values[1] == 0)
            result = _ARITHMETIC[op](*values)
    return result, missing | np.isnan(result)


class _ArrayFrame(Frame):
    """``x`` value per numeric column (plus ``off``); ``raw`` identity, coded on first use."""

    def __init__(self, cols, n_obs, x, raw, codes, off=None, weight=None, within=None,
                 within_cols=(), keys=None, group_keys=(), dropped=None, moved=frozenset()):
        super().__init__(cols, n_obs, x, keys, group_keys, dropped)
        self.x, self.raw, self.codes, self.moved = x, raw, codes, moved
        self.off, self.weight = off or {}, weight
        self.within, self.within_cols = within, within_cols  # (rows, q, q) and its q columns

    def code(self, name):
        if name not in self.codes:
            c, lv = pd.factorize(self.raw[name], sort=False)
            dtype = np.int32 if len(lv) < 2**31 else np.int64
            self.codes[name] = c.astype(dtype, copy=False)
        return self.codes[name]

    def rows(self):
        return self.n_obs if self.weight is None else len(self.weight)

    @property
    def n_patterns(self):
        return self.rows()

    def total(self, values):
        """Sum over observations of a per-row value."""
        return (values if self.weight is None else values * self.weight).sum()

    def centred(self, name, center=0.0):
        if name == INTERCEPT:
            return np.full(self.rows(), 1.0 - center)
        return self.x[name] - (center - self.off.get(name, 0.0))

    def within_product(self, a, b):
        """Within-pattern sum of e_a * e_b for two residual coefficient dicts."""
        if self.within is None:
            return 0.0
        ca, cb = (np.array([r.get(c, 0.0) for c in self.within_cols]) for r in (a, b))
        return np.einsum("pij,i,j->p", self.within, ca, cb)


class ArrayEngine:
    capabilities = frozenset({"compress", "absorb"})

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

        n = len(relation) if isinstance(relation, pd.DataFrame) else len(next(iter(relation.values())))
        base_keep = np.ones(n, bool)
        if sample.where is not None:
            values, missing = _evaluate(sample.where, relation, n)
            base_keep &= (_number(values) != 0) & ~missing
        raw_cols = {}
        for column in dict.fromkeys(c for expr in by_name.values() for c in columns(expr)):
            src = relation[column]
            if type(src) is np.ndarray and src.dtype != object and src.dtype.kind in "biuf":
                raw_cols[column] = src
                if src.dtype.kind == "f":
                    base_keep &= np.isfinite(src)
            else:
                vals, missing = _column(src)
                raw_cols[column] = vals
                base_keep &= ~missing
                if vals.dtype.kind == "f":
                    base_keep &= np.isfinite(vals)

        keep = base_keep.copy() if any(expr[0] != "col" for expr in by_name.values()) else base_keep
        raw, x = {}, {}
        for name, expr in by_name.items():
            if expr[0] == "col":
                raw[name] = raw_cols[expr[1]]
                if raw[name].dtype.kind in "biuf":
                    x[name] = raw[name].astype(np.float64, copy=False)
                continue
            raw[name], missing = _evaluate(expr, relation, n)
            keep &= ~missing
            if raw[name].dtype.kind in "biuf":
                x[name] = raw[name].astype(np.float64, copy=False)
                keep &= np.isfinite(x[name])
        del raw_cols

        nonfinite = int((base_keep & ~keep).sum()) if any(
            (name in x or by_name[name][0] == "cell") and _has_expr(by_name[name])
            for name in by_name
        ) else 0

        if not keep.all():
            _keep_rows(raw, x, keep)
        n_before = int(keep.sum())
        singletons = 0
        codes_dict = {}
        if effects and sample.singletons != "keep":
            codes = []
            max_levels = []
            for e in effects:
                c, lv = pd.factorize(raw[e], sort=False)
                codes.append(c.astype(np.int32, copy=False))
                max_levels.append(len(lv))
            s_keep = np.ones(n_before, bool)
            all_active = True
            while n_before:
                prev = None if all_active else s_keep.copy()
                before_pass = n_before if all_active else int(prev.sum())
                for code, ml in zip(codes, max_levels):
                    active_code = code if all_active else code[prev]
                    s_keep &= np.bincount(active_code, minlength=ml)[code] >= 2
                all_active = False
                if sample.singletons == "one_pass" or int(s_keep.sum()) == before_pass:
                    break
            singletons = n_before - int(s_keep.sum())
            if singletons:
                _keep_rows(raw, x, s_keep)
                codes_dict = {e: pd.factorize(c[s_keep], sort=False)[0].astype(np.int32, copy=False) for e, c in zip(effects, codes)}
                n_before = int(s_keep.sum())
            else:
                codes_dict = dict(zip(effects, codes))

        return _ArrayFrame(
            by_name, n_before, x, raw, codes_dict, group_keys=group_keys,
            dropped={"nonfinite": nonfinite, "singletons": singletons},
        )

    def compress(self, frame, keys, cols, by=(), digits=None):
        if frame.keys is not None:
            raise ValueError("the frame is already compressed")
        keys = tuple(dict.fromkeys(keys))
        by = tuple(dict.fromkeys(by))
        cols = [c for c in dict.fromkeys(cols) if c not in keys]
        frame.need(keys, numeric=True)
        frame.need(by, group=True)
        frame.need(cols, numeric=True)
        if digits is not None and (isinstance(digits, bool) or not isinstance(digits, int)):
            raise ValueError(f"digits must be an int or None, got {digits!r}")

        key_vals = {
            k: (_round(frame.x[k], digits) if digits is not None else frame.x[k])
            for k in keys
        }
        codes = [pd.factorize(key_vals[k])[0] for k in keys] + [frame.code(b) for b in by]
        ids = pd.factorize(_combine(codes))[0] if codes else np.zeros(frame.n_obs, np.int64)
        first = np.unique(ids, return_index=True)[1]
        n = np.bincount(ids, minlength=len(first)).astype(np.float64)
        x = {k: key_vals[k][first] for k in keys}
        off, deviations = {}, []
        for c in cols:
            # offset first: group means of small numbers keep their precision
            off[c] = frame.x[c].mean() if frame.n_obs else 0.0
            z = frame.x[c] - off[c]
            x[c] = np.bincount(ids, z, len(first)) / n
            deviations.append(z - x[c][ids])
            off[c] += frame.off.get(c, 0.0)
        within = np.zeros((len(first), len(cols), len(cols)))
        for i, di in enumerate(deviations):
            for j, dj in enumerate(deviations):
                within[:, i, j] = np.bincount(ids, di * dj, len(first))
        out_cols = tuple(dict.fromkeys((*keys, *by, *cols)))
        out_raw = {b: frame.raw[b][first] for b in by}
        out_codes = {b: frame.code(b)[first] for b in by}
        return _ArrayFrame(
            out_cols, frame.n_obs, x, out_raw, out_codes, off, n, within, tuple(cols),
            keys=keys, group_keys=frozenset(by), dropped=frame.dropped,
        )

    def gram(self, frame, cols):
        frame.need(cols, numeric=True)
        n, k = frame.n_obs, len(cols)
        if not n:
            return Gram(0, np.full(k, np.nan), np.zeros((k, k)))
        if not frame.weight is None or k == 0:
            mean = np.array([frame.total(frame.x[c]) / n for c in cols])
        else:
            mean = np.array([frame.x[c].mean() for c in cols])
        D = np.empty((frame.rows(), k), dtype=np.float64, order="F")
        for j, (c, m) in enumerate(zip(cols, mean)):
            np.subtract(frame.x[c], m, out=D[:, j])
        weighted = D if frame.weight is None else D * frame.weight[:, None]
        rest = weighted.sum(axis=0)  # corrects the rounding of the mean
        cross = weighted.T @ D - np.outer(rest, rest) / n
        position = {c: i for i, c in enumerate(frame.within_cols)}
        if frame.within is not None:
            total = frame.within.sum(axis=0)
            for i, a in enumerate(cols):
                for j, b in enumerate(cols):
                    if a in position and b in position:
                        cross[i, j] += total[position[a], position[b]]
        for i, c in enumerate(cols):
            within_zero = frame.within is None or c not in position or frame.within[:, position[c], position[c]].sum() == 0
            if within_zero and np.ptp(frame.x[c]) == 0:
                cross[i, :] = 0.0
                cross[:, i] = 0.0
        means = mean + rest / n + np.array([frame.off.get(c, 0.0) for c in cols])
        return Gram(n, means, cross)

    def count_groups(self, frame, keys) -> int:
        frame.need(keys, group=True)
        if not keys:
            return 1 if frame.n_obs else 0
        if not frame.rows():
            return 0
        codes = [frame.code(k) for k in keys]
        strides = [int(c.max(initial=-1)) + 1 for c in codes]
        if any(s <= 0 for s in strides):
            return 0
        prod = 1
        for s in strides:
            prod *= s
        if prod <= 4 * frame.rows() and all(int(c.min(initial=0)) >= 0 for c in codes):
            if len(codes) == 1:
                flat = codes[0]
            else:
                flat = codes[0].astype(np.int32 if prod < 2**31 else np.int64, copy=True)
                for c, s in zip(codes[1:], strides[1:]):
                    flat *= s
                    flat += c
            seen = np.zeros(prod, dtype=bool)
            seen[flat] = True
            return int(seen.sum())
        if len(keys) == 1:
            return int(len(np.unique(codes[0])))
        return int(pd.factorize(_combine(codes))[0].max(initial=-1) + 1)

    def group_sum(self, frame, keys, cols):
        frame.need(keys, group=True)
        frame.need(cols, numeric=True)
        if keys:
            codes = [frame.code(k) for k in keys]
            ids = pd.factorize(_combine(codes))[0]
            first = np.unique(ids, return_index=True)[1]
        else:
            codes, ids, first = [], np.zeros(frame.rows(), np.int64), np.zeros(1, np.int64)
        size = len(first)
        weight = np.ones(frame.rows()) if frame.weight is None else frame.weight
        n = np.bincount(ids, weight, size).astype(np.int64)
        values = np.zeros((size, len(cols)))
        for j, c in enumerate(cols):
            values[:, j] = np.bincount(ids, weight * frame.x[c], size) + n * frame.off.get(c, 0.0)
        return LevelTable(tuple(keys), tuple(code[first] for code in codes), n, values)

    def subtract(self, frame, cols, tables):
        check_tables(frame, cols, tables)
        x = dict(frame.x)
        for table in tables:
            size = len(table.values)
            if table.keys:
                ids = _combine([np.concatenate([level, frame.code(k)])
                                for k, level in zip(table.keys, table.levels)])
                position = pd.Index(ids[:size]).get_indexer(ids[size:])
            else:
                position = np.zeros(frame.n_obs, np.int64) if size else np.full(frame.n_obs, -1)
            if (position < 0).any():
                raise ValueError(f"a level of {table.keys} is missing from the table")
            for j, c in enumerate(cols):
                x[c] = x[c] - table.values[position, j]
        for k in frame.cols:  # identities must be fixed before values change
            if k in cols and k in frame.group_keys:
                frame.code(k)
        return _ArrayFrame(
            frame.cols, frame.n_obs, x, frame.raw, frame.codes,
            group_keys=frame.group_keys, dropped=frame.dropped,
            moved=frame.moved | (set(cols) & frame.group_keys),
        )

    def meat(self, frame, left, right=None, by=((),)):
        right = left if right is None else right
        by = check_scores(frame, (left, right), by)
        rows = frame.rows()
        buf = np.empty(rows, dtype=np.float64)

        def side(scores):
            cols_list = [
                frame.x[c] if (c != INTERCEPT and scores.centers.get(c, 0.0) == 0.0 and frame.off.get(c, 0.0) == 0.0)
                else frame.centred(c, scores.centers.get(c, 0.0))
                for c in scores.cols
            ]
            e = np.zeros(rows, dtype=np.float64)
            for c, b in scores.resid.items():
                col_arr = (
                    frame.x[c] if (c != INTERCEPT and scores.centers.get(c, 0.0) == 0.0 and frame.off.get(c, 0.0) == 0.0)
                    else frame.centred(c, scores.centers.get(c, 0.0))
                )
                if b == 1.0:
                    e += col_arr
                elif b == -1.0:
                    e -= col_arr
                else:
                    np.multiply(col_arr, b, out=buf)
                    e += buf
            f = 1.0
            if scores.leverage is not None:
                S = np.column_stack(cols_list)
                h = np.einsum("ij,jk,ik->i", S, scores.leverage, S)
                f = np.maximum(1.0 - h, 1e-10) ** -scores.power
            return cols_list, e, f

        (S1_cols, e1, f1), (S2_cols, e2, f2) = side(left), side(right)
        w = 1.0 if frame.weight is None else frame.weight
        w_unit = isinstance(w, (int, float)) and w == 1.0

        def _scale(e, f):
            if w_unit and isinstance(f, (int, float)) and f == 1.0:
                return e
            return w * e * f

        out = []
        for g in by:
            if not g:
                S1 = np.column_stack(S1_cols)
                S2 = S1 if right is left else np.column_stack(S2_cols)
                q = (w * e1 * e2 + frame.within_product(left.resid, right.resid)) * f1 * f2
                out.append(Meat((S1 * np.reshape(q, (-1, 1))).T @ S2, frame.n_obs))
            else:
                ids = frame.code(g[0]) if len(g) == 1 else pd.factorize(_combine([frame.code(k) for k in g]))[0]
                size = int(ids.max(initial=-1) + 1)
                wef1 = _scale(e1, f1)
                A = np.empty((size, len(S1_cols)), dtype=np.float64)
                for j, col in enumerate(S1_cols):
                    np.multiply(col, wef1, out=buf)
                    A[:, j] = np.bincount(ids, buf, size)
                if right is left:
                    B = A
                else:
                    wef2 = _scale(e2, f2)
                    B = np.empty((size, len(S2_cols)), dtype=np.float64)
                    for j, col in enumerate(S2_cols):
                        np.multiply(col, wef2, out=buf)
                        B[:, j] = np.bincount(ids, buf, size)
                out.append(Meat(A.T @ B, size))
        return tuple(out)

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
        try:
            if frame.keys is not None:
                raise ValueError("cannot absorb on a compressed frame")
            effects = tuple(dict.fromkeys(effects))
            cols = tuple(dict.fromkeys(cols))
            frame.need(effects, group=True)
            frame.need(cols, numeric=True)
            n_obs = frame.n_obs
            codes, counts = [], []
            for e in effects:
                if n_obs:
                    if e in frame.codes:
                        c = frame.codes[e].astype(np.int32, copy=False)
                        cnt = np.bincount(c).astype(np.float64)
                    else:
                        c, lv = pd.factorize(frame.code(e), sort=False)
                        c = c.astype(np.int32, copy=False)
                        cnt = np.bincount(c, minlength=len(lv)).astype(np.float64)
                    codes.append(c)
                    counts.append(cnt)
                else:
                    codes.append(np.empty(0, dtype=np.int32))
                    counts.append(np.empty(0, dtype=np.float64))
            levels = {e: len(cnt) for e, cnt in zip(effects, counts)}
            if cols and n_obs:
                values = np.empty((n_obs, len(cols)), dtype=np.float64, order="F")
                for j, c in enumerate(cols):
                    values[:, j] = frame.x.pop(c) if c not in frame.group_keys else frame.x[c]
            else:
                values = np.empty((n_obs, len(cols)), dtype=np.float64)
            values, ss_before, _, redundant, iterations, converged, method = absorb_arrays(
                values, codes, counts, list(effects), list(cols),
                max_iterations=max_iterations, tolerance=tolerance,
                order=order, drop_constant=drop_constant,
            )
            for k in frame.cols:
                if k in cols and k in frame.group_keys:
                    frame.code(k)
            new_x = dict(frame.x)
            for j, c in enumerate(cols):
                new_x[c] = values[:, j]
            out = _ArrayFrame(
                frame.cols, n_obs, new_x, dict(frame.raw), dict(frame.codes),
                group_keys=frame.group_keys, dropped=frame.dropped,
                moved=frame.moved | (set(cols) & frame.group_keys),
            )
            return Absorbed(out, levels, redundant, ss_before, iterations, method, bool(converged))
        finally:
            self.drop(frame)

    def patterns(self, frame) -> dict:
        rows = frame.rows()
        n = np.ones(rows, dtype=np.int64) if frame.weight is None else frame.weight.astype(np.int64, copy=False)
        values = {
            c: (frame.x[c] + frame.off.get(c, 0.0) if c in frame.numeric else frame.raw[c])
            for c in frame.cols
        }
        by = {b: frame.raw[b] for b in sorted(frame.group_keys)}
        keys_set = set(frame.keys or ())
        pos = {c: i for i, c in enumerate(frame.within_cols)}
        within = {
            c: (
                frame.within[:, pos[c], pos[c]].copy()
                if frame.within is not None and c in pos
                else np.zeros(rows, dtype=np.float64)
            )
            for c in frame.numeric
            if c not in keys_set
        }
        return {"n": n, "values": values, "by": by, "within": within}

    def drop(self, frame):
        frame.x, frame.raw, frame.codes, frame.within = {}, {}, {}, None
