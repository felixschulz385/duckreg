"""All models in the compiled core (`omnireg._core`, sources in `rust/`)."""

import json
import logging
import uuid
import warnings
from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .. import _core
from ..core.loaders import ArrayEngine, load
from ..core.spec import ModelSpec, columns, shifts, to_json
from ..utils.formula_parser import quote_identifier
from .linear import LinearFitResult, _LinearEstimator

logger = logging.getLogger(__name__)

_NUMERIC = ("outcomes", "exogenous", "endogenous", "instruments", "mediators")
_TERMS = (*_NUMERIC, "effects", "clusters")


def _weight_terms(spec: ModelSpec) -> list:
    return [spec.weights.term] if spec.weights else []


def _all_terms(spec: ModelSpec) -> list:
    return [t for field in _TERMS for t in getattr(spec, field)] + [p for _, p in spec.nested] + _weight_terms(spec)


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


def core_columns(relation, spec: ModelSpec):
    """Columns as the core reads them, and the values behind the codes of each coded column.

    Raises ``NotImplementedError`` for a column that only DuckDB reads exactly.
    """
    terms = _all_terms(spec)
    in_terms = {c for t in terms for c in columns(t.expr)}
    # a plain grouping column only needs equal codes for equal values
    keys = {t.expr[1] for t in (*spec.effects, *spec.clusters) if t.expr[0] == "col"}
    numeric = [t for field in _NUMERIC for t in getattr(spec, field)] + _weight_terms(spec)
    numbers = {c for t in numeric for c in columns(t.expr)}
    if spec.near:  # its values count, not only which rows share them
        numbers.add(spec.near.time)
    if spec.dist:
        numbers |= {spec.dist.lat, spec.dist.lon}
    # a row may be the source of another row's lag, so none is removed here
    lags = bool(shifts(spec))
    out, levels, lost = {}, {}, None
    for name in relation:
        data = relation[name]
        if isinstance(getattr(data, "dtype", None), pd.CategoricalDtype):
            if name in numbers and pd.api.types.infer_dtype(data.cat.categories) != "string":
                raise NotImplementedError(f"the levels of {name!r} are not text")
            out[name] = np.ascontiguousarray(data.cat.codes, dtype=np.int32), [str(v) for v in data.cat.categories]
            levels[name] = data.cat.categories.to_numpy()
            continue
        values, missing = _column(data)
        kind = values.dtype.kind
        too_big = kind == "u" and values.dtype.itemsize == 8 and values.max(initial=0) > np.iinfo(np.int64).max
        if kind == "f":
            values = np.ascontiguousarray(values, dtype=np.float64)
            if np.isfinite(values[missing]).any():  # a placeholder of a nullable type
                values = np.where(missing, np.nan, values)
            out[name] = values
        elif kind in "biu" and not (too_big and name in keys - numbers):
            # NaN for a missing value: `subset` does not take it for False, and lags keep the row
            if missing.any() and (lags or name not in in_terms):
                if lags and kind == "b" and name in in_terms:
                    raise NotImplementedError(f"DuckDB reads the missing values in {name!r}")
                if kind != "b" and np.abs(values).max(initial=0) > 2**53:
                    raise NotImplementedError(f"{name!r} has missing values and integers above 2**53")
                values = np.where(missing, np.nan, values)
            elif missing.any():
                lost = missing if lost is None else lost | missing
            dtype = values.dtype if values.dtype.kind in "bf" else np.float64 if too_big else np.int64
            out[name] = np.ascontiguousarray(values, dtype=dtype)
        else:
            codes, found = pd.factorize(values, sort=False)
            codes = codes.astype(np.int32)
            codes[missing] = -1
            text = pd.api.types.infer_dtype(found, skipna=False) == "string"
            if name in numbers and not text:
                raise NotImplementedError(f"{name!r} is neither a number nor text")
            out[name] = codes, [str(v) for v in (found if text else range(len(found)))]
            levels[name] = np.asarray(found)
    if lost is not None:  # rows that the model drops anyway
        keep = ~lost
        out = {n: (v[0][keep], v[1]) if isinstance(v, tuple) else v[keep] for n, v in out.items()}
    return out, levels


class _RetainedRows:
    """Rows of the regression, for ``_build_df_compressed``; a table in DuckDB or arrays."""

    def __init__(self, outcome, regressors, clusters, weighted, arrays=None, conn=None, table=None):
        self.weighted = weighted  # the last column holds analytic weights
        self.names, self.arrays, self.conn, self.table = (outcome, regressors, clusters), arrays, conn, table

    def patterns(self) -> Dict[str, Any]:
        outcome, regressors, clusters = self.names
        arrays = self.arrays
        if arrays is None:
            found = self.conn.execute(f"SELECT * FROM {quote_identifier(self.table)}").fetchnumpy()
            arrays = [np.asarray(a) for a in found.values()]
        extra = {}
        if self.weighted:
            *arrays, extra["weight"] = arrays
        *_, n, mean, within = arrays
        by = dict(zip(clusters, arrays[len(regressors):]))
        return {"n": n, "values": {**dict(zip(regressors, arrays)), outcome: mean}, "by": by,
                "within": {outcome: within}, **extra}

    def drop(self) -> None:
        self.arrays = None
        if self.table is not None and self.conn is not None:
            self.conn.execute(f"DROP TABLE IF EXISTS {quote_identifier(self.table)}")


class CoreEstimator(_LinearEstimator):
    """Everything after the choice of the engine happens in the compiled core."""

    def _core_spec(self, spec: ModelSpec) -> ModelSpec:
        return replace(spec, vcov="none") if self._no_vcov else replace(spec, ssc=self.vcov_spec.ssc)

    def _core_options(self, **extra) -> str:
        named = {"auto": "auto", None: "exact", -1: "never"}
        return json.dumps({
            "compression": named.get(self.compression, {"digits": self.compression}),
            "seed": int(self.seed),
            "collin_tol": self.collin_tol,
            "tolerance": self.tolerance,
            # the default leaves the limit to the size of the problem
            "max_iterations": None if self.max_iterations == 1000 else self.max_iterations,
            "mundlak": getattr(self, "method", None) == "mundlak",
            **extra,
        })

    def _fit_source_arrays(self, spec, all_terms, initial_compression) -> Optional[LinearFitResult]:
        """``None`` if only DuckDB reads the source exactly."""
        needed = dict.fromkeys(c for t in all_terms for c in columns(t.expr))
        if spec.sample.where is not None:
            needed.update(dict.fromkeys(columns(spec.sample.where)))
        if shifts(spec):
            needed.update(dict.fromkeys((spec.panel.unit, spec.panel.time)))
        if spec.lp and spec.lp.clean:
            needed[spec.lp.clean] = None
        try:
            relation = load(self._source, ArrayEngine(), list(needed))
            self._integer_columns = {c for c, v in relation.items() if getattr(v.dtype, "kind", "O") in "biu"}
            return self._fit_arrays(relation, self._core_spec(spec), initial_compression)
        except (ImportError, KeyError, NotImplementedError, TypeError) as exc:
            logger.debug("DuckDB reads the source: %s", exc)
            self._integer_columns = None
            return None

    def _fit_arrays(self, relation, spec: ModelSpec, initial_compression) -> LinearFitResult:
        cols, levels = core_columns(relation, spec)
        del relation
        rows = [] if self.retain_compressed or self.keep_connection_open else None
        fit = json.loads(_core.fit_arrays(cols, to_json(spec), self._core_options(), rows))
        if spec.effects and self.engine == "auto":  # now for the filtered rows
            self.estimated_memory = int(fit["estimated_memory"])
        if rows is not None:
            first = len(fit["regressors"])
            for i, term in enumerate(spec.clusters, first):
                source = term.expr[1] if term.expr[0] == "col" else None
                if source in levels:
                    rows[i] = levels[source][rows[i]]
                elif source is None:
                    rows[i] = rows[i].astype(object)
                elif cols[source].dtype == bool:
                    rows[i] = rows[i].astype(bool)
        return self._read_fit(fit, spec, initial_compression, arrays=rows)

    def _fit_on_connection(self, spec, initial_compression, engine) -> LinearFitResult:
        spec = self._core_spec(spec)
        table = f"_omnireg_rows_{uuid.uuid4().hex}" if self.retain_compressed or self.keep_connection_open else None
        options = self._core_options(
            engine=engine, retain=table, n_rows=getattr(self, "_source_n_rows", None),
        )
        fit = json.loads(_core.fit(self.conn, self.table_name, to_json(spec), options))
        if "estimated_memory" in fit:
            self.estimated_memory = int(fit["estimated_memory"])
        if table is not None:
            self._live_cleanup.append(("table", table, None))
        return self._read_fit(fit, spec, initial_compression, conn=self.conn, table=table)

    def _read_fit(self, fit: Dict[str, Any], spec: ModelSpec, initial_compression, **rows) -> LinearFitResult:
        """Copy what the core reports to the estimator."""
        self._warn_nonfinite(fit["n_dropped_nonfinite"])
        for text in fit["warnings"]:
            if "non-finite transformed values" not in text:
                warnings.warn(text, UserWarning, stacklevel=2)

        self.resolved_engine = fit["engine"]
        self.n_obs = self.n_compression_base_rows = fit["n_obs"]
        self.n_compressed_rows = fit["n_patterns"]
        if "expanded" in fit:
            self.covariates, instruments = fit["expanded"]
            if self._is_iv:
                self.exogenous_vars, self.instrument_vars, self.covariates = self.covariates, instruments, []
        self.n_rows_dropped_singletons = fit["n_dropped_singletons"]
        if spec.effects:
            self.demean_method = fit["method"]
            self.map_iterations = int(fit["method"] != "mundlak")
            self._converged = True
            self._k_fe = fit["k_fe"]
            self._fe_nesting_cache = (fit["k_fe_nested"], fit["n_fe_fully_nested"])
        if fit["distinct_ratio"] is None:
            self.resolved_compression = self.compression
        else:
            self.compression = self.resolved_compression = None if fit["distinct_ratio"] <= 0.75 else -1
            self.round_strata = None
            self.metadata["compression_sample_ratio"] = fit["distinct_ratio"]
        if spec.effects and initial_compression is None and fit["method"] != "mundlak":
            self._maybe_warn_low_compression([t.name for t in spec.exogenous])

        outcome, clusters = spec.outcomes[0].name, [t.name for t in spec.clusters]
        if self.retain_compressed or self.keep_connection_open:
            retained = _RetainedRows(outcome, fit["regressors"], clusters, self._analytic, **rows)
            self._finalize_retention(retained, outcome, fit["regressors"], clusters)

        return self._linear_result(fit)

    def _linear_result(self, fit: Dict[str, Any]) -> LinearFitResult:
        """One equation of the core's report."""
        vcov = meta = None
        if fit["vcov"] is not None:
            names = fit["coef_names"]
            vcov = np.array(fit["vcov"], dtype=np.float64).reshape(len(names), len(names))
            meta = {key: value for key, value in fit["vcov_meta"].items() if value is not None}
            meta.setdefault("ssc", np.nan)
            if meta["vcov_type"] == "iid":
                meta.setdefault("sigma2", np.nan)
            meta["ssc_kfixef"] = self.vcov_spec.ssc.k_fixef
        coefficients: List[float] = fit["coefficients"]
        return LinearFitResult(
            np.array(coefficients, dtype=np.float64), fit["coef_names"], fit["dropped_collinear"], vcov, meta,
            fit["se_type"], fit["n_obs"],
            {name: np.nan if value is None else value for name, value in fit["fit_stats"].items()},
            {k: list(v) for k, v in (fit.get("factor_terms") or {}).items()},
            fit.get("aggregates") or {},
        )
