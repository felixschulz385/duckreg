"""Everything around a fit that all estimators share: options, choice of the engine, retained rows."""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import _core
from ..core.loaders import row_count
from ..core.spec import ModelSpec, Term, from_formula, has_sql, to_json
from ..core.vcov import VcovSpec, VcovTypeNotSupportedError
from ..utils.formula_parser import TransformType, quote_identifier
from ..utils.resources import detect_memory_cap
from .base import DuckEstimator, SEMethod

logger = logging.getLogger(__name__)

_SIZE = re.compile(r"\s*\d+(\.\d*)?\s*([KMGT]I?)?B\s*", re.IGNORECASE)


@dataclass(frozen=True)
class LinearFitResult:
    """One fitted equation."""

    coefficients: np.ndarray
    coef_names: List[str]
    dropped_collinear: List[str]
    vcov: Optional[np.ndarray]
    vcov_meta: Optional[Dict[str, Any]]
    se_type: str
    n_obs: int
    fit_stats: Dict[str, float] = field(default_factory=dict)
    factor_terms: Dict[str, List[str]] = field(default_factory=dict)
    aggregates: Dict[str, Any] = field(default_factory=dict)


def _source_relation_sql(relation: str) -> str:
    """The relation in SQL; a name with spaces needs quotes."""
    stripped = relation.strip()
    if "(" in stripped or stripped.startswith('"') or not any(char.isspace() for char in stripped):
        return relation
    return quote_identifier(stripped)


def _dedupe_terms(terms: Sequence[Term]) -> List[Term]:
    """Deduplicate identical Term entries while preserving conflicts for prepare()."""
    seen: Dict[str, Term] = {}
    out: List[Term] = []
    for t in terms:
        prev = seen.get(t.name)
        if prev is not None and prev.expr == t.expr:
            continue
        seen[t.name] = t
        out.append(t)
    return out


class _LinearEstimator(DuckEstimator):
    """Shared by DuckRegression, DuckFE, Duck2SLS and DuckMediation; ``CoreEstimator`` adds the fit."""

    _CLUSTER_ALIAS = "__cluster__"
    _is_iv = False
    _allows_no_formula = False

    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        formula=None,
        compression: Any = "auto",
        duckdb_kwargs: dict = None,
        subset: str = None,
        engine: str = "memory",
        remove_singletons: bool = True,
        vcov_spec: Optional[VcovSpec] = None,
        weights: Optional[str] = None,
        weights_type: str = "aweights",
        panel: Optional[str] = None,
        **kwargs,
    ):
        if formula is None and not self._allows_no_formula:
            raise ValueError("Formula object is required")

        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            compression=compression,
            duckdb_kwargs=duckdb_kwargs,
            engine=engine,
            remove_singletons=remove_singletons,
            **kwargs,
        )

        self.formula = formula
        self.subset = subset
        self.vcov_spec = vcov_spec
        self.weights = weights
        self.weights_type = weights_type
        self.panel = panel
        self._analytic = weights is not None and weights_type == "aweights"
        self.ssc_config = vcov_spec.ssc.to_dict() if vcov_spec is not None else None

        if formula is not None:
            self.outcome_vars = formula.get_outcome_names()
            if not self.outcome_vars:
                raise ValueError("No outcome variables provided")
            self.covariates = [
                v.name for v in self.formula.covariates if not v.is_intercept()
            ] + [i.name for i in self.formula.interactions]
            self.strata_cols = [
                v.sql_name for v in self.formula.covariates if not v.is_intercept()
            ] + [i.sql_name for i in self.formula.interactions]
            self.fe_cols = formula.get_fe_names()
            self.has_intercept = bool(getattr(formula, "has_intercept", True))
        else:
            self.outcome_vars = []
            self.covariates = []
            self.strata_cols = []
            self.fe_cols = []
            self.has_intercept = True
        self.cluster_col = None

        self._boolean_cols: Optional[set] = None
        self.n_compressed_rows: Optional[int] = None
        self.n_compression_base_rows: Optional[int] = None
        self._results = None
        self.vcov_meta: Optional[Dict[str, Any]] = None
        self._df_compressed: Optional[pd.DataFrame] = None
        self._data_fetched: bool = False
        self._retained_state: Optional[tuple] = None
        self._live_cleanup: List[tuple] = []
        self._integer_columns: Optional[set] = None  # known when NumPy read the source itself
        self._k_fe: int = 0
        self._fe_nesting_cache: Tuple[int, int] = (0, 0)
        self.demean_method: Optional[str] = None
        self._converged: Optional[bool] = None

    def get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Return (k_fe, n_fe, k_fe_nested, n_fe_fully_nested)."""
        return (self._k_fe, len(self.fe_cols), *self._fe_nesting_cache)

    def _option_info(self) -> Dict[str, str]:
        """Entries of ``as_dict()["model_spec"]`` for weights and panel, if given."""
        out = {}
        if self.weights is not None:
            out = {"weights": self.weights.strip().removeprefix("~").strip(), "weights_type": self.weights_type}
        if self.panel is not None:
            out["panel"] = self.panel.strip().removeprefix("~").strip()
        return out

    def as_dict(self) -> Dict[str, Any]:
        result = super().as_dict()
        result["model_spec"].update(self._option_info())
        if self.vcov_meta and "n_periods" in self.vcov_meta:
            result["model_spec"]["n_periods"] = self.vcov_meta["n_periods"]
        return result

    @property
    def nobs(self) -> int:
        return getattr(self, "n_obs", 0)

    @property
    def df_compressed(self) -> Optional[pd.DataFrame]:
        if self._df_compressed is not None:
            return self._df_compressed
        if self._closed:
            raise RuntimeError(
                "Compressed data were released when fitting completed. "
                "Refit with retain_compressed=True to preserve df_compressed."
            )
        if self._retained_state is not None:
            self._df_compressed = self._build_df_compressed(*self._retained_state)
            self._data_fetched = True
        return self._df_compressed

    @df_compressed.setter
    def df_compressed(self, value: Optional[pd.DataFrame]) -> None:
        self._df_compressed = value
        self._data_fetched = value is not None

    def prepare_data(self):
        raise NotImplementedError("Use fit()")

    def compress_data(self):
        raise NotImplementedError("Use fit()")

    def estimate(self) -> np.ndarray:
        raise NotImplementedError("Use fit()")

    def fit_vcov(self, vcov: str = SEMethod.HC1):
        raise NotImplementedError("Use fit()")

    def _cleanup_tracked(self, keep_retained: bool = False) -> None:
        retained_table = self._retained_state[0].table if keep_retained and self._retained_state else None
        remaining = []
        for kind, obj, eng in reversed(self._live_cleanup):
            if kind == "table" and obj == retained_table:
                remaining.append((kind, obj, eng))
                continue
            try:
                if kind == "frame":
                    eng.drop(obj)
                elif self.conn is not None:
                    self.conn.execute(f"DROP {kind.upper()} IF EXISTS {quote_identifier(obj)}")
            except Exception:
                pass
        self._live_cleanup = list(reversed(remaining))

    def close(self):
        if self._closed:
            return
        try:
            self._cleanup_tracked(keep_retained=False)
            self._retained_state = None
        finally:
            super().close()

    def _warn_nonfinite(self, count: int) -> None:
        if count and not self._nonfinite_counted:
            self._nonfinite_counted = True
            warnings.warn(
                f"Dropped {count} row(s) with non-finite transformed values "
                "(e.g. log of zero or of a negative number).",
                UserWarning,
                stacklevel=2,
            )

    def _build_df_compressed(
        self,
        retained,
        outcome: str,
        regressors: Sequence[str],
        clusters: Sequence[str],
    ) -> pd.DataFrame:
        p = retained.patterns()
        n = p["n"]
        term_to_sql: Dict[str, str] = {}
        if self.formula is not None:
            for var in (
                *self.formula.outcomes,
                *self.formula.covariates,
                *self.formula.fixed_effects,
                *self.formula.endogenous,
                *self.formula.instruments,
                *self.formula.mediators,
            ):
                term_to_sql[var.display_name] = var.sql_name
            for inter in self.formula.interactions:
                term_to_sql[inter.name] = inter.sql_name
            for mfe in self.formula.merged_fes:
                term_to_sql[mfe.name] = mfe.sql_name

        reg_set = set(regressors)
        data: Dict[str, Any] = {}
        for r in regressors:
            data[term_to_sql.get(r, r)] = p["values"][r]
        for idx, c in enumerate(clusters):
            c_sql = term_to_sql.get(c, c)
            if c in reg_set:
                if self.fe_cols or self.compression not in (-1, None):
                    alias = self._CLUSTER_ALIAS if len(clusters) == 1 else f"__cluster_{idx}__"
                    data[alias] = p["by"][c]
            else:
                data[c_sql] = p["by"][c]

        data[self._weight_col] = n
        if "weight" in p:
            data["__omnireg_weight__" if "weight" in data else "weight"] = p["weight"]
        y_sql = self.formula.outcomes[0].sql_name if self.formula is not None else outcome
        mean_y = np.asarray(p["values"][outcome], dtype=np.float64)
        wss_y = np.asarray(p["within"][outcome], dtype=np.float64)
        data[f"sum_{y_sql}"] = n * mean_y
        data[f"sum_{y_sql}_sq"] = wss_y + n * (mean_y ** 2)
        data[f"sum_{y_sql}_wss"] = wss_y
        return pd.DataFrame(data)

    def _source_row_count(self) -> int:
        n_rows = getattr(self, "_source_n_rows", None)
        if n_rows is None:
            n_rows = row_count(self._source)
        if n_rows is None:
            src = _source_relation_sql(self.table_name)
            n_rows = self.conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
        return int(n_rows)

    def _fits_in_memory(self, spec: ModelSpec) -> bool:
        """Whether the unfiltered rows surely fit in memory, for data read without DuckDB."""
        # DuckDB's own default is 80% of memory
        limit = (self.duckdb_kwargs or {}).get("memory_limit") or f"{int(0.8 * detect_memory_cap())}B"
        fits, estimate = _core.fits_in_memory(to_json(spec), self._source_row_count(), str(limit))
        self.estimated_memory = int(estimate)
        return fits

    def _can_read_directly(self, spec: ModelSpec, terms: Sequence[Term]) -> bool:
        """Whether NumPy may read the source without DuckDB, before looking at the columns."""
        sizes = [(self.duckdb_kwargs or {}).get(k) for k in ("memory_limit", "max_temp_directory_size")]
        if not self._read_directly or not all(s is None or _SIZE.fullmatch(str(s)) for s in sizes):
            return False  # DuckDB reports a wrong setting
        exprs = [t.expr for t in terms] + ([spec.sample.where] if spec.sample.where is not None else [])
        return not any(has_sql(e) for e in exprs)

    def _maybe_warn_low_compression(self, regressors: Sequence[str]) -> None:
        if self.compression is not None or self.round_strata is not None:
            return
        if not self.n_obs or self.n_compressed_rows is None:
            return
        if (self.n_compressed_rows / self.n_obs) < 0.95:
            return
        if not self._has_likely_continuous_rhs():
            return
        logger.warning(
            "Weak FE compression after demeaning (%s strata for %s observations). "
            "If the RHS contains continuous covariates, consider setting "
            "compression to improve memory use.",
            self.n_compressed_rows,
            self.n_obs,
        )

    def _has_likely_continuous_rhs(self) -> bool:
        integer_like = {
            "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
            "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
            "BOOLEAN",
        }
        if self.formula is None:
            return True
        if self._integer_columns is not None:
            source_types = dict.fromkeys(self._integer_columns, "BIGINT")
        else:
            src = _source_relation_sql(self.table_name)
            source_types = {
                row[0]: row[1]
                for row in self.conn.execute(
                    f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {src})"
                ).fetchall()
            }
        for var in self.formula.covariates:
            if var.is_intercept():
                continue
            if var.transform != TransformType.NONE or var.is_expr():
                return True
            col_type = source_types.get(var.sql_name)
            if col_type is None or col_type.upper() not in integer_like:
                return True
        return False

    def _build_spec(
        self,
        vcov_text: str,
        subset_clean: Optional[str],
        singleton_mode: str,
    ) -> ModelSpec:
        return from_formula(
            self.formula,
            vcov=vcov_text,
            subset=subset_clean,
            singletons=singleton_mode,
            weights=self.weights,
            weights_type=self.weights_type,
            panel=self.panel,
        )

    def fit(self, vcov: str = SEMethod.IID):
        logger.debug("fit() START with vcov=%s", vcov)
        self._no_vcov = isinstance(vcov, str) and vcov.strip() == "none"

        if isinstance(vcov, dict) or (
            self.vcov_spec is None and not self._no_vcov and vcov is not None
        ):
            self.vcov_spec = VcovSpec.build(
                vcov=vcov,
                has_fixef=bool(self.fe_cols),
                is_iv=self._is_iv,
                has_cluster_col=bool(self.cluster_col),
                ssc=self.ssc_config,
                panel=self.panel,
            )
        elif self.vcov_spec is not None and not self._no_vcov:
            effective = self.vcov_spec.vcov_detail
            if effective not in (SEMethod.IID, SEMethod.HC1, SEMethod.CRV1, "HC2", "HC3", "hetero"):
                raise VcovTypeNotSupportedError(
                    f"Unsupported vcov '{effective}'. "
                    "Supported types: iid, hetero, HC1, HC2, HC3, CRV1, none."
                )

        vcov_spec = self.vcov_spec
        if not self._no_vcov and vcov_spec is None:
            vcov_spec = self.vcov_spec = VcovSpec.build(
                SEMethod.HC1, has_fixef=bool(self.fe_cols), is_iv=self._is_iv
            )
        if vcov_spec is not None and vcov_spec.is_clustered and not vcov_spec.cluster_vars:
            if not self.cluster_col:
                raise ValueError("CRV1 needs a cluster variable, e.g. '~ cluster_col'.")
            vcov_spec = self.vcov_spec = VcovSpec.build(
                f"~ {self.cluster_col}",
                has_fixef=bool(self.fe_cols),
                is_iv=self._is_iv,
                ssc=self.ssc_config,
            )

        if vcov_spec is not None:
            self.ssc_config = vcov_spec.ssc.to_dict()
        vcov_text = vcov_spec.formula if vcov_spec is not None else SEMethod.HC1
        subset_clean = self.subset.strip() or None if self.subset is not None else None
        singleton_mode = "keep" if not self.remove_singletons else self.singleton_pruning
        spec = self._build_spec(vcov_text, subset_clean, singleton_mode)
        all_terms = _dedupe_terms([
            *spec.outcomes,
            *spec.exogenous,
            *spec.endogenous,
            *spec.instruments,
            *spec.mediators,
            *spec.effects,
            *spec.clusters,
            *(parent for _, parent in spec.nested),
            *([spec.weights.term] if spec.weights else []),
        ])
        initial_compression = self.compression

        succeeded = False
        try:
            fit_res = self._fit_in_core(spec, all_terms, initial_compression)

            self.point_estimate = fit_res.coefficients
            self.coef_names_ = fit_res.coef_names
            self.dropped_collinear = fit_res.dropped_collinear
            self.vcov = fit_res.vcov
            self.vcov_meta = fit_res.vcov_meta
            self.fit_stats = fit_res.fit_stats
            self.factor_terms = fit_res.factor_terms
            self.aggregates = fit_res.aggregates
            self._se_type = fit_res.se_type
            if self.n_obs:
                comp_rows = self.n_compressed_rows or self.n_obs
                self.compression_ratio = comp_rows / self.n_obs
            self.metadata.update({
                "resolved_engine": self.resolved_engine,
                "resolved_compression": self.resolved_compression,
                "estimated_memory": self.estimated_memory,
                "compression_ratio": self.compression_ratio,
                "map_iterations": self.map_iterations,
            })
            for setting in ("threads", "memory_limit", "max_temp_directory_size") if self._conn is not None else ():
                try:
                    self.metadata[setting] = self.conn.execute(
                        f"SELECT current_setting('{setting}')"
                    ).fetchone()[0]
                except Exception:
                    pass
            succeeded = True
        finally:
            self._cleanup_tracked(keep_retained=succeeded and self.keep_connection_open and not self.retain_compressed)
            if not self.keep_connection_open:
                self.close()

        logger.debug("fit() END")

    def _fit_in_core(self, spec: ModelSpec, all_terms: List[Term], initial_compression: Any) -> LinearFitResult:
        """Hand over the data as arrays if they can be read exactly without DuckDB, else the connection."""
        if self.engine != "duckdb":
            try:
                if self._can_read_directly(spec, all_terms) and (self.engine == "memory" or self._fits_in_memory(spec)):
                    fit = self._fit_source_arrays(spec, all_terms, initial_compression)
                    if fit is not None:
                        return fit
                return self._fit_on_connection(spec, initial_compression, self.engine)
            except MemoryError:
                if self.engine == "memory":
                    raise
                self._cleanup_tracked(keep_retained=False)
                self._integer_columns = None
                self.metadata["memory_fallback"] = True
                self.compression = initial_compression
        return self._fit_on_connection(spec, initial_compression, "duckdb")

    def _finalize_retention(self, retained, outcome: str, regressors: Sequence[str], clusters: Sequence[str]) -> None:
        if self.retain_compressed:
            self._df_compressed = self._build_df_compressed(retained, outcome, regressors, clusters)
            self._data_fetched = True
            retained.drop()
        else:
            self._retained_state = (retained, outcome, tuple(regressors), tuple(clusters))
