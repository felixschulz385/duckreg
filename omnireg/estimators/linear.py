"""Everything around a fit that all estimators share: options, choice of the engine, retained rows."""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.duckdb_engine import DuckDBEngine, _has_sql, _source_relation_sql
from ..core.loaders import row_count
from ..core.session import duckdb_memory_budget
from ..core.spec import ModelSpec, Term, from_formula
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
        engine: str = "numpy",
        remove_singletons: bool = True,
        vcov_spec: Optional[VcovSpec] = None,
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

    def fit_vcov(self, se_method: str = SEMethod.HC1):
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
        y_sql = self.formula.outcomes[0].sql_name if self.formula is not None else outcome
        mean_y = np.asarray(p["values"][outcome], dtype=np.float64)
        wss_y = np.asarray(p["within"][outcome], dtype=np.float64)
        data[f"sum_{y_sql}"] = n * mean_y
        data[f"sum_{y_sql}_sq"] = wss_y + n * (mean_y ** 2)
        data[f"sum_{y_sql}_wss"] = wss_y
        return pd.DataFrame(data)

    def _explicit_engine(self) -> Optional[str]:
        return None if self.engine == "auto" else self.engine

    def _source_row_count(self) -> int:
        n_rows = getattr(self, "_source_n_rows", None)
        if n_rows is None:
            n_rows = row_count(self._source)
        if n_rows is not None:
            return int(n_rows)
        src = _source_relation_sql(self.table_name)
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0])

    def _memory_budget(self) -> int:
        if self._conn is not None or not self._read_directly:
            limit = self.conn
        else:  # DuckDB's own default is 80% of memory
            limit = (self.duckdb_kwargs or {}).get("memory_limit") or f"{int(0.8 * detect_memory_cap())}B"
        return min(2 * 1024**3, duckdb_memory_budget(limit))

    def _can_read_directly(self, spec: ModelSpec, terms: Sequence[Term]) -> bool:
        """Whether NumPy may read the source without DuckDB, before looking at the columns."""
        sizes = [(self.duckdb_kwargs or {}).get(k) for k in ("memory_limit", "max_temp_directory_size")]
        if not self._read_directly or not all(s is None or _SIZE.fullmatch(str(s)) for s in sizes):
            return False  # DuckDB reports a wrong setting
        exprs = [t.expr for t in terms] + ([spec.sample.where] if spec.sample.where is not None else [])
        return not any(_has_sql(e) for e in exprs)

    def _choose_pooled_engine(self, n_rows: int, k_cols: int, n_clusters: int) -> str:
        self.estimated_memory = 3 * int(n_rows) * (8 * (k_cols + 2) + 8 * n_clusters)
        budget = self._memory_budget()
        return "numpy" if (n_rows < 50_000 and self.estimated_memory < budget) else "duckdb"

    def _choose_fe_engine(self, db_frame, n_rows: int, fe_names: Sequence[str], n_var_cols: int) -> str:
        if n_rows == 0:
            return "duckdb"
        fe_bytes = 8 * len(fe_names)
        if fe_names:
            try:
                col_types = {
                    row[0]: str(row[1]).upper()
                    for row in self.conn.execute(f"DESCRIBE {db_frame.table}").fetchall()
                }
                fe_bytes = sum(
                    64
                    if any(
                        t in col_types.get(db_frame.k_col[fe], "")
                        for t in ("VARCHAR", "CHAR", "TEXT", "STRING", "JSON", "BLOB", "STRUCT")
                    )
                    else 8
                    for fe in fe_names
                )
            except Exception:
                fe_bytes = 64 * len(fe_names)
        row_bytes = max(8, 8 * n_var_cols + fe_bytes)
        self.estimated_memory = 3 * n_rows * row_bytes
        budget = self._memory_budget()
        return "numpy" if self.estimated_memory < budget else "duckdb"

    def _fits_before_filtering(self, n_effects: int, n_var_cols: int) -> bool:
        """Whether even the unfiltered rows fit in memory, with every effect counted as text.

        If not, ``_choose_fe_engine`` decides on the filtered rows.
        """
        n_rows = self._source_row_count()
        self.estimated_memory = 3 * n_rows * (8 * n_var_cols + 64 * n_effects)
        return 0 < self.estimated_memory < self._memory_budget()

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
        vcov_label: str,
        clusters_arg: Tuple[str, ...],
        subset_clean: Optional[str],
        singleton_mode: str,
    ) -> ModelSpec:
        return from_formula(
            self.formula,
            vcov=vcov_label,
            clusters=clusters_arg,
            subset=subset_clean,
            singletons=singleton_mode,
        )

    def fit(self, se_method: str = SEMethod.IID):
        logger.debug("fit() START with se_method=%s", se_method)
        self._no_vcov = se_method in (SEMethod.NONE, "none")

        if isinstance(se_method, dict) or (
            self.vcov_spec is None and not self._no_vcov and se_method is not None
        ):
            self.vcov_spec = VcovSpec.build(
                se_method=se_method,
                has_fixef=bool(self.fe_cols),
                is_iv=self._is_iv,
                has_cluster_col=bool(self.cluster_col),
            )
        elif self.vcov_spec is not None and not self._no_vcov:
            effective = self.vcov_spec.vcov_detail
            if effective not in (SEMethod.IID, SEMethod.HC1, SEMethod.CRV1, "HC2", "HC3", "hetero"):
                raise VcovTypeNotSupportedError(
                    f"Unsupported se_method '{effective}'. "
                    "Supported types: iid, hetero, HC1, HC2, HC3, CRV1, none."
                )

        vcov_spec = self.vcov_spec
        if not self._no_vcov and vcov_spec is None:
            vcov_spec = self.vcov_spec = VcovSpec.build(
                SEMethod.HC1, has_fixef=bool(self.fe_cols), is_iv=self._is_iv
            )
        if vcov_spec is not None and vcov_spec.is_clustered and not vcov_spec.cluster_vars:
            if not self.cluster_col:
                raise ValueError("CRV1 needs a cluster variable, e.g. {'CRV1': 'cluster_col'}.")
            vcov_spec = self.vcov_spec = replace(vcov_spec, cluster_vars=[self.cluster_col])

        clusters_arg = tuple(vcov_spec.cluster_vars or ()) if vcov_spec is not None else ()
        if vcov_spec is not None:
            self.ssc_config = vcov_spec.ssc.to_dict()
        vcov_label = vcov_spec.vcov_detail if vcov_spec is not None else SEMethod.HC1
        subset_clean = self.subset.strip() or None if self.subset is not None else None
        singleton_mode = "keep" if not self.remove_singletons else self.singleton_pruning
        spec = self._build_spec(vcov_label, clusters_arg, subset_clean, singleton_mode)

        fe_names = tuple(t.name for t in spec.effects)
        clusters = tuple(t.name for t in spec.clusters)
        if vcov_spec is not None and vcov_spec.is_clustered and list(clusters) != list(vcov_spec.cluster_vars or ()):
            vcov_spec = self.vcov_spec = replace(vcov_spec, cluster_vars=list(clusters))
        all_keys = tuple(dict.fromkeys([*fe_names, *clusters, *(p.name for _, p in spec.nested)]))
        all_terms = _dedupe_terms([
            *spec.outcomes,
            *spec.exogenous,
            *spec.endogenous,
            *spec.instruments,
            *spec.mediators,
            *spec.effects,
            *spec.clusters,
            *(parent for _, parent in spec.nested),
        ])
        # the numeric right-hand side: absorbed, fetched and kept together
        cov_names = tuple(dict.fromkeys(
            t.name for t in (*spec.exogenous, *spec.endogenous, *spec.instruments, *spec.mediators)
        ))

        explicit = self._explicit_engine()
        was_auto = explicit is None
        initial_compression = self.compression

        succeeded = False
        try:
            fit_res, engine_name = self._fit_ols_or_demean(
                spec, all_terms, all_keys, cov_names, fe_names, clusters, explicit, was_auto, initial_compression,
            )

            self.point_estimate = fit_res.coefficients
            self.coef_names_ = fit_res.coef_names
            self.dropped_collinear = fit_res.dropped_collinear
            self.vcov = fit_res.vcov
            self.vcov_meta = fit_res.vcov_meta
            self._se_type = fit_res.se_type
            self.resolved_engine = engine_name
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

    def _fit_ols_or_demean(
        self,
        spec: ModelSpec,
        all_terms: List[Term],
        all_keys: Tuple[str, ...],
        cov_names: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        explicit: Optional[str],
        was_auto: bool,
        initial_compression: Any,
    ) -> Tuple[LinearFitResult, str]:
        is_fe = bool(fe_names)
        pre_prepared_db_frame = None
        direct = explicit != "duckdb" and self._can_read_directly(spec, all_terms)

        if explicit is not None:
            engine_name = explicit
        elif is_fe and direct and self._fits_before_filtering(len(fe_names), len(cov_names) + 1):
            engine_name = "numpy"
        elif is_fe:
            direct = False
            db_engine = DuckDBEngine(self.conn)
            pre_prepared_db_frame = db_engine.prepare(self.table_name, all_terms, spec.sample.where, all_keys)
            self._live_cleanup.append(("frame", pre_prepared_db_frame, db_engine))
            self._warn_nonfinite(pre_prepared_db_frame.n_nonfinite)
            n_rows = db_engine.count(pre_prepared_db_frame)
            if n_rows == 0:
                self.n_obs = 0
                self._raise_if_no_observations()
            engine_name = self._choose_fe_engine(
                pre_prepared_db_frame, n_rows, fe_names, len(cov_names) + 1
            )
            if engine_name == "duckdb":
                db_engine.drop(pre_prepared_db_frame)
        else:
            n_rows = self._source_row_count()
            engine_name = self._choose_pooled_engine(
                n_rows, len(cov_names) + int(spec.intercept), len(clusters)
            )

        if engine_name == "numpy":
            try:
                return (
                    self._run_in_memory(
                        direct, spec, all_terms, all_keys, initial_compression, pre_prepared_db_frame
                    ),
                    "numpy",
                )
            except MemoryError:
                if not was_auto:
                    raise
                self._cleanup_tracked(keep_retained=False)
                self._integer_columns = None
                self.metadata["numpy_memory_fallback"] = True
                self.compression = initial_compression

        return self._run_in_duckdb(spec, initial_compression), "duckdb"

    def _finalize_retention(self, retained, outcome: str, regressors: Sequence[str], clusters: Sequence[str]) -> None:
        if self.retain_compressed:
            self._df_compressed = self._build_df_compressed(retained, outcome, regressors, clusters)
            self._data_fetched = True
            retained.drop()
        else:
            self._retained_state = (retained, outcome, tuple(regressors), tuple(clusters))
