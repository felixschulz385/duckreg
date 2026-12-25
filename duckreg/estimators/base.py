"""Base estimator class for all DuckDB-based estimators"""
import logging
import warnings
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

import numpy as np

from ..core.session import (
    build_where_clause_sql,
    cleanup_internal_objects,
    close_estimator_resources,
    duckdb_memory_budget,
    get_column_names_by_type,
    log_memory_state,
    open_connection,
    release_post_fit_state,
    resolve_auto_compression,
)
from ..core.transformers.fe_prep import (
    build_demean_transformer,
    compute_fe_nesting_for_table,
    remove_singleton_observations,
    resolve_demean_backend,
)

logger = logging.getLogger(__name__)


class SEMethod:
    """Standard error computation methods"""
    IID = "iid"
    HC1 = "HC1"
    CRV1 = "CRV1"
    NONE = "none"


class _StandardErrorAccessor:
    """Callable accessor that preserves ``model.se()`` and string compatibility."""

    def __init__(self, estimator: "DuckEstimator"):
        self._estimator = estimator

    def _value(self) -> Optional[str]:
        return getattr(self._estimator, "_se_type", None)

    def __call__(self):
        results = getattr(self._estimator, "results", None)
        if results is None:
            raise ValueError("No results available. Call fit() first.")
        return results.se()

    def __str__(self) -> str:
        return self._value() or ""

    def __repr__(self) -> str:
        return repr(self._value())

    def __eq__(self, other: object) -> bool:
        return self._value() == other


class DuckEstimator(ABC):
    """Abstract base class for all DuckDB-based estimators.
    
    This provides the minimal interface that all estimators must implement,
    plus shared DuckDB connection management.
    """
    
    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        fitter: str = "auto",
        keep_connection_open: bool = False,
        compression: Any = "auto",
        round_strata: int = None,
        duckdb_kwargs: dict = None,
        remove_singletons: bool = True,
        retain_compressed: bool = False,
        demean_backend: str = "auto",
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        singleton_pruning: str = "iterative",
        fe_order: str = "input",
        drop_constant_variables: bool = False,
        collin_tol: float = 1e-12,
        cleanup_db: bool = False,
    ):
        logger.debug(f"DuckEstimator.__init__: db={db_name}, table={table_name}")
        
        self.db_name = db_name
        self.table_name = table_name
        self.seed = seed
        self.fitter = fitter
        self.keep_connection_open = keep_connection_open
        if compression is not None and round_strata is not None and compression != round_strata:
            raise ValueError(
                "compression and round_strata specify different settings. "
                "Use only one, or make them equal."
            )
        resolved_compression = compression if compression != "auto" else "auto"
        if compression is None and round_strata is not None:
            resolved_compression = round_strata
        if resolved_compression not in (None, "auto"):
            if isinstance(resolved_compression, bool) or not isinstance(resolved_compression, int) or resolved_compression < -1:
                raise ValueError(
                    f"compression must be an integer >= -1 or None, got {resolved_compression!r}"
                )
        self.compression = resolved_compression
        self.round_strata = None if resolved_compression in (-1, "auto") else resolved_compression
        self.duckdb_kwargs = duckdb_kwargs
        self.remove_singletons = remove_singletons
        self.retain_compressed = bool(retain_compressed)
        self.demean_backend = demean_backend
        self.resolved_fitter = None if fitter == "auto" else fitter
        self.resolved_compression = None if resolved_compression == "auto" else resolved_compression
        self.resolved_demean_backend = None if demean_backend == "auto" else demean_backend
        self.estimated_memory = None
        self.compression_ratio = None
        self.map_iterations = None
        self.metadata: Dict[str, Any] = {}
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables
        if collin_tol < 0:
            raise ValueError(f"collin_tol must be non-negative, got {collin_tol!r}")
        self.collin_tol = float(collin_tol)
        self.dropped_collinear: List[str] = []
        self._cleanup_db = bool(cleanup_db)
        self._closed = False
        
        # State
        self.conn: Optional[duckdb.DuckDBPyConnection] = None
        self.point_estimate: Optional[np.ndarray] = None
        self.vcov: Optional[np.ndarray] = None
        self._se_type: Optional[str] = None
        self.se = _StandardErrorAccessor(self)
        self.coef_names_: Optional[List[str]] = None
        self.n_obs: Optional[int] = None
        self.n_compression_base_rows: Optional[int] = None
        self.n_rows_dropped_singletons: int = 0
        self._cleanup_temp_dir: Optional[str] = None
        self._nonfinite_counted = False
        
        self._init_connection()

    @property
    def _effective_cluster_cols(self) -> List[str]:
        """Cluster columns resolved from vcov_spec.cluster_vars or explicit cluster_col."""
        vcov_spec = getattr(self, "vcov_spec", None)
        if (
            vcov_spec is not None
            and vcov_spec.is_clustered
            and vcov_spec.cluster_vars
        ):
            return list(vcov_spec.cluster_vars)
        if getattr(self, "cluster_col", None):
            return [self.cluster_col]
        return []

    @property
    def _effective_cluster_col(self) -> Optional[str]:
        """Primary cluster column resolved from vcov_spec or explicit cluster_col."""
        cols = self._effective_cluster_cols
        return cols[0] if cols else None

    @property
    def results(self):
        """Return fitted regression results as a RegressionResults object."""
        if getattr(self, "_results", None) is not None:
            return self._results
        if getattr(self, "point_estimate", None) is None:
            return None
        from ..core.results import RegressionResults
        vcov_meta = getattr(self, "vcov_meta", None)
        df_t = vcov_meta.get("dft") if isinstance(vcov_meta, dict) else None
        self._results = RegressionResults(
            coefficients=self.point_estimate,
            coef_names=getattr(self, "coef_names_", []),
            vcov=getattr(self, "vcov", None),
            n_obs=getattr(self, "n_obs", None),
            n_compressed=getattr(self, "n_compressed_rows", None),
            se_type=getattr(self, "_se_type", None),
            df_t=int(df_t) if df_t is not None else None,
            dropped_collinear=list(getattr(self, "dropped_collinear", []) or []),
        )
        return self._results

    @property
    def _weight_col(self) -> str:
        """Use 'count' unless a model column is named 'count'."""
        reserved = set(getattr(self, "strata_cols", []) or [])
        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        if formula is not None:
            reserved.update(formula.get_covariate_sql_names())
            reserved.update(formula.get_outcome_sql_names())
            reserved.update(formula.get_fe_sql_names())
            reserved.update(v.sql_name for v in formula.endogenous)
            reserved.update(v.sql_name for v in formula.instruments)
            reserved.update(v.sql_name for v in formula.mediators)
        reserved.update(getattr(self, "outcome_vars", []) or [])
        reserved.update(getattr(self, "covariates", []) or [])
        reserved.update(getattr(self, "_effective_cluster_cols", []) or [])
        return "__duckreg_count__" if "count" in reserved else "count"

    @property
    def compression_disabled(self) -> bool:
        """Whether row-level compression has been disabled entirely."""
        return self.compression == -1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _scratch_object_names(self) -> List[Optional[str]]:
        return [
            getattr(self, "_COMPRESSED_VIEW", None),
            getattr(self, "_STAGING_TABLE", None),
            getattr(self, "_DEMEANED_STAGING", None),
            getattr(self, "_DEMEAN_VIEW", None),
            getattr(self, "_FIT_VIEW", None),
        ]

    def close(self):
        """Release DuckDB resources. Safe to call more than once."""
        if self._closed:
            return
        try:
            close_estimator_resources(
                conn=self.conn,
                db_name=self.db_name,
                cleanup_db=self._cleanup_db,
                keep_connection_open=self.keep_connection_open,
                cleanup_temp_dir=getattr(self, "_cleanup_temp_dir", None),
                extra_names=self._scratch_object_names(),
            )
        finally:
            if self.conn is not None:
                self.conn = None
                self._closed = True

    def _cleanup_internal_objects(self):
        """Drop scratch objects created by an estimator before closing."""
        cleanup_internal_objects(self.conn, extra_names=self._scratch_object_names())

    def _init_connection(self):
        """Initialize DuckDB connection."""
        self.conn = open_connection(self.db_name, self.duckdb_kwargs)

    def _apply_duckdb_config(self, config: Optional[Dict[str, Any]]):
        """Apply DuckDB configuration settings."""
        if config and self.conn is not None:
            for key, value in config.items():
                self.conn.execute(f"SET {key} = '{value}'")

    def _log_state(self, tag: str) -> None:
        """DEBUG-only: process RSS plus DuckDB memory and spill size at a pipeline stage."""
        log_memory_state(self.conn, tag, logger)

    def fit(self, se_method: str = SEMethod.IID):
        """Main fitting method - orchestrates the estimation pipeline.
        
        Subclasses should not override this; override the individual steps instead.
        """
        logger.debug(f"fit() START with se_method={se_method}")

        self._no_vcov = se_method in (SEMethod.NONE, "none")
        # Build/update vcov_spec BEFORE prepare_data() runs so staging tables
        # include cluster columns and first-stage fits honour se_method.
        if isinstance(se_method, dict) or (
            getattr(self, "vcov_spec", None) is None
            and not self._no_vcov
            and se_method is not None
        ):
            from ..core.vcov import VcovSpec
            has_fixef = bool(getattr(self, 'fe_cols', None))
            is_iv = bool(getattr(self, 'endogenous_vars', None))
            self.vcov_spec = VcovSpec.build(
                se_method=se_method,
                has_fixef=has_fixef,
                is_iv=is_iv,
                has_cluster_col=bool(getattr(self, 'cluster_col', None)),
            )

        try:
            try:
                self.prepare_data()
            except MemoryError:
                if self.demean_backend != "auto" or self.resolved_demean_backend != "numpy":
                    raise
                self.demean_backend = self.resolved_demean_backend = "duckdb"
                self.metadata["numpy_demean_memory_fallback"] = True
                self.prepare_data()
            self._log_state('prepare_data')
            if self.n_obs is not None:
                self._raise_if_no_observations()
            self._resolve_compression_if_needed()
            # IV and mediation staging know their analytic row count before
            # building equation data, so resolve early enough to choose the
            # correct setup path. Pooled/FE models resolve after compression.
            if self.fitter == "auto" and getattr(self, "n_obs", None) is not None:
                self._resolve_fitter_if_needed()
            try:
                self.compress_data()
            except MemoryError:
                if self.demean_backend == "auto" and self.resolved_demean_backend == "numpy":
                    self.demean_backend = self.resolved_demean_backend = "duckdb"
                    self.metadata["numpy_demean_memory_fallback"] = True
                    self.compress_data()
                elif getattr(self, "_fitter_was_auto", False) and self.resolved_fitter == "numpy":
                    self._release_numpy_state()
                    self.fitter = self.resolved_fitter = "duckdb"
                    self.metadata["numpy_memory_fallback"] = True
                    self.compress_data()
                else:
                    raise
            self._log_state('compress_data')
            self._raise_if_no_observations()
            self._resolve_fitter_if_needed()
            try:
                self.point_estimate = self.estimate()
            except MemoryError:
                if self.fitter != "numpy" or self.resolved_fitter != "numpy" or not getattr(self, "_fitter_was_auto", False):
                    raise
                self._release_numpy_state()
                self.fitter = self.resolved_fitter = "duckdb"
                self.metadata["numpy_memory_fallback"] = True
                self._prepare_duckdb_fallback()
                self.point_estimate = self.estimate()
            self._log_state('estimate')
            self._compute_standard_errors(se_method)
            self._log_state('standard_errors')
            transformer = getattr(self, "_transformer", None) or getattr(self, "_demean_transformer", None)
            self.map_iterations = getattr(transformer, "n_iterations", None)
            if self.n_obs:
                compressed_rows = getattr(self, "n_compressed_rows", None) or self.n_obs
                self.compression_ratio = compressed_rows / self.n_obs
            self.metadata.update({
                "resolved_fitter": self.resolved_fitter,
                "resolved_compression": self.resolved_compression,
                "resolved_demean_backend": self.resolved_demean_backend,
                "estimated_memory": self.estimated_memory,
                "compression_ratio": self.compression_ratio,
                "map_iterations": self.map_iterations,
            })
            release_post_fit_state(self, transformer, logger)
        finally:
            if not self.keep_connection_open:
                self.close()
        
        logger.debug(f"fit() END")

    def _compute_standard_errors(self, se_method: str):
        """Dispatch standard error computation based on method"""
        # When vcov_spec is set (via duckreg API), derive the effective method from it.
        # This ensures the parsed VcovSpec is used rather than the string fallback.
        if getattr(self, "_no_vcov", False):
            self.vcov = None
            self._se_type = SEMethod.NONE
            return
        vcov_spec = getattr(self, 'vcov_spec', None)
        effective = vcov_spec.vcov_detail if vcov_spec is not None else se_method

        # For string se_method (not dict), ensure vcov_spec is built so all
        # subclasses (DuckLinearModel, Duck2SLS) can read self.vcov_spec in
        # their fit_vcov implementations.
        if vcov_spec is None and effective not in (SEMethod.NONE, None):
            from ..core.vcov import VcovSpec
            has_fixef = bool(getattr(self, 'fe_cols', None))
            is_iv     = bool(getattr(self, 'endogenous_vars', None))
            self.vcov_spec = VcovSpec.build(
                effective, None, has_fixef=has_fixef, is_iv=is_iv,
                has_cluster_col=bool(getattr(self, 'cluster_col', None)),
            )

        if effective == SEMethod.NONE:
            logger.debug("Skipping standard error computation")
        elif effective in (SEMethod.IID, SEMethod.HC1, SEMethod.CRV1,
                           'HC2', 'HC3', 'hetero', 'iid'):
            logger.debug(f"Computing {effective} standard errors")
            self.fit_vcov(effective)
        else:
            from ..core.vcov import VcovTypeNotSupportedError
            raise VcovTypeNotSupportedError(
                f"Unsupported se_method '{effective}'. "
                "Supported types: iid, hetero, HC1, HC2, HC3, CRV1, none."
            )

    def _resolve_fitter_if_needed(self):
        if self.fitter != "auto":
            self.resolved_fitter = self.fitter
            return
        self._fitter_was_auto = True
        rows = int(getattr(self, "n_compressed_rows", None) or getattr(self, "n_obs", 0) or 0)
        k = max(1, int(getattr(self, "_get_n_coefs", lambda: 1)()))
        cluster_cols = len(getattr(getattr(self, "vcov_spec", None), "cluster_vars", []) or [])
        self.estimated_memory = 3 * rows * (8 * (k + 2) + 8 * cluster_cols)
        uncompressed = self.compression_disabled or not getattr(self, "_supports_compression", True)
        if (
            uncompressed
            and rows >= 50_000
            and getattr(self, "_prefer_duckdb_when_uncompressed", False)
        ):
            self.fitter = self.resolved_fitter = "duckdb"
            return
        budget = min(2 * 1024**3, self._duckdb_memory_budget())
        self.fitter = self.resolved_fitter = "numpy" if self.estimated_memory < budget else "duckdb"

    def _resolve_compression_if_needed(self):
        """Resolve automatic compression from a bounded deterministic sample."""
        resolve_auto_compression(self)

    def _duckdb_memory_budget(self) -> int:
        """Return forty percent of DuckDB's effective memory limit."""
        return duckdb_memory_budget(self.conn)

    def _resolve_demean_backend(
        self,
        source_table: str,
        fe_sql_names: List[str],
        n_var_cols: int,
        where_clause: str = "",
        n_rows: Optional[int] = None,
    ) -> str:
        """Choose 'numpy' or 'duckdb' demean backend based on projected memory."""
        backend, projected = resolve_demean_backend(
            conn=self.conn,
            source_table=source_table,
            fe_sql_names=fe_sql_names,
            n_var_cols=n_var_cols,
            demean_backend=self.demean_backend,
            where_clause=where_clause,
            n_rows=n_rows,
        )
        if projected is not None:
            self.estimated_memory = projected
        self.resolved_demean_backend = backend
        return backend

    def _build_demean_transformer(
        self,
        source_table: str,
        fe_sql_names: List[str],
        n_var_cols: int,
        cluster_col: Optional[str] = None,
        remove_singletons: bool = True,
        fe_nesting: Optional[List] = None,
        carry_cols: Optional[List[str]] = None,
        merged_fe_component_map: Optional[Dict] = None,
        where_clause: str = "",
        n_rows: Optional[int] = None,
    ):
        """Resolve demean backend and instantiate the matching FE transformer."""
        transformer, backend, projected = build_demean_transformer(
            conn=self.conn,
            source_table=source_table,
            fe_sql_names=fe_sql_names,
            n_var_cols=n_var_cols,
            demean_backend=self.demean_backend,
            cluster_col=cluster_col,
            remove_singletons=remove_singletons,
            fe_nesting=fe_nesting,
            carry_cols=carry_cols,
            merged_fe_component_map=merged_fe_component_map,
            where_clause=where_clause,
            n_rows=n_rows,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            singleton_pruning=self.singleton_pruning,
            fe_order=self.fe_order,
            drop_constant_variables=self.drop_constant_variables,
        )
        if projected is not None:
            self.estimated_memory = projected
        self.resolved_demean_backend = backend
        return transformer

    def _release_numpy_state(self):
        for name in ("_numpy_X", "_numpy_y", "_numpy_weights", "_numpy_cluster_ids",
                     "_numpy_sum_y_sq", "_numpy_within_ss"):
            setattr(self, name, None)

    def _prepare_duckdb_fallback(self):
        """Hook called if estimate() falls back from NumPy to DuckDB on MemoryError."""
        pass

    # -------------------------------------------------------------------------
    # Abstract methods - must be implemented by subclasses
    # -------------------------------------------------------------------------

    @abstractmethod
    def prepare_data(self):
        """Prepare data tables for estimation.
        
        This may include:
        - Creating design matrices
        - Running first-stage regressions (for IV)
        - Absorbing fixed effects (via demeaning)
        """
        pass

    @abstractmethod
    def compress_data(self):
        """Compress data for efficient estimation.
        
        Creates aggregated views/tables with sufficient statistics.
        """
        pass

    @abstractmethod
    def estimate(self) -> np.ndarray:
        """Estimate model coefficients.
        
        Returns:
            Array of coefficient estimates
        """
        pass

    @abstractmethod
    def fit_vcov(self, se_method: str = SEMethod.HC1):
        """Compute variance-covariance matrix."""
        pass

    # -------------------------------------------------------------------------
    # Common utility methods
    # -------------------------------------------------------------------------

    def _get_boolean_columns(self) -> set:
        """Get boolean columns from source table (cached)."""
        if getattr(self, "_boolean_cols", None) is None:
            self._boolean_cols = get_column_names_by_type(
                self.conn, self.table_name,
                self.formula.get_source_columns_for_null_check(), ("BOOLEAN",),
            )
        return self._boolean_cols

    def _get_float_columns(self) -> set:
        """Floating-point model columns of the source table (cached)."""
        if getattr(self, "_float_cols", None) is not None:
            return self._float_cols
        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        table = getattr(self, "table_name", None)
        if formula is None or table is None or self.conn is None:
            return set()
        self._float_cols = get_column_names_by_type(
            self.conn, table, formula.get_source_columns_for_null_check(), ("DOUBLE", "FLOAT"),
        )
        return self._float_cols

    def _get_table_columns(self, table_name: str) -> set:
        """Get column names from a table"""
        return set(
            self.conn.execute(f"SELECT column_name FROM (DESCRIBE {table_name})")
            .fetchdf()['column_name'].tolist()
        )

    def _raise_if_no_observations(self) -> None:
        """Raise an informative error when the analytic sample is empty."""
        if self.n_obs is not None and self.n_obs > 0:
            return

        reasons = ["all observations were removed before estimation"]
        if getattr(self, "n_rows_dropped_singletons", 0):
            reasons.append(
                f"singleton pruning dropped all {self.n_rows_dropped_singletons} remaining row(s)"
            )
        elif getattr(self, "fe_cols", None):
            reasons.append(
                "the combination of fixed effects, null filtering, and subset conditions left no usable rows"
            )

        detail = "; ".join(reasons)
        raise ValueError(
            "No observations remain for estimation after filtering/compression: "
            f"{detail}. Adjust the sample restrictions or disable singleton pruning "
            "if that matches the intended specification."
        )

    def _build_where_clause(self, user_subset: Optional[str] = None) -> str:
        """Build WHERE clause with NULL checks (including external cluster) and optional subset."""
        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        where = build_where_clause_sql(
            formula=formula,
            user_subset=user_subset,
            float_cols=self._get_float_columns(),
            eff_clusters=getattr(self, "_effective_cluster_cols", []) or [],
        )
        checks = formula.get_finite_checks() if formula is not None else []
        if not checks:
            return where
        finite = " AND ".join(checks)
        if not self._nonfinite_counted:  # several callers; warn once
            self._nonfinite_counted = True
            dropped = self.conn.execute(
                f"SELECT COUNT(*) FROM {self.table_name} {where} AND NOT ({finite})"
            ).fetchone()[0]
            if dropped:
                warnings.warn(
                    f"Dropped {dropped} row(s) with non-finite transformed values "
                    "(e.g. log of zero or of a negative number).",
                    UserWarning,
                    stacklevel=2,
                )
        return f"{where} AND {finite}"

    def _compute_fe_nesting_for_table(
        self,
        table_name: str,
        fe_cols: List[str],
        cluster_col: Any = None,
    ) -> tuple:
        """Detect redundant FE dimensions (coarser parent spanned by finer FE, or FE nested in cluster)."""
        transformer = getattr(self, "_transformer", None) or getattr(self, "_demean_transformer", None)
        levels = getattr(transformer, "_fe_level_counts", None) or {}
        precomputed_fe_nested = None
        same_sample = False
        if transformer is not None:
            nested_parents = getattr(transformer, "_nested_fe_parents", None)
            t_fe_cols = getattr(transformer, "fe_cols", None)
            t_n_obs = getattr(transformer, "_n_obs", None)
            same_sample = (
                table_name == getattr(transformer, "_RESULT_TABLE", None)
                or (
                    table_name == getattr(self, "_STAGING_TABLE", None)
                    and getattr(self, "n_obs", None) is not None
                    and self.n_obs == t_n_obs
                )
            )
            if (
                nested_parents is not None
                and t_fe_cols is not None
                and list(fe_cols) == list(t_fe_cols)
                and set(fe_cols) <= set(levels)
                and same_sample
            ):
                precomputed_fe_nested = nested_parents
        return compute_fe_nesting_for_table(
            conn=self.conn,
            table_name=table_name,
            fe_cols=fe_cols,
            cluster_col=cluster_col,
            level_counts=levels if same_sample else {},
            precomputed_fe_nested=precomputed_fe_nested,
        )

    def _remove_singleton_observations(self, table_name: str, fe_col_sql_names: List[str]):
        """Iteratively remove observations from singleton FE groups."""
        if not self.remove_singletons or not fe_col_sql_names:
            return
        self.n_rows_dropped_singletons = remove_singleton_observations(
            conn=self.conn,
            table_name=table_name,
            fe_col_sql_names=fe_col_sql_names,
            singleton_pruning=getattr(self, "singleton_pruning", "iterative"),
        )

    def _require_results(self):
        """Return fitted results or raise a consistent fit-first error."""
        results = getattr(self, "results", None)
        if results is None:
            raise ValueError("No results available. Call fit() first.")
        return results

    def as_dict(self) -> Dict[str, Any]:
        """Return exhaustive machine-readable model output."""
        from ..core.results import ModelSummary
        return ModelSummary.from_estimator(self).to_dict()

    def summary(
        self,
        precision: int = 4,
        include_diagnostics: bool = True,
    ) -> str:
        """Return a human-readable summary string."""
        self._require_results()
        from ..utils.summary import format_model_summary
        return format_model_summary(
            self.as_dict(),
            precision=precision,
            include_diagnostics=include_diagnostics,
        )

    def tidy(self):
        """Get results as a tidy DataFrame."""
        return self._require_results().tidy()

    def coef(self):
        """Return coefficient estimates."""
        return self._require_results().coef()

    def tstat(self):
        """Return t-statistics."""
        return self._require_results().tstat()

    def pvalue(self):
        """Return p-values."""
        return self._require_results().pvalue()

    def confint(self):
        """Return confidence intervals."""
        return self._require_results().confint()
