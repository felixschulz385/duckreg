"""Base estimator class for all DuckDB-based estimators"""
import logging
import sys
import warnings
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

import duckdb
import numpy as np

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
        check_interval: int = 2,
        convergence_sample: float = 1.0,
        min_iterations_before_check: int = 5,
        check_interval_growth: bool = True,
        max_check_interval: int = 25,
        singleton_pruning: str = "iterative",
        fe_order: str = "input",
        drop_constant_variables: bool = False,
        residual_type: str = "DOUBLE",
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
        self.check_interval = check_interval
        self.convergence_sample = convergence_sample
        self.min_iterations_before_check = min_iterations_before_check
        self.check_interval_growth = check_interval_growth
        self.max_check_interval = max_check_interval
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables
        if residual_type == "FLOAT":
            warnings.warn(
                "residual_type='FLOAT' is deprecated and will be removed: on DuckDB it only "
                "rounds the inputs to float32 and gains nothing.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.residual_type = residual_type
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
        
        self._init_connection()

    @property
    def _effective_cluster_col(self) -> Optional[str]:
        """Cluster column resolved from explicit cluster_col or vcov_spec.cluster_vars."""
        if getattr(self, "cluster_col", None):
            return self.cluster_col
        vcov_spec = getattr(self, "vcov_spec", None)
        if (
            vcov_spec is not None
            and vcov_spec.is_clustered
            and vcov_spec.cluster_vars
        ):
            return vcov_spec.cluster_vars[0]
        return None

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
        eff_cluster = getattr(self, "_effective_cluster_col", None)
        if eff_cluster:
            reserved.add(eff_cluster)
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

    def close(self):
        """Release DuckDB resources. Safe to call more than once."""
        if self._closed:
            return
        conn = self.conn
        if conn is not None:
            try:
                self._cleanup_internal_objects()
            finally:
                try:
                    conn.close()
                finally:
                    self.conn = None
                    self._closed = True
        if (
            self._cleanup_db
            and not self.keep_connection_open
            and self.db_name
            and self.db_name != ":memory:"
        ):
            from pathlib import Path
            for suffix in ("", ".wal"):
                try:
                    Path(f"{self.db_name}{suffix}").unlink(missing_ok=True)
                except OSError:
                    pass
            import shutil
            shutil.rmtree(f"{self.db_name}.tmp", ignore_errors=True)  # spill directory of a file-backed db
        if getattr(self, "_cleanup_temp_dir", None) and not self.keep_connection_open:
            import shutil
            shutil.rmtree(self._cleanup_temp_dir, ignore_errors=True)

    def _cleanup_internal_objects(self):
        """Drop scratch objects created by an estimator before closing."""
        if self.conn is None:
            return
        names = {
            getattr(self, "_COMPRESSED_VIEW", None),
            getattr(self, "_STAGING_TABLE", None),
            getattr(self, "_DEMEANED_STAGING", None),
            getattr(self, "_DEMEAN_VIEW", None),
            getattr(self, "_FIT_VIEW", None),
            "_fs_view", "_fs_demean_view", "_fs_first_stage_norm",
            "demeaned_data", "design_matrix", "_numpy_demeaned_data",
            "_iv_staging", "_duckfe_staging", "_demeaned_staging",
            "_demeaned_staging_fit", "_mediation_demeaned", "_mediation_fit",
            "iv_compressed", "_resid_store", "_singleton_work",
            "_singleton_next", "_numpy_iv_demeaned",
        }
        for name in filter(None, names):
            for kind in ("VIEW", "TABLE"):
                try:
                    self.conn.execute(f'DROP {kind} IF EXISTS "{name}"')
                except Exception:
                    pass

    def _init_connection(self):
        """Initialize DuckDB connection."""
        self.conn = duckdb.connect(self.db_name)
        # Row order is never relied on (fetches use ORDER BY / explicit codes); lets staging and window
        # operators stream instead of buffering to keep insertion order. User config below may override.
        self.conn.execute("SET preserve_insertion_order = false")
        self._apply_duckdb_config(self.duckdb_kwargs)

    def _apply_duckdb_config(self, config: Optional[Dict[str, Any]]):
        """Apply DuckDB configuration settings"""
        if config:
            for key, value in config.items():
                self.conn.execute(f"SET {key} = '{value}'")

    def _log_state(self, tag: str) -> None:
        """DEBUG-only: process RSS plus DuckDB memory and spill size at a pipeline stage."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
            mem = self.conn.execute("SELECT coalesce(sum(memory_usage_bytes),0) FROM duckdb_memory()").fetchone()[0]
            tmp = self.conn.execute("SELECT coalesce(sum(size),0) FROM duckdb_temporary_files()").fetchone()[0]
            logger.debug("state[%s]: peak_rss=%.0fMB duckdb_mem=%.0fMB spill=%.0fMB",
                         tag, rss, mem / 2**20, tmp / 2**20)
        except Exception as exc:
            logger.debug("state[%s]: unavailable (%s)", tag, exc)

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
            for setting in ("threads", "memory_limit", "max_temp_directory_size"):
                try:
                    self.metadata[setting] = self.conn.execute(
                        f"SELECT current_setting('{setting}')"
                    ).fetchone()[0]
                except Exception:
                    pass
            if self.retain_compressed:
                try:
                    if hasattr(self, "_ensure_data_fetched"):
                        try:
                            self._ensure_data_fetched(force=True)
                        except TypeError:
                            self._ensure_data_fetched()
                    elif hasattr(type(self), "df_compressed"):
                        _ = self.df_compressed
                except Exception as exc:
                    logger.debug("No materialized compressed relation to retain: %s", exc)
            elif hasattr(self, "_df_compressed"):
                self._df_compressed = None
                self._data_fetched = False
            if transformer is not None and hasattr(transformer, "_frame"):
                transformer._frame = None
            eq_data = getattr(self, "_eq_data", None)
            if isinstance(eq_data, dict):
                for eq in eq_data.values():
                    if isinstance(eq, dict):
                        eq["X"] = None
                        eq["y"] = None
                        eq["cluster_ids"] = None
            if not self.retain_compressed:
                self._release_numpy_state()
            # IV and mediation keep observation-sized working arrays only until
            # all requested covariance calculations have finished.
            for name in ("_y", "_X_fitted", "_X_actual", "_Z", "_weights", "_cluster_ids"):
                if hasattr(self, name):
                    setattr(self, name, None)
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
                effective, None, has_fixef=has_fixef, is_iv=is_iv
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
        budget = min(2 * 1024**3, self._duckdb_memory_budget())
        self.fitter = self.resolved_fitter = "numpy" if self.estimated_memory < budget else "duckdb"

    def _resolve_compression_if_needed(self):
        """Resolve automatic compression from a bounded deterministic sample."""
        if self.compression != "auto":
            self.resolved_compression = self.compression
            return
        if not getattr(self, "_supports_compression", True):
            self.compression = self.resolved_compression = -1
            self.round_strata = None
            return
        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        result_table = getattr(self, "_result_table", None)
        transformer = getattr(self, "_transformer", None)
        cluster = getattr(self, "_effective_cluster_col", None)

        if result_table is not None and transformer is not None and formula is not None:
            # Sample the post-demeaning table so discrete raw covariates that
            # become continuous after FE absorption do not trigger a futile GROUP BY.
            rhs_sql = [
                v.sql_name for v in formula.covariates if not v.is_intercept()
            ] + [i.sql_name for i in formula.interactions]
            keys = [transformer.residual_column_name(c) for c in rhs_sql]
            if cluster:
                keys.append(getattr(transformer, "cluster_col", cluster))
            sample_source = result_table
            where = ""
        else:
            keys = []
            if formula is not None:
                keys.extend(
                    v.sql_name for v in formula.covariates if not v.is_intercept()
                )
            if cluster:
                keys.append(cluster)
            sample_source = self.table_name
            where = self._build_where_clause(getattr(self, "subset", None))

        # Intercept-only specifications have a single exact stratum.
        if not keys:
            resolved = None
            ratio = 0.0
        else:
            from ..utils.formula_parser import quote_identifier
            aliases = [f"__k{i}" for i in range(len(keys))]
            projection = ", ".join(
                f"{quote_identifier(key)} AS {alias}" for key, alias in zip(keys, aliases)
            )
            distinct = ", ".join(aliases)
            query = f"""
                WITH sampled AS (
                    SELECT {projection} FROM {sample_source}
                    {where}
                    USING SAMPLE reservoir(100000 ROWS) REPEATABLE ({int(self.seed)})
                )
                SELECT
                    (SELECT COUNT(*) FROM (SELECT DISTINCT {distinct} FROM sampled)),
                    (SELECT COUNT(*) FROM sampled)
            """
            try:
                distinct_n, sample_n = self.conn.execute(query).fetchone()
                ratio = float(distinct_n) / sample_n if sample_n else 0.0
            except Exception:
                # Expression-heavy formulas are resolved against transformed
                # columns later; disabling grouping remains exact and safe.
                ratio = 1.0
            resolved = None if ratio <= 0.75 else -1
        self.compression = self.resolved_compression = resolved
        self.round_strata = None
        self.metadata["compression_sample_ratio"] = ratio

    def _duckdb_memory_budget(self) -> int:
        """Return forty percent of DuckDB's effective memory limit."""
        try:
            raw = self.conn.execute("SELECT current_setting('memory_limit')").fetchone()[0]
            units = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
                     "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}
            parts = str(raw).upper().replace(" ", "").rstrip("B")
            import re
            match = re.fullmatch(r"([0-9.]+)([KMGT]?I?)", parts)
            if match:
                suffix = (match.group(2) + "B") if match.group(2) else "B"
                return int(float(match.group(1)) * units[suffix] * 0.4)
        except Exception:
            pass
        return 2 * 1024**3

    def _resolve_demean_backend(
        self,
        source_table: str,
        fe_sql_names: List[str],
        n_var_cols: int,
        where_clause: str = "",
        n_rows: Optional[int] = None,
    ) -> str:
        """Choose 'numpy' or 'duckdb' demean backend based on projected memory."""
        backend = self.demean_backend
        if backend != "auto":
            self.resolved_demean_backend = backend
            return backend

        if n_rows is None:
            try:
                n_rows = int(
                    self.conn.execute(
                        f"SELECT COUNT(*) FROM {source_table} {where_clause}"
                    ).fetchone()[0]
                )
            except Exception:
                self.resolved_demean_backend = "duckdb"
                return "duckdb"

        # Budget string/JSON FE columns at ~64 B/row instead of 8 B/row.
        fe_bytes = 8 * len(fe_sql_names)
        if fe_sql_names:
            try:
                col_types = {
                    row[0]: str(row[1]).upper()
                    for row in self.conn.execute(
                        f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {source_table})"
                    ).fetchall()
                }
                fe_bytes = sum(
                    64
                    if any(
                        t in col_types.get(fe, "")
                        for t in ("VARCHAR", "CHAR", "TEXT", "STRING", "JSON", "BLOB")
                    )
                    else 8
                    for fe in fe_sql_names
                )
            except Exception:
                fe_bytes = 64 * len(fe_sql_names)

        row_bytes = max(8, 8 * n_var_cols + fe_bytes)
        projected = 3 * int(n_rows) * row_bytes
        backend = "numpy" if projected < min(2 * 1024**3, self._duckdb_memory_budget()) else "duckdb"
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
        backend = self._resolve_demean_backend(
            source_table=source_table,
            fe_sql_names=fe_sql_names,
            n_var_cols=n_var_cols,
            where_clause=where_clause,
            n_rows=n_rows,
        )
        common = dict(
            conn=self.conn,
            table_name=source_table,
            fe_cols=fe_sql_names,
            cluster_col=cluster_col,
            remove_singletons=remove_singletons,
            fe_nesting=fe_nesting,
            carry_cols=carry_cols,
            merged_fe_component_map=merged_fe_component_map or {},
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            singleton_pruning=self.singleton_pruning,
            fe_order=self.fe_order,
            drop_constant_variables=self.drop_constant_variables,
            residual_type=self.residual_type,
        )
        if backend == "numpy":
            from ..core.transformers.numpy_demean import NumpyDemeanTransformer
            return NumpyDemeanTransformer(**common)
        from ..core.transformers import IterativeDemeanTransformer
        return IterativeDemeanTransformer(
            **common,
            check_interval=self.check_interval,
            convergence_sample=self.convergence_sample,
            min_iterations_before_check=self.min_iterations_before_check,
            check_interval_growth=self.check_interval_growth,
            max_check_interval=self.max_check_interval,
        )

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
        - Computing Mundlak means (for Mundlak approach)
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
        if hasattr(self, '_boolean_cols') and self._boolean_cols is not None:
            return self._boolean_cols
        
        all_cols = set(self.formula.get_source_columns_for_null_check())
        cols_sql = ', '.join(f"'{c}'" for c in all_cols)
        query = f"""
        SELECT column_name FROM (DESCRIBE SELECT * FROM {self.table_name})
        WHERE column_name IN ({cols_sql}) AND column_type = 'BOOLEAN'
        """
        self._boolean_cols = set(self.conn.execute(query).fetchdf()['column_name'].tolist())
        return self._boolean_cols

    def _get_float_columns(self) -> set:
        """Floating-point model columns of the source table (cached).

        A float NaN is not NULL, so ``IS NOT NULL`` keeps it and it would poison the
        stratum sums; these columns also get an ``isfinite`` filter.
        """
        if getattr(self, '_float_cols', None) is not None:
            return self._float_cols
        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        table = getattr(self, "table_name", None)
        if formula is None or table is None or self.conn is None:
            return set()
        cols_sql = ', '.join(f"'{c}'" for c in formula.get_source_columns_for_null_check())
        if not cols_sql:
            return set()
        rows = self.conn.execute(
            f"SELECT column_name FROM (DESCRIBE SELECT * FROM {table}) "
            f"WHERE column_name IN ({cols_sql}) AND column_type IN ('DOUBLE', 'FLOAT')"
        ).fetchall()
        self._float_cols = {r[0] for r in rows}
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
        from ..utils.formula_parser import quote_identifier

        formula = getattr(self, "formula", None) or getattr(self, "_formula", None)
        if formula is not None:
            where = formula.get_where_clause_sql(user_subset)
        else:
            where = f"WHERE ({user_subset})" if user_subset else ""

        # isfinite, not NOT isnan: DuckDB 2.0.1 folds isnan() to false on parquet scans
        # (column statistics exclude NaN); isfinite also drops +-inf, which poisons sums too.
        nan_checks = [f"isfinite({quote_identifier(c)})" for c in sorted(self._get_float_columns())]
        if nan_checks and where:
            where = f"{where} AND {' AND '.join(nan_checks)}"

        eff_cluster = getattr(self, "_effective_cluster_col", None)
        merged_names = (
            {mfe.sql_name for mfe in formula.merged_fes}
            | {mfe.name for mfe in formula.merged_fes}
            if formula is not None
            else set()
        )
        # Merged FE components are already null-checked via get_source_columns_for_null_check().
        if eff_cluster and eff_cluster not in merged_names:
            cluster_check = f"{quote_identifier(eff_cluster)} IS NOT NULL"
            where = f"{where} AND {cluster_check}" if where else f"WHERE {cluster_check}"
        return where

    def _compute_fe_nesting_for_table(
        self,
        table_name: str,
        fe_cols: List[str],
        cluster_col: Optional[str] = None,
    ) -> tuple:
        """Detect redundant FE dimensions (coarser parent spanned by a finer FE, or FE nested in cluster)."""
        from ..utils.formula_parser import quote_identifier

        if not fe_cols or self.conn is None:
            return 0, 0

        k_fe_nested = 0
        n_fe_fully_nested = 0
        already_nested = set()
        # Level counts are known for free after iterative demeaning; they prune scans.
        levels = getattr(getattr(self, "_transformer", None), "_fe_level_counts", None) or {}

        # (A) FE-to-FE nesting: if every fe_b maps to one fe_a, the coarser
        # parent fe_a (index j) is spanned by fe_b and is the redundant FE.
        if len(fe_cols) >= 2:
            for i, fe_b in enumerate(fe_cols):
                if i in already_nested:
                    continue
                fe_b_sql = quote_identifier(fe_b)
                for j, fe_a in enumerate(fe_cols):
                    if i == j or j in already_nested:
                        continue
                    # fe_b can only nest in fe_a if fe_a has no more levels than fe_b
                    if levels.get(fe_a, 0) > levels.get(fe_b, float("inf")):
                        continue
                    fe_a_sql = quote_identifier(fe_a)
                    row = self.conn.execute(f"""
                        SELECT MAX(cnt) AS max_a_per_b,
                               COUNT(DISTINCT a_val) AS n_levels_a
                        FROM (
                            SELECT {fe_b_sql},
                                   COUNT(DISTINCT {fe_a_sql}) AS cnt,
                                   MIN({fe_a_sql}) AS a_val
                            FROM {table_name}
                            GROUP BY {fe_b_sql}
                        ) t
                    """).fetchone()
                    if row is not None and row[0] == 1:
                        already_nested.add(j)
                        n_fe_fully_nested += 1
                        k_fe_nested += int(row[1]) if row[1] is not None else 0

        # (B) FE-to-cluster nesting: fe_b nested in the CRV cluster column.
        if cluster_col:
            cluster_sql = quote_identifier(cluster_col)
            for i, fe_b in enumerate(fe_cols):
                if i in already_nested:
                    continue
                fe_b_sql = quote_identifier(fe_b)
                row = self.conn.execute(f"""
                    SELECT MAX(cnt) AS max_c_per_b,
                           COUNT(DISTINCT {fe_b_sql}) AS n_levels_b
                    FROM (
                        SELECT {fe_b_sql}, COUNT(DISTINCT {cluster_sql}) AS cnt
                        FROM {table_name}
                        GROUP BY {fe_b_sql}
                    ) t
                """).fetchone()
                if row is not None and row[0] == 1:
                    already_nested.add(i)
                    n_fe_fully_nested += 1
                    k_fe_nested += int(row[1]) if row[1] is not None else 0

        return k_fe_nested, n_fe_fully_nested

    def _remove_singleton_observations(self, table_name: str, fe_col_sql_names: List[str]):
        """Iteratively remove observations from singleton FE groups."""
        if not self.remove_singletons or not fe_col_sql_names:
            return

        from ..utils.formula_parser import quote_identifier

        logger.debug(f"Removing singleton FE observations from {len(fe_col_sql_names)} FE groups")
        rows_before = self.conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        prev_rows = rows_before

        while prev_rows > 0:
            for fe_sql in fe_col_sql_names:
                q_fe = quote_identifier(fe_sql)
                self.conn.execute(f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT *
                FROM {table_name}
                ANTI JOIN (
                    SELECT {q_fe}
                    FROM {table_name}
                    GROUP BY {q_fe}
                    HAVING COUNT(*) < 2
                ) singletons
                USING ({q_fe})
                """)
            curr_rows = self.conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            if (
                curr_rows == prev_rows
                or len(fe_col_sql_names) == 1
                or getattr(self, "singleton_pruning", "iterative") == "one_pass"
            ):
                prev_rows = curr_rows
                break
            prev_rows = curr_rows

        self.n_rows_dropped_singletons = rows_before - prev_rows
        logger.debug(
            f"After singleton removal: {prev_rows} observations "
            f"({self.n_rows_dropped_singletons} rows removed)"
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
