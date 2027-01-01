"""Base estimator class for all DuckDB-based estimators"""
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

import duckdb
import numpy as np

from ..core.loaders import load
from ..core.session import (
    close_estimator_resources,
    open_connection,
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

    estimator_type = "OLS"  # shown in results
    
    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        engine: str = "auto",
        keep_connection_open: bool = False,
        compression: Any = "auto",
        round_strata: int = None,
        duckdb_kwargs: dict = None,
        remove_singletons: bool = True,
        retain_compressed: bool = False,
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
        if engine not in ("auto", "memory", "duckdb"):
            raise ValueError("engine must be 'auto', 'memory', or 'duckdb'")
        self.engine = engine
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
        self.resolved_engine = None if engine == "auto" else engine
        self.resolved_compression = None if resolved_compression == "auto" else resolved_compression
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
        self._conn: Optional[duckdb.DuckDBPyConnection] = None
        self._source = None  # set by ols(); DuckDB gets it when the connection opens
        self._read_directly = False  # set by ols(): NumPy may read the source itself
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

    @property
    def conn(self) -> Optional[duckdb.DuckDBPyConnection]:
        """DuckDB connection, opened on first use; ``None`` after ``close()``."""
        if self._conn is None and not self._closed:
            self._conn = open_connection(self.db_name, self.duckdb_kwargs)
            if self._source is not None:
                load(self._source, self._conn)
        return self._conn

    @conn.setter
    def conn(self, value) -> None:
        self._conn = value

    @property
    def _effective_cluster_cols(self) -> List[str]:
        """Cluster columns resolved from vcov_spec.cluster_vars or explicit cluster_col."""
        meta = getattr(self, "vcov_meta", None) or {}
        if "formula" in meta:  # with near() or dist(), the formula with the lag that was used
            return [meta["formula"]]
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
            factor_terms=dict(getattr(self, "factor_terms", None) or {}),
            fit_stats=getattr(self, "fit_stats", {}),
            aggregates=getattr(self, "aggregates", {}),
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
        vcov_spec = getattr(self, "vcov_spec", None)
        if vcov_spec is not None and vcov_spec.terms:
            reserved.update(c for term in vcov_spec.terms for c in term)
            reserved.update(vcov_spec.value_columns)
        else:
            reserved.update(getattr(self, "_effective_cluster_cols", []) or [])
        return "__omnireg_count__" if "count" in reserved else "count"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        """Release DuckDB resources. Safe to call more than once."""
        if self._closed:
            return
        try:
            close_estimator_resources(
                conn=self._conn,
                db_name=self.db_name,
                cleanup_db=self._cleanup_db,
                keep_connection_open=self.keep_connection_open,
                cleanup_temp_dir=getattr(self, "_cleanup_temp_dir", None),
            )
        finally:
            self._conn = self._source = None
            self._closed = True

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
    def fit_vcov(self, vcov: str = SEMethod.HC1):
        """Compute variance-covariance matrix."""
        pass

    # -------------------------------------------------------------------------
    # Common utility methods
    # -------------------------------------------------------------------------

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

    def confint(self, level: float = 0.95):
        """Return confidence intervals."""
        return self._require_results().confint(level)

    def test(self, hypothesis: Optional[str] = None, level: float = 0.95):
        """Test a linear or nonlinear null hypothesis on the fitted coefficients."""
        return self._require_results().test(hypothesis, level)

    def aggregate(self, by: str = "att"):
        """Average the effects of ``sunab()`` or ``etwfe()`` in another way, see :meth:`RegressionResults.aggregate`."""
        return self._require_results().aggregate(by)
