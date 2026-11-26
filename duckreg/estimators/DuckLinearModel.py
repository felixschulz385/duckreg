"""
Base class for linear model estimators.

This module provides the shared functionality for OLS estimators that use
either demeaning or Mundlak device for fixed effects.

Architecture:
- DuckLinearModel extends DuckEstimator
- Results containers are imported from core/results.py (Single Responsibility)
- VCOV helpers are imported from core/vcov.py (DRY)
- SQL builders are imported from core/sql_builders.py (DRY)
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, List, Dict, Any

from .base import DuckEstimator, SEMethod
from ..core.fitters.base import FitterResult
from ..core.fitters.numpy_fitter import NumpyFitter
from ..core.fitters.duckdb_fitter import DuckDBFitter, wls
from ..utils.formula_parser import cast_if_boolean, needs_quoting, quote_identifier, _make_sql_safe_name

# Import from refactored modules - Single Responsibility Principle
from ..core.results import RegressionResults, FirstStageResults
from ..core.vcov import VcovSpec
from ..utils.name_utils import build_coef_name_lists

logger = logging.getLogger(__name__)


# ============================================================================
# Base Linear Model
# ============================================================================

class DuckLinearModel(DuckEstimator):
    """Base class for single-stage linear models (OLS, Mundlak).
    
    This class handles:
    - Formula-based model specification
    - Data compression for efficient estimation
    - Coefficient estimation (numpy or duckdb)
    - Analytical VCOV computation
    
    Subclasses should override:
    - prepare_data(): Create design matrix tables
    - compress_data(): Create compressed views
    - collect_data(): Extract arrays from compressed data
    """
    
    _COMPRESSED_VIEW = "_compressed_view"
    _DUCKDB_AUTO_FETCH_MAX_ROWS = 250_000
    
    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        formula=None,
        compression: Any = "auto",
        duckdb_kwargs: dict = None,
        subset: str = None,
        fitter: str = "numpy",
        remove_singletons: bool = True,
        vcov_spec: Optional[VcovSpec] = None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        vcov_spec : VcovSpec, optional
            Fully-parsed vcov specification created once at the API boundary.
            Encapsulates the SE type, SSC configuration, and cluster info.
            When *None* (the default), each vcov method uses HC1 defaults.
        """
        if formula is None:
            raise ValueError("Formula object is required")
        
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            compression=compression,
            duckdb_kwargs=duckdb_kwargs,
            fitter=fitter,
            remove_singletons=remove_singletons,
            **kwargs,
        )
        
        self.formula = formula
        self.subset = subset
        self.vcov_spec = vcov_spec
        self.ssc_config = vcov_spec.ssc.to_dict() if vcov_spec is not None else None

        # State
        self.strata_cols: List[str] = []
        self._boolean_cols: Optional[set] = None
        self._fitter_result: Optional[FitterResult] = None
        self._data_fetched: bool = False
        self._df_compressed: Optional[pd.DataFrame] = None
        self.agg_query: Optional[str] = None
        self.n_compressed_rows: Optional[int] = None
        self.n_compression_base_rows: Optional[int] = None
        self._results: Optional[RegressionResults] = None
        self.vcov_meta: Optional[Dict[str, Any]] = None
        
        # Extract from formula
        self.outcome_vars = formula.get_outcome_names()
        self.covariates = formula.get_covariate_names()
        self.fe_cols = formula.get_fe_names()
        self.cluster_col = formula.cluster.name if formula.cluster else None
        
        if not self.outcome_vars:
            raise ValueError("No outcome variables provided")
        
        logger.debug(f"{self.__class__.__name__}: outcomes={self.outcome_vars}, "
                    f"covariates={self.covariates}, fe={self.fe_cols}, cluster={self.cluster_col}, "
                    f"fitter={fitter}")

    # -------------------------------------------------------------------------
    # Results property
    # -------------------------------------------------------------------------
    
    @property
    def results(self) -> Optional[RegressionResults]:
        """Get regression results as a RegressionResults object"""
        if self._results is not None:
            return self._results
        
        if not hasattr(self, 'point_estimate') or self.point_estimate is None:
            return None
        
        self._results = RegressionResults(
            coefficients=self.point_estimate,
            coef_names=getattr(self, 'coef_names_', []),
            vcov=getattr(self, 'vcov', None),
            n_obs=getattr(self, 'n_obs', None),
            n_compressed=self.n_compressed_rows,
            se_type=getattr(self, '_se_type', None),
        )
        return self._results

    @property
    def df_compressed(self) -> Optional[pd.DataFrame]:
        """Compressed data, fetched lazily for DuckDB-backed workflows."""
        if self._closed and self._df_compressed is None:
            raise RuntimeError(
                "Compressed data were released when fitting completed. "
                "Refit with retain_compressed=True to preserve df_compressed."
            )
        if not self._data_fetched and self.agg_query is not None and self.conn is not None:
            self._ensure_data_fetched(force=True)
        return self._df_compressed

    @df_compressed.setter
    def df_compressed(self, value: Optional[pd.DataFrame]) -> None:
        self._df_compressed = value
        self._data_fetched = value is not None

    # -------------------------------------------------------------------------
    # Shared utilities
    # -------------------------------------------------------------------------



    @property
    def _effective_cluster_col(self) -> Optional[str]:
        """Cluster column resolved from the formula *or* from ``vcov_spec``.

        When the cluster is encoded in the formula (legacy syntax), returns
        ``self.cluster_col``.  When it is supplied only via
        ``se_method={'CRV1': 'var'}`` (preferred), falls back to the first
        element of ``vcov_spec.cluster_vars``.
        """
        if self.cluster_col:
            return self.cluster_col
        if (
            self.vcov_spec is not None
            and self.vcov_spec.is_clustered
            and self.vcov_spec.cluster_vars
        ):
            return self.vcov_spec.cluster_vars[0]
        return None

    def _get_cluster_col_for_vcov(self) -> Optional[str]:
        """Get cluster column name for vcov computation.

        Returns the cluster column parsed from the formula (e.g. ``y ~ x | fe ^
        cluster``) if available.  When the cluster is specified only through
        *se_method* (e.g. ``se_method={'CRV1': 'unit'}``), the formula parser
        leaves ``self.cluster_col`` as *None* and the cluster variable lives in
        ``vcov_spec.cluster_vars``.  Fall back to that list so the duckdb and
        numpy fitters receive a non-None value and take the CRV code path.
        """
        return self._effective_cluster_col

    def _get_unit_col(self) -> Optional[str]:
        """Get unit column (first FE) for panel operations"""
        return self.fe_cols[0] if self.fe_cols else None

    def _get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Return (k_fe, n_fe, k_fe_nested, n_fe_fully_nested) for VcovContext.

        Parameters
        ----------
        k_fe : int
            Total number of absorbed fixed-effect levels across all FE
            dimensions (i.e. sum of distinct-level counts per dimension).
            Used together with ``n_fe`` to adjust :math:`N - k - G` degrees
            of freedom inside :class:`~duckreg.core.vcov.VcovContext`.
        n_fe : int
            Number of FE dimensions (i.e. ``len(fe_cols)``).
        k_fe_nested : int
            Total FE levels in fully-nested dimensions (for nonnested SSC).
        n_fe_fully_nested : int
            Number of FE dimensions fully nested within another.

        Default ``(0, 0, 0, 0)`` is correct for:

        * :class:`DuckRegression` – no fixed effects at all.
        * :class:`DuckFE` (Mundlak method) – FE parameters appear as explicit
          regressors and are already counted in ``k``; no additional DOF
          adjustment is needed.

        Must be overridden for :class:`DuckFE` (iterative demean method), where
        fixed effects are absorbed via demeaning and are *not* present in ``X``.
        """
        return 0, 0, 0, 0

    def get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Public wrapper for :meth:`_get_vcov_fe_params`.

        Returns (k_fe, n_fe, k_fe_nested, n_fe_fully_nested).
        """
        return self._get_vcov_fe_params()

    @property
    def nobs(self) -> int:
        """Number of observations (sum of weights / strata counts)."""
        return getattr(self, 'n_obs', 0)

    def _should_skip_auto_fetch(self) -> bool:
        """Whether automatic pandas materialisation should be suppressed."""
        return (
            self.fitter == "duckdb"
            and self.n_compressed_rows is not None
            and self.n_compressed_rows > self._DUCKDB_AUTO_FETCH_MAX_ROWS
        )

    def _ensure_data_fetched(self, force: bool = False):
        """Fetch compressed data to memory if not already done"""
        if self._data_fetched:
            return
        
        if self.agg_query is None:
            raise ValueError("compress_data must be called before fetching data")

        if not force and self._should_skip_auto_fetch():
            logger.debug(
                "Skipping automatic fetch of compressed data for large DuckDB FE job "
                "(n_compressed_rows=%s).",
                self.n_compressed_rows,
            )
            return
        
        self.df_compressed = self.conn.execute(
            f"SELECT * FROM {self._COMPRESSED_VIEW}"
        ).fetchdf()

    def _create_compressed_view(self):
        """Materialise compressed data as a DuckDB table.

        Using TABLE (not VIEW) means the aggregation over the source parquet
        files is executed exactly once here.  Subsequent queries (sufficient
        statistics, cluster-score residuals, data fetch for numpy fitter, …)
        all hit the already-materialised in-process table rather than
        re-scanning the source data from disk on every access.
        """
        if self.agg_query is None:
            raise ValueError("agg_query must be set before creating view")

        self.conn.execute(
            f"CREATE OR REPLACE TABLE {self._COMPRESSED_VIEW} AS {self.agg_query}"
        )
        
        result = self.conn.execute(f"""
            SELECT SUM(count) as n_obs, COUNT(*) as n_compressed 
            FROM {self._COMPRESSED_VIEW}
        """).fetchone()
        self.n_obs = int(result[0]) if result[0] else 0
        self.n_compression_base_rows = self.n_obs
        self.n_compressed_rows = int(result[1]) if result[1] else 0

    def _get_view_columns(self) -> List[str]:
        """Get column names from compressed view"""
        return self.conn.execute(
            f"SELECT column_name FROM (DESCRIBE SELECT * FROM {self._COMPRESSED_VIEW})"
        ).fetchdf()['column_name'].tolist()

    # -------------------------------------------------------------------------
    # Abstract method to be implemented by subclasses
    # -------------------------------------------------------------------------

    def collect_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract y, X, weights arrays from compressed data.
        
        Must be implemented by subclasses (DuckRegression, DuckFE).
        
        Returns:
            Tuple of (y, X, weights) arrays
        """
        raise NotImplementedError("Subclasses must implement collect_data")

    # -------------------------------------------------------------------------
    # Estimation
    # -------------------------------------------------------------------------

    def estimate(self) -> np.ndarray:
        """Estimate coefficients using WLS"""
        self._raise_if_no_observations()
        if self.fitter == "duckdb":
            return self._estimate_duckdb()
        return self._estimate_numpy()

    def _raise_if_no_observations(self) -> None:
        """Raise an informative error when the analytic sample is empty."""
        if self.n_obs is not None and self.n_obs > 0:
            return

        reasons = ["all observations were removed before estimation"]
        if self.n_rows_dropped_singletons:
            reasons.append(
                f"singleton pruning dropped all {self.n_rows_dropped_singletons} remaining row(s)"
            )
        elif self.fe_cols:
            reasons.append(
                "the combination of fixed effects, null filtering, and subset conditions left no usable rows"
            )

        detail = "; ".join(reasons)
        raise ValueError(
            "No observations remain for estimation after filtering/compression: "
            f"{detail}. Adjust the sample restrictions or disable singleton pruning "
            "if that matches the intended specification."
        )
    
    def _estimate_numpy(self) -> np.ndarray:
        """Estimate using in-memory numpy WLS"""
        self._ensure_data_fetched()
        
        y, X, n = self.collect_data(data=self.df_compressed)
        cluster_ids = self._get_cluster_ids_from_df()
        sum_y_sq = self._get_sum_y_sq_from_df()
        self._numpy_y, self._numpy_X = y, X
        self._numpy_weights, self._numpy_cluster_ids = n, cluster_ids
        self._numpy_sum_y_sq = sum_y_sq
        
        numpy_fitter = NumpyFitter(alpha=1e-8, se_type="stata")
        self._fitter_result = numpy_fitter.fit(
            X=X, y=y, weights=n,
            coef_names=getattr(self, 'coef_names_', None),
            cluster_ids=cluster_ids,
            sum_y_sq=sum_y_sq,
        )
        
        self._update_coef_names()
        return self._fitter_result.coefficients
    
    def _estimate_duckdb(self) -> np.ndarray:
        """Estimate using DuckDB sufficient statistics"""
        x_cols = self._get_x_cols_for_duckdb()
        y_col = self._get_y_col_for_duckdb()
        cluster_col = self._get_cluster_col_for_vcov()
        view_cols = self._get_view_columns()
        
        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=1e-8, se_type="stata")
        self._fitter_result = duckdb_fitter.fit(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_cols,
            y_col=y_col,
            weight_col="count",
            add_intercept=self._needs_intercept_for_duckdb(),
            cluster_col=cluster_col if cluster_col in view_cols else None
        )
        
        self._update_coef_names()

        return self._fitter_result.coefficients
    
    def _get_y_col_for_duckdb(self) -> str:
        """Get the y column name for DuckDB fitter"""
        outcome_sql_name = self.formula.get_outcome_sql_names()[0]
        col_name = f"sum_{outcome_sql_name}"
        return quote_identifier(col_name) if needs_quoting(col_name) else col_name

    def _get_x_cols_for_duckdb(self) -> List[str]:
        """Get x column names for DuckDB fitter"""
        non_intercept_sql_names = [
            var.sql_name for var in self.formula.covariates if not var.is_intercept()
        ] + [i.sql_name for i in self.formula.interactions]
        return [quote_identifier(col) if needs_quoting(col) else col for col in non_intercept_sql_names]
    
    def _needs_intercept_for_duckdb(self) -> bool:
        """Determine if DuckDBFitter should add an intercept."""
        return not self.fe_cols

    def _get_cluster_ids_from_df(self) -> Optional[np.ndarray]:
        """Get cluster IDs from compressed dataframe"""
        cluster_col = self._get_cluster_col_for_vcov()
        if cluster_col and self.df_compressed is not None and cluster_col in self.df_compressed.columns:
            return self.df_compressed[cluster_col].values
        return None

    def _get_sum_y_sq_from_df(self) -> Optional[np.ndarray]:
        """Get exact per-stratum sum(y^2) values from compressed dataframe when available."""
        if self.df_compressed is None or not self.formula.outcomes:
            return None
        sq_cols = [f"sum_{v.sql_name}_sq" for v in self.formula.outcomes]
        if not all(col in self.df_compressed.columns for col in sq_cols):
            return None
        values = self.df_compressed[sq_cols].to_numpy(dtype=np.float64)
        return values[:, 0] if values.shape[1] == 1 else values

    def _update_coef_names(self):
        """Update coefficient names from fitter result or formula.
        
        For DuckDB fitter, builds names from formula to avoid loading data.
        """
        # If we already have coef_names_, use them
        if hasattr(self, 'coef_names_') and self.coef_names_:
            pass
        # Try to get from fitter result
        elif self._fitter_result is not None and self._fitter_result.coef_names is not None:
            self.coef_names_ = self._fitter_result.coef_names
        # Build from formula for DuckDB fitter (avoids loading data)
        elif self.fitter == "duckdb":
            self.coef_names_ = self._build_coef_names_from_formula()
        
        if len(self.outcome_vars) > 1 and hasattr(self, 'coef_names_') and self.coef_names_:
            self.coef_names_ = [f"{name}:{outcome}" 
                               for outcome in self.outcome_vars 
                               for name in self.coef_names_]
    
    def _build_coef_names_from_formula(self) -> List[str]:
        """Build coefficient names from formula without loading data.
        
        Used by DuckDB fitter path to avoid memory loading.
        
        Returns:
            List of display names for coefficients
        """
        include_intercept = self._needs_intercept_for_duckdb()
        display_names, sql_names = build_coef_name_lists(
            formula=self.formula,
            fe_method='demean',  # DuckLinearModel uses demeaning by default
            include_intercept=include_intercept,
            fe_cols=None,  # No Mundlak means in base class
            is_iv=False
        )
        # Store sql_names for potential use in SQL column selection
        self._coef_sql_names = sql_names
        return display_names

    # -------------------------------------------------------------------------
    # Variance-covariance
    # -------------------------------------------------------------------------

    def fit_vcov(self, se_method: str = None):
        """Compute variance-covariance matrix using self.vcov_spec."""
        if self.fitter == "duckdb":
            self._fit_vcov_duckdb()
        else:
            self._fit_vcov_numpy()
    
    def _fit_vcov_numpy(self):
        """Compute vcov using numpy (in-memory) backend via NumpyFitter"""
        if getattr(self, "_numpy_X", None) is None:
            self._ensure_data_fetched()
            y, X, n = self.collect_data(data=self.df_compressed)
            cluster_ids = self._get_cluster_ids_from_df()
            sum_y_sq = self._get_sum_y_sq_from_df()
        else:
            y, X, n = self._numpy_y, self._numpy_X, self._numpy_weights
            cluster_ids = self._numpy_cluster_ids
            sum_y_sq = getattr(self, "_numpy_sum_y_sq", None)
        k_fe, n_fe, k_fe_nested, n_fe_fully_nested = self._get_vcov_fe_params()
        
        # Resolve vcov_spec: use stored spec or default to HC1
        vcov_spec = self.vcov_spec if self.vcov_spec is not None else VcovSpec.build('HC1', None)

        # Use NumpyFitter for vcov computation
        fitter = NumpyFitter(alpha=1e-8, se_type="stata")
        
        vcov, vcov_meta, _ = fitter.fit_vcov(
            X=X,
            y=y,
            weights=n,
            coefficients=self.point_estimate,
            cluster_ids=cluster_ids,
            vcov_spec=vcov_spec,
            coef_names=getattr(self, 'coef_names_', None),
            k_fe=k_fe,
            n_fe=n_fe,
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            existing_result=self._fitter_result,
            sum_y_sq=sum_y_sq,
        )

        self.vcov = vcov
        # Annotate meta with the SSC kfixef actually used, for inspection.
        vcov_meta['ssc_kfixef'] = vcov_spec.ssc.kfixef if vcov_spec is not None else None
        self.vcov_meta = vcov_meta
        self._se_type = vcov_meta.get('vcov_type_detail', vcov_spec.vcov_detail)
        self._results = None
        self._release_numpy_state()

    def _fit_vcov_duckdb(self):
        """Compute vcov using DuckDB (out-of-core) backend"""
        # Option B fix: _get_vcov_fe_params() is called BEFORE the early-return
        # guard so the cached result is only reused when k_fe == 0 (no FE DOF
        # correction is needed).  When k_fe > 0 (DuckFE / iterative_demean),
        # any vcov cached inside DuckDBFitter.fit() was built with k_fe=0 and
        # would underestimate SEs.  Evaluating k_fe first ensures we always fall
        # through to the full DuckDBFitter.fit_vcov() path for FE models,
        # without touching DuckDBFitter or any other module.
        k_fe, n_fe, k_fe_nested, n_fe_fully_nested = self._get_vcov_fe_params()

        # Resolve vcov_spec: use stored spec or default to HC1
        vcov_spec = self.vcov_spec if self.vcov_spec is not None else VcovSpec.build('HC1', None)

        # Only reuse the fitter's cached vcov when there are no absorbed FE
        # levels (DuckRegression / no-FE case).  For k_fe > 0 (DuckFE),
        # always recompute via fit_vcov() so the DOF correction is applied.
        if k_fe == 0 and self._fitter_result is not None and self._fitter_result.vcov is not None:
            if self._fitter_result.se_type == vcov_spec.vcov_detail or vcov_spec.vcov_detail in self._fitter_result.se_type:
                self.vcov = self._fitter_result.vcov
                self._se_type = self._fitter_result.se_type
                self._results = None
                return
        
        # Compute using DuckDB fitter
        x_cols = self._get_x_cols_for_duckdb()
        y_col = self._get_y_col_for_duckdb()
        cluster_col = self._get_cluster_col_for_vcov()
        view_cols = self._get_view_columns()
        # k_fe, n_fe, k_fe_nested, n_fe_fully_nested already resolved above
        
        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=1e-8, se_type="stata")
        vcov, vcov_meta, _ = duckdb_fitter.fit_vcov(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_cols,
            y_col=y_col,
            weight_col="count",
            add_intercept=self._needs_intercept_for_duckdb(),
            coefficients=self.point_estimate,
            cluster_col=cluster_col if cluster_col in view_cols else None,
            vcov_spec=vcov_spec,
            k_fe=k_fe,
            n_fe=n_fe,
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            existing_result=self._fitter_result,
        )

        self.vcov = vcov
        # Annotate meta with the SSC kfixef actually used, for inspection.
        vcov_meta['ssc_kfixef'] = vcov_spec.ssc.kfixef if vcov_spec is not None else None
        self.vcov_meta = vcov_meta
        self._se_type = vcov_meta.get('vcov_type_detail', vcov_spec.vcov_detail)
        self._results = None

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def _require_results(self) -> RegressionResults:
        """Return fitted results or raise a consistent fit-first error."""
        if self.results is None:
            raise ValueError("No results available. Call fit() first.")
        return self.results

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
    
    def tidy(self) -> pd.DataFrame:
        """Get results as a tidy DataFrame."""
        return self._require_results().tidy()

    def coef(self) -> pd.Series:
        """Return coefficient estimates."""
        return self._require_results().coef()

    def tstat(self) -> pd.Series:
        """Return t-statistics."""
        return self._require_results().tstat()

    def pvalue(self) -> pd.Series:
        """Return p-values."""
        return self._require_results().pvalue()

    def confint(self) -> pd.DataFrame:
        """Return confidence intervals."""
        return self._require_results().confint()
