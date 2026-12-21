"""
Base class for linear model estimators.

This module provides the shared functionality for single-stage linear OLS
estimators (pooled OLS and demeaned fixed-effects models).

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
from ..core.fitters.duckdb_fitter import DuckDBFitter
from ..utils.formula_parser import quote_identifier

# Import from refactored modules - Single Responsibility Principle
from ..core.results import RegressionResults
from ..core.vcov import VcovSpec
from ..utils.name_utils import build_coef_name_lists

logger = logging.getLogger(__name__)


# ============================================================================
# Base Linear Model
# ============================================================================

class DuckLinearModel(DuckEstimator):
    """Base class for single-stage linear models (pooled OLS, demeaned FE).
    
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
    _prefer_duckdb_when_uncompressed = True
    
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
        self.has_intercept = bool(getattr(formula, "has_intercept", True))
        self.cluster_col = None
        
        if not self.outcome_vars:
            raise ValueError("No outcome variables provided")
        
        logger.debug(f"{self.__class__.__name__}: outcomes={self.outcome_vars}, "
                    f"covariates={self.covariates}, fe={self.fe_cols}, cluster={self.cluster_col}, "
                    f"fitter={fitter}")

    # -------------------------------------------------------------------------
    # Shared utilities
    # -------------------------------------------------------------------------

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

    def _get_cluster_cols_for_vcov(self) -> List[str]:
        """Get cluster column names for vcov computation."""
        return self._effective_cluster_cols

    def _get_cluster_col_for_vcov(self) -> Optional[str]:
        """Get primary cluster column name for vcov computation."""
        cols = self._get_cluster_cols_for_vcov()
        return cols[0] if cols else None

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

    def _drop_compressed_view_if_exists(self) -> None:
        """Drop any existing TABLE or VIEW named ``self._COMPRESSED_VIEW``."""
        row = self.conn.execute(
            "SELECT table_type FROM information_schema.tables "
            "WHERE table_catalog = current_database() "
            "AND table_schema = current_schema() "
            f"AND table_name = '{self._COMPRESSED_VIEW}'"
        ).fetchone()
        if row is not None:
            drop_kw = "VIEW" if row[0] == "VIEW" else "TABLE"
            self.conn.execute(f"DROP {drop_kw} {self._COMPRESSED_VIEW}")

    def _create_compressed_view(self):
        """Materialise grouped strata as a TABLE, or expose uncompressed rows as a VIEW."""
        if self.agg_query is None:
            raise ValueError("agg_query must be set before creating view")

        self._drop_compressed_view_if_exists()
        if self.compression_disabled:
            self.conn.execute(
                f"CREATE OR REPLACE VIEW {self._COMPRESSED_VIEW} AS {self.agg_query}"
            )
            transformer = getattr(self, "_transformer", None)
            if transformer is not None and getattr(transformer, "_n_obs", None) is not None:
                n = int(transformer.n_obs)
            else:
                row = self.conn.execute(
                    f"SELECT COUNT(*) FROM {self._COMPRESSED_VIEW}"
                ).fetchone()
                n = int(row[0]) if row and row[0] else 0
            self.n_obs = self.n_compression_base_rows = self.n_compressed_rows = n
            return

        self.conn.execute(
            f"CREATE OR REPLACE TABLE {self._COMPRESSED_VIEW} AS {self.agg_query}"
        )

        q_weight = quote_identifier(self._weight_col)
        result = self.conn.execute(f"""
            SELECT SUM({q_weight}) as n_obs, COUNT(*) as n_compressed 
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
    
    def _get_nuisance_prefix_len(self) -> int:
        return 0

    def _get_pre_demean_ss(self) -> Optional[List[Optional[float]]]:
        return None

    def _get_k_reg_for_vcov(self) -> Optional[int]:
        return None

    def _get_vcov_slice(self) -> Optional[List[int]]:
        return None

    def _ensure_numpy_arrays(self) -> None:
        """Populate cached numpy estimation/vcov arrays from compressed data."""
        self._ensure_data_fetched()

        y, X, n = self.collect_data(data=self.df_compressed)
        self._numpy_y, self._numpy_X = y, X
        self._numpy_weights = n
        self._numpy_cluster_ids = self._get_cluster_ids_from_df()
        self._numpy_sum_y_sq = self._get_sum_y_sq_from_df()
        self._numpy_within_ss = self._get_within_ss_from_df()

    def _estimate_numpy(self) -> np.ndarray:
        """Estimate using in-memory numpy WLS"""
        self._ensure_numpy_arrays()
        y, X, n = self._numpy_y, self._numpy_X, self._numpy_weights
        cluster_ids = self._numpy_cluster_ids
        sum_y_sq = self._numpy_sum_y_sq
        within_ss = self._numpy_within_ss
        
        self._update_coef_names()  # so collinearity checks name the display columns
        numpy_fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        self._fitter_result = numpy_fitter.fit(
            X=X, y=y, weights=n,
            coef_names=getattr(self, 'coef_names_', None),
            cluster_ids=cluster_ids,
            sum_y_sq=sum_y_sq,
            within_ss=within_ss,
            nuisance_prefix_len=self._get_nuisance_prefix_len(),
            pre_demean_ss=self._get_pre_demean_ss(),
        )

        self._apply_fitter_collinearity(self._fitter_result)
        return self._fitter_result.coefficients
    
    def _estimate_duckdb(self) -> np.ndarray:
        """Estimate using DuckDB sufficient statistics"""
        x_cols = self._get_x_cols_for_duckdb()
        y_col = self._get_y_col_for_duckdb()
        cluster_col = self._get_cluster_col_for_vcov()
        view_cols = self._get_view_columns()

        self._update_coef_names()
        need_fit_stats = (
            not getattr(self, "_no_vcov", False)
            and self.vcov_spec is not None
            and self.vcov_spec.vcov_type == "iid"
        )
        duckdb_fitter = DuckDBFitter(
            conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol
        )
        self._fitter_result = duckdb_fitter.fit(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_cols,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=self._needs_intercept_for_duckdb(),
            cluster_col=cluster_col if cluster_col in view_cols else None,
            coef_names=getattr(self, 'coef_names_', None),
            nuisance_prefix_len=self._get_nuisance_prefix_len(),
            pre_demean_ss=self._get_pre_demean_ss(),
            compute_fit_stats=need_fit_stats,
        )

        self._apply_fitter_collinearity(self._fitter_result)
        return self._fitter_result.coefficients

    def _apply_fitter_collinearity(self, fitter_result: FitterResult) -> None:
        """Sync coef_names_, _coef_sql_names, and dropped_collinear after fitting."""
        self.dropped_collinear = list(getattr(fitter_result, "dropped_collinear", []) or [])
        prefix = self._get_nuisance_prefix_len()
        if fitter_result.dropped_collinear or (fitter_result.kept_indices is not None and prefix > 0):
            self.coef_names_ = list(fitter_result.coef_names)
            kept = fitter_result.kept_indices
            if kept is not None and getattr(self, "_coef_sql_names", None):
                struct_kept = [i - prefix for i in kept if i >= prefix]
                if len(self._coef_sql_names) >= len(struct_kept):
                    self._coef_sql_names = [self._coef_sql_names[i] for i in struct_kept]
    
    def _get_y_col_for_duckdb(self) -> str:
        """Get the unquoted y column name for DuckDB fitter."""
        outcome_sql_name = self.formula.get_outcome_sql_names()[0]
        return f"sum_{outcome_sql_name}"

    def _get_x_cols_for_duckdb(self) -> List[str]:
        """Get unquoted x column names for DuckDB fitter."""
        return [
            var.sql_name for var in self.formula.covariates if not var.is_intercept()
        ] + [i.sql_name for i in self.formula.interactions]
    
    def _needs_intercept_for_duckdb(self) -> bool:
        """Determine if DuckDBFitter should add an intercept."""
        return (not self.fe_cols) and self.has_intercept

    def _get_cluster_ids_from_df(self):
        """Get cluster IDs from compressed dataframe (1D array or [c1, c2])."""
        cluster_cols = self._get_cluster_cols_for_vcov()
        if not cluster_cols or self.df_compressed is None:
            return None
        missing = [c for c in cluster_cols if c not in self.df_compressed.columns]
        if missing:
            raise ValueError(f"Cluster column(s) {missing} missing from compressed data.")
        if len(cluster_cols) == 1:
            return self.df_compressed[cluster_cols[0]].values
        return [self.df_compressed[c].values for c in cluster_cols]

    def _get_stratum_col_from_df(self, suffix: str) -> Optional[np.ndarray]:
        """Per-stratum outcome column ``sum_<y><suffix>`` from the compressed frame, if present."""
        if self.df_compressed is None or not self.formula.outcomes:
            return None
        cols = [f"sum_{v.sql_name}{suffix}" for v in self.formula.outcomes]
        if not all(col in self.df_compressed.columns for col in cols):
            return None
        return self.df_compressed[cols[0]].to_numpy(dtype=np.float64)

    def _get_sum_y_sq_from_df(self) -> Optional[np.ndarray]:
        """Per-stratum sum(y^2) (legacy within-SS source) from the compressed frame."""
        return self._get_stratum_col_from_df("_sq")

    def _get_within_ss_from_df(self) -> Optional[np.ndarray]:
        """Stable per-stratum within-SS from the compressed frame."""
        return self._get_stratum_col_from_df("_wss")

    def _update_coef_names(self):
        """Update coefficient names from formula when not already populated."""
        if not getattr(self, 'coef_names_', None):
            self.coef_names_ = self._build_coef_names_from_formula()

        if len(self.outcome_vars) > 1 and getattr(self, 'coef_names_', None):
            self.coef_names_ = [
                f"{name}:{outcome}"
                for outcome in self.outcome_vars
                for name in self.coef_names_
            ]
    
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
            fe_cols=None,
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
            self._ensure_numpy_arrays()
        y, X, n = self._numpy_y, self._numpy_X, self._numpy_weights
        cluster_ids = self._numpy_cluster_ids
        sum_y_sq = getattr(self, "_numpy_sum_y_sq", None)
        within_ss = getattr(self, "_numpy_within_ss", None)
        k_fe, n_fe, k_fe_nested, n_fe_fully_nested = self._get_vcov_fe_params()
        
        # Resolve vcov_spec: use stored spec or default to HC1
        vcov_spec = self.vcov_spec if self.vcov_spec is not None else VcovSpec.build('HC1', None)

        # Use NumpyFitter for vcov computation
        fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        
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
            within_ss=within_ss,
            k_reg=self._get_k_reg_for_vcov(),
            vcov_slice=self._get_vcov_slice(),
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
        k_fe, n_fe, k_fe_nested, n_fe_fully_nested = self._get_vcov_fe_params()

        # Resolve vcov_spec: use stored spec or default to HC1
        vcov_spec = self.vcov_spec if self.vcov_spec is not None else VcovSpec.build('HC1', None)

        # Compute using DuckDB fitter
        x_cols = self._get_x_cols_for_duckdb()
        y_col = self._get_y_col_for_duckdb()
        cluster_cols = self._get_cluster_cols_for_vcov()
        view_cols = set(self._get_view_columns())
        if cluster_cols:
            missing = [c for c in cluster_cols if c not in view_cols]
            if missing:
                raise ValueError(f"Cluster column(s) {missing} missing from compressed view.")
            cluster_arg = cluster_cols[0] if len(cluster_cols) == 1 else cluster_cols
        else:
            cluster_arg = None

        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        vcov, vcov_meta, _ = duckdb_fitter.fit_vcov(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_cols,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=self._needs_intercept_for_duckdb(),
            coefficients=self.point_estimate,
            cluster_col=cluster_arg,
            vcov_spec=vcov_spec,
            k_fe=k_fe,
            n_fe=n_fe,
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            existing_result=self._fitter_result,
            k_reg=self._get_k_reg_for_vcov(),
            vcov_slice=self._get_vcov_slice(),
        )

        self.vcov = vcov
        # Annotate meta with the SSC kfixef actually used, for inspection.
        vcov_meta['ssc_kfixef'] = vcov_spec.ssc.kfixef if vcov_spec is not None else None
        self.vcov_meta = vcov_meta
        self._se_type = vcov_meta.get('vcov_type_detail', vcov_spec.vcov_detail)
        self._results = None
