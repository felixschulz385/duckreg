"""
Two-Stage Least Squares (2SLS) / Instrumental Variables Estimator

Uses the FETransformer architecture for fixed-effect absorption (via
iterative demeaning / exact FE solvers, or plain OLS when no FEs are present).

Pipeline
--------
1. ``prepare_data()``:  build ``_iv_staging`` from the source table using the
   formula helpers and apply singleton removal when FEs are present.

2. ``compress_data()`` (= first + second stage setup):

   a. When fixed effects are present, demean outcome, exogenous covariates,
      endogenous variables, and instruments once via the FE transformer, then
      run first-stage OLS to generate fitted endogenous columns.

   b. When no fixed effects are present, run first-stage OLS on ``_iv_staging``
      directly and set up the second-stage view / arrays.

Standard Error Computation
--------------------------
Second-stage SEs use the IV-adjusted sandwich estimator::

    V = Bread @ Meat_IV @ Bread

where::

    Bread   = (X̂'X̂)⁻¹
    Meat_IV = (X̂'Z)(Z'Z)⁻¹ Ω (Z'Z)⁻¹ (Z'X̂)
    Ω       = Z'diag(e²w)Z  (inner meat, evaluated at *actual* X residuals)
    X̂      = design matrix with fitted endogenous
    Z       = instrument matrix (intercept + exog + instruments)
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import DuckEstimator
from ..core.linalg import safe_inv, safe_solve, select_full_rank_columns
from ..core.transformers import IterativeDemeanTransformer
from ..core.fitters.numpy_fitter import NumpyFitter
from ..core.fitters.base import FitterResult, _drop_collinear_columns
from ..core.fitters.duckdb_fitter import DuckDBFitter
from ..core.vcov import VcovSpec
from ..core.results import RegressionResults, FirstStageResults
from ..utils.formula_parser import cast_if_boolean, quote_identifier

logger = logging.getLogger(__name__)


class Duck2SLS(DuckEstimator):
    """Two-Stage Least Squares estimator with optional FE absorption.

    When fixed effects are specified, FEs are absorbed via iterative demeaning
    (MAP) / exact FE solvers and both stages run without an intercept.

    Parameters
    ----------
    db_name, table_name, formula
        Standard DuckEstimator / formula arguments.
    method : str
        FE absorption strategy.  Only ``'demean'`` is supported.
    max_iterations, tolerance
        Forwarded to the FE demean transformer for convergence.
    fitter : {'numpy', 'duckdb'}
        Estimation backend.
    """

    _STAGING_BASE    = "_iv_staging_base"
    _STAGING_TABLE   = "_iv_staging"
    _COMPRESSED_VIEW = "_duckreg_iv_compressed"
    _CLUSTER_ALIAS   = "__cluster__"
    _DEMEANED_STAGING = "_demeaned_staging"
    _supports_compression = False
    _prefer_duckdb_when_uncompressed = True
    
    def __init__(
        self,
        db_name: str,
        table_name: str,
        formula,
        seed: int = 42,
        compression: int = None,
        duckdb_kwargs: dict = None,
        subset: str = None,
        fitter: str = "numpy",
        method: str = "demean",
        vcov_spec: Optional[VcovSpec] = None,
        remove_singletons: bool = True,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            compression=compression,
            duckdb_kwargs=duckdb_kwargs,
            fitter=fitter,
            remove_singletons=remove_singletons,
            max_iterations=max_iterations,
            tolerance=tolerance,
            **kwargs,
        )

        self.formula    = formula
        self.subset     = subset
        self.method      = method
        self.vcov_spec   = vcov_spec
        self.ssc_config  = vcov_spec.ssc.to_dict() if vcov_spec is not None else None
        self.vcov_meta: Optional[Dict[str, Any]] = None
        self._df_compressed: Optional[pd.DataFrame] = None
        self._data_fetched: bool = False

        # Formula extractions
        self.outcome_vars    = formula.get_outcome_names()
        self.fe_cols         = formula.get_fe_names()
        self._has_intercept  = (not self.fe_cols) and bool(getattr(self.formula, "has_intercept", True))
        self.cluster_col     = None
        self.endogenous_vars = formula.get_endogenous_display_names()
        self.instrument_vars = formula.get_instrument_display_names()
        self.exogenous_vars  = [
            v.display_name for v in formula.covariates
            if not v.is_intercept() and v.display_name not in
            formula.get_endogenous_display_names()
        ] + [inter.name for inter in formula.interactions]

        if self.method != "demean":
            raise ValueError(
                f"Duck2SLS: unsupported method {self.method!r}. "
                "Valid option is 'demean'."
            )

        self.max_iterations = max_iterations
        self.tolerance      = tolerance

        # Internal state
        self._first_stage_results: Dict[str, FirstStageResults] = {}
        self._results: Optional[RegressionResults] = None
        self.n_compressed_rows: Optional[int] = None
        self.n_compression_base_rows: Optional[int] = None
        self.n_rows_dropped_singletons: int = 0

        # Cached SQL name lists
        self._ss_result_table:  Optional[str]                = None
        self._exog_sql:         Optional[List[str]]          = None
        self._fitted_endog_sql: Optional[List[str]]          = None
        self._actual_endog_sql: Optional[List[str]]          = None
        self._outcome_sql:      Optional[List[str]]          = None
        self._inst_sql:         Optional[List[str]]          = None
        self._kept_exog_sql:    Optional[List[str]]          = None
        self._kept_inst_sql:    Optional[List[str]]          = None
        self._fitter_result     = None

        # Demean-path state
        self._demean_transformer:   Optional[IterativeDemeanTransformer] = None
        self._demean_result_table:  Optional[str]                        = None
        self._df_correction:        int                                  = 0
        self._fe_nesting_cache:     Optional[Tuple[int, int]]            = None
        self._fitted_exprs:         Dict[str, str]                       = {}
        self._kept_fs_pos:          Optional[List[int]]                  = None
        self._joint_iv_cache:       Optional[FitterResult]               = None
        self._ss_iv_matrices:       Optional[Dict[str, Any]]             = None
        self._staging_df:           Optional[pd.DataFrame]               = None
        self._fitted_arrays:        Optional[Dict[str, np.ndarray]]      = None
        self._batch_fitted_endog:   Optional[np.ndarray]                 = None

        # Numpy-path arrays
        self._y:           Optional[np.ndarray] = None
        self._X_fitted:    Optional[np.ndarray] = None
        self._X_actual:    Optional[np.ndarray] = None
        self._Z:           Optional[np.ndarray] = None
        self._weights:     Optional[np.ndarray] = None
        self._cluster_ids: Optional[np.ndarray] = None

        logger.debug(
            f"Duck2SLS: endogenous={self.endogenous_vars}, "
            f"instruments={self.instrument_vars}, method={self.method}"
        )

    def _get_n_coefs(self) -> int:
        return len(self.exogenous_vars) + len(self.endogenous_vars) + int(self._has_intercept)

    def _scratch_object_names(self) -> List[Optional[str]]:
        return super()._scratch_object_names() + [
            self._STAGING_BASE,
            f"{self._DEMEANED_STAGING}_fit",
            "_fs_collin_view",
            "_fs_view",
            "_fs_demean_view",
        ]

    def _drop_relation(self, name: str) -> None:
        """Drop an existing TABLE or VIEW named *name* to avoid DuckDB catalog collisions."""
        rows = self.conn.execute(
            "SELECT table_catalog, table_schema, table_type "
            "FROM information_schema.tables "
            f"WHERE table_name = '{name}' "
            "AND ((table_catalog = current_database() AND table_schema = current_schema()) "
            "OR table_catalog = 'temp')"
        ).fetchall()
        for catalog, schema, ttype in rows:
            drop_kw = "VIEW" if ttype == "VIEW" else "TABLE"
            if catalog == "temp":
                target = f"temp.{quote_identifier(schema)}.{quote_identifier(name)}"
            else:
                target = quote_identifier(name)
            self.conn.execute(f"DROP {drop_kw} IF EXISTS {target}")

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def df_compressed(self) -> Optional[pd.DataFrame]:
        """Compressed IV data, fetched lazily for DuckDB-backed workflows."""
        if self._closed and self._df_compressed is None:
            raise RuntimeError(
                "Compressed data were released when fitting completed. "
                "Refit with retain_compressed=True to preserve df_compressed."
            )
        if (
            not self._data_fetched
            and self.n_compressed_rows is not None
            and self.conn is not None
        ):
            self._ensure_compressed_data_fetched()
        return self._df_compressed

    @df_compressed.setter
    def df_compressed(self, value: Optional[pd.DataFrame]) -> None:
        self._df_compressed = value
        self._data_fetched = value is not None

    def _ensure_compressed_data_fetched(self) -> None:
        """Materialise the compressed IV table only when callers need it."""
        if self._data_fetched:
            return
        source_table = (
            f"{self._DEMEANED_STAGING}_fit"
            if self.fe_cols and self.fitter == "duckdb"
            else self._COMPRESSED_VIEW
        )
        self._df_compressed = self.conn.execute(
            f"SELECT * FROM {source_table}"
        ).fetchdf()
        self._data_fetched = True

    @staticmethod
    def _dedupe_cols(cols: List[Optional[str]]) -> List[str]:
        """Return columns in first-seen order, dropping None and duplicates."""
        result = []
        seen = set()
        for col in cols:
            if col is None or col in seen:
                continue
            seen.add(col)
            result.append(col)
        return result

    def _fetch_projected_df(self, table: str, cols: List[Optional[str]]) -> pd.DataFrame:
        """Fetch only requested columns from a DuckDB relation."""
        projected = self._dedupe_cols(cols)
        if not projected:
            return pd.DataFrame()
        select_sql = ", ".join(quote_identifier(col) for col in projected)
        return self.conn.execute(f"SELECT {select_sql} FROM {table}").fetchdf().dropna()

    @property
    def _cluster_staging_cols(self) -> List[str]:
        """Column names for cluster variables as they appear in the staging table."""
        eff_cols = self._effective_cluster_cols
        if not eff_cols:
            return []
        fe_sql_set = set(self._resolve_fe_sql_names()) if self.fe_cols else set()
        result: List[str] = []
        for idx, eff in enumerate(eff_cols):
            if eff in fe_sql_set:
                result.append(eff)
            else:
                result.append(self._CLUSTER_ALIAS if idx == 0 else f"__cluster_{idx}__")
        return result

    @property
    def _cluster_staging_col(self) -> Optional[str]:
        """Primary cluster column name in the staging table."""
        cols = self._cluster_staging_cols
        return cols[0] if cols else None

    def _cluster_fitter_arg(self):
        """Return None, str, or List[str] for DuckDBFitter.fit_vcov."""
        cols = self._cluster_staging_cols
        if not cols:
            return None
        return cols[0] if len(cols) == 1 else cols

    def _extract_cluster_ids(self, df: pd.DataFrame):
        """Extract cluster IDs from *df* (1D array or [arr1, arr2])."""
        cols = self._cluster_staging_cols
        if not cols:
            return None
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Cluster column(s) {missing} missing from staging DataFrame.")
        if len(cols) == 1:
            return df[cols[0]].values
        return [df[c].values for c in cols]

    @property
    def first_stage(self) -> Dict[str, FirstStageResults]:
        return self._first_stage_results

    def get_first_stage_f_stats(self) -> Dict[str, Optional[float]]:
        """Get F-statistics for all first stages."""
        return {e: fs.f_statistic for e, fs in self._first_stage_results.items()}

    def has_weak_instruments(self) -> bool:
        """Check if any first stage has weak instruments (F < 10)."""
        return any(
            fs.is_weak_instrument
            for fs in self._first_stage_results.values()
            if fs.is_weak_instrument is not None
        )

    # =========================================================================
    # Transformer factory  (mirrors DuckFE._make_transformer)
    # =========================================================================

    def _resolve_fe_sql_names(self) -> List[str]:
        """Resolve FE logical names to SQL-safe names via formula metadata."""
        result = []
        for fe_name in self.fe_cols:
            fe_var = self.formula.get_fe_by_name(fe_name)
            mfe    = self.formula.get_merged_fe_by_name(fe_name)
            result.append(
                fe_var.sql_name if fe_var
                else (mfe.sql_name if mfe else fe_name)
            )
        return result

    def _get_transformer_carry_cols(self) -> List[str]:
        """Columns needed for FE nesting validation/decomposition and extra cluster vars."""
        cols = list(self.formula.get_fe_dependency_sql_names())
        for c in self._cluster_staging_cols[1:]:
            if c not in cols:
                cols.append(c)
        return cols

    # =========================================================================
    # Estimation pipeline  (DuckEstimator interface)
    # =========================================================================

    def _reset_stage_state(self) -> None:
        self._fitted_exprs = {}
        self._kept_fs_pos = None
        self._joint_iv_cache = None
        self._ss_iv_matrices = None
        self._staging_df = None
        self._fitted_arrays = None
        self._batch_fitted_endog = None

    def _release_numpy_state(self):
        super()._release_numpy_state()
        self._staging_df = None
        self._fitted_arrays = None
        self._batch_fitted_endog = None
        for attr in ("_y", "_X_fitted", "_X_actual", "_Z", "_weights", "_cluster_ids"):
            setattr(self, attr, None)

    def prepare_data(self):
        """Build the staging relation (virtual view unless singleton removal needs a table)."""
        from ..utils.formula_parser import FormulaParser

        self._reset_stage_state()
        self._fe_nesting_cache = None
        self._first_stage_results = {}
        for rel in (
            self._STAGING_BASE,
            self._STAGING_TABLE,
            self._COMPRESSED_VIEW,
            self._DEMEANED_STAGING,
            f"{self._DEMEANED_STAGING}_fit",
        ):
            self._drop_relation(rel)

        self.formula = FormulaParser.resolve_numeric_merge(
            self.formula, self.conn, self.table_name
        )
        boolean_cols = self._get_boolean_columns()
        eff_clusters = self._effective_cluster_cols
        staging_clusters = self._cluster_staging_cols

        select_parts = []
        seen_sql_cols = set()

        fe_sql = self.formula.get_fe_select_sql(boolean_cols)
        if fe_sql:
            select_parts.append(fe_sql)
            seen_sql_cols.update(self._resolve_fe_sql_names())
        dependency_sql = self.formula.get_fe_dependency_select_sql(boolean_cols)
        if dependency_sql:
            select_parts.append(dependency_sql)
            seen_sql_cols.update(self.formula.get_fe_dependency_sql_names())

        for var in self.formula.outcomes:
            if var.sql_name not in seen_sql_cols:
                select_parts.append(var.get_select_sql(boolean_cols))
                seen_sql_cols.add(var.sql_name)

        # Exogenous covariates (exclude intercept and endogenous) and exogenous interactions
        for var in self.formula.covariates:
            if var.is_intercept() or var.display_name in self.endogenous_vars:
                continue
            if var.sql_name not in seen_sql_cols:
                expr = cast_if_boolean(var.get_sql_expression(), var.name, boolean_cols)
                select_parts.append(f"{expr} AS {quote_identifier(var.sql_name)}")
                seen_sql_cols.add(var.sql_name)
        for inter in self.formula.interactions:
            if inter.sql_name not in seen_sql_cols:
                select_parts.append(inter.get_select_sql(boolean_cols))
                seen_sql_cols.add(inter.sql_name)

        for var in self.formula.endogenous:
            if var.sql_name not in seen_sql_cols:
                select_parts.append(var.get_select_sql(boolean_cols))
                seen_sql_cols.add(var.sql_name)

        for var in self.formula.instruments:
            if var.sql_name not in seen_sql_cols:
                select_parts.append(var.get_select_sql(boolean_cols))
                seen_sql_cols.add(var.sql_name)

        # Only select cluster aliases when clustering on non-FE columns;
        # FE columns (including merged FEs) are already selected above.
        fe_sql_set = set(self._resolve_fe_sql_names()) if self.fe_cols else set()
        for eff_c, st_c in zip(eff_clusters, staging_clusters):
            if eff_c not in fe_sql_set and st_c not in seen_sql_cols:
                cluster_sql = self.formula.get_cluster_select_sql(
                    boolean_cols, st_c, eff_c
                )
                if cluster_sql:
                    select_parts.append(cluster_sql)
                    seen_sql_cols.add(st_c)

        base_sql = (
            f"SELECT {', '.join(p for p in select_parts if p)} "
            f"FROM {self.table_name} "
            f"{self._build_where_clause(self.subset)}"
        )
        if self.fe_cols and self.remove_singletons:
            self.conn.execute(
                f"CREATE OR REPLACE TABLE {self._STAGING_BASE} AS {base_sql}"
            )
            self._remove_singleton_fe_observations()
        else:
            self.conn.execute(
                f"CREATE OR REPLACE TEMP VIEW {self._STAGING_BASE} AS {base_sql}"
            )

        self.conn.execute(
            f"CREATE OR REPLACE TEMP VIEW {self._STAGING_TABLE} AS "
            f"SELECT * FROM {self._STAGING_BASE}"
        )

        self.n_obs = self.conn.execute(
            f"SELECT COUNT(*) FROM {self._STAGING_BASE}"
        ).fetchone()[0]
        self.n_compression_base_rows = self.n_obs
        self.n_compressed_rows = self.n_obs

    def compress_data(self):
        """Run first stages then prepare the second-stage working table."""
        self._reset_stage_state()
        self._first_stage_results = {}
        if self.fe_cols:
            self._demean_all_variables()
            self._run_first_stages_demean()
            self._setup_second_stage_demean()
        else:
            self._run_first_stages()
            self._setup_second_stage()

    def estimate(self) -> np.ndarray:
        """Estimate second-stage coefficients."""
        if self.fitter == "duckdb":
            if self.fe_cols:
                return self._estimate_duckdb_demean()
            return self._estimate_duckdb()
        return self._estimate_numpy()

    # =========================================================================
    # First stage (no FE)
    # =========================================================================

    def _prune_first_stage_columns(
        self,
        table: str,
        exog_sql: List[str],
        inst_sql: List[str],
        has_intercept: bool,
        batch_XtX: Optional[np.ndarray] = None,
    ) -> Tuple[List[str], List[str]]:
        """Drop collinear / FE-absorbed exogenous regressors and instruments once."""
        x_sql = exog_sql + inst_sql
        if batch_XtX is None:
            from ..core.suffstats import compute_sufficient_stats_sql
            q_weight = quote_identifier(self._weight_col)
            self.conn.execute(
                f"CREATE OR REPLACE TEMP VIEW _fs_collin_view AS SELECT *, 1 AS {q_weight} FROM {table}"
            )
            y_sql = self.formula.endogenous[0].sql_name
            ss = compute_sufficient_stats_sql(
                conn=self.conn,
                table_name="_fs_collin_view",
                x_cols=x_sql,
                y_col=y_sql,
                weight_col=self._weight_col,
                add_intercept=has_intercept,
            )
            batch_XtX = ss.XtX
            if has_intercept and x_sql and ss.n_obs > 0:
                xbar_p1 = batch_XtX[0, 1:] / ss.n_obs
                diag_x = np.diag(batch_XtX)[1:]
                if np.any((diag_x > 0.0) & (ss.n_obs * (xbar_p1 ** 2) > 0.99 * diag_x)):
                    S_xx, _, _, _ = DuckDBFitter._centered_moments_sql(
                        conn=self.conn,
                        table_name="_fs_collin_view",
                        x_cols=x_sql,
                        y_col=None,
                        weight_col=self._weight_col,
                        xbar_p1=xbar_p1,
                        ybar_p1=0.0,
                        n_obs=ss.n_obs,
                    )
                    batch_XtX = np.zeros_like(batch_XtX)
                    batch_XtX[0, 0] = float(ss.n_obs)
                    batch_XtX[1:, 1:] = S_xx

        sql_to_display = self._sql_to_display_map()
        names = (["Intercept"] if has_intercept else []) + [sql_to_display.get(s, s) for s in x_sql]
        pre_ss = None
        if not has_intercept and self.fe_cols and self._demean_transformer is not None:
            pre_map = getattr(self._demean_transformer, "pre_demean_ss", None)
            if pre_map:
                pre_ss = [pre_map.get(s) for s in x_sql]
        kept_idx, dropped_names = select_full_rank_columns(
            batch_XtX, names, tol=self.collin_tol, pre_demean_ss=pre_ss
        )
        offset = 1 if has_intercept else 0
        if has_intercept and 0 not in kept_idx:
            raise ValueError("Intercept is collinear; cannot estimate 2SLS model.")
        kept_pos = [i - offset for i in kept_idx if not (has_intercept and i == 0)]
        kept_exog = [x_sql[p] for p in kept_pos if p < len(exog_sql)]
        kept_inst = [x_sql[p] for p in kept_pos if p >= len(exog_sql)]

        if len(kept_inst) < len(self.endogenous_vars):
            raise ValueError(
                f"Model is underidentified after dropping collinear/FE-absorbed variables "
                f"(dropped: {dropped_names}; {len(kept_inst)} instrument(s) remain for "
                f"{len(self.endogenous_vars)} endogenous variable(s))."
            )

        if dropped_names:
            warnings.warn(
                f"The following collinear variable(s) have been dropped: {dropped_names}",
                UserWarning,
                stacklevel=2,
            )
            self.dropped_collinear = list(dropped_names)

        self._kept_exog_sql = kept_exog
        self._kept_inst_sql = kept_inst
        self._kept_fs_pos = kept_pos
        return kept_exog, kept_inst

    def _compute_joint_iv_stats_sql(
        self,
        table: str,
        exog_sql: List[str],
        inst_sql: List[str],
        endog_sql: List[str],
        outcome_sql: str,
        has_intercept: bool,
    ) -> Dict[str, Any]:
        """Compute [Z, D, y]'[Z, D, y] and optional centered moments in minimal SQL scans."""
        A = exog_sql + inst_sql + endog_sql + [outcome_sql]
        U = list(dict.fromkeys(A))
        u_idx = {col: i for i, col in enumerate(U)}
        z_u_idx = [u_idx[c] for c in (exog_sql + inst_sql)]
        d_u_idx = [u_idx[c] for c in endog_sql]
        y_u_idx = u_idx[outcome_sql]

        p_u = len(U)
        q_u = [quote_identifier(c) for c in U]
        agg_parts = ["COUNT(*) AS n_obs"]
        agg_parts.extend(f"SUM(CAST({qu} AS DOUBLE))" for qu in q_u)
        for r in range(p_u):
            for s in range(r, p_u):
                agg_parts.append(f"SUM(CAST({q_u[r]} AS DOUBLE) * CAST({q_u[s]} AS DOUBLE))")

        q_table = quote_identifier(table)
        row = self.conn.execute(f"SELECT {', '.join(agg_parts)} FROM {q_table}").fetchone()
        if row is None or row[0] is None or int(row[0]) <= 0:
            raise ValueError(f"No observations remain in '{table}' for 2SLS sufficient statistics.")
        n_obs = int(row[0])
        if any(v is None for v in row[1:]):
            raise ValueError(f"Incomplete sufficient statistics produced for '{table}'.")

        sum_u = np.array([float(v) for v in row[1 : 1 + p_u]], dtype=np.float64)
        UtU = np.zeros((p_u, p_u), dtype=np.float64)
        idx = 1 + p_u
        for r in range(p_u):
            for s in range(r, p_u):
                val = float(row[idx])
                UtU[r, s] = val
                UtU[s, r] = val
                idx += 1

        centered = False
        S_UU = None
        u_means = None
        if has_intercept and p_u > 0 and n_obs > 0:
            means_p1 = sum_u / n_obs
            diag_p1 = np.diag(UtU)
            if np.any((diag_p1 > 0.0) & (n_obs * (means_p1 ** 2) > 0.99 * diag_p1)):
                q_w = quote_identifier(self._weight_col)
                cview = "_iv_ss_center_view"
                self.conn.execute(
                    f"CREATE OR REPLACE TEMP VIEW {cview} AS "
                    f"SELECT *, 1 AS {q_w} FROM {q_table}"
                )
                try:
                    S_UU, _, u_means, _ = DuckDBFitter._centered_moments_sql(
                        conn=self.conn,
                        table_name=cview,
                        x_cols=U,
                        y_col=None,
                        weight_col=self._weight_col,
                        xbar_p1=means_p1,
                        ybar_p1=0.0,
                        n_obs=n_obs,
                    )
                finally:
                    self.conn.execute(f"DROP VIEW IF EXISTS {cview}")
                centered = True

        return {
            "n_obs": n_obs,
            "U": U,
            "z_u_idx": z_u_idx,
            "d_u_idx": d_u_idx,
            "y_u_idx": y_u_idx,
            "sum_u": sum_u,
            "UtU": UtU,
            "centered": centered,
            "S_UU": S_UU,
            "u_means": u_means,
        }

    def _run_duckdb_joint_first_stages(
        self,
        table: str,
        fs_view: str,
        has_intercept: bool,
        is_demean: bool,
    ) -> None:
        """Solve all first stages and cache second-stage stats from a joint SQL Gram scan."""
        exog_sql = self._get_exog_sql()
        inst_sql = self._get_inst_sql()
        endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql = self.formula.outcomes[0].sql_name
        cluster_col = self._cluster_fitter_arg()

        stats = self._compute_joint_iv_stats_sql(
            table=table,
            exog_sql=exog_sql,
            inst_sql=inst_sql,
            endog_sql=endog_sql,
            outcome_sql=outcome_sql,
            has_intercept=has_intercept,
        )
        n_obs = stats["n_obs"]
        z_u_idx = stats["z_u_idx"]
        d_u_idx = stats["d_u_idx"]
        y_u_idx = stats["y_u_idx"]
        sum_u = stats["sum_u"]
        UtU = stats["UtU"]
        centered = stats["centered"]
        S_UU = stats["S_UU"]
        u_means = stats["u_means"]

        p_z_full = len(z_u_idx)
        if has_intercept:
            full_ZtZ_raw = np.zeros((1 + p_z_full, 1 + p_z_full), dtype=np.float64)
            full_ZtZ_raw[0, 0] = float(n_obs)
            if p_z_full:
                full_ZtZ_raw[0, 1:] = sum_u[z_u_idx]
                full_ZtZ_raw[1:, 0] = sum_u[z_u_idx]
                full_ZtZ_raw[1:, 1:] = UtU[np.ix_(z_u_idx, z_u_idx)]
        else:
            full_ZtZ_raw = UtU[np.ix_(z_u_idx, z_u_idx)]

        if centered:
            batch_XtX = np.zeros((1 + p_z_full, 1 + p_z_full), dtype=np.float64)
            batch_XtX[0, 0] = float(n_obs)
            if p_z_full:
                batch_XtX[1:, 1:] = S_UU[np.ix_(z_u_idx, z_u_idx)]
        else:
            batch_XtX = full_ZtZ_raw

        kept_exog, kept_inst = self._prune_first_stage_columns(
            table, exog_sql, inst_sql, has_intercept=has_intercept, batch_XtX=batch_XtX
        )
        kept_pos = self._kept_fs_pos
        kept_x_sql = kept_exog + kept_inst
        kept_z_u_idx = [z_u_idx[p] for p in kept_pos]
        p_exog = len(kept_exog)
        p_z_k = len(kept_x_sql)
        m = len(endog_sql)

        self._exog_sql = kept_exog
        self._fitted_endog_sql = [f"fitted_{v.sql_name}" for v in self.formula.endogenous]
        self._actual_endog_sql = list(endog_sql)
        self._outcome_sql = [outcome_sql]
        self._inst_sql = kept_inst

        raw_kept_idx = ([0] + [1 + p for p in kept_pos]) if has_intercept else list(kept_pos)
        raw_ZtZ = full_ZtZ_raw[np.ix_(raw_kept_idx, raw_kept_idx)]
        if has_intercept:
            raw_ZtD = np.vstack([
                sum_u[d_u_idx].reshape(1, m),
                UtU[np.ix_(kept_z_u_idx, d_u_idx)],
            ])
            raw_Zty = np.concatenate(([sum_u[y_u_idx]], UtU[kept_z_u_idx, y_u_idx]))
        else:
            raw_ZtD = UtU[np.ix_(kept_z_u_idx, d_u_idx)]
            raw_Zty = UtU[kept_z_u_idx, y_u_idx]

        if centered:
            S_ZZ_k = S_UU[np.ix_(kept_z_u_idx, kept_z_u_idx)]
            S_ZD_k = S_UU[np.ix_(kept_z_u_idx, d_u_idx)]
            S_Zy_k = S_UU[kept_z_u_idx, y_u_idx]
            S_DD = S_UU[np.ix_(d_u_idx, d_u_idx)]
            S_yy = float(S_UU[y_u_idx, y_u_idx])
            z_means_k = u_means[kept_z_u_idx]
            d_means = u_means[d_u_idx]
            y_mean = float(u_means[y_u_idx])

            Pi_1 = np.asarray(safe_solve(S_ZZ_k, S_ZD_k, 0.0), dtype=np.float64).reshape(p_z_k, m)
            Pi_0 = d_means - (z_means_k @ Pi_1)
            Pi = np.vstack([Pi_0.reshape(1, m), Pi_1])

            B_Z_c = np.zeros((1 + p_z_k, 1 + p_z_k), dtype=np.float64)
            B_Z_c[0, 0] = 1.0 / n_obs
            if p_z_k > 0:
                B_Z_c[1:, 1:] = safe_inv(S_ZZ_k, use_pinv=True)
            T_Z = np.eye(1 + p_z_k, dtype=np.float64)
            if p_z_k > 0:
                T_Z[0, 1:] = -z_means_k
            ZtZ_inv = T_Z @ B_Z_c @ T_Z.T
            ZtZ_inv = 0.5 * (ZtZ_inv + ZtZ_inv.T)
        else:
            Pi = np.asarray(safe_solve(raw_ZtZ, raw_ZtD, 0.0), dtype=np.float64).reshape(raw_ZtZ.shape[0], m)
            ZtZ_inv = safe_inv(raw_ZtZ, use_pinv=True)

        no_vcov = getattr(self, "_no_vcov", False)
        vcov_fitter = None
        k_fe_nested, n_fe_fully_nested = (0, 0)
        if not no_vcov:
            q_weight = quote_identifier(self._weight_col)
            self.conn.execute(
                f"CREATE OR REPLACE TEMP VIEW {fs_view} AS SELECT *, 1 AS {q_weight} FROM {table}"
            )
            vcov_fitter = DuckDBFitter(
                conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol
            )
            if is_demean:
                k_fe_nested, n_fe_fully_nested = self._compute_fe_nesting()

        sql_to_display = self._sql_to_display_map()
        fs_coef_names = self._build_fs_display_names(
            kept_exog, kept_inst, include_intercept=has_intercept
        )
        kept_inst_display = [sql_to_display.get(s, s) for s in kept_inst]

        for j, endog_var in enumerate(self.endogenous_vars):
            endog_obj = next(v for v in self.formula.endogenous if v.display_name == endog_var)
            pi_j = Pi[:, j]
            if centered:
                pi_1_j = Pi_1[:, j]
                s_dd_j = float(S_DD[j, j])
                quad_j = float(pi_1_j @ S_ZZ_k @ pi_1_j)
                raw_fs_rss = s_dd_j - 2.0 * float(pi_1_j @ S_ZD_k[:, j]) + quad_j
                scale_j = max(s_dd_j, quad_j)
                fs_center_state = {
                    "x_means": z_means_k,
                    "y_mean": float(d_means[j]),
                    "B_c": B_Z_c,
                    "T": T_Z,
                    "beta_1": pi_1_j,
                }
            else:
                dtd_j = float(UtU[d_u_idx[j], d_u_idx[j]])
                quad_j = float(pi_j @ raw_ZtZ @ pi_j)
                raw_fs_rss = dtd_j - 2.0 * float(pi_j @ raw_ZtD[:, j]) + quad_j
                scale_j = max(dtd_j, quad_j)
                fs_center_state = None
            fs_rss = max(0.0, raw_fs_rss) if (scale_j == 0.0 or raw_fs_rss >= 1e-4 * scale_j) else None

            fs_fit = FitterResult(
                coefficients=pi_j,
                coef_names=fs_coef_names,
                n_obs=n_obs,
                rss=fs_rss,
                XtX=raw_ZtZ,
                Xty=raw_ZtD[:, j],
                XtX_inv=ZtZ_inv,
                kept_indices=None,
                center_state=fs_center_state,
            )
            if no_vcov:
                vcov, meta = None, {}
            else:
                vcov, meta, _ = vcov_fitter.fit_vcov(
                    table_name=fs_view,
                    x_cols=kept_x_sql,
                    y_col=endog_obj.sql_name,
                    weight_col=self._weight_col,
                    add_intercept=has_intercept,
                    coefficients=pi_j,
                    cluster_col=cluster_col,
                    vcov_spec=self.vcov_spec,
                    k_fe=self._df_correction if is_demean else 0,
                    n_fe=len(self.fe_cols or []) if is_demean else 0,
                    k_fe_nested=k_fe_nested,
                    n_fe_fully_nested=n_fe_fully_nested,
                    existing_result=fs_fit,
                )

            if is_demean:
                self._add_fitted_column_demean(
                    endog_sql=endog_obj.sql_name,
                    x_sql=kept_x_sql,
                    coefs=pi_j,
                )
            else:
                self._add_fitted_column(
                    endog_sql=endog_obj.sql_name,
                    x_sql=kept_x_sql,
                    coefs=pi_j,
                    center_state=fs_center_state,
                )

            reg_results = RegressionResults(
                coefficients=pi_j.reshape(-1, 1),
                coef_names=fs_coef_names,
                vcov=vcov,
                n_obs=n_obs,
                se_type=meta.get("vcov_type_detail", "none"),
                df_t=int(meta["dft"]) if meta.get("dft") is not None else None,
                dropped_collinear=list(self.dropped_collinear),
            )
            self._first_stage_results[endog_var] = FirstStageResults(
                endog_var=endog_var,
                results=reg_results,
                instrument_names=kept_inst_display,
            )

        # Second-stage estimates, collinearity check, actual-X RSS/R2, and IV matrices
        ss_coef_names = self._build_second_stage_coef_names(include_intercept=has_intercept)
        pre_ss_ss = self._second_stage_pre_demean_ss() if is_demean else None
        p_x_slopes = p_exog + m
        xa_u_idx = kept_z_u_idx[:p_exog] + d_u_idx

        if centered:
            L_1 = np.zeros((p_z_k, p_x_slopes), dtype=np.float64)
            if p_exog > 0:
                L_1[:p_exog, :p_exog] = np.eye(p_exog, dtype=np.float64)
            L_1[:, p_exog:] = Pi_1

            S_XX = L_1.T @ S_ZZ_k @ L_1
            S_XX = 0.5 * (S_XX + S_XX.T)
            S_Xy = L_1.T @ S_Zy_k
            x_means_ss = np.concatenate([z_means_k[:p_exog], d_means])

            XtX_c = np.zeros((1 + p_x_slopes, 1 + p_x_slopes), dtype=np.float64)
            XtX_c[0, 0] = float(n_obs)
            XtX_c[1:, 1:] = S_XX
            Xty_c = np.empty(1 + p_x_slopes, dtype=np.float64)
            Xty_c[0] = float(n_obs) * y_mean
            Xty_c[1:] = S_Xy

            _drop_collinear_columns(
                XtX_c, Xty_c, ss_coef_names, self.collin_tol,
                allow_collinear_drop=False, pre_demean_ss=pre_ss_ss,
            )

            beta_1 = np.asarray(safe_solve(S_XX, S_Xy, 0.0), dtype=np.float64).reshape(-1)
            beta_0 = float(y_mean - x_means_ss @ beta_1)
            theta = np.concatenate(([beta_0], beta_1))

            k_ss = 1 + p_x_slopes
            B_c = np.zeros((k_ss, k_ss), dtype=np.float64)
            B_c[0, 0] = 1.0 / n_obs
            B_c[1:, 1:] = safe_inv(S_XX, use_pinv=True)
            T = np.eye(k_ss, dtype=np.float64)
            T[0, 1:] = -x_means_ss
            XtX_inv = T @ B_c @ T.T
            XtX_inv = 0.5 * (XtX_inv + XtX_inv.T)
            center_state = {
                "x_means": x_means_ss,
                "y_mean": y_mean,
                "B_c": B_c,
                "T": T,
                "beta_1": beta_1,
            }

            L_raw = np.zeros((1 + p_z_k, k_ss), dtype=np.float64)
            L_raw[0, 0] = 1.0
            if p_exog > 0:
                L_raw[1 : 1 + p_exog, 1 : 1 + p_exog] = np.eye(p_exog, dtype=np.float64)
            L_raw[:, 1 + p_exog :] = Pi
            raw_XtX_ss = L_raw.T @ raw_ZtZ @ L_raw
            raw_XtX_ss = 0.5 * (raw_XtX_ss + raw_XtX_ss.T)
            raw_Xty_ss = L_raw.T @ raw_Zty

            tXZ_c = np.zeros((k_ss, 1 + p_z_k), dtype=np.float64)
            tXZ_c[0, 0] = float(n_obs)
            tXZ_c[1:, 1:] = L_1.T @ S_ZZ_k
            iv_matrices = {
                "tXZ": tXZ_c,
                "tZZinv": B_Z_c,
                "tZX": tXZ_c.T,
                "z_means": z_means_k,
            }

            S_XaXa = S_UU[np.ix_(xa_u_idx, xa_u_idx)]
            S_Xay = S_UU[xa_u_idx, y_u_idx]
            quad_xa = float(beta_1 @ S_XaXa @ beta_1)
            raw_rss = S_yy - 2.0 * float(beta_1 @ S_Xay) + quad_xa
            scale = max(S_yy, quad_xa)
            tss = S_yy
        else:
            offset = 1 if has_intercept else 0
            L = np.zeros((offset + p_z_k, offset + p_x_slopes), dtype=np.float64)
            if has_intercept:
                L[0, 0] = 1.0
            if p_exog > 0:
                L[offset : offset + p_exog, offset : offset + p_exog] = np.eye(p_exog, dtype=np.float64)
            L[:, offset + p_exog :] = Pi

            Xhat_t_Xhat = L.T @ raw_ZtZ @ L
            Xhat_t_Xhat = 0.5 * (Xhat_t_Xhat + Xhat_t_Xhat.T)
            Xhat_t_y = L.T @ raw_Zty

            _drop_collinear_columns(
                Xhat_t_Xhat, Xhat_t_y, ss_coef_names, self.collin_tol,
                allow_collinear_drop=False, pre_demean_ss=pre_ss_ss,
            )

            theta = np.asarray(safe_solve(Xhat_t_Xhat, Xhat_t_y, 0.0), dtype=np.float64).reshape(-1)
            XtX_inv = safe_inv(Xhat_t_Xhat, use_pinv=True)
            center_state = None
            raw_XtX_ss = Xhat_t_Xhat
            raw_Xty_ss = Xhat_t_y

            tXZ = L.T @ raw_ZtZ
            iv_matrices = {"tXZ": tXZ, "tZZinv": ZtZ_inv, "tZX": tXZ.T}

            yty = float(UtU[y_u_idx, y_u_idx])
            sum_y = float(sum_u[y_u_idx])
            if has_intercept:
                XaXa = np.zeros((1 + p_x_slopes, 1 + p_x_slopes), dtype=np.float64)
                XaXa[0, 0] = float(n_obs)
                XaXa[0, 1:] = sum_u[xa_u_idx]
                XaXa[1:, 0] = sum_u[xa_u_idx]
                XaXa[1:, 1:] = UtU[np.ix_(xa_u_idx, xa_u_idx)]
                Xay = np.concatenate(([sum_y], UtU[xa_u_idx, y_u_idx]))
            else:
                XaXa = UtU[np.ix_(xa_u_idx, xa_u_idx)]
                Xay = UtU[xa_u_idx, y_u_idx]
            quad_xa = float(theta @ XaXa @ theta)
            raw_rss = yty - 2.0 * float(theta @ Xay) + quad_xa
            scale = max(yty, quad_xa)
            tss = max(0.0, yty - (sum_y ** 2) / n_obs)

        if (
            (scale == 0.0 or raw_rss >= 1e-4 * scale)
            and (centered or yty == 0.0 or tss >= 1e-4 * yty)
        ):
            rss = max(0.0, raw_rss)
            r_squared = max(0.0, 1.0 - rss / tss) if tss > 0.0 else 0.0
        else:
            residual_x_cols = kept_exog + endog_sql
            q_table = quote_identifier(table)
            q_y = quote_identifier(outcome_sql)
            mean_y = float(y_mean) if centered else float(sum_u[y_u_idx] / n_obs)
            cy_expr = f"(CAST({q_y} AS DOUBLE) - ({mean_y:.17e}))"
            if centered:
                if residual_x_cols:
                    slope_terms = " + ".join(
                        f"({float(beta_1[i]):.17e}) * (CAST({quote_identifier(col)} AS DOUBLE) - ({float(x_means_ss[i]):.17e}))"
                        for i, col in enumerate(residual_x_cols)
                    )
                    resid_expr = f"({cy_expr} - ({slope_terms}))"
                else:
                    resid_expr = cy_expr
            else:
                offset = 1 if has_intercept else 0
                terms = [f"({float(theta[0]):.17e})"] if has_intercept else []
                terms.extend(
                    f"({float(theta[offset + i]):.17e}) * CAST({quote_identifier(col)} AS DOUBLE)"
                    for i, col in enumerate(residual_x_cols)
                )
                pred_expr = " + ".join(terms) if terms else "0.0"
                resid_expr = f"(CAST({q_y} AS DOUBLE) - ({pred_expr}))"
            rss_row = self.conn.execute(
                f"SELECT SUM(POW({resid_expr}, 2)), SUM(POW({cy_expr}, 2)) FROM {q_table}"
            ).fetchone()
            rss = float(rss_row[0] or 0.0)
            tss_sql = float(rss_row[1] or 0.0)
            r_squared = max(0.0, 1.0 - rss / tss_sql) if tss_sql > 0.0 else 0.0

        self._joint_iv_cache = FitterResult(
            coefficients=theta,
            coef_names=ss_coef_names,
            n_obs=n_obs,
            vcov=None,
            se_type="none",
            r_squared=r_squared,
            rss=rss,
            XtX=raw_XtX_ss,
            Xty=raw_Xty_ss,
            XtX_inv=XtX_inv,
            n_clusters=None,
            vcov_meta={},
            dropped_collinear=[],
            kept_indices=None,
            center_state=center_state,
        )
        self._ss_iv_matrices = iv_matrices

    def _run_first_stages(self):
        """Run one first-stage regression per endogenous variable."""
        if self.fitter == "duckdb":
            self._run_duckdb_joint_first_stages(
                table=self._STAGING_BASE,
                fs_view="_fs_view",
                has_intercept=self._has_intercept,
                is_demean=False,
            )
            return

        exog_sql = self._get_exog_sql()
        inst_sql = self._get_inst_sql()
        endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql = self.formula.outcomes[0].sql_name
        x_sql = exog_sql + inst_sql

        df = self._fetch_projected_df(
            self._STAGING_BASE,
            [outcome_sql] + x_sql + endog_sql + self._cluster_staging_cols,
        )
        self._staging_df = df
        n = len(df)
        Z_full = (
            df[x_sql].to_numpy(dtype=np.float64)
            if x_sql else np.empty((n, 0), dtype=np.float64)
        )
        if self._has_intercept:
            batch_XtX = np.zeros((1 + len(x_sql), 1 + len(x_sql)), dtype=np.float64)
            batch_XtX[0, 0] = float(n)
            if len(x_sql) > 0 and n > 0:
                dz = Z_full - Z_full[0]
                dz -= dz.mean(axis=0)
                is_const = np.max(Z_full, axis=0) == np.min(Z_full, axis=0)
                if np.any(is_const):
                    dz[:, is_const] = 0.0
                batch_XtX[1:, 1:] = dz.T @ dz
        else:
            batch_XtX = Z_full.T @ Z_full

        kept_exog, kept_inst = self._prune_first_stage_columns(
            self._STAGING_BASE, exog_sql, inst_sql, has_intercept=self._has_intercept,
            batch_XtX=batch_XtX,
        )
        kept_pos = self._kept_fs_pos
        kept_x_sql = kept_exog + kept_inst

        X_fs_base = Z_full[:, kept_pos] if kept_pos else np.empty((n, 0), dtype=np.float64)
        if self._has_intercept:
            X_fs = np.c_[np.ones(n, dtype=np.float64), X_fs_base]
            fs_coef_names_raw = ["Intercept"] + kept_x_sql
        else:
            X_fs = X_fs_base
            fs_coef_names_raw = list(kept_x_sql)

        w = np.ones(n, dtype=np.float64)
        ids = self._extract_cluster_ids(df)
        np_fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        no_vcov = getattr(self, "_no_vcov", False)
        coef_names = self._build_fs_display_names(
            kept_exog, kept_inst, include_intercept=self._has_intercept
        )
        sql_to_display = self._sql_to_display_map()
        kept_inst_display = [sql_to_display.get(s, s) for s in kept_inst]
        self._fitted_arrays = {}

        for endog_var in self.endogenous_vars:
            endog_obj = next(v for v in self.formula.endogenous if v.display_name == endog_var)
            y_j = df[endog_obj.sql_name].to_numpy(dtype=np.float64).reshape(-1, 1)
            fit = np_fitter.fit(
                X=X_fs, y=y_j, weights=w, coef_names=fs_coef_names_raw,
                allow_collinear_drop=False,
            )
            if no_vcov:
                vcov, meta = None, {}
            else:
                vcov, meta, _ = np_fitter.fit_vcov(
                    X=X_fs, y=y_j, weights=w, coefficients=fit.coefficients,
                    cluster_ids=ids, vcov_spec=self.vcov_spec, existing_result=fit,
                )
            coefs = fit.coefficients.flatten()
            cs = fit.center_state
            if cs is not None:
                fitted_vals = float(cs["y_mean"]) + (X_fs_base - cs["x_means"]) @ cs["beta_1"]
            else:
                fitted_vals = X_fs @ coefs
            self._fitted_arrays[f"fitted_{endog_obj.sql_name}"] = fitted_vals

            self._add_fitted_column(
                endog_sql=endog_obj.sql_name,
                x_sql=kept_x_sql,
                coefs=coefs,
                center_state=cs,
            )
            reg_results = RegressionResults(
                coefficients=coefs.reshape(-1, 1),
                coef_names=coef_names,
                vcov=vcov,
                n_obs=n,
                se_type=meta.get("vcov_type_detail", "none"),
                df_t=int(meta["dft"]) if meta.get("dft") is not None else None,
                dropped_collinear=list(self.dropped_collinear),
            )
            self._first_stage_results[endog_var] = FirstStageResults(
                endog_var=endog_var,
                results=reg_results,
                instrument_names=kept_inst_display,
            )

    # =========================================================================
    # Demean path: FE absorption via iterative demeaning
    # =========================================================================

    def _demean_all_variables(self) -> str:
        """Absorb fixed effects via :class:`IterativeDemeanTransformer` (method='demean').

        Runs the transformer once on the union of outcomes, exogenous
        regressors, endogenous variables, and instruments.  The result is
        stored in the ``_duckreg_demeaned_data`` temp table. A renaming view
        ``_demeaned_staging`` is created so that downstream SQL uses the
        original column names again.

        Sets ``self._demean_transformer``, ``self._demean_result_table``, and
        ``self._df_correction`` (total absorbed FE levels).

        Returns
        -------
        str
            Name of the renaming view (``"_demeaned_staging"``).
        """
        exog_sql         = self._get_exog_sql()
        actual_endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql      = [v.sql_name for v in self.formula.outcomes]
        inst_sql         = self._get_inst_sql()
        fe_sql_names     = self._resolve_fe_sql_names() if self.fe_cols else []
        staging_clusters = self._cluster_staging_cols
        cluster_col      = staging_clusters[0] if staging_clusters else None

        variables = self._dedupe_cols(outcome_sql + exog_sql + actual_endog_sql + inst_sql)

        prev_transformer = getattr(self, "_demean_transformer", None)
        if prev_transformer is not None:
            if hasattr(prev_transformer, "_frame"):
                prev_transformer._frame = None
            try:
                self.conn.unregister("_numpy_demeaned_data")
            except Exception:
                pass
            self._demean_transformer = None

        transformer = self._build_demean_transformer(
            source_table=self._STAGING_BASE,
            fe_sql_names=fe_sql_names,
            n_var_cols=len(variables),
            cluster_col=cluster_col,
            remove_singletons=False,
            fe_nesting=self.formula.get_fe_nesting(),
            carry_cols=self._get_transformer_carry_cols(),
            merged_fe_component_map=self.formula.get_merged_fe_component_map(),
            n_rows=self.n_obs,
        )
        self._demean_result_table = transformer.fit_transform(variables, where_clause="")
        self._demean_transformer  = transformer
        self._df_correction       = transformer.df_correction

        # Build a renaming view so downstream SQL uses original column names.
        rename_fragment = transformer.transform_query(variables)
        select_parts    = []
        if fe_sql_names:
            select_parts.append(", ".join(quote_identifier(c) for c in fe_sql_names))
        for sc in staging_clusters:
            if sc not in fe_sql_names:
                select_parts.append(quote_identifier(sc))
        select_parts.append(rename_fragment)

        self._drop_relation(self._DEMEANED_STAGING)
        self.conn.execute(f"""
        CREATE OR REPLACE TEMP VIEW {self._DEMEANED_STAGING} AS
        SELECT {', '.join(select_parts)}
        FROM {self._demean_result_table}
        """)

        logger.debug(
            f"_demean_all_variables: {len(variables)} variable(s) demeaned, "
            f"df_correction={self._df_correction}"
        )
        return self._DEMEANED_STAGING

    def _run_first_stages_demean(self):
        """Run first stages as plain OLS on the pre-demeaned data (no intercept)."""
        if self.fitter == "duckdb":
            self._run_duckdb_joint_first_stages(
                table=self._DEMEANED_STAGING,
                fs_view="_fs_demean_view",
                has_intercept=False,
                is_demean=True,
            )
            return

        exog_sql = self._get_exog_sql()
        inst_sql = self._get_inst_sql()
        endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql = self.formula.outcomes[0].sql_name
        cluster_cols = self._cluster_staging_cols
        x_sql = exog_sql + inst_sql

        frame = getattr(self._demean_transformer, "_frame", None)
        if frame is not None:
            resid_name = self._demean_transformer.residual_column_name
            n = len(frame)
            full_X = (
                np.column_stack([frame[resid_name(c)].to_numpy(dtype=np.float64) for c in x_sql])
                if x_sql else np.empty((n, 0), dtype=np.float64)
            )
            batch_Y = np.column_stack(
                [frame[resid_name(c)].to_numpy(dtype=np.float64) for c in endog_sql]
            )
            ids = self._extract_cluster_ids(frame)
        else:
            demeaned_df = self._fetch_projected_df(
                self._DEMEANED_STAGING,
                [outcome_sql] + x_sql + endog_sql + cluster_cols,
            )
            self._staging_df = demeaned_df
            n = len(demeaned_df)
            full_X = (
                demeaned_df[x_sql].to_numpy(dtype=np.float64)
                if x_sql else np.empty((n, 0), dtype=np.float64)
            )
            batch_Y = demeaned_df[endog_sql].to_numpy(dtype=np.float64)
            ids = self._extract_cluster_ids(demeaned_df)

        kept_exog, kept_inst = self._prune_first_stage_columns(
            self._DEMEANED_STAGING, exog_sql, inst_sql, has_intercept=False,
            batch_XtX=full_X.T @ full_X,
        )
        kept_pos = self._kept_fs_pos
        kept_x_sql = kept_exog + kept_inst
        batch_X = full_X[:, kept_pos] if kept_pos else np.empty((n, 0), dtype=np.float64)
        batch_XtX = batch_X.T @ batch_X
        batch_coefs = np.asarray(safe_solve(batch_XtX, batch_X.T @ batch_Y), dtype=np.float64)
        if batch_coefs.ndim == 1:
            batch_coefs = batch_coefs.reshape(-1, len(endog_sql))
        self._batch_fitted_endog = batch_X @ batch_coefs
        self.metadata["batched_first_stages"] = len(endog_sql)

        sql_to_display = self._sql_to_display_map()
        kept_inst_display = [sql_to_display.get(s, s) for s in kept_inst]
        np_fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        w = np.ones(n, dtype=np.float64)
        no_vcov = getattr(self, "_no_vcov", False)
        k_fe_nested, n_fe_fully_nested = (0, 0) if no_vcov else self._compute_fe_nesting()

        for j, endog_var in enumerate(self.endogenous_vars):
            endog_var_obj = next(v for v in self.formula.endogenous if v.display_name == endog_var)
            y = batch_Y[:, j].reshape(-1, 1)
            coefs = batch_coefs[:, j]
            fit = FitterResult(
                coefficients=coefs, coef_names=kept_x_sql, n_obs=n,
                XtX=batch_XtX, Xty=batch_X.T @ y,
            )
            if no_vcov:
                vcov, meta = None, {}
            else:
                vcov, meta, _ = np_fitter.fit_vcov(
                    X=batch_X, y=y, weights=w,
                    coefficients=fit.coefficients,
                    cluster_ids=ids,
                    vcov_spec=self.vcov_spec,
                    k_fe=self._df_correction,
                    n_fe=len(self.fe_cols or []),
                    k_fe_nested=k_fe_nested,
                    n_fe_fully_nested=n_fe_fully_nested,
                    existing_result=fit,
                )
            coefs = fit.coefficients.flatten()

            self._add_fitted_column_demean(
                endog_sql=endog_var_obj.sql_name,
                x_sql=kept_x_sql,
                coefs=coefs,
            )

            reg_results = RegressionResults(
                coefficients=coefs.reshape(-1, 1),
                coef_names=[sql_to_display.get(s, s) for s in kept_x_sql],
                vcov=vcov,
                n_obs=n,
                se_type=meta.get("vcov_type_detail", "none"),
                df_t=int(meta["dft"]) if meta.get("dft") is not None else None,
                dropped_collinear=list(self.dropped_collinear),
            )
            self._first_stage_results[endog_var] = FirstStageResults(
                endog_var=endog_var,
                results=reg_results,
                instrument_names=kept_inst_display,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"Demean first stage '{endog_var}': "
                    f"F-stat={self._first_stage_results[endog_var].f_statistic}"
                )

    # =========================================================================
    # Second stage setup
    # =========================================================================

    def _setup_second_stage(self):
        """Prepare second-stage estimation directly from the staging table (no FE)."""
        exog_sql         = self._kept_exog_sql if self._kept_exog_sql is not None else self._get_exog_sql()
        fitted_endog_sql = [f"fitted_{v.sql_name}" for v in self.formula.endogenous]
        actual_endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql      = [v.sql_name for v in self.formula.outcomes]
        inst_sql         = self._kept_inst_sql if self._kept_inst_sql is not None else self._get_inst_sql()

        self._exog_sql         = exog_sql
        self._fitted_endog_sql = fitted_endog_sql
        self._actual_endog_sql = actual_endog_sql
        self._outcome_sql      = outcome_sql
        self._inst_sql         = inst_sql
        self._ss_result_table  = self._STAGING_TABLE

        if self.fitter == "duckdb":
            self._create_compressed_view()
        else:
            self._build_numpy_arrays()

    def _create_compressed_view(self):
        """Create the observation-level working table for DuckDB 2SLS (no FE).

        Rows are kept at observation level so actual endogenous regressors and
        outcomes preserve exact within-stratum residual variance for iid/HC1 SEs.
        """
        weight_col = self._weight_col
        q_weight = quote_identifier(weight_col)

        group_cols = self._dedupe_cols(
            self._exog_sql
            + self._fitted_endog_sql
            + self._inst_sql
            + self._cluster_staging_cols
        )
        select_parts = [quote_identifier(c) for c in group_cols] + [f"1 AS {q_weight}"]
        for sql_name in self._outcome_sql:
            q = quote_identifier(sql_name)
            select_parts.append(f"{q} AS {quote_identifier(f'sum_{sql_name}')}")
            select_parts.append(f"CAST({q} AS DOUBLE) * CAST({q} AS DOUBLE) AS {quote_identifier(f'sum_{sql_name}_sq')}")
        for sql_name in self._actual_endog_sql:
            q = quote_identifier(sql_name)
            select_parts.append(f"{q} AS {quote_identifier(f'sum_{sql_name}')}")
            select_parts.append(f"CAST({q} AS DOUBLE) * CAST({q} AS DOUBLE) AS {quote_identifier(f'sum_{sql_name}_sq')}")
            if sql_name not in group_cols:
                select_parts.append(f"{q} AS {q}")
        self._drop_relation(self._COMPRESSED_VIEW)
        self.conn.execute(f"""
        CREATE OR REPLACE TEMP VIEW {self._COMPRESSED_VIEW} AS
        SELECT {', '.join(select_parts)}
        FROM {self._ss_result_table}
        """)

        if self.n_obs is None:
            row = self.conn.execute(
                f"SELECT COUNT(*) FROM {self._COMPRESSED_VIEW}"
            ).fetchone()
            self.n_obs = int(row[0]) if row and row[0] else 0
        self.n_compression_base_rows = self.n_obs
        self.n_compressed_rows = self.n_obs
        self._df_compressed = None
        self._data_fetched = False

    def _create_demeaned_fit_view(self):
        """Create the DuckDB fit view over ``_DEMEANED_STAGING``."""
        outcome_col = self._outcome_sql[0]
        q_out = quote_identifier(outcome_col)
        q_sum = quote_identifier(f"sum_{outcome_col}")
        q_sum_sq = quote_identifier(f"sum_{outcome_col}_sq")
        q_out_sq = quote_identifier(f"{outcome_col}_sq")
        q_weight = quote_identifier(self._weight_col)
        self._drop_relation(f"{self._DEMEANED_STAGING}_fit")
        self.conn.execute(f"""
        CREATE OR REPLACE TEMP VIEW {self._DEMEANED_STAGING}_fit AS
        SELECT *,
               1 AS {q_weight},
               {q_out} AS {q_sum},
               CAST({q_out} AS DOUBLE) * CAST({q_out} AS DOUBLE) AS {q_sum_sq},
               CAST({q_out} AS DOUBLE) * CAST({q_out} AS DOUBLE) AS {q_out_sq}
        FROM {self._DEMEANED_STAGING}
        """)

    def _prepare_duckdb_fallback(self):
        """Ensure DuckDB second-stage views exist when estimate() falls back from NumPy."""
        if self.fe_cols:
            self._create_demeaned_fit_view()
        else:
            self._create_compressed_view()

    def _setup_second_stage_demean(self):
        """Rebuild the demeaned staging view (with fitted columns) and populate
        numpy arrays for second-stage estimation (demean path)."""
        exog_sql         = self._kept_exog_sql if self._kept_exog_sql is not None else self._get_exog_sql()
        fitted_endog_sql = [f"fitted_{v.sql_name}" for v in self.formula.endogenous]
        actual_endog_sql = [v.sql_name for v in self.formula.endogenous]
        outcome_sql      = [v.sql_name for v in self.formula.outcomes]
        inst_sql         = self._kept_inst_sql if self._kept_inst_sql is not None else self._get_inst_sql()
        staging_clusters = self._cluster_staging_cols

        self._exog_sql         = exog_sql
        self._fitted_endog_sql = fitted_endog_sql
        self._actual_endog_sql = actual_endog_sql
        self._outcome_sql      = outcome_sql
        self._inst_sql         = inst_sql

        demean_vars     = self._dedupe_cols(outcome_sql + exog_sql + actual_endog_sql + inst_sql)
        rename_fragment = self._demean_transformer.transform_query(demean_vars)
        fe_sql_names    = self._resolve_fe_sql_names()
        select_parts    = []
        if fe_sql_names:
            select_parts.append(", ".join(quote_identifier(c) for c in fe_sql_names))
        for sc in staging_clusters:
            if sc not in fe_sql_names:
                select_parts.append(quote_identifier(sc))
        select_parts.append(rename_fragment)
        for fc in fitted_endog_sql:
            expr = self._fitted_exprs.get(fc)
            if expr is not None:
                select_parts.append(f"({expr}) AS {quote_identifier(fc)}")
            else:
                select_parts.append(quote_identifier(fc))

        self._drop_relation(self._DEMEANED_STAGING)
        self.conn.execute(f"""
        CREATE OR REPLACE TEMP VIEW {self._DEMEANED_STAGING} AS
        SELECT {', '.join(select_parts)}
        FROM {self._demean_result_table}
        """)

        self._ss_result_table = self._DEMEANED_STAGING

        if self.fitter == "duckdb":
            self._create_demeaned_fit_view()
            logger.debug("Created demeaned fit view for DuckDB second stage.")
        else:
            self._build_numpy_arrays_demean()

    def _second_stage_pre_demean_ss(self) -> Optional[List[Optional[float]]]:
        """Pre-demean SS aligned to second-stage regressors (using raw endog SS for fitted_<endog>)."""
        if not self.fe_cols or self._demean_transformer is None:
            return None
        pre_map = getattr(self._demean_transformer, "pre_demean_ss", None)
        if not pre_map:
            return None
        return [pre_map.get(c) for c in (self._exog_sql + self._actual_endog_sql)]

    def _estimate_duckdb_demean(self) -> np.ndarray:
        """Estimate second-stage coefficients via DuckDB (demean path, no intercept)."""
        x_sql       = self._exog_sql + self._fitted_endog_sql
        residual_x  = self._exog_sql + self._actual_endog_sql
        y_col       = self._outcome_sql[0]
        cluster_col = self._cluster_fitter_arg()
        view        = f"{self._DEMEANED_STAGING}_fit"

        self.coef_names_     = self._build_second_stage_coef_names(include_intercept=False)
        self._coef_sql_names = x_sql
        if self._joint_iv_cache is not None:
            self._fitter_result = self._joint_iv_cache
            self._joint_iv_cache = None
            self.n_obs = self._fitter_result.n_obs
            return self._fitter_result.coefficients

        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        self._fitter_result = duckdb_fitter.fit(
            table_name=view,
            x_cols=x_sql,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=False,
            cluster_col=cluster_col,
            residual_x_cols=residual_x,
            coef_names=self.coef_names_,
            allow_collinear_drop=False,
            pre_demean_ss=self._second_stage_pre_demean_ss(),
        )

        self.n_obs           = self._fitter_result.n_obs
        return self._fitter_result.coefficients

    def _fit_vcov_duckdb_demean(self, vcov_spec: VcovSpec = None):
        """Compute IV vcov via DuckDB for the demean path (no intercept)."""
        if vcov_spec is None:
            vcov_spec = VcovSpec.build('HC1', None, is_iv=True)
        x_sql       = self._exog_sql + self._fitted_endog_sql
        residual_x  = self._exog_sql + self._actual_endog_sql
        z_cols      = self._exog_sql + self._inst_sql
        y_col       = self._outcome_sql[0]
        cluster_col = self._cluster_fitter_arg()
        view        = f"{self._DEMEANED_STAGING}_fit"
        k_fe_nested, n_fe_fully_nested = self._compute_fe_nesting()

        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=0.0, se_type=vcov_spec.vcov_detail)
        vcov, vcov_meta, _ = duckdb_fitter.fit_vcov(
            table_name=view,
            x_cols=x_sql,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=False,
            coefficients=self.point_estimate,
            cluster_col=cluster_col,
            vcov_spec=vcov_spec,
            residual_x_cols=residual_x,
            z_cols=z_cols,
            is_iv=True,
            k_fe=self._df_correction,
            n_fe=len(self.fe_cols or []),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            existing_result=self._fitter_result,
            iv_matrices=self._ss_iv_matrices,
        )
        self._ss_iv_matrices = None
        self.vcov        = vcov
        self.vcov_spec   = vcov_spec
        self.vcov_meta   = vcov_meta
        self.ssc_config  = vcov_spec.ssc.to_dict()
        self._se_type    = vcov_meta["vcov_type_detail"]
        self._n_clusters = vcov_meta.get("n_clusters")
        self._results    = None

    def _add_fitted_column_demean(
        self,
        endog_sql: str,
        x_sql: List[str],
        coefs: np.ndarray,
    ):
        """Record first-stage fitted expression for projection in *_DEMEANED_STAGING*."""
        fitted_col   = f"fitted_{endog_sql}"
        if x_sql:
            expr_parts = [
                f"({float(coefs[i]):.17e} * "
                f"CAST({quote_identifier(self._demean_transformer.residual_column_name(col))} AS DOUBLE))"
                for i, col in enumerate(x_sql)
            ]
            fitted_expr = " + ".join(expr_parts)
        else:
            fitted_expr = "0.0"

        self._fitted_exprs[fitted_col] = fitted_expr
        logger.debug(f"Recorded fitted expression '{fitted_col}' for demeaned view.")

    def _build_numpy_arrays_demean(self):
        """Build numpy arrays for second-stage estimation (demean path, no intercept)."""
        x_fitted_cols = self._exog_sql + self._fitted_endog_sql
        x_actual_cols = self._exog_sql + self._actual_endog_sql
        z_cols = self._exog_sql + self._inst_sql

        frame = getattr(self._demean_transformer, "_frame", None)
        if frame is not None and self._batch_fitted_endog is not None:
            resid_name = self._demean_transformer.residual_column_name
            n = len(frame)
            self._y = frame[resid_name(self._outcome_sql[0])].to_numpy(dtype=np.float64).reshape(-1, 1)
            exog_arr = (
                np.column_stack([frame[resid_name(c)].to_numpy(dtype=np.float64) for c in self._exog_sql])
                if self._exog_sql else np.empty((n, 0), dtype=np.float64)
            )
            actual_arr = np.column_stack(
                [frame[resid_name(c)].to_numpy(dtype=np.float64) for c in self._actual_endog_sql]
            )
            inst_arr = (
                np.column_stack([frame[resid_name(c)].to_numpy(dtype=np.float64) for c in self._inst_sql])
                if self._inst_sql else np.empty((n, 0), dtype=np.float64)
            )
            fitted_arr = self._batch_fitted_endog
            self._X_fitted = np.hstack([exog_arr, fitted_arr])
            self._X_actual = np.hstack([exog_arr, actual_arr])
            self._Z = np.hstack([exog_arr, inst_arr])
            self._cluster_ids = self._extract_cluster_ids(frame)
            self._batch_fitted_endog = None
        elif self._staging_df is not None and self._batch_fitted_endog is not None:
            df = self._staging_df
            n = len(df)
            self._y = df[self._outcome_sql[0]].to_numpy(dtype=np.float64).reshape(-1, 1)
            exog_arr = (
                df[self._exog_sql].to_numpy(dtype=np.float64).reshape(n, -1)
                if self._exog_sql else np.empty((n, 0), dtype=np.float64)
            )
            actual_arr = df[self._actual_endog_sql].to_numpy(dtype=np.float64).reshape(n, -1)
            inst_arr = (
                df[self._inst_sql].to_numpy(dtype=np.float64).reshape(n, -1)
                if self._inst_sql else np.empty((n, 0), dtype=np.float64)
            )
            self._X_fitted = np.hstack([exog_arr, self._batch_fitted_endog])
            self._X_actual = np.hstack([exog_arr, actual_arr])
            self._Z = np.hstack([exog_arr, inst_arr])
            self._cluster_ids = self._extract_cluster_ids(df)
            self._staging_df = None
            self._batch_fitted_endog = None
        else:
            df = self._fetch_projected_df(
                self._ss_result_table,
                [self._outcome_sql[0]] + x_fitted_cols + x_actual_cols + z_cols + self._cluster_staging_cols,
            )
            n = len(df)
            self._y = df[self._outcome_sql[0]].values.reshape(-1, 1)
            self._X_fitted = df[x_fitted_cols].values
            self._X_actual = df[x_actual_cols].values
            self._Z = df[z_cols].values
            self._cluster_ids = self._extract_cluster_ids(df)

        self._weights = np.ones(n)
        self.n_obs = n
        self.coef_names_ = self._build_second_stage_coef_names(include_intercept=False)
        self._coef_sql_names = x_fitted_cols

        logger.debug(
            f"_build_numpy_arrays_demean: n={n}, "
            f"X_fitted.shape={self._X_fitted.shape}, "
            f"Z.shape={self._Z.shape}, df_correction={self._df_correction}"
        )

    def _build_numpy_arrays(self):
        """Build numpy arrays for estimation (no FE), reusing single-fetch staging df."""
        x_fitted_cols = self._exog_sql + self._fitted_endog_sql
        x_actual_cols = self._exog_sql + self._actual_endog_sql
        z_cols = self._exog_sql + self._inst_sql

        if self._staging_df is not None and self._fitted_arrays is not None:
            df = self._staging_df
            n = len(df)
            self._y = df[self._outcome_sql[0]].to_numpy(dtype=np.float64).reshape(-1, 1)
            exog_arr = (
                df[self._exog_sql].to_numpy(dtype=np.float64).reshape(n, -1)
                if self._exog_sql else np.empty((n, 0), dtype=np.float64)
            )
            fitted_arr = np.column_stack([self._fitted_arrays[fc] for fc in self._fitted_endog_sql])
            actual_arr = df[self._actual_endog_sql].to_numpy(dtype=np.float64).reshape(n, -1)
            inst_arr = (
                df[self._inst_sql].to_numpy(dtype=np.float64).reshape(n, -1)
                if self._inst_sql else np.empty((n, 0), dtype=np.float64)
            )
            X_fitted_raw = np.hstack([exog_arr, fitted_arr])
            X_actual_raw = np.hstack([exog_arr, actual_arr])
            Z_raw = np.hstack([exog_arr, inst_arr])
            self._cluster_ids = self._extract_cluster_ids(df)
            self._staging_df = None
            self._fitted_arrays = None
        else:
            df = self._fetch_projected_df(
                self._ss_result_table,
                [self._outcome_sql[0]] + x_fitted_cols + x_actual_cols + z_cols + self._cluster_staging_cols,
            )
            n = len(df)
            self._y = df[self._outcome_sql[0]].values.reshape(-1, 1)

            def _to_2d(cols: List[str]) -> np.ndarray:
                if not cols:
                    return np.empty((n, 0), dtype=np.float64)
                arr = df[cols].to_numpy(dtype=np.float64)
                return arr.reshape(-1, 1) if arr.ndim == 1 else arr

            X_fitted_raw = _to_2d(x_fitted_cols)
            X_actual_raw = _to_2d(x_actual_cols)
            Z_raw = _to_2d(z_cols)
            self._cluster_ids = self._extract_cluster_ids(df)

        if self._has_intercept:
            self._X_fitted = np.c_[np.ones(n), X_fitted_raw]
            self._X_actual = np.c_[np.ones(n), X_actual_raw]
            self._Z = np.c_[np.ones(n), Z_raw]
            self.coef_names_ = self._build_second_stage_coef_names(include_intercept=True)
            self._coef_sql_names = ["Intercept"] + x_fitted_cols
        else:
            self._X_fitted = X_fitted_raw
            self._X_actual = X_actual_raw
            self._Z = Z_raw
            self.coef_names_ = self._build_second_stage_coef_names(include_intercept=False)
            self._coef_sql_names = list(x_fitted_cols)

        self._weights = np.ones(n)
        self.n_obs = n

    # =========================================================================
    # Estimation
    # =========================================================================

    def _estimate_numpy(self) -> np.ndarray:
        if self._X_fitted is None:
            raise RuntimeError("compress_data() must be called before estimate()")
        fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        self._fitter_result = fitter.fit(
            X=self._X_fitted,
            y=self._y,
            weights=self._weights,
            coef_names=self.coef_names_,
            allow_collinear_drop=False,
            pre_demean_ss=self._second_stage_pre_demean_ss(),
            residual_X=self._X_actual,
        )
        return self._fitter_result.coefficients

    def _estimate_duckdb(self) -> np.ndarray:
        x_sql       = self._exog_sql + self._fitted_endog_sql
        residual_x  = self._exog_sql + self._actual_endog_sql
        y_col       = f"sum_{self._outcome_sql[0]}"
        cluster_col = self._cluster_fitter_arg()

        self.coef_names_     = self._build_second_stage_coef_names(include_intercept=self._has_intercept)
        self._coef_sql_names = (["Intercept"] + x_sql) if self._has_intercept else list(x_sql)
        if self._joint_iv_cache is not None:
            self._fitter_result = self._joint_iv_cache
            self._joint_iv_cache = None
            return self._fitter_result.coefficients

        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
        self._fitter_result = duckdb_fitter.fit(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_sql,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=self._has_intercept,
            cluster_col=cluster_col,
            residual_x_cols=residual_x,
            coef_names=self.coef_names_,
            allow_collinear_drop=False,
        )

        return self._fitter_result.coefficients

    # =========================================================================
    # Variance-covariance
    # =========================================================================

    def fit_vcov(self, se_method: str = "HC1"):
        """Compute vcov with correct 2SLS formula using actual residuals."""
        vcov_spec = self.vcov_spec or VcovSpec.build(
            se_method, None, has_fixef=bool(self.fe_cols), is_iv=True
        )
        if self.fitter == "duckdb":
            if self.fe_cols:
                self._fit_vcov_duckdb_demean(vcov_spec)
            else:
                self._fit_vcov_duckdb(vcov_spec)
        else:
            self._fit_vcov_numpy(vcov_spec)

    def _compute_fe_nesting(self) -> Tuple[int, int]:
        """Compute (k_fe_nested, n_fe_fully_nested) for SSC kfixef='nonnested'."""
        if self._fe_nesting_cache is not None:
            return self._fe_nesting_cache
        if not self.fe_cols:
            self._fe_nesting_cache = (0, 0)
            return self._fe_nesting_cache

        fe_cols = self._resolve_fe_sql_names()
        self._fe_nesting_cache = self._compute_fe_nesting_for_table(
            self._STAGING_TABLE, fe_cols, self._cluster_staging_cols
        )
        return self._fe_nesting_cache

    def _fit_vcov_numpy(self, vcov_spec: VcovSpec = None):
        if self._X_actual is None or self._X_fitted is None or self._Z is None:
            raise RuntimeError("compress_data() must be called before fit_vcov()")
        if vcov_spec is None:
            vcov_spec = VcovSpec.build('HC1', None, is_iv=True)
        k_fe_nested, n_fe_fully_nested = self._compute_fe_nesting()
        fitter = NumpyFitter(alpha=0.0, se_type=vcov_spec.vcov_detail)
        vcov, vcov_meta, _ = fitter.fit_vcov(
            X=self._X_fitted,
            y=self._y,
            weights=self._weights,
            coefficients=self.point_estimate,
            cluster_ids=self._cluster_ids,
            vcov_spec=vcov_spec,
            Z=self._Z,
            is_iv=True,
            residual_X=self._X_actual,
            k_fe=self._df_correction,
            n_fe=len(self.fe_cols or []),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            existing_result=self._fitter_result,
        )
        self.vcov        = vcov
        self.vcov_spec   = vcov_spec
        self.vcov_meta   = vcov_meta
        self.ssc_config  = vcov_spec.ssc.to_dict()
        self._se_type    = vcov_meta["vcov_type_detail"]
        self._n_clusters = vcov_meta.get("n_clusters")
        self._results    = None

    def _fit_vcov_duckdb(self, vcov_spec: VcovSpec = None):
        if vcov_spec is None:
            vcov_spec = VcovSpec.build('HC1', None, is_iv=True)
        x_sql      = self._exog_sql + self._fitted_endog_sql
        residual_x = self._exog_sql + self._actual_endog_sql
        y_col      = f"sum_{self._outcome_sql[0]}"
        z_cols     = self._exog_sql + self._inst_sql
        cluster_col = self._cluster_fitter_arg()

        duckdb_fitter = DuckDBFitter(conn=self.conn, alpha=0.0, se_type=vcov_spec.vcov_detail)
        vcov, vcov_meta, _ = duckdb_fitter.fit_vcov(
            table_name=self._COMPRESSED_VIEW,
            x_cols=x_sql,
            y_col=y_col,
            weight_col=self._weight_col,
            add_intercept=self._has_intercept,
            coefficients=self.point_estimate,
            cluster_col=cluster_col,
            vcov_spec=vcov_spec,
            residual_x_cols=residual_x,
            z_cols=z_cols,
            is_iv=True,
            existing_result=self._fitter_result,
            iv_matrices=self._ss_iv_matrices,
        )
        self._ss_iv_matrices = None
        self.vcov        = vcov
        self.vcov_spec   = vcov_spec
        self.vcov_meta   = vcov_meta
        self.ssc_config  = vcov_spec.ssc.to_dict()
        self._se_type    = vcov_meta["vcov_type_detail"]
        self._n_clusters = vcov_meta.get("n_clusters")
        self._results    = None

    # =========================================================================
    # Fitted-value transfer  (design_matrix → staging table)
    # =========================================================================

    def _add_fitted_column(
        self,
        endog_sql: str,
        x_sql: List[str],
        coefs: np.ndarray,
        center_state: Optional[Dict[str, Any]] = None,
    ):
        """Compute first-stage fitted values directly on the staging table."""
        fitted_col = f"fitted_{endog_sql}"

        if self._has_intercept and center_state is not None and len(center_state["x_means"]) == len(x_sql):
            x_means = center_state["x_means"]
            beta_1 = center_state["beta_1"]
            expr_parts = [f"{float(center_state['y_mean']):.17e}"]
            for i, col in enumerate(x_sql):
                expr_parts.append(
                    f"({float(beta_1[i]):.17e} * (CAST({quote_identifier(col)} AS DOUBLE) - ({float(x_means[i]):.17e})))"
                )
        elif self._has_intercept:
            expr_parts = [f"{float(coefs[0]):.17e}"]
            for i, col in enumerate(x_sql):
                expr_parts.append(f"({float(coefs[i + 1]):.17e} * CAST({quote_identifier(col)} AS DOUBLE))")
        else:
            if x_sql:
                expr_parts = [
                    f"({float(coefs[i]):.17e} * CAST({quote_identifier(col)} AS DOUBLE))"
                    for i, col in enumerate(x_sql)
                ]
            else:
                expr_parts = ["0.0"]
        fitted_expr = " + ".join(expr_parts)

        self._fitted_exprs[fitted_col] = fitted_expr
        fitted_selects = ", ".join(
            f"({expr}) AS {quote_identifier(col)}"
            for col, expr in self._fitted_exprs.items()
        )
        self.conn.execute(
            f"CREATE OR REPLACE TEMP VIEW {self._STAGING_TABLE} AS "
            f"SELECT *, {fitted_selects} FROM {self._STAGING_BASE}"
        )
        logger.debug(f"Projected fitted column '{fitted_col}' into {self._STAGING_TABLE}.")

    # =========================================================================
    # Singleton removal
    # =========================================================================

    def _remove_singleton_fe_observations(self):
        if not self.remove_singletons or not self.fe_cols:
            return
        fe_sql_names = self._resolve_fe_sql_names()
        if fe_sql_names:
            self._remove_singleton_observations(self._STAGING_BASE, fe_sql_names)

    # =========================================================================
    # Column name helpers
    # =========================================================================

    def _get_exog_sql(self) -> List[str]:
        """SQL names of exogenous (non-intercept, non-endogenous) covariates and interactions."""
        return [
            v.sql_name for v in self.formula.covariates
            if not v.is_intercept() and v.display_name not in self.endogenous_vars
        ] + [inter.sql_name for inter in self.formula.interactions]

    def _get_inst_sql(self) -> List[str]:
        """SQL names of instruments."""
        return [v.sql_name for v in self.formula.instruments]

    def _sql_to_display_map(self) -> Dict[str, str]:
        """Map SQL column names back to user-facing display names."""
        mapping = {v.sql_name: v.display_name for v in self.formula.covariates}
        mapping.update({i.sql_name: i.name for i in self.formula.interactions})
        mapping.update({v.sql_name: v.display_name for v in self.formula.endogenous})
        mapping.update({v.sql_name: v.display_name for v in self.formula.instruments})
        return mapping

    def _build_fs_display_names(
        self,
        exog_sql: List[str],
        inst_sql: List[str],
        include_intercept: bool = True,
    ) -> List[str]:
        """Human-readable coefficient names for first-stage output."""
        sql_to_display = self._sql_to_display_map()
        names = ["Intercept"] if include_intercept else []
        for sql in exog_sql:
            names.append(sql_to_display.get(sql, sql))
        for sql in inst_sql:
            names.append(sql_to_display.get(sql, sql))
        return names

    def _build_second_stage_coef_names(self, include_intercept: bool = True) -> List[str]:
        """Human-readable coefficient names for second-stage output."""
        sql_to_display = self._sql_to_display_map()
        names = ["Intercept"] if include_intercept else []
        for sql in (self._exog_sql or []):
            names.append(sql_to_display.get(sql, sql))
        for sql in (self._fitted_endog_sql or []):
            base = sql[len("fitted_"):] if sql.startswith("fitted_") else sql
            names.append(sql_to_display.get(base, base))
        return names
