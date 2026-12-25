"""
Generalized linear mediation estimator for large datasets.

``DuckMediation`` fits a system of equations representing parallel linear
mediation:

    For each mediator ``m_k`` in ``M``:
        m_k = alpha_k + A_k · X + G_k · C + u_k          (mediator equations)

    Outcome equation:
        Y   = beta   + C' · X  + B · M  + P · C + e

where X are the focal exposures, M the mediators, and C the controls.

Direct, specific indirect, total indirect, and total effects are derived
from the estimated equation-level coefficients using the delta method for
analytical standard errors.

Supported FE methods: ``'demean'`` (iterative MAP / exact FE solver).
Supported SE types: anything accepted by :class:`~duckreg.core.vcov.VcovSpec`.
Supported backends: ``'numpy'`` (always) and ``'duckdb'`` (staged to numpy
after FE absorption — pure DuckDB aggregation is not yet implemented for
multi-equation mediation).
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import DuckEstimator, SEMethod
from ..core.linalg import safe_inv, safe_solve, select_full_rank_columns
from ..core.fitters.numpy_fitter import NumpyFitter
from ..core.fitters.base import FitterResult
from ..core.transformers import IterativeDemeanTransformer
from ..core.vcov import VcovSpec
from ..core.results import RegressionResults, MediationEffects, MediationResults


# ============================================================================
# EquationSpec — internal per-equation layout descriptor
# ============================================================================

@dataclass
class EquationSpec:
    """Internal description of a single regression equation.

    Used by :class:`DuckMediation` to encapsulate per-equation regressor
    lists and metadata without duplicating logic.

    Parameters
    ----------
    name : str
        Identifier for the equation (mediator column name, or
        ``'__outcome__'``).
    dependent : str
        SQL column name of the dependent variable.
    regressors : List[str]
        SQL column names of the regressors, *excluding* the intercept.
    has_intercept : bool
        Whether an intercept is included.  ``False`` for iterative-demean
        path (already zero-mean).
    exposure_indices : List[int]
        Zero-based positions of the exposure variables within *regressors*.
    mediator_indices : List[int]
        Zero-based positions of the mediator variables within *regressors*
        (empty for mediator equations).
    display_map : Dict[str, str]
        Map from SQL column name to display name shown in summaries.
    fe_correction : int
        Number of absorbed FE levels for DOF adjustment (demean path).
    n_fe : int
        Number of FE dimensions (demean path).
    """

    name: str
    dependent: str
    regressors: List[str]
    has_intercept: bool = field(default=True)
    exposure_indices: List[int] = field(default_factory=list)
    mediator_indices: List[int] = field(default_factory=list)
    display_map: Dict[str, str] = field(default_factory=dict)
    fe_correction: int = 0
    n_fe: int = 0

    @property
    def coef_names(self) -> List[str]:
        """Human-readable coefficient names (intercept first if present)."""
        names = []
        if self.has_intercept:
            names.append("Intercept")
        for col in self.regressors:
            names.append(self.display_map.get(col, col))
        return names

    @property
    def n_params(self) -> int:
        """Total number of parameters including intercept."""
        return len(self.regressors) + int(self.has_intercept)

    def intercept_offset(self) -> int:
        """Offset to add to regressor index to get parameter index."""
        return 1 if self.has_intercept else 0

logger = logging.getLogger(__name__)


class DuckMediation(DuckEstimator):
    """System-of-equations linear mediation estimator.

    Fits a parallel mediation system (no mediator-to-mediator paths)
    for large datasets using DuckDB for data preparation and optional
    fixed-effect absorption.

    Parameters
    ----------
    db_name : str
        DuckDB database path (``':memory:'`` for in-memory operation).
    table_name : str
        Source table / view name inside DuckDB.
    outcome : str
        Column name of the outcome variable Y.
    exposures : List[str]
        Column names of the focal exposure variables X.
    mediators : List[str], optional
        Column names of mediator variables M.  Pass an empty list (or omit)
        for a plain outcome regression without mediation.
    controls : List[str], optional
        Column names of control variables C.
    fe_cols : List[str], optional
        Column names of the fixed-effect dimensions.
    fe_method : {'demean'}
        FE absorption strategy.  Ignored when ``fe_cols`` is empty.
        ``'demean'`` (default) absorbs FEs once via iterative demeaning and runs
        all equations without an intercept.
    cluster_col : str, optional
        Column name for cluster-robust standard errors.  Can also be
        supplied via ``se_method={'CRV1': 'col'}`` at :meth:`fit` time.
    vcov_spec : VcovSpec, optional
        Pre-parsed variance-covariance specification.  Built automatically
        from ``se_method`` when not provided.
    fitter : str
        ``'numpy'`` (default) or ``'duckdb'``.  Both paths stage data into
        numpy arrays after FE absorption; the setting currently controls
        staging behaviour only.
    subset : str, optional
        SQL ``WHERE`` clause to filter the source table.
    seed : int
        Random seed.
    remove_singletons : bool
        Drop singleton FE groups (observations that are the sole member of
        a FE cell).
    max_iterations : int
        Maximum MAP iterations for the ``'demean'`` path.
    tolerance : float
        MAP convergence tolerance.
    duckdb_kwargs : Dict, optional
        DuckDB resource settings (e.g. ``threads``, ``memory_limit``).
    """

    _STAGING_TABLE = "_mediation_staging"
    _DEMEAN_VIEW   = "_mediation_demeaned"
    _FIT_VIEW      = "_mediation_fit"
    _CLUSTER_ALIAS = "__cluster__"
    _supports_compression = False

    # ------------------------------------------------------------------
    # Expression-variable helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _col_alias(name: str) -> str:
        """Return the SQL-safe alias for a column name or parenthesised expression."""
        from ..utils.formula_parser import _make_sql_safe_name
        return _make_sql_safe_name(name) if name.startswith('(') else name

    @staticmethod
    def _col_select_expr(raw_name: str, bool_cols: set) -> str:
        """Return a SELECT fragment for one variable.

        * Expression ``(col == 190)``  →  ``CAST((col = 190) AS SMALLINT) AS alias``
        * Boolean column               →  ``CAST(col AS SMALLINT) AS col``
        * Plain column                 →  ``col``
        """
        import re as _re
        from ..utils.formula_parser import _make_sql_safe_name, quote_identifier
        if raw_name.startswith('('):
            alias    = _make_sql_safe_name(raw_name)
            sql_expr = _re.sub(r'(?<![!<>=])={2}(?!=)', '=', raw_name)
            return f"CAST({sql_expr} AS SMALLINT) AS {quote_identifier(alias)}"
        q_raw = quote_identifier(raw_name)
        if raw_name in bool_cols:
            return f"CAST({q_raw} AS SMALLINT) AS {q_raw}"
        return q_raw

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        db_name: str,
        table_name: str,
        outcome: str,
        exposures: List[str],
        mediators: Optional[List[str]] = None,
        controls: Optional[List[str]] = None,
        fe_cols: Optional[List[str]] = None,
        fe_method: str = "demean",
        cluster_col: Optional[str] = None,
        vcov_spec: Optional[VcovSpec] = None,
        fitter: str = "numpy",
        subset: Optional[str] = None,
        seed: int = 42,
        remove_singletons: bool = True,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        duckdb_kwargs: Optional[Dict] = None,
        formula=None,
        has_intercept: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            fitter=fitter,
            remove_singletons=remove_singletons,
            duckdb_kwargs=duckdb_kwargs,
            retain_compressed=kwargs.pop("retain_compressed", False),
            demean_backend=kwargs.pop("demean_backend", "auto"),
            max_iterations=max_iterations,
            tolerance=tolerance,
            **kwargs,
        )

        # ── variable blocks ─────────────────────────────────────────────
        self._formula       = formula  # FormulaParser result; preserves transforms/interactions
        self._display_map: Dict[str, str] = {}
        self._exposures_raw = list(exposures)
        self._mediators_raw = list(mediators or [])
        self._controls_raw  = list(controls or [])

        if self._formula is not None:
            out_var = self._formula.outcomes[0]
            self.outcome_col = out_var.sql_name
            self._display_map[out_var.sql_name] = out_var.display_name
            # the parser never puts the same term in both covariates and mediators
            exp_vars = [v for v in self._formula.covariates if not v.is_intercept()]
            self.exposures_sql = [v.sql_name for v in exp_vars] + [
                inter.sql_name for inter in self._formula.interactions
            ]
            for v in exp_vars:
                self._display_map[v.sql_name] = v.display_name
            for inter in self._formula.interactions:
                self._display_map[inter.sql_name] = inter.name
            self.mediators_sql = [v.sql_name for v in self._formula.mediators]
            for v in self._formula.mediators:
                self._display_map[v.sql_name] = v.display_name
            self.controls_sql = [self._col_alias(v) for v in self._controls_raw]
        else:
            self.outcome_col   = outcome
            self.exposures_sql = [self._col_alias(v) for v in self._exposures_raw]
            self.mediators_sql = [self._col_alias(v) for v in self._mediators_raw]
            self.controls_sql  = [self._col_alias(v) for v in self._controls_raw]
        self.fe_cols        = list(fe_cols or [])
        self.cluster_col    = cluster_col
        self.fe_method      = fe_method if self.fe_cols else None
        self.subset         = subset
        self.vcov_spec      = vcov_spec
        self._no_fe_has_intercept = (
            bool(getattr(self._formula, "has_intercept", True))
            if has_intercept is None
            else bool(has_intercept)
        )

        # convenience aliases expected by DuckEstimator helpers
        self.outcome_vars   = [outcome]
        self.covariates     = self.exposures_sql + self.mediators_sql + self.controls_sql

        if self.fe_method is not None and self.fe_method != "demean":
            raise ValueError(
                f"DuckMediation: fe_method must be 'demean', "
                f"got {self.fe_method!r}."
            )
        if (
            not self.fe_cols
            and not self._no_fe_has_intercept
            and not self.exposures_sql
            and not self.controls_sql
        ):
            raise ValueError(
                "No-intercept mediation requires at least one exposure or control "
                "variable when no fixed effects are present."
            )

        # ── FE transformer settings ──────────────────────────────────────
        self.max_iterations        = max_iterations
        self.tolerance             = tolerance

        # ── internal state ───────────────────────────────────────────────
        #  per-equation data: name -> {X, y, cluster_ids, eq_spec}
        self._eq_data: Dict[str, Dict[str, Any]] = {}
        #  per-equation raw fitter results (no vcov)
        self._eq_raw: Dict[str, Any] = {}
        #  demean transformer (set after compress_data on demean path)
        self._demean_transformer: Optional[IterativeDemeanTransformer] = None
        self._df_correction: int = 0

        self.mediation_results: Optional[MediationResults] = None
        self.n_rows_dropped_singletons: int = 0

        logger.debug(
            f"DuckMediation: outcome={outcome}, "
            f"exposures={self.exposures_sql}, "
            f"mediators={self.mediators_sql}, "
            f"fe={self.fe_cols}, fe_method={self.fe_method}"
        )

    def _get_n_coefs(self) -> int:
        return max(
            1,
            len(self.exposures_sql) + len(self.mediators_sql) + len(self.controls_sql)
            + (0 if (self.fe_cols or not self._no_fe_has_intercept) else 1),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def _cluster_staging_cols(self) -> List[str]:
        """Names of cluster columns in the staging / transformed table."""
        eff_cols = self._effective_cluster_cols
        if not eff_cols:
            return []
        fe_names_set = set(self.fe_cols)
        if self._formula is not None:
            fe_names_set.update(self._formula.get_fe_sql_names())
        result: List[str] = []
        for idx, eff in enumerate(eff_cols):
            if eff in fe_names_set:
                result.append(eff)
            else:
                result.append(self._CLUSTER_ALIAS if idx == 0 else f"__cluster_{idx}__")
        return result

    @property
    def _cluster_staging_col(self) -> Optional[str]:
        """Name of the primary cluster column in the staging / transformed table."""
        cols = self._cluster_staging_cols
        return cols[0] if cols else None

    def _cluster_fitter_arg(self):
        """Return None, str, or List[str] for DuckDBFitter."""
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
            raise ValueError(f"Cluster column(s) {missing} missing from mediation staging DataFrame.")
        if len(cols) == 1:
            return df[cols[0]].values
        return [df[c].values for c in cols]

    def _get_transformer_carry_cols(self) -> List[str]:
        """Columns needed for FE nesting validation/decomposition and extra cluster vars."""
        cols = list(self._formula.get_fe_dependency_sql_names()) if self._formula is not None else []
        for c in self._cluster_staging_cols[1:]:
            if c not in cols:
                cols.append(c)
        return cols

    # ------------------------------------------------------------------
    # Pipeline (DuckEstimator interface)
    # ------------------------------------------------------------------

    def prepare_data(self):
        """Build a denormalised staging table with all needed columns.

        Adds a ``_row_idx`` column and handles boolean casting.  Applies
        the optional ``subset`` filter.  After running, removes singleton
        FE observations.
        """
        if self._formula is not None:
            from ..utils.formula_parser import FormulaParser

            self._formula = FormulaParser.resolve_numeric_merge(
                self._formula, self.conn, self.table_name
            )

        # All variable inputs in their raw form (expressions preserved)
        # Note: fe_cols are handled separately via formula.get_fe_select_sql
        # to correctly expand interaction terms (e.g. country^year → country_year).
        all_raw = (
            [self.outcome_col]
            + self._exposures_raw
            + self._mediators_raw
            + self._controls_raw
        )
        # SQL-safe aliases (used for singleton removal, NULL checks, etc.)
        all_cols = (
            [self.outcome_col]
            + self.exposures_sql
            + self.mediators_sql
            + self.controls_sql
            + self.fe_cols
        )

        # Detect boolean columns in source table
        try:
            desc = self.conn.execute(
                f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {self.table_name})"
            ).fetchdf()
            bool_cols: set = set(
                desc[desc["column_type"].str.upper() == "BOOLEAN"]["column_name"].tolist()
            )
        except Exception:
            bool_cols = set()
        self._boolean_cols = bool_cols

        eff_clusters = self._effective_cluster_cols
        staging_clusters = self._cluster_staging_cols

        select_parts = []
        if self._formula is not None:
            select_parts.append(
                self._formula.outcomes[0].get_select_sql(bool_cols)
            )
            for v in self._formula.covariates:
                if not v.is_intercept():
                    select_parts.append(v.get_select_sql(bool_cols))
            for inter in self._formula.interactions:
                select_parts.append(inter.get_select_sql(bool_cols))
            for v in self._formula.mediators:
                select_parts.append(v.get_select_sql(bool_cols))
            for raw in self._controls_raw:
                select_parts.append(self._col_select_expr(raw, bool_cols))
        else:
            for raw in all_raw:
                select_parts.append(self._col_select_expr(raw, bool_cols))

        # Add FE columns.  When a parsed Formula is available, use its
        # get_fe_select_sql() so that merged FE terms like country^year are
        # properly expanded.
        from ..utils.formula_parser import quote_identifier
        if self.fe_cols:
            if self._formula is not None:
                fe_sql = self._formula.get_fe_select_sql(bool_cols)
                if fe_sql:
                    select_parts.append(fe_sql)
                dependency_sql = self._formula.get_fe_dependency_select_sql(bool_cols)
                if dependency_sql:
                    select_parts.append(dependency_sql)
            else:
                for fe_col in self.fe_cols:
                    select_parts.append(quote_identifier(fe_col))

        # Always alias non-FE cluster columns so _cluster_staging_cols
        # stays consistent even when clustering on an exposure, mediator, or control.
        fe_names_set = set(self.fe_cols)
        if self._formula is not None:
            fe_names_set.update(self._formula.get_fe_sql_names())
        for eff_c, st_c in zip(eff_clusters, staging_clusters):
            if eff_c not in fe_names_set:
                select_parts.append(f"{quote_identifier(eff_c)} AS {quote_identifier(st_c)}")

        if self._formula is not None:
            where_clause = self._build_where_clause(self.subset)
        else:
            null_cols = [
                c for c in all_raw + self.fe_cols + eff_clusters
                if c and not c.startswith("(")
            ]
            null_checks = [f"{quote_identifier(c)} IS NOT NULL" for c in dict.fromkeys(null_cols)]
            if self.subset:
                null_checks.append(f"({self.subset})")
            where_clause = f"WHERE {' AND '.join(null_checks)}" if null_checks else ""

        self.conn.execute(f"""
        CREATE OR REPLACE TABLE {self._STAGING_TABLE} AS
        SELECT {', '.join(select_parts)}
        FROM {self.table_name}
        {where_clause}
        """)

        # Singleton removal
        if self.remove_singletons and self.fe_cols:
            fe_sql_names = (
                self._formula.get_fe_sql_names() if self._formula is not None else self.fe_cols
            )
            self._remove_singleton_observations(self._STAGING_TABLE, fe_sql_names)

        self.n_obs = self.conn.execute(
            f"SELECT COUNT(*) FROM {self._STAGING_TABLE}"
        ).fetchone()[0]
        logger.debug(f"DuckMediation.prepare_data: n_obs={self.n_obs}")

    def compress_data(self):
        """Apply FE transforms and build per-equation numpy arrays."""
        if not self.fe_cols or self.fe_method is None:
            self._stage_no_fe()
        else:
            self._stage_demean()

    def _apply_eq_collinearity(
        self,
        spec: EquationSpec,
        dropped_collinear: List[str],
        kept_indices: List[int],
    ) -> None:
        """Validate and apply dropped collinear controls for one equation."""
        if not dropped_collinear:
            return
        focal_indices = set(spec.exposure_indices) | set(spec.mediator_indices)
        focal_names = {
            spec.display_map.get(spec.regressors[i], spec.regressors[i])
            for i in focal_indices
            if i < len(spec.regressors)
        }
        bad_focal = [name for name in dropped_collinear if name in focal_names]
        if bad_focal:
            raise ValueError(
                f"Exposure or mediator variable(s) are collinear or absorbed by "
                f"fixed effects: {bad_focal}."
            )
        if spec.has_intercept and 0 not in kept_indices:
            raise ValueError("Intercept is collinear; cannot estimate mediation equation.")
        offset = spec.intercept_offset()
        kept_reg_pos = [i - offset for i in kept_indices if not (spec.has_intercept and i == 0)]
        spec.regressors = [spec.regressors[p] for p in kept_reg_pos]
        for name in dropped_collinear:
            if name not in self.dropped_collinear:
                self.dropped_collinear.append(name)

    def _eq_pre_demean_ss(self, spec: EquationSpec) -> Optional[List[Optional[float]]]:
        """Pre-demean SS aligned to *spec* regressors on the demean path."""
        if not self.fe_cols or self.fe_method != "demean" or self._demean_transformer is None or spec.has_intercept:
            return None
        pre_map = getattr(self._demean_transformer, "pre_demean_ss", None)
        if not pre_map:
            return None
        return [pre_map.get(c) for c in spec.regressors]

    def estimate(self) -> np.ndarray:
        """Run OLS for each equation; return outcome-equation coefficients."""
        self.dropped_collinear = []
        mediator_names = [name for name in self._eq_data if name != "__outcome__"]
        if self.fitter == "duckdb":
            from ..core.fitters.duckdb_fitter import DuckDBFitter
            need_fit_stats = (
                not getattr(self, "_no_vcov", False)
                and self.vcov_spec is not None
                and self.vcov_spec.vcov_type == "iid"
            )
            shared_xtx_inv = None
            for name in mediator_names:
                eq = self._eq_data[name]
                spec: EquationSpec = eq["eq_spec"]
                fitter = DuckDBFitter(
                    conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol
                )
                with warnings.catch_warnings(record=True) as caught_warns:
                    warnings.simplefilter("always", UserWarning)
                    raw = fitter.fit(
                        table_name=self._FIT_VIEW,
                        x_cols=spec.regressors,
                        y_col=spec.dependent,
                        weight_col=self._weight_col,
                        add_intercept=spec.has_intercept,
                        cluster_col=self._cluster_fitter_arg(),
                        coef_names=spec.coef_names,
                        allow_collinear_drop=bool(self.controls_sql),
                        pre_demean_ss=self._eq_pre_demean_ss(spec),
                        compute_fit_stats=need_fit_stats,
                    )
                self._apply_eq_collinearity(spec, raw.dropped_collinear, raw.kept_indices or [])
                for w_msg in caught_warns:
                    warnings.warn(w_msg.message, w_msg.category, stacklevel=2)
                if shared_xtx_inv is None:
                    if raw.XtX_inv is not None:
                        shared_xtx_inv = raw.XtX_inv
                    elif raw.XtX is not None:
                        shared_xtx_inv = safe_inv(raw.XtX, use_pinv=True)
                raw.XtX_inv = shared_xtx_inv
                raw.coef_names = spec.coef_names
                self._eq_raw[name] = (fitter, raw, eq)
            if "__outcome__" in self._eq_data:
                eq = self._eq_data["__outcome__"]
                spec = eq["eq_spec"]
                fitter = DuckDBFitter(
                    conn=self.conn, alpha=0.0, se_type="stata", collin_tol=self.collin_tol
                )
                with warnings.catch_warnings(record=True) as caught_warns:
                    warnings.simplefilter("always", UserWarning)
                    raw = fitter.fit(
                        table_name=self._FIT_VIEW,
                        x_cols=spec.regressors,
                        y_col=spec.dependent,
                        weight_col=self._weight_col,
                        add_intercept=spec.has_intercept,
                        cluster_col=self._cluster_fitter_arg(),
                        coef_names=spec.coef_names,
                        allow_collinear_drop=bool(self.controls_sql),
                        pre_demean_ss=self._eq_pre_demean_ss(spec),
                        compute_fit_stats=need_fit_stats,
                    )
                self._apply_eq_collinearity(spec, raw.dropped_collinear, raw.kept_indices or [])
                for w_msg in caught_warns:
                    warnings.warn(w_msg.message, w_msg.category, stacklevel=2)
                raw.coef_names = spec.coef_names
                self._eq_raw["__outcome__"] = (fitter, raw, eq)
        else:
            if mediator_names:
                first = self._eq_data[mediator_names[0]]
                first_spec: EquationSpec = first["eq_spec"]
                X = np.asarray(first["X"], dtype=np.float64)
                Y = np.column_stack([
                    np.asarray(self._eq_data[name]["y"], dtype=np.float64).reshape(-1)
                    for name in mediator_names
                ])
                batch_fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
                with warnings.catch_warnings(record=True) as caught_warns:
                    warnings.simplefilter("always", UserWarning)
                    batch_fit = batch_fitter.fit(
                        X=X,
                        y=Y,
                        weights=np.ones(len(X)),
                        coef_names=first_spec.coef_names,
                        allow_collinear_drop=bool(self.controls_sql),
                        pre_demean_ss=self._eq_pre_demean_ss(first_spec),
                    )
                dropped_med = list(batch_fit.dropped_collinear)
                kept_idx = batch_fit.kept_indices if batch_fit.kept_indices is not None else list(range(X.shape[1]))
                if dropped_med:
                    for name in mediator_names:
                        sp = self._eq_data[name]["eq_spec"]
                        self._apply_eq_collinearity(sp, dropped_med, kept_idx)
                        self._eq_data[name]["X"] = np.asarray(
                            self._eq_data[name]["X"], dtype=np.float64
                        )[:, kept_idx]
                    X = X[:, kept_idx]
                for w_msg in caught_warns:
                    warnings.warn(w_msg.message, w_msg.category, stacklevel=2)
                XtX = batch_fit.XtX
                XtX_inv = batch_fit.XtX_inv if batch_fit.XtX_inv is not None else safe_inv(XtX, use_pinv=True)
                coefficients = batch_fit.coefficients
                if coefficients.ndim == 1:
                    coefficients = coefficients.reshape(-1, 1)
                batch_cs = batch_fit.center_state
                for j, name in enumerate(mediator_names):
                    eq = self._eq_data[name]
                    fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
                    med_cs = None
                    if batch_cs is not None:
                        y_m = batch_cs["y_mean"]
                        b1_m = batch_cs["beta_1"]
                        med_cs = {
                            "x_means": batch_cs["x_means"],
                            "y_mean": float(y_m) if np.ndim(y_m) == 0 else float(y_m[j]),
                            "B_c": batch_cs["B_c"],
                            "T": batch_cs["T"],
                            "beta_1": b1_m if b1_m.ndim == 1 else b1_m[:, j],
                        }
                    raw = FitterResult(
                        coefficients=coefficients[:, j],
                        coef_names=eq["eq_spec"].coef_names,
                        n_obs=len(eq["y"]),
                        XtX=XtX,
                        XtX_inv=XtX_inv,
                        Xty=batch_fit.Xty if batch_fit.Xty.ndim == 1 else batch_fit.Xty[:, j],
                        dropped_collinear=list(dropped_med),
                        center_state=med_cs,
                    )
                    self._eq_raw[name] = (fitter, raw, eq)
                self.metadata["batched_mediator_equations"] = len(mediator_names)

            if "__outcome__" in self._eq_data:
                eq = self._eq_data["__outcome__"]
                spec = eq["eq_spec"]
                fitter = NumpyFitter(alpha=0.0, se_type="stata", collin_tol=self.collin_tol)
                with warnings.catch_warnings(record=True) as caught_warns:
                    warnings.simplefilter("always", UserWarning)
                    raw = fitter.fit(
                        X=eq["X"],
                        y=eq["y"],
                        weights=np.ones(len(eq["y"])),
                        coef_names=spec.coef_names,
                        allow_collinear_drop=bool(self.controls_sql),
                        pre_demean_ss=self._eq_pre_demean_ss(spec),
                    )
                if raw.dropped_collinear:
                    self._apply_eq_collinearity(spec, raw.dropped_collinear, raw.kept_indices or [])
                    eq["X"] = np.asarray(eq["X"], dtype=np.float64)[:, raw.kept_indices]
                    raw.kept_indices = list(range(len(raw.kept_indices)))
                for w_msg in caught_warns:
                    warnings.warn(w_msg.message, w_msg.category, stacklevel=2)
                self._eq_raw["__outcome__"] = (fitter, raw, eq)

        # Populate point-estimate MediationResults so se_method="none" has full results.
        eq_results: Dict[str, RegressionResults] = {}
        for eq_name, (_, raw, eq) in self._eq_raw.items():
            spec: EquationSpec = eq["eq_spec"]
            eq_results[eq_name] = RegressionResults(
                coefficients=raw.coefficients.reshape(-1, 1),
                coef_names=spec.coef_names,
                vcov=None,
                n_obs=self.n_obs,
                se_type=SEMethod.NONE,
                dropped_collinear=list(raw.dropped_collinear),
            )
        med_results = {k: v for k, v in eq_results.items() if k != "__outcome__"}
        outcome_result = eq_results.get("__outcome__")
        effects = (
            self._compute_effects(med_results, outcome_result)
            if outcome_result is not None else None
        )
        self.mediation_results = MediationResults(
            mediator_results=med_results,
            outcome_result=outcome_result,
            effects=effects,
            n_obs=self.n_obs,
            se_type=SEMethod.NONE,
        )

        if "__outcome__" in self._eq_data:
            out_eq = self._eq_data["__outcome__"]
            _, raw_out, _ = self._eq_raw["__outcome__"]
            self.coef_names_ = out_eq["eq_spec"].coef_names
            self.point_estimate = raw_out.coefficients
            return raw_out.coefficients
        return np.array([])

    def fit_vcov(self, se_method: str = SEMethod.HC1):
        """Compute per-equation vcovs and derive mediation effects.

        Analytical delta-method SEs are computed for all direct, specific
        indirect, total indirect, and total effects.
        """
        vcov_spec = self.vcov_spec or VcovSpec.build(
            se_method, has_fixef=bool(self.fe_cols),
            has_cluster_col=bool(self.cluster_col),
        )

        k_fe  = self._df_correction if self.fe_method == "demean" else 0
        n_fe  = len(self.fe_cols)    if self.fe_method == "demean" else 0
        if self.fe_method == "demean" and self.fe_cols:
            fe_sql_names = (
                self._formula.get_fe_sql_names() if self._formula is not None else self.fe_cols
            )
            k_fe_nested, n_fe_fully_nested = self._compute_fe_nesting_for_table(
                self._STAGING_TABLE, fe_sql_names, self._cluster_staging_cols
            )
        else:
            k_fe_nested, n_fe_fully_nested = 0, 0

        eq_results: Dict[str, RegressionResults] = {}
        eq_ssc: Dict[str, float] = {}
        eq_meta: Dict[str, Dict[str, Any]] = {}

        for eq_name, (eq_fitter, raw, eq) in self._eq_raw.items():
            spec: EquationSpec = eq["eq_spec"]
            if self.fitter == "duckdb":
                vcov, vcov_meta, _ = eq_fitter.fit_vcov(
                    table_name=self._FIT_VIEW,
                    x_cols=spec.regressors,
                    y_col=spec.dependent,
                    weight_col=self._weight_col,
                    add_intercept=spec.has_intercept,
                    coefficients=raw.coefficients,
                    cluster_col=self._cluster_fitter_arg(),
                    vcov_spec=vcov_spec,
                    k_fe=k_fe, n_fe=n_fe,
                    k_fe_nested=k_fe_nested,
                    n_fe_fully_nested=n_fe_fully_nested,
                    existing_result=raw,
                )
            else:
                X, y, ids = eq["X"], eq["y"], eq["cluster_ids"]
                w = np.ones(len(y))

                vcov, vcov_meta, _ = eq_fitter.fit_vcov(
                    X=X, y=y, weights=w,
                    coefficients=raw.coefficients,
                    cluster_ids=ids,
                    vcov_spec=vcov_spec,
                    k_fe=k_fe, n_fe=n_fe,
                    k_fe_nested=k_fe_nested,
                    n_fe_fully_nested=n_fe_fully_nested,
                    existing_result=raw,
                )
            eq_ssc[eq_name] = float(vcov_meta.get("ssc", 1.0))
            eq_meta[eq_name] = vcov_meta
            eq_results[eq_name] = RegressionResults(
                coefficients=raw.coefficients.reshape(-1, 1),
                coef_names=spec.coef_names,
                vcov=vcov,
                n_obs=self.n_obs,
                se_type=vcov_meta.get("vcov_type_detail", se_method),
                df_t=int(vcov_meta["dft"]) if vcov_meta.get("dft") is not None else None,
                dropped_collinear=list(raw.dropped_collinear),
            )

        self._se_type = vcov_spec.vcov_detail
        self.vcov  = eq_results.get("__outcome__", RegressionResults(
            np.array([]), [], None, None
        )).vcov

        med_results     = {k: v for k, v in eq_results.items() if k != "__outcome__"}
        outcome_result  = eq_results.get("__outcome__")

        self._eq_vcov_meta = eq_meta
        a_cov = self._mediator_cross_cov(vcov_spec, med_results, eq_ssc)
        ab_cov = self._path_cross_cov(vcov_spec, outcome_result, eq_meta)
        effects = (
            self._compute_effects(med_results, outcome_result, a_cov=a_cov, ab_cov=ab_cov)
            if outcome_result is not None else None
        )

        self.mediation_results = MediationResults(
            mediator_results=med_results,
            outcome_result=outcome_result,
            effects=effects,
            n_obs=self.n_obs,
            se_type=self._se_type,
        )
        # Reset cached single-equation result to prevent stale access
        self._results = None
        logger.debug("DuckMediation.fit_vcov: mediation effects computed.")

    # ------------------------------------------------------------------
    # Staging helpers
    # ------------------------------------------------------------------

    def _create_fit_view(self, source_view: str, all_vars: List[str]) -> None:
        """Create a DuckDB view with unit weights and non-null rows for DuckDBFitter."""
        from ..utils.formula_parser import quote_identifier
        q_weight = quote_identifier(self._weight_col)
        non_null_cols = list(dict.fromkeys(all_vars))
        where_sql = (
            "WHERE " + " AND ".join(f"{quote_identifier(c)} IS NOT NULL" for c in non_null_cols)
            if non_null_cols else ""
        )
        self.conn.execute(f"""
        CREATE OR REPLACE VIEW {self._FIT_VIEW} AS
        SELECT *, 1 AS {q_weight}
        FROM {source_view}
        {where_sql}
        """)

    def _prepare_duckdb_fallback(self):
        all_vars = (
            [self.outcome_col]
            + self.exposures_sql
            + self.mediators_sql
            + self.controls_sql
        )
        source_view = self._DEMEAN_VIEW if (self.fe_cols and self.fe_method is not None) else self._STAGING_TABLE
        self._create_fit_view(source_view, all_vars)

    def _populate_eq_specs_duckdb(self, has_intercept: bool) -> None:
        """Populate per-equation specs without fetching arrays into memory."""
        fe_corr = self._df_correction if (self.fe_cols and self.fe_method == "demean") else 0
        n_fe = len(self.fe_cols) if (self.fe_cols and self.fe_method == "demean") else 0
        for med in self.mediators_sql:
            regressors = self.exposures_sql + self.controls_sql
            exp_idx = list(range(len(self.exposures_sql)))
            spec = self._make_eq_spec(
                name=med, dependent=med,
                regressors=regressors, has_intercept=has_intercept,
                exposure_indices=exp_idx, mediator_indices=[],
                fe_correction=fe_corr, n_fe=n_fe,
            )
            self._eq_data[med] = dict(X=None, y=None, cluster_ids=None, eq_spec=spec)

        regressors_out = self.exposures_sql + self.mediators_sql + self.controls_sql
        exp_idx_out = list(range(len(self.exposures_sql)))
        med_idx_out = list(range(
            len(self.exposures_sql),
            len(self.exposures_sql) + len(self.mediators_sql),
        ))
        spec_out = self._make_eq_spec(
            name="__outcome__", dependent=self.outcome_col,
            regressors=regressors_out, has_intercept=has_intercept,
            exposure_indices=exp_idx_out, mediator_indices=med_idx_out,
            fe_correction=fe_corr, n_fe=n_fe,
        )
        self._eq_data["__outcome__"] = dict(X=None, y=None, cluster_ids=None, eq_spec=spec_out)

    def _stage_no_fe(self):
        """No FE: stage data out-of-core (DuckDB) or into numpy arrays."""
        all_vars = (
            [self.outcome_col]
            + self.exposures_sql
            + self.mediators_sql
            + self.controls_sql
        )
        if self.fitter == "duckdb":
            self._create_fit_view(self._STAGING_TABLE, all_vars)
            self.n_obs = int(self.conn.execute(f"SELECT COUNT(*) FROM {self._FIT_VIEW}").fetchone()[0])
            self._populate_eq_specs_duckdb(has_intercept=self._no_fe_has_intercept)
            logger.debug(f"_stage_no_fe (duckdb): n_obs={self.n_obs}, n_mediator_eqs={len(self.mediators_sql)}")
            return

        df = (
            self.conn.execute(f"SELECT * FROM {self._STAGING_TABLE}")
            .fetchdf()
            .dropna(subset=all_vars)
        )
        self.n_obs = len(df)
        ids = self._extract_cluster_ids(df)

        # ── mediator equations ───────────────────────────────────────
        for med in self.mediators_sql:
            regressors    = self.exposures_sql + self.controls_sql
            exp_idx       = list(range(len(self.exposures_sql)))
            X             = self._build_X(df, regressors, intercept=self._no_fe_has_intercept)
            y             = df[med].values.reshape(-1, 1)
            spec          = self._make_eq_spec(
                name=med, dependent=med,
                regressors=regressors, has_intercept=self._no_fe_has_intercept,
                exposure_indices=exp_idx, mediator_indices=[],
                fe_correction=0, n_fe=0,
            )
            self._eq_data[med] = dict(X=X, y=y, cluster_ids=ids, eq_spec=spec)

        # ── outcome equation ─────────────────────────────────────────
        regressors_out = self.exposures_sql + self.mediators_sql + self.controls_sql
        exp_idx_out    = list(range(len(self.exposures_sql)))
        med_idx_out    = list(range(
            len(self.exposures_sql),
            len(self.exposures_sql) + len(self.mediators_sql),
        ))
        X_out = self._build_X(df, regressors_out, intercept=self._no_fe_has_intercept)
        y_out = df[self.outcome_col].values.reshape(-1, 1)
        spec_out = self._make_eq_spec(
            name="__outcome__", dependent=self.outcome_col,
            regressors=regressors_out, has_intercept=self._no_fe_has_intercept,
            exposure_indices=exp_idx_out, mediator_indices=med_idx_out,
            fe_correction=0, n_fe=0,
        )
        self._eq_data["__outcome__"] = dict(
            X=X_out, y=y_out, cluster_ids=ids, eq_spec=spec_out
        )

        logger.debug(
            f"_stage_no_fe: n_obs={self.n_obs}, "
            f"n_mediator_eqs={len(self.mediators_sql)}"
        )

    def _stage_demean(self):
        """Demean all variables once; stage out-of-core or into numpy arrays (no intercept)."""
        all_vars     = (
            [self.outcome_col]
            + self.exposures_sql
            + self.mediators_sql
            + self.controls_sql
        )
        staging_clusters = self._cluster_staging_cols
        cluster_col  = staging_clusters[0] if staging_clusters else None

        fe_sql_names = (
            self._formula.get_fe_sql_names() if self._formula is not None else self.fe_cols
        )
        transformer = self._build_demean_transformer(
            source_table=self._STAGING_TABLE,
            fe_sql_names=fe_sql_names,
            n_var_cols=len(all_vars),
            cluster_col=cluster_col,
            remove_singletons=False,   # singletons already handled in prepare_data
            fe_nesting=self._formula.get_fe_nesting() if self._formula is not None else [],
            carry_cols=self._get_transformer_carry_cols(),
            merged_fe_component_map=(
                self._formula.get_merged_fe_component_map()
                if self._formula is not None else {}
            ),
            n_rows=self.n_obs,
        )
        result_table = transformer.fit_transform(all_vars, where_clause="")
        self._demean_transformer = transformer
        self._df_correction      = transformer.df_correction

        # Build renaming view: ``resid_v AS v``
        rename_frag = transformer.transform_query(all_vars)
        from ..utils.formula_parser import quote_identifier
        parts: List[str] = []
        if fe_sql_names:
            parts.append(", ".join(quote_identifier(c) for c in fe_sql_names))
        for sc in staging_clusters:
            if sc not in fe_sql_names:
                parts.append(quote_identifier(sc))
        parts.append(rename_frag)

        self.conn.execute(f"""
        CREATE OR REPLACE VIEW {self._DEMEAN_VIEW} AS
        SELECT {', '.join(parts)}
        FROM {result_table}
        """)

        if self.fitter == "duckdb":
            self._create_fit_view(self._DEMEAN_VIEW, all_vars)
            self.n_obs = int(self.conn.execute(f"SELECT COUNT(*) FROM {self._FIT_VIEW}").fetchone()[0])
            self._populate_eq_specs_duckdb(has_intercept=False)
            logger.debug(f"_stage_demean (duckdb): n_obs={self.n_obs}, df_correction={self._df_correction}")
            return

        df = (
            self.conn.execute(f"SELECT * FROM {self._DEMEAN_VIEW}")
            .fetchdf()
            .dropna(subset=all_vars)
        )
        self.n_obs = len(df)
        ids = self._extract_cluster_ids(df)

        # ── mediator equations (no intercept) ────────────────────────
        for med in self.mediators_sql:
            regressors  = self.exposures_sql + self.controls_sql
            exp_idx     = list(range(len(self.exposures_sql)))
            X           = self._build_X(df, regressors, intercept=False)
            y           = df[med].values.reshape(-1, 1)
            spec        = self._make_eq_spec(
                name=med, dependent=med,
                regressors=regressors, has_intercept=False,
                exposure_indices=exp_idx, mediator_indices=[],
                fe_correction=self._df_correction, n_fe=len(self.fe_cols),
            )
            self._eq_data[med] = dict(X=X, y=y, cluster_ids=ids, eq_spec=spec)

        # ── outcome equation (no intercept) ───────────────────────────
        regressors_out = self.exposures_sql + self.mediators_sql + self.controls_sql
        exp_idx_out    = list(range(len(self.exposures_sql)))
        med_idx_out    = list(range(
            len(self.exposures_sql),
            len(self.exposures_sql) + len(self.mediators_sql),
        ))
        X_out  = self._build_X(df, regressors_out, intercept=False)
        y_out  = df[self.outcome_col].values.reshape(-1, 1)
        spec_out = self._make_eq_spec(
            name="__outcome__", dependent=self.outcome_col,
            regressors=regressors_out, has_intercept=False,
            exposure_indices=exp_idx_out, mediator_indices=med_idx_out,
            fe_correction=self._df_correction, n_fe=len(self.fe_cols),
        )
        self._eq_data["__outcome__"] = dict(
            X=X_out, y=y_out, cluster_ids=ids, eq_spec=spec_out
        )

        logger.debug(
            f"_stage_demean: n_obs={self.n_obs}, "
            f"df_correction={self._df_correction}"
        )

    # ------------------------------------------------------------------
    # Effect decomposition (delta method)
    # ------------------------------------------------------------------

    def _compute_effects(
        self,
        med_results: Dict[str, RegressionResults],
        outcome_result: RegressionResults,
        a_cov: Optional[np.ndarray] = None,
        ab_cov: Optional[np.ndarray] = None,
    ) -> MediationEffects:
        """Compute direct / indirect / total indirect / total effects.

        Uses the delta method. Under IID and HC errors the mediator-equation
        and outcome-equation blocks are uncorrelated (``Cov(A, B) = 0``) because
        the triangular system places ``M`` in the outcome equation. Under CRV1
        errors may correlate across units within a cluster, so
        ``ab_cov[j, k, q] = Cov(A[j,k], theta_out[q])`` enters the indirect,
        total indirect and total effect variances (see
        :meth:`_path_cross_cov`). Within the outcome equation the full vcov matrix is
        used. Across mediator equations, ``a_cov[j, k, l] = Cov(A[j,k], A[j,l])``
        is used when given: it is not zero when mediator errors are correlated,
        and omitting it mis-states the total indirect and total effect SEs.

        Parameters
        ----------
        med_results
            Fitted :class:`RegressionResults` per mediator equation.
        outcome_result
            Fitted :class:`RegressionResults` for the outcome equation.

        Returns
        -------
        MediationEffects
        """
        ne = len(self.exposures_sql)
        nm = len(self.mediators_sql)

        # Outcome equation layout
        out_spec: EquationSpec = self._eq_data["__outcome__"]["eq_spec"]
        out_coefs = outcome_result.coefficients.flatten()
        out_vcov  = outcome_result.vcov         # (k_out, k_out) or None
        out_off   = out_spec.intercept_offset()

        # Exposure indices in outcome equation (absolute, incl. intercept offset)
        de_idx = [out_off + j for j in out_spec.exposure_indices]
        # Mediator (path-B) indices in outcome equation
        b_idx  = [out_off + k for k in out_spec.mediator_indices]

        # ── A matrix and its variance ─────────────────────────────────
        # A[j, k] = effect of exposure j on mediator k
        A     = np.zeros((ne, nm))
        A_var = np.zeros((ne, nm))   # Var(A[j,k]) diagonal only

        for col_k, med in enumerate(self.mediators_sql):
            if med not in med_results:
                continue
            res_k   = med_results[med]
            coefs_k = res_k.coefficients.flatten()
            vcov_k  = res_k.vcov
            med_spec: EquationSpec = self._eq_data[med]["eq_spec"]
            med_off  = med_spec.intercept_offset()

            for j_idx, j in enumerate(med_spec.exposure_indices):
                param_idx = med_off + j
                if param_idx < len(coefs_k):
                    A[j_idx, col_k] = coefs_k[param_idx]
                if vcov_k is not None and param_idx < vcov_k.shape[0]:
                    A_var[j_idx, col_k] = vcov_k[param_idx, param_idx]

        # ── B vector ─────────────────────────────────────────────────
        B = np.array([
            out_coefs[b_idx[k]] if k < len(b_idx) and b_idx[k] < len(out_coefs) else 0.0
            for k in range(nm)
        ])

        # ── direct effects (C') ───────────────────────────────────────
        DE = np.array([
            out_coefs[de_idx[j]] if j < len(de_idx) and de_idx[j] < len(out_coefs) else 0.0
            for j in range(ne)
        ])

        # ── specific indirect effects IE[j, k] = A[j,k] * B[k] ──────
        IE = A * B[np.newaxis, :]   # (ne, nm)

        # delta-method variance for IE[j,k]
        IE_var = np.zeros((ne, nm))
        if out_vcov is not None:
            for j in range(ne):
                for k in range(nm):
                    var_Ajk = A_var[j, k]
                    b_i     = b_idx[k] if k < len(b_idx) else -1
                    var_Bk  = (
                        float(out_vcov[b_i, b_i])
                        if b_i >= 0 and b_i < out_vcov.shape[0]
                        else 0.0
                    )
                    IE_var[j, k] = B[k] ** 2 * var_Ajk + A[j, k] ** 2 * var_Bk
                    if ab_cov is not None and b_i >= 0:
                        IE_var[j, k] += 2.0 * A[j, k] * B[k] * ab_cov[j, k, b_i]
        IE_se = np.sqrt(np.maximum(IE_var, 0.0))

        # ── total indirect effect TIE[j] = sum_k IE[j,k] ─────────────
        TIE = IE.sum(axis=1)  # (ne,)

        def med_part_of(j: int) -> float:
            """Var(sum_k B_k * A[j,k]) over A, holding B fixed (delta method)."""
            if a_cov is not None and a_cov.shape == (ne, nm, nm):
                cov = 0.5 * (a_cov[j] + a_cov[j].T)
                np.fill_diagonal(cov, A_var[j])
                if not np.all(np.isfinite(cov)):
                    return float("nan")
                eigvals, eigvecs = np.linalg.eigh(cov)
                if eigvals.size and float(np.min(eigvals)) < 0.0:
                    cov = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
                    cov = 0.5 * (cov + cov.T)
                return float(np.maximum(0.0, B @ cov @ B))
            return float(np.sum(B ** 2 * A_var[j]))

        TIE_var = np.zeros(ne)
        if out_vcov is not None:
            for j in range(ne):
                # Contribution from mediator-equation vcovs (block-diagonal)
                med_part = med_part_of(j)
                # Contribution from outcome-equation vcov (B cross-terms)
                g = np.zeros(len(out_coefs))
                for k in range(nm):
                    b_i = b_idx[k] if k < len(b_idx) else -1
                    if 0 <= b_i < len(g):
                        g[b_i] = A[j, k]
                out_part = float(g @ out_vcov @ g)
                TIE_var[j] = med_part + out_part
                if ab_cov is not None:
                    TIE_var[j] += 2.0 * float(B @ ab_cov[j] @ g)
        TIE_se = np.sqrt(np.maximum(TIE_var, 0.0))

        # ── total effects TE[j] = DE[j] + TIE[j] ────────────────────
        TE = DE + TIE

        TE_var = np.zeros(ne)
        if out_vcov is not None:
            for j in range(ne):
                med_part = med_part_of(j)
                # Gradient w.r.t. outcome coefs: 1 at DE_idx[j], A[j,k] at b_idx[k]
                g_te = np.zeros(len(out_coefs))
                de_i = de_idx[j] if j < len(de_idx) else -1
                if 0 <= de_i < len(g_te):
                    g_te[de_i] = 1.0
                for k in range(nm):
                    b_i = b_idx[k] if k < len(b_idx) else -1
                    if 0 <= b_i < len(g_te):
                        g_te[b_i] = A[j, k]
                out_part = float(g_te @ out_vcov @ g_te)
                TE_var[j] = med_part + out_part
                if ab_cov is not None:
                    TE_var[j] += 2.0 * float(B @ ab_cov[j] @ g_te)
        TE_se = np.sqrt(np.maximum(TE_var, 0.0))

        # ── SE for direct effects (from outcome vcov diagonal) ────────
        if out_vcov is not None:
            de_se = np.array([
                float(np.sqrt(np.maximum(0.0, out_vcov[de_idx[j], de_idx[j]])))
                if j < len(de_idx) and de_idx[j] < out_vcov.shape[0]
                else np.nan
                for j in range(ne)
            ])
        else:
            de_se = None

        return MediationEffects(
            exposure_names=[self._display_map.get(c, c) for c in self.exposures_sql],
            mediator_names=[self._display_map.get(c, c) for c in self.mediators_sql],
            direct=DE,
            direct_se=de_se,
            indirect=IE,
            indirect_se=IE_se if out_vcov is not None else None,
            total_indirect=TIE,
            total_indirect_se=TIE_se if out_vcov is not None else None,
            total=TE,
            total_se=TE_se if out_vcov is not None else None,
        )

    # ------------------------------------------------------------------
    # Cross-mediator covariance of the path-A coefficients
    # ------------------------------------------------------------------

    def _mediator_cross_cov(
        self,
        vcov_spec: VcovSpec,
        med_results: Dict[str, RegressionResults],
        eq_ssc: Dict[str, float],
    ) -> Optional[np.ndarray]:
        """``Cov(A[j,k], A[j,l])`` across mediator equations, shape ``(ne, nm, nm)``.

        All mediator equations share one design matrix X, so the covariance of
        exposure coefficient ``p`` in equations k and l is
        ``ssc * sum_i s_i u_i^2 e_ki e_li`` with ``u = X (X'X)^{-1} e_p`` (heteroskedastic),
        ``ssc * bread_pp * e_k'e_l / (N-1)`` (iid), or the clustered analogue.
        Returns None with one mediator, or when equations differ in regressors.
        """
        names = [m for m in self.mediators_sql if m in med_results]
        if len(names) < 2:
            return None
        specs = [self._eq_data[m]["eq_spec"] for m in names]
        if any(sp.regressors != specs[0].regressors or sp.has_intercept != specs[0].has_intercept
               for sp in specs):
            logger.warning(
                "Mediator equations have different regressors; covariance across "
                "mediator equations is ignored in total indirect / total effect SEs."
            )
            return None
        raws = [self._eq_raw[m][1] for m in names]
        bread = raws[0].XtX_inv
        thetas = [np.asarray(r.coefficients, dtype=np.float64).reshape(-1) for r in raws]
        ssc = float(np.mean([eq_ssc[m] for m in names]))
        eq_meta = getattr(self, "_eq_vcov_meta", None) or {}
        ssc_terms = eq_meta.get(names[0], {}).get("ssc_terms")
        off = specs[0].intercept_offset()
        ne, nm = len(self.exposures_sql), len(names)
        p_idx = [off + j for j in specs[0].exposure_indices]
        detail = vcov_spec.vcov_detail
        hc_pow = {"HC2": 1, "HC3": 2}.get(detail, 0)
        N = max(1, int(self.n_obs))

        out = np.zeros((ne, nm, nm))
        if self.fitter == "duckdb":
            meat = self._cross_meat_sql(vcov_spec, specs, thetas, bread, p_idx, hc_pow, ssc_terms=ssc_terms, raws=raws)
        else:
            meat = self._cross_meat_numpy(vcov_spec, names, thetas, bread, p_idx, hc_pow, ssc_terms=ssc_terms, raws=raws)
        is_twoway = vcov_spec.vcov_type == "CRV" and ssc_terms is not None
        for j_idx, p in enumerate(p_idx[:ne]):
            m = meat[j_idx]
            if is_twoway:
                out[j_idx] = m
            else:
                out[j_idx] = ssc * (bread[p, p] * m / (N - 1 if N > 1 else 1) if vcov_spec.vcov_type == "iid" else m)
        return out

    @staticmethod
    def _bread(raw):
        return raw.XtX_inv if raw.XtX_inv is not None else safe_inv(raw.XtX, use_pinv=True)

    def _eq_design_numpy(self, name, theta, raw):
        """``(X, bread, residuals)`` of one equation, centered when the fit was."""
        eq = self._eq_data[name]
        spec = eq["eq_spec"]
        X = np.asarray(eq["X"], dtype=np.float64)
        y = np.asarray(eq["y"], dtype=np.float64).reshape(-1)
        cs = raw.center_state
        if cs is None or not spec.has_intercept or X.shape[1] != 1 + len(cs["x_means"]):
            return X, self._bread(raw), y - X @ theta
        X_work = np.ones_like(X)
        X_work[:, 1:] = X[:, 1:] - cs["x_means"]
        e = y - cs["y_mean"]
        if len(cs["x_means"]):
            e = e - X_work[:, 1:] @ cs["beta_1"]
        return X_work, cs["B_c"], e

    def _cross_meat_numpy(self, vcov_spec, names, thetas, bread, p_idx, hc_pow, ssc_terms=None, raws=None):
        raw_list = list(raws) if raws is not None else [self._eq_raw[m][1] for m in names]
        designs = [self._eq_design_numpy(m, th, r) for m, th, r in zip(names, thetas, raw_list)]
        X_work, bread_work = designs[0][0], designs[0][1]  # shared across mediators
        E = np.column_stack([d[2] for d in designs])
        if vcov_spec.vcov_type == "iid":
            return [E.T @ E for _ in p_idx]
        s = np.ones(len(X_work))
        if hc_pow:
            h = np.sum((X_work @ bread_work) * X_work, axis=1)
            s = 1.0 / np.maximum(1.0 - h, 1e-10) ** hc_pow
        ids = self._eq_data[names[0]]["cluster_ids"] if vcov_spec.vcov_type == "CRV" else None
        meats = []
        for p in p_idx:
            # For slope indices p >= 1 with intercept, (X @ bread)[:, p] == (X_c @ B_c)[:, p].
            u = X_work @ bread_work[:, p]
            if ids is None:
                Psi = E * (u * np.sqrt(s))[:, None]
                meats.append(Psi.T @ Psi)
            elif isinstance(ids, (list, tuple)) and len(ids) == 2:
                from ..core.vcov import compute_cluster_scores as _ccs, _cluster_pair_ids
                Psi = E * u[:, None]
                s1, _ = _ccs(Psi, ids[0], sort=False)
                s2, _ = _ccs(Psi, ids[1], sort=False)
                s12, _ = _ccs(Psi, _cluster_pair_ids(ids[0], ids[1]), sort=False)
                w1, w2, w12 = ssc_terms if ssc_terms is not None else (1.0, 1.0, -1.0)
                meats.append(w1 * (s1.T @ s1) + w2 * (s2.T @ s2) + w12 * (s12.T @ s12))
            else:
                from ..core.vcov import compute_cluster_scores as _ccs
                S, _ = _ccs(E * u[:, None], ids, sort=False)
                meats.append(S.T @ S)
        return meats

    def _eq_design_sql(self, spec, theta, raw):
        """SQL ``(x_exprs, bread, residual)`` of one equation, centered when the fit was."""
        from ..core.sql_builders import _quote_col, build_residual_expr
        from ..utils.formula_parser import quote_identifier

        q_w = quote_identifier(self._weight_col)
        cs = raw.center_state
        if cs is None or not spec.has_intercept or len(spec.regressors) != len(cs["x_means"]):
            x_cols = ["1"] + list(spec.regressors) if spec.has_intercept else list(spec.regressors)
            resid = build_residual_expr(theta, x_cols, spec.dependent, self._weight_col)
            return [_quote_col(x) for x in x_cols], self._bread(raw), resid
        xm, b1 = cs["x_means"], cs.get("beta_1")
        centered = [
            f"(CAST({quote_identifier(col)} AS DOUBLE) - ({float(xm[i]):.17e}))"
            for i, col in enumerate(spec.regressors)
        ]
        resid = (
            f"((CAST({quote_identifier(spec.dependent)} AS DOUBLE) / CAST({q_w} AS DOUBLE))"
            f" - ({float(cs['y_mean']):.17e}))"
        )
        if centered:
            slopes = " + ".join(f"({float(b1[i]):.17e}) * {x}" for i, x in enumerate(centered))
            resid = f"({resid} - ({slopes}))"
        return ["1"] + centered, cs["B_c"], resid

    def _cross_meat_sql(self, vcov_spec, specs, thetas, bread, p_idx, hc_pow, ssc_terms=None, raws=None):
        from ..core.sql_builders import build_leverage_expr
        from ..utils.formula_parser import quote_identifier

        spec = specs[0]  # regressors are identical across mediator equations
        raw_list = list(raws) if raws is not None else [self._eq_raw[sp.name][1] for sp in specs]
        designs = [self._eq_design_sql(sp, th, r) for sp, th, r in zip(specs, thetas, raw_list)]
        x_exprs, bread_work = designs[0][0], designs[0][1]
        is_centered = raw_list[0].center_state is not None and spec.has_intercept
        q_view = quote_identifier(self._FIT_VIEW)
        resid = [f"CAST({d[2]} AS DOUBLE) AS __e{k}" for k, d in enumerate(designs)]
        nm = len(thetas)

        def u_expr(p):
            return " + ".join(f"({bread_work[c, p]:.17e}) * ({expr})" for c, expr in enumerate(x_exprs))

        if vcov_spec.vcov_type == "iid":
            sums = ", ".join(f"SUM(__e{k} * __e{l})" for k in range(nm) for l in range(nm))
            row = self.conn.execute(f"SELECT {sums} FROM (SELECT {', '.join(resid)} FROM {q_view})").fetchone()
            return [np.array(row, dtype=np.float64).reshape(nm, nm) for _ in p_idx]

        meats = []
        cluster_cols = self._cluster_staging_cols if vcov_spec.vcov_type == "CRV" else []
        if cluster_cols:
            from ..core.residual_aggregates import _unpack_symmetric_meat
            scores = ", ".join(f"SUM(__u * __e{k}) AS a{k}" for k in range(nm))
            meat_aggs = ", ".join(f"SUM(a{k} * a{l})" for k in range(nm) for l in range(k, nm))
        for p in p_idx:
            if vcov_spec.vcov_type == "CRV":
                def _oneway_meat_sql(c_col: str) -> np.ndarray:
                    qc = quote_identifier(c_col)
                    sub_sql = f"SELECT {', '.join(resid)}, ({u_expr(p)}) AS __u, {qc} FROM {q_view}"
                    row = self.conn.execute(
                        f"WITH _cs AS (SELECT {scores} FROM ({sub_sql}) GROUP BY {qc}) "
                        f"SELECT {meat_aggs} FROM _cs"
                    ).fetchone()
                    return _unpack_symmetric_meat(row, nm) if row else np.zeros((nm, nm))

                if len(cluster_cols) == 2:
                    c1, c2 = cluster_cols
                    w1, w2, w12 = ssc_terms if ssc_terms is not None else (1.0, 1.0, -1.0)
                    if c1.casefold() == c2.casefold():
                        meats.append((w1 + w2 + w12) * _oneway_meat_sql(c1))
                    else:
                        qc1, qc2 = quote_identifier(c1), quote_identifier(c2)
                        sub_sql = f"SELECT {', '.join(resid)}, ({u_expr(p)}) AS __u, {qc1}, {qc2} FROM {q_view}"
                        rows = self.conn.execute(
                            f"WITH _cs AS ("
                            f"SELECT GROUPING({qc1}, {qc2}) AS _gid, {scores} "
                            f"FROM ({sub_sql}) "
                            f"GROUP BY GROUPING SETS (({qc1}), ({qc2}), ({qc1}, {qc2}))"
                            f") SELECT _gid, {meat_aggs} FROM _cs GROUP BY _gid"
                        ).fetchall()
                        by_gid = {gid: np.zeros((nm, nm)) for gid in (0, 1, 2)}
                        for row in rows:
                            by_gid[int(row[0])] = _unpack_symmetric_meat(row[1:], nm)
                        meats.append(w1 * by_gid[1] + w2 * by_gid[2] + w12 * by_gid[0])
                else:
                    meats.append(_oneway_meat_sql(cluster_cols[0]))
            else:
                scale = f"POW({u_expr(p)}, 2)"
                if hc_pow:
                    if is_centered:
                        k_w = len(x_exprs)
                        h = " + ".join(
                            f"({x_exprs[j]}) * ({bread_work[j, l]:.17e}) * ({x_exprs[l]})"
                            for j in range(k_w) for l in range(k_w)
                        )
                    else:
                        h = build_leverage_expr(
                            list(spec.regressors), bread, add_intercept=spec.has_intercept
                        )
                    scale += f" / POW(GREATEST(1.0 - ({h}), 1e-10), {hc_pow})"
                sums = ", ".join(f"SUM(__e{k} * __e{l} * __s)" for k in range(nm) for l in range(nm))
                row = self.conn.execute(
                    f"SELECT {sums} FROM (SELECT {', '.join(resid)}, ({scale}) AS __s FROM {q_view})"
                ).fetchone()
                meats.append(np.array(row, dtype=np.float64).reshape(nm, nm))
        return meats

    # ------------------------------------------------------------------
    # Cross-equation covariance of path A and the outcome coefficients
    # ------------------------------------------------------------------

    def _path_cross_cov(
        self,
        vcov_spec: VcovSpec,
        outcome_result: Optional[RegressionResults],
        eq_meta: Dict[str, Dict[str, Any]],
    ) -> Optional[np.ndarray]:
        """CRV1 ``Cov(A[j,k], theta_out[q])``, shape ``(ne, nm, k_out)``.

        Sums the products of the two equations' cluster scores. Each cross term
        takes the geometric mean of the equations' small-sample factors (two-way:
        per inclusion-exclusion term, with that term's sign). Only exposure and
        mediator entries ``q`` are filled. ``None`` for iid / HC errors, where
        the two equations are uncorrelated.
        """
        if vcov_spec.vcov_type != "CRV" or outcome_result is None or not self.mediators_sql:
            return None
        out_name = "__outcome__"
        out_spec: EquationSpec = self._eq_data[out_name]["eq_spec"]
        off = out_spec.intercept_offset()
        q_idx = [off + i for i in out_spec.exposure_indices + out_spec.mediator_indices]

        def terms(name):
            meta = eq_meta[name]
            ssc = meta.get("ssc_terms")
            return (meta["ssc"],) if ssc is None else ssc

        out = np.zeros((len(self.exposures_sql), len(self.mediators_sql), len(outcome_result.coefficients)))
        for k, med in enumerate(self.mediators_sql):
            spec: EquationSpec = self._eq_data[med]["eq_spec"]
            p_idx = [spec.intercept_offset() + i for i in spec.exposure_indices]
            weights = [
                np.sign(a) * np.sqrt(abs(a * b)) for a, b in zip(terms(med), terms(out_name))
            ]
            meats = (
                self._cross_scores_sql if self.fitter == "duckdb" else self._cross_scores_numpy
            )((med, out_name), (p_idx, q_idx))
            out[:, k, q_idx] = sum(w * m for w, m in zip(weights, meats))
        return out

    def _cross_scores_numpy(self, names, idx):
        """Cluster-score cross products of two equations, one per clustering term."""
        from ..core.vcov import compute_cluster_scores, _cluster_pair_ids

        psi = []
        for name, cols in zip(names, idx):
            raw = self._eq_raw[name][1]
            theta = np.asarray(raw.coefficients, dtype=np.float64).reshape(-1)
            X, bread, e = self._eq_design_numpy(name, theta, raw)
            psi.append((X @ bread[:, cols]) * e[:, None])
        n_left = psi[0].shape[1]
        psi = np.hstack(psi)

        ids = self._eq_data[names[0]]["cluster_ids"]
        if isinstance(ids, (list, tuple)):
            ids = [ids[0], ids[1], _cluster_pair_ids(ids[0], ids[1])]
        else:
            ids = [ids]
        meats = []
        for cluster in ids:
            S, _ = compute_cluster_scores(psi, cluster, sort=False)
            meats.append(S[:, :n_left].T @ S[:, n_left:])
        return meats

    def _cross_scores_sql(self, names, idx):
        """Out-of-core counterpart of :meth:`_cross_scores_numpy`."""
        from ..utils.formula_parser import quote_identifier

        selects, aliases = [], []
        for side, name, cols in zip("ab", names, idx):
            _, raw, eq = self._eq_raw[name]
            theta = np.asarray(raw.coefficients, dtype=np.float64).reshape(-1)
            x_exprs, bread, resid = self._eq_design_sql(eq["eq_spec"], theta, raw)
            for i, col in enumerate(cols):
                u = " + ".join(f"({bread[c, col]:.17e}) * ({x})" for c, x in enumerate(x_exprs))
                selects.append(f"({u}) * ({resid}) AS __{side}{i}")
            aliases.append([f"__{side}{i}" for i in range(len(cols))])

        clusters = [quote_identifier(c) for c in self._cluster_staging_cols]
        groups = [[c] for c in clusters]
        if len(clusters) == 2:
            groups.append(clusters)
        sums = ", ".join(f"SUM({a}) AS {a}" for side in aliases for a in side)
        crosses = ", ".join(f"SUM({a} * {b})" for a in aliases[0] for b in aliases[1])
        source = (
            f"SELECT {', '.join(selects + list(dict.fromkeys(clusters)))} "
            f"FROM {quote_identifier(self._FIT_VIEW)}"
        )
        meats = []
        for group in groups:
            row = self.conn.execute(
                f"WITH _cs AS (SELECT {sums} FROM ({source}) GROUP BY {', '.join(dict.fromkeys(group))}) "
                f"SELECT {crosses} FROM _cs"
            ).fetchone()
            meats.append(np.array(row, dtype=np.float64).reshape(len(aliases[0]), len(aliases[1])))
        return meats

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_X(
        df: pd.DataFrame,
        regressors: List[str],
        intercept: bool,
    ) -> np.ndarray:
        """Build a design matrix from *df* columns.

        Parameters
        ----------
        df : DataFrame
            Source data.
        regressors : List[str]
            Column names (already validated to exist in *df*).
        intercept : bool
            Prepend a column of ones when ``True``.

        Returns
        -------
        np.ndarray  shape (n, k)
        """
        n = len(df)
        if regressors:
            cols = np.column_stack([df[c].values for c in regressors])
        else:
            cols = np.empty((n, 0))
        return np.c_[np.ones(n), cols] if intercept else cols

    def _make_eq_spec(
        self,
        name: str,
        dependent: str,
        regressors: List[str],
        has_intercept: bool,
        exposure_indices: List[int],
        mediator_indices: List[int],
        fe_correction: int,
        n_fe: int,
    ) -> EquationSpec:
        """Factory for :class:`EquationSpec`."""
        return EquationSpec(
            name=name,
            dependent=dependent,
            regressors=regressors,
            has_intercept=has_intercept,
            exposure_indices=exposure_indices,
            mediator_indices=mediator_indices,
            display_map=dict(self._display_map),
            fe_correction=fe_correction,
            n_fe=n_fe,
        )

    # ------------------------------------------------------------------
    # Summary / output
    # ------------------------------------------------------------------

    @property
    def results(self):
        """Alias to maintain compatibility with single-equation estimators.

        Returns the outcome-equation :class:`RegressionResults` or ``None``.
        """
        if self.mediation_results is not None:
            return self.mediation_results.outcome_result
        return None

    def as_dict(self) -> Dict[str, Any]:
        """Return a structured summary dictionary matching DuckEstimator.as_dict()."""
        from .._version import __version__
        from ..core.results import _get_timestamp

        out: Dict[str, Any] = {
            "version_info": {
                "duckreg_version": __version__,
                "computed_at": _get_timestamp(),
            },
            "model_spec": {
                "estimator_type": self.__class__.__name__,
                "outcome": self.outcome_col,
                "exposures": self.exposures_sql,
                "mediators": self.mediators_sql,
                "controls": self.controls_sql,
                "fe_cols": self.fe_cols,
                "fe_method": self.fe_method,
                "cluster_col": " + ".join(self._effective_cluster_cols) or None,
            },
            "sample_info": {
                "n_obs": self.n_obs,
                "n_rows_dropped_singletons": self.n_rows_dropped_singletons,
            },
        }

        if self.dropped_collinear:
            out["model_spec"]["dropped_collinear"] = list(self.dropped_collinear)

        if self.mediation_results is not None:
            eq_section = {}
            for med, res in self.mediation_results.mediator_results.items():
                eq_section[f"mediator:{med}"] = res.to_dict()
            if self.mediation_results.outcome_result is not None:
                eq_section["outcome"] = self.mediation_results.outcome_result.to_dict()
            out["equations"] = eq_section

            if self.mediation_results.effects is not None:
                out["effects"] = self.mediation_results.effects.to_tidy_df().to_dict(
                    orient="records"
                )

        return out

    def tidy(self) -> pd.DataFrame:
        """Combined tidy DataFrame: equation results + effect decomposition."""
        if self.mediation_results is None:
            raise ValueError("No results available. Call fit() first.")
        return self.mediation_results.to_tidy_df()

    def summary(self, precision: int = 4, include_diagnostics: bool = True) -> str:
        """Return formatted mediation results as a human-readable string."""
        if self.mediation_results is None:
            raise ValueError("No results available. Call fit() first.")

        width = 80
        lines: List[str] = [
            "=" * width,
            "MEDIATION ANALYSIS RESULTS",
            "=" * width,
        ]
        spec = self.as_dict()["model_spec"]
        lines.append(f"Outcome  : {spec['outcome']}")
        lines.append(f"Exposures: {', '.join(spec['exposures'])}")
        lines.append(f"Mediators: {', '.join(spec['mediators']) or '(none)'}")
        if spec['controls']:
            lines.append(f"Controls : {', '.join(spec['controls'])}")
        if spec['fe_cols']:
            lines.append(f"FE       : {', '.join(spec['fe_cols'])} ({spec['fe_method']})")
        if spec['cluster_col']:
            lines.append(f"Cluster  : {spec['cluster_col']}")
        if spec.get('dropped_collinear'):
            lines.append(f"Dropped  : {', '.join(spec['dropped_collinear'])} (collinear)")
        lines.append(f"SE type  : {self.mediation_results.se_type or '?'}")
        n = self.n_obs or 0
        n_drop = self.n_rows_dropped_singletons or 0
        lines.append(f"N        : {n:,}" + (f"  ({n_drop:,} singletons removed)" if n_drop else ""))
        lines.append("")

        from ..utils.summary import format_coef_table, significance_stars

        def _append_eq(title: str, res: RegressionResults):
            lines.append(f"  {title}")
            lines.append("  " + "-" * (width - 2))
            lines.extend(
                format_coef_table(
                    coef_names=res.coef_names,
                    coefs=res.coefficients.flatten(),
                    ses=res.std_errors,
                    t_stats=res.t_stats,
                    p_vals=res.p_values,
                    precision=precision,
                    indent="  ",
                    name_width=32,
                    col_width=precision + 8,
                    coef_label="Estimate",
                    p_label="p-val",
                    show_na_when_no_se=True,
                    rule_width=width,
                    footer_rule=False,
                )
            )
            lines.append("")

        lines.append("EQUATION RESULTS")
        lines.append("-" * width)
        for med, res in self.mediation_results.mediator_results.items():
            _append_eq(f"Mediator equation: {med}", res)
        if self.mediation_results.outcome_result is not None:
            _append_eq("Outcome equation", self.mediation_results.outcome_result)

        if self.mediation_results.effects is not None:
            lines.append("MEDIATION EFFECTS")
            lines.append("-" * width)
            eff = self.mediation_results.effects
            efmt = f"{{:<36}} {{:>{precision+8}}} {{:>{precision+8}}} {{:>10}} {{:>10}} {{:>3}}"
            ehdr = efmt.format("Effect", "Estimate", "Std. Error", "z-stat", "p-val", "")
            lines.append("  " + ehdr)
            lines.append("  " + "-" * (width - 2))
            tidy = eff.to_tidy_df()
            for _, row in tidy.iterrows():
                label = f"[{row['effect_type']}] {row['exposure']}"
                if row.get("mediator"):
                    label += f" → {row['mediator']}"
                se_v = row["std_error"]
                z_v  = row["z_stat"]
                p_v  = row["p_value"]
                sig  = significance_stars(p_v)
                lines.append("  " + efmt.format(
                    label[:35],
                    f"{row['estimate']:.{precision}f}",
                    f"{se_v:.{precision}f}" if np.isfinite(se_v) else "N/A",
                    f"{z_v:.{precision}f}"  if np.isfinite(z_v) else "N/A",
                    f"{p_v:.{precision}f}"  if np.isfinite(p_v) else "N/A",
                    sig,
                ))
            lines.append("")
        lines.append("=" * width)
        return "\n".join(lines)
