"""Unified fixed-effects estimator backed by pluggable transformers.

``DuckFE`` is a single entry point for FE regression that delegates the
data transformation step to a :class:`~duckreg.core.transformers.FETransformer`
subclass.  The estimator itself only handles formula parsing, compression,
coefficient naming, and vcov dispatch — concerns that are independent of the
chosen FE method.

Supported methods
-----------------
``'iterative_demean'``
    Method of Alternating Projections (MAP).  Absorbs FEs by iterative
    demeaning.  Correct for any panel structure including unbalanced multi-way
    FE.  No intercept; robust DOF correction via :attr:`df_correction`.

``'mundlak'``
    Mundlak device.  Includes within-group means of covariates as explicit
    regressors (and binary dummies for low-cardinality FEs).  Uses the
    Wooldridge correction for unbalanced panels.  Keeps data in levels;
    estimates both within- and between-group effects.  Not recommended for
    unbalanced panels.

``'auto_fe'``
    Automatic routing: each FE dimension is independently routed based on a
    cheap cardinality estimate on a random row sample.  Very low and very
    high cardinality dimensions use Mundlak; intermediate cardinality
    dimensions use MAP.  Hybrid cases apply Mundlak augmentation first, then
    MAP demeaning on the augmented data.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .DuckLinearModel import DuckLinearModel
from ..core.transformers import IterativeDemeanTransformer
from ..utils.formula_parser import TransformType, quote_identifier
from ..utils.api import MUNDLAK_DISABLED_MESSAGE

logger = logging.getLogger(__name__)


class DuckFE(DuckLinearModel):
    """Unified fixed-effects OLS estimator.

    Parameters
    ----------
    *args
        Positional arguments forwarded to :class:`DuckLinearModel`.
    method : {'iterative_demean', 'mundlak', 'auto_fe'}
        FE absorption strategy.  Default is ``'iterative_demean'``.
    max_iterations : int
        *(Iterative demean only)* Maximum MAP iterations.
    tolerance : float
        *(Iterative demean only)* Convergence criterion
        (max absolute residual change).
    check_interval : int
        *(Iterative demean only)* Evaluate the convergence criterion every
        ``check_interval`` MAP iterations.
    convergence_sample : float
        *(Iterative demean only)* Fraction of rows sampled for convergence
        checks. Reduces convergence-check I/O on large jobs.
    min_iterations_before_check : int
        *(Iterative demean only)* Minimum number of MAP iterations before
        non-final convergence checks are allowed.
    check_interval_growth : bool
        *(Iterative demean only)* Whether convergence checks become less
        frequent after early iterations.
    max_check_interval : int
        *(Iterative demean only)* Upper bound for adaptive convergence-check
        intervals.
    singleton_pruning : {'iterative', 'one_pass'}
        *(Iterative demean only)* Singleton pruning strategy.
    fe_order : {'input', 'ascending_groups', 'descending_groups'}
        *(Iterative demean only)* Order in which FE dimensions are applied
        inside each MAP sweep.
    drop_constant_variables : bool
        *(Iterative demean only)* Skip constant residual columns during MAP.
    residual_type : {'DOUBLE', 'FLOAT'}
        *(Iterative demean only)* Storage type for residual columns.
    fe_types : Dict[str, str], optional
        *(Mundlak only)* Override automatic FE classification:
        ``{fe_col: 'fixed' | 'asymptotic'}``.
    cardinality_threshold : int
        *(Mundlak only)* Max cardinality for automatic *fixed* classification.
    singleton_threshold : float
        *(Mundlak only)* Max singleton share for *asymptotic* classification.
    max_fixed_fe_levels : int
        *(Mundlak only)* Level limit for fixed FEs (prevents column explosion).
    auto_fe_kwargs : dict, optional
        *(auto_fe only)* Extra keyword arguments forwarded to
        :class:`~duckreg.core.transformers.AutoFETransformer` (e.g.
        ``cardinality_ratio``, ``sample_size``, ``mundlak_kwargs``,
        ``map_kwargs``).
    **kwargs
        Keyword arguments forwarded to :class:`DuckLinearModel`.  Includes
        ``compression`` / legacy ``round_strata`` from :func:`duckreg`:
        ``None`` keeps exact compression, non-negative integers round
        demeaned covariate columns before grouping, and ``-1`` disables
        compression entirely.
    """

    _CLUSTER_ALIAS = "__cluster__"
    _STAGING_TABLE = "_duckfe_staging"

    def __init__(
        self,
        *args,
        method: str = "iterative_demean",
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
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if method == "auto_fe":
            raise NotImplementedError(
                "'auto_fe' is experimental and has been temporarily disabled. "
                "Use method='iterative_demean' instead."
            )
        if method == "mundlak":
            raise NotImplementedError(MUNDLAK_DISABLED_MESSAGE)
        if method not in ("iterative_demean", "mundlak"):
            raise ValueError(
                f"Unknown method {method!r}. "
                "Choose 'iterative_demean' or 'mundlak'."
            )
        if not self.fe_cols:
            raise ValueError("DuckFE requires at least one fixed effect.")

        self.method = method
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
        self.residual_type = residual_type

        self._transformer: Optional[object] = None
        self._result_table: Optional[str] = None

    # -------------------------------------------------------------------------
    # Transformer factory helpers
    # -------------------------------------------------------------------------

    def _resolve_fe_sql_names(self) -> List[str]:
        """Resolve FE logical names to SQL-safe names via formula metadata."""
        result = []
        for fe_name in self.fe_cols:
            fe_var = self.formula.get_fe_by_name(fe_name)
            mfe = self.formula.get_merged_fe_by_name(fe_name)
            result.append(
                fe_var.sql_name if fe_var
                else (mfe.sql_name if mfe else fe_name)
            )
        return result

    def _get_rhs_cov_sql_names(self) -> List[str]:
        """SQL names of all non-intercept RHS regressors, including interactions."""
        return [
            v.sql_name for v in self.formula.covariates if not v.is_intercept()
        ] + [inter.sql_name for inter in self.formula.interactions]

    def _get_transformer_carry_cols(self) -> List[str]:
        """Columns needed for FE nesting validation/decomposition."""
        return self.formula.get_fe_dependency_sql_names()

    def _drop_staging_if_exists(self) -> None:
        """Drop _STAGING_TABLE unconditionally, regardless of whether it is a
        TABLE or a VIEW.  DuckDB's ``DROP VIEW IF EXISTS`` raises an error when
        the name belongs to a TABLE (and vice versa), so we must look up the
        actual object type in the catalog first."""
        row = self.conn.execute(
            "SELECT table_type FROM information_schema.tables "
            f"WHERE table_name = '{self._STAGING_TABLE}'"
        ).fetchone()
        if row is None:
            return
        drop_kw = "VIEW" if row[0] == "VIEW" else "TABLE"
        self.conn.execute(f"DROP {drop_kw} {self._STAGING_TABLE}")

    # _effective_cluster_col is inherited from DuckLinearModel

    def _make_transformer(
        self,
        fe_sql_names: List[str],
        cov_sql_names: List[str],
        cluster_col: Optional[str],
        source_table: str,
    ):
        """Instantiate the appropriate :class:`FETransformer`."""
        common = dict(
            conn=self.conn,
            table_name=source_table,
            fe_cols=fe_sql_names,
            cluster_col=cluster_col,
            remove_singletons=self.remove_singletons,
            fe_nesting=self.formula.get_fe_nesting(),
            carry_cols=self._get_transformer_carry_cols(),
            merged_fe_component_map=self.formula.get_merged_fe_component_map(),
        )
        backend = self.demean_backend
        if backend == "auto":
            try:
                n_rows = int(self.conn.execute(f"SELECT COUNT(*) FROM {source_table}").fetchone()[0])
            except Exception:
                n_rows = 0
            projected = 3 * n_rows * 8 * max(1, len(fe_sql_names) + len(cov_sql_names) + len(self.outcome_vars))
            backend = "numpy" if projected < min(2 * 1024**3, self._duckdb_memory_budget()) else "duckdb"
            self.estimated_memory = projected
        self.resolved_demean_backend = backend
        if backend == "numpy":
            from ..core.transformers.numpy_demean import NumpyDemeanTransformer
            return NumpyDemeanTransformer(
                **common,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
                singleton_pruning=self.singleton_pruning,
                fe_order=self.fe_order,
                drop_constant_variables=self.drop_constant_variables,
                residual_type=self.residual_type,
            )
        return IterativeDemeanTransformer(
            **common,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            check_interval=self.check_interval,
            convergence_sample=self.convergence_sample,
            min_iterations_before_check=self.min_iterations_before_check,
            check_interval_growth=self.check_interval_growth,
            max_check_interval=self.max_check_interval,
            singleton_pruning=self.singleton_pruning,
            fe_order=self.fe_order,
            drop_constant_variables=self.drop_constant_variables,
            residual_type=self.residual_type,
        )

    # -------------------------------------------------------------------------
    # Estimation pipeline
    # -------------------------------------------------------------------------

    def prepare_data(self):
        """Build the transformed data table via the selected transformer.

        For ``'mundlak'``, a staging table is first created using the formula's
        SQL helpers (handles boolean casting, interactions, cluster aliasing)
        before handing off to :class:`MundlakTransformer`.

        For ``'iterative_demean'``, the transformer operates directly on the
        source table with the WHERE clause.
        """
        # Upgrade merged FE expressions to the numeric (BIGINT) merge path when
        # all component columns are integer types and no overflow risk exists.
        from ..utils.formula_parser import FormulaParser
        self.formula = FormulaParser.resolve_numeric_merge(
            self.formula, self.conn, self.table_name
        )

        boolean_cols = self._get_boolean_columns()
        unit_col = self._get_unit_col()
        fe_sql_names = self._resolve_fe_sql_names()

        outcome_sql = [v.sql_name for v in self.formula.outcomes]
        cov_sql = self._get_rhs_cov_sql_names()

        extra_select_exprs = []

        # Merged FE expressions (e.g. country_year from country^year)
        for mfe in self.formula.merged_fes:
            extra_select_exprs.append(mfe.get_select_sql())

        dependency_sql = self.formula.get_fe_dependency_select_sql(boolean_cols)
        if dependency_sql:
            extra_select_exprs.append(dependency_sql)

        # Transformed outcome/covariate expressions and interaction terms.
        for var in self.formula.outcomes:
            if var.transform != TransformType.NONE or var.is_expr():
                extra_select_exprs.append(
                    var.get_select_sql(unit_col, "year", boolean_cols)
                )
        for var in self.formula.covariates:
            if not var.is_intercept() and (var.transform != TransformType.NONE or var.is_expr()):
                extra_select_exprs.append(
                    var.get_select_sql(unit_col, "year", boolean_cols)
                )
        for inter in self.formula.interactions:
            extra_select_exprs.append(
                inter.get_select_sql(unit_col, "year", boolean_cols)
            )

        if extra_select_exprs:
            self._drop_staging_if_exists()
            self.conn.execute(f"""
            CREATE OR REPLACE VIEW {self._STAGING_TABLE} AS
            SELECT *, {', '.join(extra_select_exprs)}
            FROM {self.table_name}
            """)
            source_table = self._STAGING_TABLE
        else:
            source_table = self.table_name

        self._transformer = self._make_transformer(
            fe_sql_names=fe_sql_names,
            cov_sql_names=cov_sql,
            cluster_col=self._effective_cluster_col,
            source_table=source_table,
        )
        variables = outcome_sql + cov_sql
        self._result_table = self._transformer.fit_transform(
            variables,
            where_clause=self._build_where_clause(self.subset),
        )
        self._drop_staging_if_exists()

        self.n_rows_dropped_singletons = getattr(
            self._transformer, "n_rows_dropped_singletons", 0
        )
        logger.debug(
            f"DuckFE.prepare_data complete: method={self.method}, "
            f"result_table={self._result_table}, "
            f"n_obs={self._transformer.n_obs}"
        )

    def compress_data(self):
        """Create a compressed view for the estimation step.

        Both methods group by unique covariate strata and aggregate outcomes
        as weighted sums.  For **mundlak** this typically yields large
        compression ratios on repeated covariate patterns.  For **iterative
        demean**, demeaned floating-point variables rarely produce exact
        duplicate rows; set ``compression`` to round covariate columns
        before grouping to improve deduplication at the cost of a small
        approximation.
        """
        outcome_sql = [v.sql_name for v in self.formula.outcomes]
        cov_sql = self._get_rhs_cov_sql_names()
        all_variables = outcome_sql + cov_sql
        extra = self._transformer.extra_regressors

        transformed_select = self._transformer.transform_query(all_variables + extra)
        eff_cluster = self._effective_cluster_col
        rhs_cols = cov_sql + extra
        weight_col = self._weight_col
        q_weight = quote_identifier(weight_col)
        # If the cluster column is also a demeaned regressor/outcome, preserve
        # the undemeaned cluster IDs under _CLUSTER_ALIAS to avoid duplicate names.
        cluster_collides = bool(eff_cluster) and eff_cluster in set(all_variables + extra)
        cluster_out_col = self._CLUSTER_ALIAS if cluster_collides else eff_cluster
        self._cluster_compressed_col = cluster_out_col
        if eff_cluster:
            if cluster_collides:
                cluster_part_select = f", {quote_identifier(eff_cluster)} AS {quote_identifier(cluster_out_col)}"
            else:
                cluster_part_select = f", {quote_identifier(eff_cluster)}"
        else:
            cluster_part_select = ""
        self.strata_cols = list(rhs_cols)
        self._rhs_cols = list(rhs_cols)

        if self.compression_disabled:
            outcome_select = []
            for v in self.formula.outcomes:
                q_v = quote_identifier(v.sql_name)
                q_sum = quote_identifier(f"sum_{v.sql_name}")
                q_sum_sq = quote_identifier(f"sum_{v.sql_name}_sq")
                outcome_select.append(f"{q_v} AS {q_sum}")
                outcome_select.append(f"{q_v} * {q_v} AS {q_sum_sq}")
            select_cols = [quote_identifier(c) for c in rhs_cols]
            if cluster_out_col:
                select_cols.append(quote_identifier(cluster_out_col))
            leading_select = f"{', '.join(select_cols)}, " if select_cols else ""
            self.agg_query = f"""
            SELECT {leading_select}1 AS {q_weight},
                   {', '.join(outcome_select)}
            FROM (
                SELECT {transformed_select}{cluster_part_select}
                FROM {self._result_table}
            ) _t
            """
        else:
            from ..core.sql_builders import build_round_expr
            select_parts, group_parts = [], []
            for col in rhs_cols:
                sel, grp = build_round_expr(quote_identifier(col), col, self.round_strata)
                select_parts.append(sel)
                group_parts.append(grp)
            if cluster_out_col:
                q_cluster = quote_identifier(cluster_out_col)
                select_parts.append(q_cluster)
                group_parts.append(q_cluster)

            outcome_aggs = []
            for v in self.formula.outcomes:
                q_v = quote_identifier(v.sql_name)
                q_sum = quote_identifier(f"sum_{v.sql_name}")
                q_sum_sq = quote_identifier(f"sum_{v.sql_name}_sq")
                outcome_aggs.append(f"SUM({q_v}) AS {q_sum}")
                outcome_aggs.append(f"SUM({q_v} * {q_v}) AS {q_sum_sq}")

            group_select = ", ".join(select_parts) if select_parts else "1"
            group_by_clause = f"GROUP BY {', '.join(group_parts)}" if group_parts else ""
            self.agg_query = f"""
            SELECT {group_select}, COUNT(*) AS {q_weight},
                   {', '.join(outcome_aggs)}
            FROM (
                SELECT {transformed_select}{cluster_part_select}
                FROM {self._result_table}
            ) _t
            {group_by_clause}
            """

        self._create_compressed_view()
        self._maybe_warn_low_compression()
        logger.debug(
            f"Compressed view: {self.n_compressed_rows} strata, "
            f"{self.n_obs} observations"
        )

    def _maybe_warn_low_compression(self) -> None:
        """Warn when MAP compression is effectively row-preserving.

        Demeaned continuous covariates rarely deduplicate exactly, so MAP
        compression can end up materialising nearly one stratum per
        observation.  Warn only when the model is on a MAP path, rounding is
        disabled, and the compression ratio is extremely weak.
        """
        if self.compression_disabled:
            return
        if self.round_strata is not None:
            return
        if self.n_obs is None or self.n_obs == 0 or self.n_compressed_rows is None:
            return
        if not self._has_likely_continuous_rhs():
            return
        compression_ratio = self.n_compressed_rows / self.n_obs
        if compression_ratio < 0.95:
            return
        logger.warning(
            "Weak FE compression after demeaning (%s strata for %s observations). "
            "If the RHS contains continuous covariates, consider setting "
            "compression to improve memory use.",
            self.n_compressed_rows,
            self.n_obs,
        )

    def _has_likely_continuous_rhs(self) -> bool:
        """Heuristic detection for continuous RHS columns.

        Exact detection is not always possible because transformed expressions
        are materialised through staging views.  Treat expressions and unknown
        source columns as continuous so the warning errs on the side of being
        informative.
        """
        integer_like = {
            "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
            "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
            "BOOLEAN",
        }
        source_types = {
            row[0]: row[1]
            for row in self.conn.execute(
                f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {self.table_name})"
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

    def collect_data(
        self, data: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract *y*, *X*, and weights from the compressed data frame."""
        outcome_sql = [v.sql_name for v in self.formula.outcomes]
        rhs_cols = self._get_rhs_cov_sql_names() + self._transformer.extra_regressors
        y_cols = [f"sum_{v}" for v in outcome_sql]
        n = data[self._weight_col].values
        y = data[y_cols].values / n.reshape(-1, 1)
        if self._transformer.has_intercept:
            X = np.c_[np.ones(len(data)), data[rhs_cols].values]
        else:
            X = data[rhs_cols].values

        y = y.reshape(-1, 1) if y.ndim == 1 else y
        return y, X, n

    # -------------------------------------------------------------------------
    # DuckLinearModel hook overrides
    # -------------------------------------------------------------------------

    def _needs_intercept_for_duckdb(self) -> bool:
        return self._transformer.has_intercept

    def _get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Return (k_fe, n_fe, k_fe_nested, n_fe_fully_nested) for VcovContext."""
        n_fe = len(self._transformer.fe_cols)
        k_fe_nested, n_fe_fully_nested = self._compute_fe_nesting()
        return (
            self._transformer.df_correction,
            n_fe,
            k_fe_nested,
            n_fe_fully_nested,
        )

    def _compute_fe_nesting(self) -> Tuple[int, int]:
        """Detect nested FE structure for the nonnested SSC path."""
        if hasattr(self, '_fe_nesting_cache'):
            return self._fe_nesting_cache
        if self._transformer is None or self._result_table is None:
            return 0, 0

        result = self._compute_fe_nesting_for_table(
            self._result_table,
            self._transformer.fe_cols,
            self._effective_cluster_col,
        )
        self._fe_nesting_cache = result
        return result

    def _get_y_col_for_duckdb(self) -> str:
        main_outcome = self.formula.outcomes[0].sql_name
        return f"sum_{main_outcome}"

    def _get_x_cols_for_duckdb(self) -> List[str]:
        return self._get_rhs_cov_sql_names() + self._transformer.extra_regressors

    def _get_cluster_col_for_vcov(self) -> Optional[str]:
        if getattr(self, "_cluster_compressed_col", None):
            return self._cluster_compressed_col
        eff = self._effective_cluster_col
        if eff:
            return getattr(self._transformer, "cluster_col", eff)
        return None

    def _build_coef_names_from_formula(self) -> List[str]:
        from ..utils.name_utils import build_coef_name_lists

        display_names, sql_names = build_coef_name_lists(
            formula=self.formula,
            fe_method="demean",
            include_intercept=False,
            fe_cols=None,
            is_iv=False,
        )
        self._coef_sql_names = sql_names
        return display_names

    def _update_coef_names(self):
        self.coef_names_ = self._build_coef_names_from_formula()
        if len(self.outcome_vars) > 1:
            self.coef_names_ = [
                f"{name}:{outcome}"
                for outcome in self.outcome_vars
                for name in self.coef_names_
            ]

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def as_dict(self) -> Dict[str, Any]:
        result = super().as_dict()
        result["model_spec"]["estimator_type"] = "DuckFE"
        result["model_spec"]["fe_method"] = self.method

        if self._transformer is not None:
            result.setdefault("estimation_info", {}).update(
                {
                    "n_iterations": getattr(
                        self._transformer, "n_iterations", None
                    ),
                    "tolerance": self.tolerance,
                    "check_interval": self.check_interval,
                    "convergence_sample": self.convergence_sample,
                    "min_iterations_before_check": self.min_iterations_before_check,
                    "check_interval_growth": self.check_interval_growth,
                    "max_check_interval": self.max_check_interval,
                    "singleton_pruning": self.singleton_pruning,
                    "fe_order": self.fe_order,
                    "drop_constant_variables": self.drop_constant_variables,
                    "residual_type": self.residual_type,
                    "max_iterations": self.max_iterations,
                    "converged": getattr(self._transformer, "converged", None),
                }
            )
        return result
