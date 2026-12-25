"""Unified fixed-effects estimator backed by pluggable transformers.

``DuckFE`` is a single entry point for FE regression that delegates the
data transformation step to a :class:`~duckreg.core.transformers.FETransformer`
subclass.  The estimator itself only handles formula parsing, compression,
coefficient naming, and vcov dispatch — concerns that are independent of the
chosen FE method.

Supported methods
-----------------
``'iterative_demean'``
    Absorbs fixed effects via iterative alternating projections (MAP) and
    exact direct / PCG solvers.  Correct for any panel structure including
    unbalanced multi-way FE.  No intercept; robust DOF correction via
    :attr:`df_correction`.
``'mundlak'``
    Absorbs 1-way or 2-way fixed effects via balanced-panel Mundlak means
    (strictly validated in SQL; raises ``ValueError`` on unbalanced panels).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .DuckLinearModel import DuckLinearModel
from ..core.transformers import IterativeDemeanTransformer
from ..utils.formula_parser import TransformType, quote_identifier

logger = logging.getLogger(__name__)


class DuckFE(DuckLinearModel):
    """Unified fixed-effects OLS estimator.

    Parameters
    ----------
    *args
        Positional arguments forwarded to :class:`DuckLinearModel`.
    method : {'iterative_demean', 'mundlak'}
        FE absorption strategy.  Default is ``'iterative_demean'``.
    max_iterations : int
        *(Iterative demean only)* Maximum iteration budget for probe / PCG fallback.
    tolerance : float
        *(Iterative demean only)* Convergence criterion
        (relative remaining group mean).
    singleton_pruning : {'iterative', 'one_pass'}
        *(Iterative demean only)* Singleton pruning strategy.
    fe_order : {'input', 'ascending_groups', 'descending_groups'}
        *(Iterative demean only)* Order in which FE dimensions are applied
        inside each probe sweep.
    drop_constant_variables : bool
        *(Iterative demean only)* Skip constant residual columns during demeaning.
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
        singleton_pruning: str = "iterative",
        fe_order: str = "input",
        drop_constant_variables: bool = False,
        **kwargs,
    ):
        super().__init__(
            *args,
            max_iterations=max_iterations,
            tolerance=tolerance,
            singleton_pruning=singleton_pruning,
            fe_order=fe_order,
            drop_constant_variables=drop_constant_variables,
            **kwargs,
        )

        if method not in ("iterative_demean", "mundlak"):
            raise ValueError(
                f"Unknown method {method!r}. "
                "Only 'iterative_demean' and 'mundlak' are supported."
            )
        if not self.fe_cols:
            raise ValueError("DuckFE requires at least one fixed effect.")
        if not self._get_rhs_cov_sql_names():
            raise ValueError("Fixed-effects regression requires at least one covariate.")

        self.method = method
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables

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
        """Columns needed for FE nesting validation/decomposition and extra cluster vars."""
        cols = list(self.formula.get_fe_dependency_sql_names())
        for extra_c in self._effective_cluster_cols[1:]:
            if extra_c not in cols:
                cols.append(extra_c)
        return cols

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
        where_clause: str = "",
    ):
        """Instantiate the appropriate :class:`FETransformer`."""
        if self.method == "mundlak":
            from ..core.transformers.mundlak import MundlakTransformer
            return MundlakTransformer(
                conn=self.conn,
                table_name=source_table,
                fe_cols=fe_sql_names,
                cluster_col=cluster_col,
                remove_singletons=self.remove_singletons,
                covariate_cols=cov_sql_names,
                carry_cols=self._get_transformer_carry_cols(),
            )
        return self._build_demean_transformer(
            source_table=source_table,
            fe_sql_names=fe_sql_names,
            n_var_cols=len(cov_sql_names) + len(self.outcome_vars),
            cluster_col=cluster_col,
            remove_singletons=self.remove_singletons,
            fe_nesting=self.formula.get_fe_nesting(),
            carry_cols=self._get_transformer_carry_cols(),
            merged_fe_component_map=self.formula.get_merged_fe_component_map(),
            where_clause=where_clause,
        )

    # -------------------------------------------------------------------------
    # Estimation pipeline
    # -------------------------------------------------------------------------

    def prepare_data(self):
        """Build the transformed data table via the demeaning transformer.

        The transformer operates on the staged/source table with the WHERE
        clause.
        """
        # Upgrade merged FE expressions to the numeric (BIGINT) merge path when
        # all component columns are integer types and no overflow risk exists.
        from ..utils.formula_parser import FormulaParser
        self.formula = FormulaParser.resolve_numeric_merge(
            self.formula, self.conn, self.table_name
        )

        boolean_cols = self._get_boolean_columns()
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
                    var.get_select_sql(boolean_cols)
                )
        for var in self.formula.covariates:
            if not var.is_intercept() and (var.transform != TransformType.NONE or var.is_expr()):
                extra_select_exprs.append(
                    var.get_select_sql(boolean_cols)
                )
        for inter in self.formula.interactions:
            extra_select_exprs.append(
                inter.get_select_sql(boolean_cols)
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

        where_clause = self._build_where_clause(self.subset)
        self._transformer = self._make_transformer(
            fe_sql_names=fe_sql_names,
            cov_sql_names=cov_sql,
            cluster_col=self._effective_cluster_col,
            source_table=source_table,
            where_clause=where_clause,
        )
        variables = outcome_sql + cov_sql
        self._result_table = self._transformer.fit_transform(
            variables,
            where_clause=where_clause,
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

        Groups by unique covariate strata and aggregates outcomes as weighted
        sums.  Demeaned floating-point variables rarely produce exact duplicate
        rows; set ``compression`` to round covariate columns before grouping to
        improve deduplication at the cost of a small approximation.
        """
        outcome_sql = [v.sql_name for v in self.formula.outcomes]
        cov_sql = self._get_rhs_cov_sql_names()
        all_variables = outcome_sql + cov_sql
        extra = self._transformer.extra_regressors
        transformed_select = self._transformer.transform_query(all_variables + extra)
        eff_clusters = self._effective_cluster_cols
        rhs_cols = (extra + cov_sql) if self.method == "mundlak" else (cov_sql + extra)
        weight_col = self._weight_col
        q_weight = quote_identifier(weight_col)
        # If a cluster column is also a demeaned regressor/outcome, preserve
        # the undemeaned cluster IDs under an alias to avoid duplicate names.
        collide_set = set(all_variables + extra)
        cluster_out_cols: List[str] = []
        cluster_part_selects: List[str] = []
        for idx, eff_c in enumerate(eff_clusters):
            if eff_c in collide_set:
                alias = self._CLUSTER_ALIAS if len(eff_clusters) == 1 else f"__cluster_{idx}__"
                cluster_out_cols.append(alias)
                cluster_part_selects.append(
                    f", {quote_identifier(eff_c)} AS {quote_identifier(alias)}"
                )
            else:
                cluster_out_cols.append(eff_c)
                cluster_part_selects.append(f", {quote_identifier(eff_c)}")
        self._cluster_compressed_cols = list(cluster_out_cols)
        self._cluster_compressed_col = cluster_out_cols[0] if cluster_out_cols else None
        cluster_part_select = "".join(cluster_part_selects)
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
                outcome_select.append(f"CAST(0 AS DOUBLE) AS {quote_identifier(f'sum_{v.sql_name}_wss')}")
            select_cols = [quote_identifier(c) for c in rhs_cols]
            for c_out in dict.fromkeys(cluster_out_cols):
                select_cols.append(quote_identifier(c_out))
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
            for c_out in dict.fromkeys(cluster_out_cols):
                q_cluster = quote_identifier(c_out)
                select_parts.append(q_cluster)
                group_parts.append(q_cluster)

            outcome_aggs = []
            for v in self.formula.outcomes:
                q_v = quote_identifier(v.sql_name)
                q_sum = quote_identifier(f"sum_{v.sql_name}")
                q_sum_sq = quote_identifier(f"sum_{v.sql_name}_sq")
                outcome_aggs.append(f"SUM({q_v}) AS {q_sum}")
                outcome_aggs.append(f"SUM({q_v} * {q_v}) AS {q_sum_sq}")
                outcome_aggs.append(
                    f"COUNT(*) * VAR_POP(CAST({q_v} AS DOUBLE)) AS "
                    f"{quote_identifier(f'sum_{v.sql_name}_wss')}"
                )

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
        cov_sql = self._get_rhs_cov_sql_names()
        extra = self._transformer.extra_regressors
        rhs_cols = (extra + cov_sql) if self.method == "mundlak" else (cov_sql + extra)
        y_cols = [f"sum_{v}" for v in outcome_sql]
        n = data[self._weight_col].values
        y = data[y_cols].values / n.reshape(-1, 1)
        if self._transformer.has_intercept:
            X = np.c_[np.ones(len(data)), data[rhs_cols].values]
        else:
            X = data[rhs_cols].values

        y = y.reshape(-1, 1) if y.ndim == 1 else y
        return y, X, n

    def _ensure_numpy_arrays(self) -> None:
        """Read demeaned arrays straight from ``_transformer._frame`` when uncompressed."""
        if (
            self.method == "iterative_demean"
            and self.compression_disabled
            and not self.retain_compressed
            and not self._data_fetched
            and self._df_compressed is None
            and getattr(self._transformer, "_frame", None) is not None
            and not self._transformer.extra_regressors
            and not self._transformer.has_intercept
        ):
            frame = self._transformer._frame
            res_name = self._transformer.residual_column_name
            outcome_sql = [v.sql_name for v in self.formula.outcomes]
            cov_sql = self._get_rhs_cov_sql_names()
            y_cols = [res_name(c) for c in outcome_sql]
            x_cols = [res_name(c) for c in cov_sql]
            n_obs = len(frame)
            y = frame[y_cols].to_numpy(dtype=np.float64, copy=False)
            X = (
                frame[x_cols].to_numpy(dtype=np.float64, copy=False)
                if x_cols
                else np.empty((n_obs, 0), dtype=np.float64)
            )
            eff_clusters = self._effective_cluster_cols
            missing = [c for c in eff_clusters if c not in frame.columns]
            if missing:
                raise ValueError(f"Cluster column(s) {missing} missing from demeaned frame.")
            if not eff_clusters:
                cluster_ids = None
            elif len(eff_clusters) == 1:
                cluster_ids = frame[eff_clusters[0]].values
            else:
                cluster_ids = [frame[c].values for c in eff_clusters]
            self._numpy_y = y.reshape(-1, 1) if y.ndim == 1 else y
            self._numpy_X = X
            self._numpy_weights = np.ones(n_obs, dtype=np.float64)
            self._numpy_cluster_ids = cluster_ids
            self._numpy_sum_y_sq = None
            self._numpy_within_ss = None
            return
        super()._ensure_numpy_arrays()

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
            self._effective_cluster_cols,
        )
        self._fe_nesting_cache = result
        return result

    def _get_y_col_for_duckdb(self) -> str:
        main_outcome = self.formula.outcomes[0].sql_name
        return f"sum_{main_outcome}"

    def _get_x_cols_for_duckdb(self) -> List[str]:
        cov_sql = self._get_rhs_cov_sql_names()
        extra = self._transformer.extra_regressors
        return (extra + cov_sql) if self.method == "mundlak" else (cov_sql + extra)

    def _get_nuisance_prefix_len(self) -> int:
        if self.method == "mundlak" and self._transformer is not None:
            return 1 + len(self._transformer.extra_regressors)
        return 0

    def _get_pre_demean_ss(self) -> Optional[List[Optional[float]]]:
        if self.method != "iterative_demean" or self._transformer is None:
            return None
        pre_map = getattr(self._transformer, "pre_demean_ss", None)
        if not pre_map:
            return None
        return [pre_map.get(col) for col in self._get_x_cols_for_duckdb()]

    def _get_k_reg_for_vcov(self) -> Optional[int]:
        if self.method == "mundlak" and hasattr(self, "_mundlak_struct_pos"):
            return len(self._mundlak_struct_pos)
        return None

    def _get_vcov_slice(self) -> Optional[List[int]]:
        if self.method == "mundlak" and hasattr(self, "_mundlak_struct_pos"):
            return list(self._mundlak_struct_pos)
        return None

    def _build_coef_names_from_formula(self) -> List[str]:
        if self.method != "mundlak" or self._transformer is None:
            return super()._build_coef_names_from_formula()
        from ..utils.name_utils import build_coef_name_lists
        display_names, sql_names = build_coef_name_lists(
            formula=self.formula,
            fe_method="demean",
            include_intercept=False,
            fe_cols=None,
            is_iv=False,
        )
        self._coef_sql_names = list(sql_names)
        return ["Intercept"] + list(self._transformer.extra_regressors) + list(display_names)

    def estimate(self) -> np.ndarray:
        theta = super().estimate()
        if self.method != "mundlak":
            return theta
        kept = self._fitter_result.kept_indices
        prefix = self._get_nuisance_prefix_len()
        self._mundlak_struct_pos = [pos for pos, orig in enumerate(kept) if orig >= prefix]
        self._mundlak_full_theta = theta
        self._mundlak_full_names = list(self.coef_names_)
        self.coef_names_ = [self._mundlak_full_names[p] for p in self._mundlak_struct_pos]
        return theta[self._mundlak_struct_pos]

    def fit_vcov(self, se_method: str = None):
        if self.method != "mundlak":
            return super().fit_vcov(se_method)
        pos = self._mundlak_struct_pos
        full_theta = self._mundlak_full_theta
        full_names = self._mundlak_full_names
        self.point_estimate = full_theta
        self.coef_names_ = full_names
        try:
            super().fit_vcov(se_method)
        finally:
            self.point_estimate = full_theta[pos]
            self.coef_names_ = [full_names[p] for p in pos]

    def _get_cluster_cols_for_vcov(self) -> List[str]:
        if getattr(self, "_cluster_compressed_cols", None):
            return list(self._cluster_compressed_cols)
        eff = self._effective_cluster_cols
        if eff:
            primary = getattr(self._transformer, "cluster_col", eff[0])
            return [primary] + eff[1:]
        return []

    def _get_cluster_col_for_vcov(self) -> Optional[str]:
        cols = self._get_cluster_cols_for_vcov()
        return cols[0] if cols else None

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
                    "singleton_pruning": self.singleton_pruning,
                    "fe_order": self.fe_order,
                    "drop_constant_variables": self.drop_constant_variables,
                    "max_iterations": self.max_iterations,
                    "converged": getattr(self._transformer, "converged", None),
                    "demean_method": getattr(self._transformer, "demean_method", None),
                    "demean_iterations": getattr(self._transformer, "n_iterations", None),
                }
            )
        return result
