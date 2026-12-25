import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional, List

from ..utils.formula_parser import quote_identifier, cast_if_boolean
from .DuckLinearModel import DuckLinearModel

logger = logging.getLogger(__name__)


# ============================================================================
# DuckRegression (demeaning approach)
# ============================================================================

class DuckRegression(DuckLinearModel):
    """Pooled OLS regression without fixed effects.
    
    This estimator handles basic OLS regression with an intercept.
    For fixed effects estimation, use DuckFE.
    
    Supports both in-memory (numpy) and out-of-core (duckdb) fitting.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.n_rows_dropped_singletons = 0
        
        # Pooled OLS - exclude explicit intercept term ('1') since intercept is always added
        self.covariates = [
            v.name for v in self.formula.covariates if not v.is_intercept()
        ] + [i.name for i in self.formula.interactions]
        self.strata_cols = list(self.covariates)
        
        # Warn if FE columns are specified (should use different estimator)
        if self.fe_cols:
            raise ValueError(
                f"DuckRegression is for pooled OLS only (no fixed effects). "
                f"Use DuckFE for fixed effects estimation."
            )
        if not self.has_intercept and not self.covariates:
            raise ValueError("Cannot fit no-intercept regression with no covariates.")

    def _get_n_coefs(self) -> int:
        return (len(self.covariates) + int(self.has_intercept)) * len(self.outcome_vars)

    def _get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Return (k_fe, n_fe, k_fe_nested, n_fe_fully_nested) = (0, 0, 0, 0) for pooled OLS.

        DuckRegression is purely pooled OLS with no fixed effects, so no
        additional DOF correction is required.
        """
        return 0, 0, 0, 0
    
    def _build_coef_names_from_formula(self) -> List[str]:
        """Build coefficient names from formula for DuckDB fitter.
        
        Pooled OLS always includes an intercept + covariates.
        
        Returns:
            List of display names for coefficients
        """
        from ..utils.name_utils import build_coef_name_lists
        
        display_names, sql_names = build_coef_name_lists(
            formula=self.formula,
            fe_method=None,  # Pooled OLS, no FE
            include_intercept=self.has_intercept,
            fe_cols=None,
            is_iv=False
        )
        # Store sql_names for SQL column selection
        self._coef_sql_names = sql_names
        return display_names

    def _build_agg_columns(self, outcome_vars, boolean_cols):
        """Build aggregation column expressions."""
        from ..core.sql_builders import build_agg_columns
        return build_agg_columns(outcome_vars, boolean_cols, weight_col=self._weight_col)

    def prepare_data(self):
        pass

    def compress_data(self):
        """Compress data by grouping on strata columns - creates view, doesn't fetch"""
        boolean_cols = self._get_boolean_columns()
        weight_col = self._weight_col
        q_weight = quote_identifier(weight_col)
        
        if self.strata_cols:
            select_parts, group_by_parts = self._build_strata_select_sql(boolean_cols)
        else:
            select_parts, group_by_parts = [], []

        strata_sql_names = []
        for col_name in self.strata_cols:
            var = (self.formula.get_covariate_by_name(col_name) or
                   self.formula.get_fe_by_name(col_name))
            if var:
                strata_sql_names.append(var.sql_name)
            else:
                interaction = self.formula.get_interaction_by_name(col_name)
                if interaction:
                    strata_sql_names.append(interaction.sql_name)
                else:
                    mfe = self.formula.get_merged_fe_by_name(col_name)
                    if mfe:
                        strata_sql_names.append(mfe.sql_name)
                    else:
                        strata_sql_names.append(col_name)

        eff_clusters = self._effective_cluster_cols
        appended_clusters = []
        for eff_cluster in eff_clusters:
            if eff_cluster not in strata_sql_names and eff_cluster not in appended_clusters:
                q_cluster = quote_identifier(eff_cluster)
                cluster_expr = f"CAST({q_cluster} AS SMALLINT)" if eff_cluster in boolean_cols else q_cluster
                select_parts.append(f"{cluster_expr} AS {q_cluster}")
                group_by_parts.append(cluster_expr)
                appended_clusters.append(eff_cluster)
        
        agg_parts = self._build_agg_columns(self.formula.outcomes, boolean_cols)

        if self.compression_disabled:
            outcome_parts = []
            for var in self.formula.outcomes:
                col_expr = var.get_sql_expression()
                col_expr = cast_if_boolean(col_expr, var.name, boolean_cols)
                outcome_parts.append(f"{col_expr} AS {quote_identifier(f'sum_{var.sql_name}')}")
                outcome_parts.append(
                    f"CAST(({col_expr}) AS DOUBLE) * CAST(({col_expr}) AS DOUBLE) "
                    f"AS {quote_identifier(f'sum_{var.sql_name}_sq')}"
                )
                outcome_parts.append(f"CAST(0 AS DOUBLE) AS {quote_identifier(f'sum_{var.sql_name}_wss')}")
            leading_select = f"{', '.join(select_parts)}, " if select_parts else ""
            self.agg_query = f"""
            SELECT {leading_select}1 AS {q_weight}, {', '.join(outcome_parts)}
            FROM {self.table_name}
            {self._build_where_clause(self.subset)}
            """
        else:
            leading_select = f"{', '.join(select_parts)}, " if select_parts else ""
            group_by_clause = f"GROUP BY {', '.join(group_by_parts)}" if group_by_parts else ""
            self.agg_query = f"""
            SELECT {leading_select}{', '.join(agg_parts)}
            FROM {self.table_name}
            {self._build_where_clause(self.subset)}
            {group_by_clause}
            HAVING {q_weight} > 0
            """
        
        self._create_compressed_view()
        
        self._expected_cols = (
            strata_sql_names + 
            appended_clusters +
            [weight_col] + 
            [f"sum_{v.sql_name}" for v in self.formula.outcomes] + 
            [f"sum_{v.sql_name}_sq" for v in self.formula.outcomes] +
            [f"sum_{v.sql_name}_wss" for v in self.formula.outcomes]
        )

    def _ensure_data_fetched(self, force: bool = False):
        """Override to handle column renaming after fetch"""
        if self._data_fetched:
            return
        if not force and self._should_skip_auto_fetch():
            return
        
        self.df_compressed = self.conn.execute(
            f"SELECT * FROM {self._COMPRESSED_VIEW}"
        ).fetchdf()
        
        if hasattr(self, '_expected_cols'):
            self.df_compressed.columns = self._expected_cols
        
        self._data_fetched = True

    def _build_strata_select_sql(self, boolean_cols: set) -> Tuple[List[str], List[str]]:
        """Build SELECT and GROUP BY parts for strata columns.
        
        Delegates to centralized sql_builders.build_strata_select_sql.
        """
        from ..core.sql_builders import build_strata_select_sql
        return build_strata_select_sql(
            self.formula,
            self.strata_cols,
            boolean_cols,
            self.round_strata,
        )

    def collect_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collect data for pooled OLS (intercept + covariates)"""
        # Use explicit column names to avoid matching _sq columns with regex
        y_cols = [f"sum_{var.sql_name}" for var in self.formula.outcomes]
        y = data[y_cols].values
        n = data[self._weight_col].values
        
        # Convert sum to mean for WLS (WLS will multiply by sqrt(n) internally)
        y = y / n.reshape(-1, 1)
        
        # Use sql_names for non-intercept covariates + interactions
        covariate_sql_names = [
            v.sql_name for v in self.formula.covariates if not v.is_intercept()
        ] + [i.sql_name for i in self.formula.interactions]
        if covariate_sql_names:
            X = data[covariate_sql_names].values
            X = X.reshape(-1, 1) if X.ndim == 1 else X
            if self.has_intercept:
                X = np.c_[np.ones(len(data)), X]
        else:
            if not self.has_intercept:
                raise ValueError("Cannot fit no-intercept regression with no covariates.")
            X = np.ones((len(data), 1))

        y = y.reshape(-1, 1) if y.ndim == 1 else y

        if not getattr(self, "coef_names_", None):
            covariate_display_names = [
                v.display_name for v in self.formula.covariates if not v.is_intercept()
            ] + [i.name for i in self.formula.interactions]
            self.coef_names_ = (['Intercept'] if self.has_intercept else []) + covariate_display_names

        return y, X, n
