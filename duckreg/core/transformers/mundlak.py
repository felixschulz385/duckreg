"""Balanced-panel Mundlak device transformer for fixed effects."""

from typing import List, Optional

import duckdb

from .base import FETransformer
from ...utils.formula_parser import quote_identifier


class MundlakTransformer(FETransformer):
    """Absorb 1-way or 2-way fixed effects via balanced-panel Mundlak means.

    Validates exact panel balance in SQL after filtering and raises ``ValueError``
    pointing to ``fe_method="demean"`` for unbalanced or >2-FE panels.

    To deliver exact FWL coefficients AND exact within-FE standard errors
    (``iid``, ``HC1``, ``CRV1``) while compressing by ``(covariates, FE means)``,
    outcomes are within-FE demeaned in a single SQL window pass while covariates
    stay in levels augmented with their within-FE group means.
    """

    _RESULT_TABLE = "_mundlak_design"
    _FILTERED_TABLE = "_mundlak_filtered"

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        table_name: str,
        fe_cols: List[str],
        cluster_col: Optional[str] = None,
        remove_singletons: bool = True,
        covariate_cols: Optional[List[str]] = None,
        carry_cols: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__(
            conn=conn,
            table_name=table_name,
            fe_cols=fe_cols,
            cluster_col=cluster_col,
            remove_singletons=remove_singletons,
            **kwargs,
        )
        if not self.fe_cols or len(self.fe_cols) > 2:
            raise ValueError(
                "fe_method='mundlak' supports 1 or 2 fixed effects; "
                f"got {len(self.fe_cols)}. Use fe_method='demean' instead."
            )
        self._covariate_cols: List[str] = list(covariate_cols or [])
        self.carry_cols: List[str] = list(
            dict.fromkeys(
                c for c in (carry_cols or [])
                if c not in set(self.fe_cols) and c != self.cluster_col
            )
        )
        self._extra_regressors: List[str] = []
        self._fe_total_levels: int = 0
        self.n_iterations: int = 0
        self.converged: bool = False
        self.demean_method: str = "mundlak"

    @staticmethod
    def _source_relation_sql(table_name: str) -> str:
        stripped = table_name.strip()
        if "(" in stripped or stripped.startswith('"'):
            return table_name
        if any(c.isspace() for c in stripped):
            return quote_identifier(stripped)
        return table_name

    def fit_transform(self, variables: List[str], where_clause: str = "") -> str:
        """Validate balance and build ``_mundlak_design`` with FE means."""
        cov_set = set(self._covariate_cols) if self._covariate_cols else set(variables[1:])
        cov_cols = [v for v in variables if v in cov_set]
        outcome_cols = [v for v in variables if v not in cov_set]
        passthru = list(
            dict.fromkeys(
                list(self.fe_cols)
                + ([self.cluster_col] if self.cluster_col else [])
                + self.carry_cols
            )
        )
        non_null_cols = list(dict.fromkeys(passthru + list(variables)))
        null_filter = " AND ".join(f"{quote_identifier(c)} IS NOT NULL" for c in non_null_cols)
        if where_clause:
            full_where = f"{where_clause} AND {null_filter}" if null_filter else where_clause
        else:
            full_where = f"WHERE {null_filter}" if null_filter else ""

        src_cols = ", ".join(quote_identifier(c) for c in non_null_cols)
        src_sql = self._source_relation_sql(self.table_name)
        ftbl = quote_identifier(self._FILTERED_TABLE)
        self.conn.execute("SET preserve_insertion_order = false")
        self.conn.execute(f"CREATE OR REPLACE TABLE {ftbl} AS SELECT {src_cols} FROM {src_sql} {full_where}")

        try:
            n_obs = self._verify_balanced_and_count_levels(ftbl)
            self._build_design_table(ftbl, passthru, outcome_cols, cov_cols)
        finally:
            self.conn.execute(f"DROP TABLE IF EXISTS {ftbl}")

        self._n_obs = n_obs
        self.converged = True
        self._fitted = True
        return self._RESULT_TABLE

    def _verify_balanced_and_count_levels(self, ftbl: str) -> int:
        if len(self.fe_cols) == 1:
            fe0 = quote_identifier(self.fe_cols[0])
            row = self.conn.execute(
                f"SELECT COUNT(*), MIN(c), MAX(c), SUM(c) FROM "
                f"(SELECT COUNT(*) AS c FROM {ftbl} GROUP BY {fe0})"
            ).fetchone()
            g, min_c, max_c, n_obs = (row[0] or 0), row[1], row[2], (row[3] or 0)
            if n_obs == 0 or g < 1 or min_c != max_c or min_c < 2:
                raise ValueError(
                    "fe_method='mundlak' requires a balanced panel without singletons "
                    "(equal group sizes >= 2); use fe_method='demean' for unbalanced panels."
                )
            self._fe_total_levels = int(g)
            return int(n_obs)

        fe0, fe1 = quote_identifier(self.fe_cols[0]), quote_identifier(self.fe_cols[1])
        row = self.conn.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT {fe0}), COUNT(DISTINCT {fe1}), "
            f"COUNT(DISTINCT ({fe0}, {fe1})) FROM {ftbl}"
        ).fetchone()
        n_obs, g1, g2, g12 = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0), int(row[3] or 0)
        if n_obs == 0 or g1 < 2 or g2 < 2 or g1 * g2 != n_obs or g12 != n_obs:
            raise ValueError(
                "fe_method='mundlak' requires a complete balanced 2-way panel "
                "(COUNT(*) == nFE1 * nFE2 == distinct pairs, nFE >= 2); "
                "use fe_method='demean' for unbalanced panels."
            )
        self._fe_total_levels = g1 + g2
        return n_obs

    def _build_design_table(
        self,
        ftbl: str,
        passthru: List[str],
        outcome_cols: List[str],
        cov_cols: List[str],
    ) -> None:
        exprs = [quote_identifier(c) for c in passthru]
        qfe = [quote_identifier(f) for f in self.fe_cols]
        for y in outcome_cols:
            qy = quote_identifier(y)
            yc = f"CAST({qy} AS DOUBLE)"
            if len(qfe) == 1:
                exprs.append(f"{yc} - AVG({yc}) OVER (PARTITION BY {qfe[0]}) AS {qy}")
            else:
                exprs.append(
                    f"{yc} - AVG({yc}) OVER (PARTITION BY {qfe[0]}) "
                    f"- AVG({yc}) OVER (PARTITION BY {qfe[1]}) "
                    f"+ AVG({yc}) OVER () AS {qy}"
                )
        for x in cov_cols:
            qx = quote_identifier(x)
            exprs.append(f"CAST({qx} AS DOUBLE) AS {qx}")

        used = set(passthru) | set(outcome_cols) | set(cov_cols)
        extra_cols: List[str] = []
        for idx, qf in enumerate(qfe):
            for j, x in enumerate(cov_cols):
                name = f"_m_fe{idx}_{j}"
                while name in used:
                    name = f"_{name}"
                used.add(name)
                extra_cols.append(name)
                exprs.append(
                    f"AVG(CAST({quote_identifier(x)} AS DOUBLE)) OVER (PARTITION BY {qf}) "
                    f"AS {quote_identifier(name)}"
                )
        rtbl = quote_identifier(self._RESULT_TABLE)
        self.conn.execute(f"CREATE OR REPLACE TABLE {rtbl} AS SELECT {', '.join(exprs)} FROM {ftbl}")
        self._extra_regressors = extra_cols

    def transform_query(self, variables: List[str]) -> str:
        return ", ".join(quote_identifier(v) for v in variables)

    def residual_column_name(self, variable: str) -> str:
        return variable

    @property
    def n_obs(self) -> int:
        if self._n_obs is None:
            raise RuntimeError("fit_transform() has not been called yet.")
        return self._n_obs

    @property
    def df_correction(self) -> int:
        return self._fe_total_levels

    @property
    def extra_regressors(self) -> List[str]:
        return list(self._extra_regressors)

    @property
    def has_intercept(self) -> bool:
        return True
