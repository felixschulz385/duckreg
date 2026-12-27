"""Iterative demeaning transformer (Method of Alternating Projections)."""

import logging
import math
import uuid
from typing import Dict, List, Literal, Optional

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import FETransformer
from .two_way_solve import MAX_DENSE_LEVELS, PROBE_SWEEPS, pcg, solve_reduced
from ...utils.formula_parser import NestedFixedEffect

logger = logging.getLogger(__name__)


class IterativeDemeanTransformer(FETransformer):
    """Absorb fixed effects via iterative demeaning (MAP).

    The Method of Alternating Projections repeatedly subtracts FE-specific
    means until the residual columns reach a fixed point. Convergence is
    measured by the maximum absolute remaining FE-group mean across all FE
    dimensions and transformed variables. This fixed-point criterion is a
    robust global check, but it is not identical to the finite-tolerance
    row-level update norm used by fixest / PyFixest.

    After :meth:`fit_transform`, ``_duckreg_demeaned_data`` contains the original FE
    columns, the original cluster column if supplied, and one safe internal
    residual column per transformed variable. :meth:`transform_query`
    projects those internal residual columns back to the original variable
    names.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        Active DuckDB connection.
    table_name : str
        Source table/view name.
    fe_cols : List[str]
        SQL column names of the FE dimensions used for partitioning.
    cluster_col : str, optional
        SQL column name to carry through (for clustered SEs / bootstrap).
    remove_singletons : bool
        Drop singleton FE groups before demeaning.
    max_iterations : int
        Maximum iteration budget for the probe / PCG fallback.
    tolerance : float
        Stop once the exact relative remaining FE-group mean falls
        below this threshold.
    singleton_pruning : {"iterative", "one_pass"}
        Singleton pruning strategy. ``"iterative"`` removes cascading
        singletons; ``"one_pass"`` removes only groups detected in the first
        pass.
    fe_order : {"input", "ascending_groups", "descending_groups"}
        Order in which FE dimensions are applied inside each probe sweep.
    drop_constant_variables : bool
        If ``True``, residual columns that are constant after filtering are
        skipped during demeaning. With at least one FE dimension, those columns
        are set to zero.
    duckdb_memory_limit : str, optional
        If provided, forwarded to ``SET memory_limit``.
    duckdb_threads : int, optional
        If provided, forwarded to ``SET threads``.
    """

    _RESULT_TABLE = "_duckreg_demeaned_data"
    _ROW_ID_COL = "_row_id"

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        table_name: str,
        fe_cols: List[str],
        cluster_col: Optional[str] = None,
        remove_singletons: bool = True,
        fe_nesting: Optional[List[NestedFixedEffect]] = None,
        carry_cols: Optional[List[str]] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        singleton_pruning: Literal["iterative", "one_pass"] = "iterative",
        fe_order: Literal["input", "ascending_groups", "descending_groups"] = "input",
        drop_constant_variables: bool = False,
        duckdb_memory_limit: Optional[str] = None,
        duckdb_threads: Optional[int] = None,
        prepared: bool = False,
        on_source_copied=None,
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
        if singleton_pruning not in {"iterative", "one_pass"}:
            raise ValueError(
                "singleton_pruning must be 'iterative' or 'one_pass'; "
                f"got {singleton_pruning!r}"
            )
        if fe_order not in {"input", "ascending_groups", "descending_groups"}:
            raise ValueError(
                "fe_order must be 'input', 'ascending_groups', or "
                f"'descending_groups'; got {fe_order!r}"
            )
        if duckdb_threads is not None and duckdb_threads < 1:
            raise ValueError("duckdb_threads must be >= 1")
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables
        self.duckdb_memory_limit = duckdb_memory_limit
        self.duckdb_threads = duckdb_threads
        self.prepared = prepared
        self._on_source_copied = on_source_copied
        self._tmp_prefix = f"_duckreg_{uuid.uuid4().hex[:12]}_" if prepared else ""
        self._RESULT_TABLE = f"{self._tmp_prefix}demeaned" if prepared else "_duckreg_demeaned_data"
        self.n_iterations: Optional[int] = None
        self.converged: Optional[bool] = None
        self.demean_method = "probe"
        self.pre_demean_ss: Dict[str, float] = {}
        self.pre_demean_sd: Dict[str, float] = {}
        self._resid_pre_demean_sd: Dict[str, float] = {}
        self._fe_total_levels: int = 0
        self._fe_level_counts: Dict[str, int] = {}
        self._nested_fe_parents: Optional[set] = None
        self._fe_dicts_ready: bool = False
        self._resid_name_map: Dict[str, str] = {}
        self._fe_code_map: List[Dict[str, str]] = []
        self._map_fe_code_order: List[Dict[str, str]] = []
        self.fe_nesting = list(fe_nesting or [])
        self.carry_cols = self._dedupe_cols(carry_cols or [], exclude=self.fe_cols)
        if self.cluster_col:
            self.carry_cols = [col for col in self.carry_cols if col != self.cluster_col]
        self._merged_fe_component_map: Dict[str, List[str]] = dict(
            kwargs.pop("merged_fe_component_map", {})
        )
        self.conn.execute("SET preserve_insertion_order = false")
        if self.duckdb_memory_limit is not None:
            self.conn.execute(f"SET memory_limit = '{self.duckdb_memory_limit}'")
            logger.debug("Set DuckDB memory_limit=%s", self.duckdb_memory_limit)
        if self.duckdb_threads is not None:
            self.conn.execute(f"SET threads = {self.duckdb_threads}")
            logger.debug("Set DuckDB threads=%d", self.duckdb_threads)

    @staticmethod
    def _dedupe_cols(cols: List[str], exclude: Optional[List[str]] = None) -> List[str]:
        """Return columns in first-seen order, excluding any listed names."""
        seen = set(exclude or [])
        result = []
        for col in cols:
            if col in seen:
                continue
            seen.add(col)
            result.append(col)
        return result

    def _non_resid_columns(self, extra_cols: Optional[List[str]] = None) -> List[str]:
        """Return non-residual output columns in stable order."""
        cols = list(self.fe_cols)
        if self.cluster_col:
            cols.append(self.cluster_col)
        cols.extend(self.carry_cols)
        if extra_cols:
            cols.extend(extra_cols)
        return self._dedupe_cols(cols)

    @staticmethod
    def qident(name: str) -> str:
        """Return *name* quoted as a SQL identifier."""
        return '"' + name.replace('"', '""') + '"'

    @classmethod
    def _source_relation_sql(cls, table_name: str) -> str:
        """Return SQL for a source table name or relation expression."""
        stripped = table_name.strip()
        if "(" in stripped or stripped.startswith('"'):
            return table_name
        if any(char.isspace() for char in stripped):
            return cls.qident(stripped)
        return table_name

    def _tmp(self, name: str) -> str:
        return f"{self._tmp_prefix}{name}" if self.prepared else name

    def _known_tables(self) -> List[str]:
        return [
            self._tmp("_fe_store"),
            self._tmp("_resid_store"),
            self._tmp("_resid_new"),
            self._tmp("_singleton_work"),
            self._tmp("_singleton_next"),
            self._tmp("_result_final"),
        ] + [spec["dict_table"] for spec in self._fe_code_map]

    def _table_exists(self, table_name: str) -> bool:
        return bool(
            self.conn.execute(
                "SELECT 1 FROM information_schema.tables "
                f"WHERE table_name = '{table_name}'"
            ).fetchone()
        )

    def _drop_tables_if_exist(self, table_names: List[str]) -> None:
        for table_name in table_names:
            self.conn.execute(
                f"DROP TABLE IF EXISTS {self.qident(table_name)}"
            )

    def _build_fe_code_map(self) -> None:
        self._fe_code_map = [
            {
                "fe_col": fe_col,
                "dict_table": self._tmp(f"_dict_fe_{idx}"),
                "code_col": f"_code_fe_{idx}",
            }
            for idx, fe_col in enumerate(self.fe_cols)
        ]

    def _resid_cols(self, variables: List[str]) -> List[str]:
        return [self._resid_name_map[var] for var in variables]

    def fit_transform(self, variables: List[str], where_clause: str = "") -> str:
        """Demean *variables* via exact FE solver, probe, or SQL-PCG."""
        self._resid_name_map = {
            variable: f"_resid_{idx}" for idx, variable in enumerate(variables)
        }
        self._build_fe_code_map()
        self.n_iterations = None
        self.converged = None
        self.demean_method = "probe"
        self.pre_demean_ss = {}
        self.pre_demean_sd = {}
        self._resid_pre_demean_sd = {}
        self._fe_level_counts = {}
        self._nested_fe_parents = None
        self._fe_dicts_ready = False

        logger.debug(
            "Starting FE demeaning for table=%s with %d variable(s), %d FE(s), "
            "remove_singletons=%s, tolerance=%.2e, max_iterations=%d",
            self.table_name,
            len(variables),
            len(self.fe_cols),
            self.remove_singletons,
            self.tolerance,
            self.max_iterations,
        )

        self._init_demeaned_table(variables, where_clause)
        self._compute_pre_demean_stats(variables)

        if self.n_obs == 0:
            self.n_iterations = 0
            self.converged = True
            logger.debug(
                "No observations remain after filtering; skipping MAP and finalizing empty output"
            )
            self._finalize_result_from_source(self._RESULT_TABLE)
            self._compute_fe_levels()
            logger.debug(
                "Finished iterative demeaning: result_table=%s, n_obs=%d, iterations=%d",
                self._RESULT_TABLE,
                self.n_obs,
                self.n_iterations,
            )
            return self._RESULT_TABLE

        self._validate_fe_nesting()

        resid_cols = self._resid_cols(variables)
        map_resid_cols = self._filter_map_resid_cols(resid_cols)

        if not self.fe_cols:
            self.n_iterations = 0
            self.converged = True
            logger.debug(
                "No FE dimensions provided; skipping MAP iterations and finalizing pass-through output"
            )
            self._finalize_result_from_source(self._RESULT_TABLE)
            self._compute_fe_levels()
            logger.debug(
                "Finished iterative demeaning: result_table=%s, n_obs=%d, iterations=%d",
                self._RESULT_TABLE,
                self.n_obs,
                self.n_iterations,
            )
            return self._RESULT_TABLE

        self._configure_map_fe_order()
        logger.debug("Prepared MAP residual columns: %s", ", ".join(map_resid_cols))

        if not map_resid_cols:
            self.n_iterations = 0
            self.converged = True
            logger.debug("All residual columns are constant; skipping MAP iterations")
            self._finalize_result_from_source(self._RESULT_TABLE)
            self._compute_fe_levels()
            logger.debug(
                "Finished iterative demeaning: result_table=%s, n_obs=%d, iterations=%d",
                self._RESULT_TABLE,
                self.n_obs,
                self.n_iterations,
            )
            return self._RESULT_TABLE

        order = self._map_fe_code_order  # remaining FEs only: a nested FE may have been dropped
        if len(order) == 1:
            self._run_oneway_exact(map_resid_cols)
            self._compute_fe_levels()
            logger.debug(
                "Finished demeaning via one-way shortcut: "
                "result_table=%s, n_obs=%d, iterations=%d",
                self._RESULT_TABLE,
                self.n_obs,
                self.n_iterations,
            )
            return self._RESULT_TABLE

        if self._is_complete_cartesian_panel():
            self._run_balanced_cartesian_exact(map_resid_cols)
            self._compute_fe_levels()
            logger.debug(
                "Finished demeaning via balanced Cartesian shortcut: "
                "result_table=%s, n_obs=%d, iterations=%d",
                self._RESULT_TABLE,
                self.n_obs,
                self.n_iterations,
            )
            return self._RESULT_TABLE

        # Sweep up to PROBE_SWEEPS times first (near-balanced panels converge in ~6, where
        # the exact solve costs more); if not converged, finish via direct two-way or SQL-PCG.
        probe_sweeps = min(PROBE_SWEEPS, self.max_iterations) if PROBE_SWEEPS > 0 and self.max_iterations > 0 else 0
        try:
            swept = self._run_probe(map_resid_cols, probe_sweeps) if probe_sweeps > 0 else 0
            if not self.converged:
                limit_bytes = self._memory_limit_bytes()
                if len(order) == 2:
                    min_levels = min(self._fe_level_counts[s["fe_col"]] for s in order)
                    dense_bytes = self.n_obs * 64 + min_levels * min_levels * 16
                    fits_python = limit_bytes is None or dense_bytes <= int(0.45 * limit_bytes)
                    dense = min_levels <= MAX_DENSE_LEVELS and fits_python
                else:
                    dense = False
                if dense:
                    self._run_direct_two_way(map_resid_cols, rtol=self.tolerance)
                else:
                    self._run_sql_pcg(map_resid_cols)
                self.n_iterations += swept
        finally:
            self._fe_dicts_ready = False
            self._drop_tables_if_exist([spec["dict_table"] for spec in self._fe_code_map])
        self._compute_fe_levels()
        logger.debug(
            "Finished iterative demeaning: result_table=%s, n_obs=%d, iterations=%s",
            self._RESULT_TABLE,
            self.n_obs,
            self.n_iterations,
        )
        return self._RESULT_TABLE

    def transform_query(self, variables: List[str]) -> str:
        """Return transformed residual columns aliased back to original names."""
        if not self._resid_name_map:
            raise RuntimeError("fit_transform() has not been called yet.")

        missing = [variable for variable in variables if variable not in self._resid_name_map]
        if missing:
            raise ValueError(
                f"transform_query() received unknown variable(s): {', '.join(missing)}"
            )

        return ", ".join(
            f"{self.qident(self._resid_name_map[variable])} AS {self.qident(variable)}"
            for variable in variables
        )

    def residual_column_name(self, variable: str) -> str:
        """Return the internal residual-column name for *variable*."""
        if variable not in self._resid_name_map:
            raise ValueError(f"Unknown transformed variable: {variable}")
        return self._resid_name_map[variable]

    @property
    def n_obs(self) -> int:
        """Observations in ``_duckreg_demeaned_data`` after filtering."""
        if self._n_obs is None:
            raise RuntimeError("fit_transform() has not been called yet.")
        return self._n_obs

    @property
    def df_correction(self) -> int:
        """Total distinct FE levels used for DOF adjustment."""
        return self._fe_total_levels

    @property
    def extra_regressors(self) -> List[str]:
        """Iterative demeaning adds no new regressors."""
        return []

    @property
    def has_intercept(self) -> bool:
        """Demeaning absorbs the constant term."""
        return False

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _init_demeaned_table(self, variables: List[str], where_clause: str) -> None:
        """Build the working table after null filtering and singleton pruning."""
        result_table_sql = self.qident(self._RESULT_TABLE)
        # table_name may be a plain identifier or a DuckDB relation expression
        # such as read_parquet('...'), so it must not be identifier-quoted.
        source_table_sql = self._source_relation_sql(self.table_name)
        row_id_sql = self.qident(self._ROW_ID_COL)

        self.n_rows_dropped_singletons = 0

        select_parts = [f"ROW_NUMBER() OVER () AS {row_id_sql}"]
        select_parts.extend(self.qident(col) for col in self._non_resid_columns())
        for variable in variables:
            select_parts.append(
                f"CAST({self.qident(variable)} AS DOUBLE) AS "
                f"{self.qident(self._resid_name_map[variable])}"
            )

        if self.prepared:
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {result_table_sql} AS
                SELECT {', '.join(select_parts)}
                FROM {source_table_sql}
                """
            )
            if self._on_source_copied is not None:
                self._on_source_copied()
            self._n_obs = self.conn.execute(
                f"SELECT COUNT(*) FROM {result_table_sql}"
            ).fetchall()[0][0]
            return

        singleton_work_sql = self.qident("_singleton_work")
        singleton_next_sql = self.qident("_singleton_next")
        self._drop_tables_if_exist(["_singleton_work", "_singleton_next"])

        all_model_cols = self._dedupe_cols(
            list(self.fe_cols) + list(variables) + self.carry_cols
        )
        if self.cluster_col:
            all_model_cols.append(self.cluster_col)
        null_filter = " AND ".join(
            f"{self.qident(col)} IS NOT NULL" for col in all_model_cols
        )
        combined_where = (
            f"{where_clause} AND {null_filter}" if where_clause else f"WHERE {null_filter}"
        )

        logger.debug(
            "Building initial demeaned table from %s with variables=%s and where_clause=%r",
            self.table_name,
            ", ".join(variables),
            where_clause,
        )

        try:
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {singleton_work_sql} AS
                SELECT {', '.join(select_parts)}
                FROM {source_table_sql}
                {combined_where}
                """
            )

            rows_before_pruning = self.conn.execute(
                f"SELECT COUNT(*) FROM {singleton_work_sql}"
            ).fetchone()[0]
            logger.debug(
                "Rows before singleton pruning after null filtering: %d",
                rows_before_pruning,
            )

            if self.remove_singletons and self.fe_cols:
                logger.debug(
                    "Applying singleton pruning with strategy=%s across %d FE dimension(s)",
                    self.singleton_pruning,
                    len(self.fe_cols),
                )
                rows_before_pass = rows_before_pruning
                pass_num = 0

                while True:
                    pass_num += 1
                    valid_group_joins = []
                    for idx, fe_col in enumerate(self.fe_cols):
                        fe_sql = self.qident(fe_col)
                        valid_group_joins.append(
                            f"""
                            JOIN (
                                SELECT {fe_sql}
                                FROM {singleton_work_sql}
                                GROUP BY {fe_sql}
                                HAVING COUNT(*) > 1
                            ) _valid_fe_{idx}
                            ON w.{fe_sql} = _valid_fe_{idx}.{fe_sql}
                            """
                        )

                    self.conn.execute(
                        f"""
                        CREATE OR REPLACE TABLE {singleton_next_sql} AS
                        SELECT w.*
                        FROM {singleton_work_sql} w
                        {' '.join(valid_group_joins)}
                        """
                    )

                    rows_after_pass = self.conn.execute(
                        f"SELECT COUNT(*) FROM {singleton_next_sql}"
                    ).fetchone()[0]
                    rows_removed = rows_before_pass - rows_after_pass
                    self.n_rows_dropped_singletons += rows_removed

                    logger.debug(
                        "Singleton pruning pass %d: removed=%d, remaining=%d",
                        pass_num,
                        rows_removed,
                        rows_after_pass,
                    )

                    if self.singleton_pruning == "one_pass":
                        if rows_removed > 0:
                            self.conn.execute(f"DROP TABLE {singleton_work_sql}")
                            self.conn.execute(
                                f"ALTER TABLE {singleton_next_sql} RENAME TO "
                                f"{self.qident('_singleton_work')}"
                            )
                        else:
                            self.conn.execute(
                                f"DROP TABLE IF EXISTS {singleton_next_sql}"
                            )
                        logger.debug(
                            "Singleton pruning strategy=one_pass: removed=%d, "
                            "remaining=%d; no cascading passes were performed",
                            self.n_rows_dropped_singletons,
                            rows_after_pass if rows_removed > 0 else rows_before_pass,
                        )
                        break

                    if rows_removed == 0:
                        self.conn.execute(f"DROP TABLE IF EXISTS {singleton_next_sql}")
                        break

                    self.conn.execute(f"DROP TABLE {singleton_work_sql}")
                    self.conn.execute(
                        f"ALTER TABLE {singleton_next_sql} RENAME TO "
                        f"{self.qident('_singleton_work')}"
                    )
                    rows_before_pass = rows_after_pass

                logger.debug(
                    "Total singleton rows removed with strategy=%s: %d",
                    self.singleton_pruning,
                    self.n_rows_dropped_singletons,
                )
            else:
                logger.debug(
                    "Skipping singleton pruning; using null-filtered sample directly"
                )

            # The singleton-pruned work table already has the final schema.
            # Rename it into place to avoid a full-table copy.
            self.conn.execute(f"DROP TABLE IF EXISTS {result_table_sql}")
            self.conn.execute(
                f"ALTER TABLE {singleton_work_sql} RENAME TO {result_table_sql}"
            )
        finally:
            self._drop_tables_if_exist(["_singleton_work", "_singleton_next"])

        self._n_obs = self.conn.execute(
            f"SELECT COUNT(*) FROM {result_table_sql}"
        ).fetchone()[0]
        logger.debug(
            "Initial MAP working table ready: FE dims=%d, variables=%d, n_obs=%d",
            len(self.fe_cols),
            len(variables),
            self._n_obs,
        )

    def _compute_pre_demean_stats(self, variables: List[str]) -> None:
        """Compute pre-demeaning sum of squares and SDs on the pruned sample."""
        if not variables:
            return
        if not self._n_obs:
            for var in variables:
                self.pre_demean_ss[var] = 0.0
                self.pre_demean_sd[var] = 1.0
                self._resid_pre_demean_sd[self._resid_name_map[var]] = 1.0
            return
        ss_exprs = ", ".join(
            f"COUNT(*) * VAR_POP({self.qident(self._resid_name_map[var])})"
            for var in variables
        )
        row = self.conn.execute(
            f"SELECT {ss_exprs} FROM {self.qident(self._RESULT_TABLE)}"
        ).fetchone()
        for var, val in zip(variables, row):
            ss = float(val) if val is not None and math.isfinite(float(val)) and float(val) >= 0.0 else 0.0
            sd = math.sqrt(ss / self._n_obs) if ss > 0.0 else 1.0
            if not math.isfinite(sd) or sd <= 0.0:
                sd = 1.0
            self.pre_demean_ss[var] = ss
            self.pre_demean_sd[var] = sd
            self._resid_pre_demean_sd[self._resid_name_map[var]] = sd

    def _get_pre_demean_sd_array(self, resid_cols: List[str]) -> np.ndarray:
        """Return pre-probe SDs aligned to *resid_cols*, falling back to SQL if unpopulated."""
        if all(r in self._resid_pre_demean_sd for r in resid_cols):
            return np.array([self._resid_pre_demean_sd[r] for r in resid_cols], dtype=np.float64)
        sd = np.array(self.conn.execute(
            "SELECT " + ", ".join(f"STDDEV_POP({self.qident(r)})" for r in resid_cols)
            + f" FROM {self.qident(self._RESULT_TABLE)}"
        ).fetchone(), dtype=np.float64)
        sd[~(np.isfinite(sd) & (sd > 0))] = 1.0
        return sd

    def _configure_map_fe_order(self) -> None:
        """Compute FE distinct counts and choose the MAP sweep order."""
        if not self.fe_cols:
            self._map_fe_code_order = []
            return

        result_table_sql = self.qident(self._RESULT_TABLE)
        count_aliases = [f"_n_groups_{idx}" for idx, _ in enumerate(self.fe_cols)]
        count_query = ", ".join(
            f"COUNT(DISTINCT {self.qident(fe_col)}) AS {self.qident(alias)}"
            for fe_col, alias in zip(self.fe_cols, count_aliases)
        )
        counts_row = self.conn.execute(
            f"SELECT {count_query} FROM {result_table_sql}"
        ).fetchone()
        fe_counts = {
            spec["fe_col"]: int(counts_row[idx] or 0)
            for idx, spec in enumerate(self._fe_code_map)
        }
        self._fe_level_counts = fe_counts

        original_order = [spec["fe_col"] for spec in self._fe_code_map]
        if self.fe_order == "input":
            ordered_specs = list(self._fe_code_map)
        elif self.fe_order == "ascending_groups":
            ordered_specs = sorted(
                self._fe_code_map,
                key=lambda spec: (fe_counts[spec["fe_col"]], original_order.index(spec["fe_col"])),
            )
        else:
            ordered_specs = sorted(
                self._fe_code_map,
                key=lambda spec: (-fe_counts[spec["fe_col"]], original_order.index(spec["fe_col"])),
            )

        # An FE whose levels are unions of another FE's levels (e.g. year inside
        # country-year) is spanned by the finer FE: sweeping it is redundant and costs
        # a full table rewrite per sweep. fe_cols is untouched, so the df correction is.
        dropped = set()
        for child in original_order:
            for parent in original_order:
                if parent == child or parent in dropped or child in dropped:
                    continue
                if fe_counts[parent] > fe_counts[child]:
                    continue
                child_sql, parent_sql = self.qident(child), self.qident(parent)
                multi = self.conn.execute(
                    f"SELECT 1 FROM {result_table_sql} GROUP BY {child_sql} "
                    f"HAVING COUNT(DISTINCT {parent_sql}) > 1 LIMIT 1"
                ).fetchone()
                if multi is None:
                    dropped.add(parent)
        if dropped:
            logger.debug("Dropping nested FE(s) from MAP sweeps: %s", sorted(dropped))
            ordered_specs = [s for s in ordered_specs if s["fe_col"] not in dropped]
        self._nested_fe_parents = set(dropped)

        self._map_fe_code_order = ordered_specs
        logger.debug(
            "MAP FE ordering: original=%s, distinct_counts=%s, mode=%s, chosen=%s",
            original_order,
            fe_counts,
            self.fe_order,
            [spec["fe_col"] for spec in self._map_fe_code_order],
        )

    def _filter_map_resid_cols(self, resid_cols: List[str]) -> List[str]:
        """Drop constant residual columns from MAP and zero them when needed."""
        if not self.drop_constant_variables or not resid_cols:
            return resid_cols

        result_table_sql = self.qident(self._RESULT_TABLE)
        agg_parts = []
        for idx, resid_col in enumerate(resid_cols):
            agg_parts.append(
                f"MIN({self.qident(resid_col)}) AS {self.qident(f'_min_{idx}')}"
            )
            agg_parts.append(
                f"MAX({self.qident(resid_col)}) AS {self.qident(f'_max_{idx}')}"
            )
        stats = self.conn.execute(
            f"SELECT {', '.join(agg_parts)} FROM {result_table_sql}"
        ).fetchone()

        constant_cols = []
        active_cols = []
        for idx, resid_col in enumerate(resid_cols):
            col_min = stats[2 * idx]
            col_max = stats[2 * idx + 1]
            if col_min is None or col_min == col_max:
                constant_cols.append(resid_col)
            else:
                active_cols.append(resid_col)

        if not constant_cols:
            return resid_cols

        constant_vars = [
            variable
            for variable, resid_col in self._resid_name_map.items()
            if resid_col in constant_cols
        ]
        logger.debug(
            "Dropping constant residual columns from MAP: vars=%s, cols=%s",
            constant_vars,
            constant_cols,
        )

        if self.fe_cols and self.n_obs > 0:
            update_expr = ", ".join(
                f"{self.qident(resid_col)} = 0.0" for resid_col in constant_cols
            )
            self.conn.execute(
                f"UPDATE {result_table_sql} SET {update_expr}"
            )
            logger.debug(
                "Set constant residual columns to zero before MAP because FE dimensions are present"
            )

        return active_cols

    def _is_complete_cartesian_panel(self) -> bool:
        """Return whether every FE combination appears exactly once."""
        if len(self.fe_cols) < 2 or self.n_obs == 0 or not self._fe_level_counts:
            return False

        expected_cells = 1
        for fe_col in self.fe_cols:
            expected_cells *= self._fe_level_counts.get(fe_col, 0)
        if expected_cells != self.n_obs:
            return False

        result_table_sql = self.qident(self._RESULT_TABLE)
        fe_select = ", ".join(self.qident(fe_col) for fe_col in self.fe_cols)
        combo_count = self.conn.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT {fe_select}
                FROM {result_table_sql}
                GROUP BY {fe_select}
            ) _fe_combos
            """
        ).fetchone()[0]
        is_complete = combo_count == self.n_obs
        logger.debug(
            "Balanced Cartesian FE check: expected_cells=%d, observed_combos=%d, "
            "n_obs=%d, complete=%s",
            expected_cells,
            combo_count,
            self.n_obs,
            is_complete,
        )
        return is_complete

    def _replace_result_with_select(self, select_parts: List[str], joins: str = "") -> None:
        """Replace ``_duckreg_demeaned_data`` with a final projection (``joins`` follow ``src``)."""
        result_table_sql = self.qident(self._RESULT_TABLE)
        final_table = self._tmp("_result_final")
        final_table_sql = self.qident(final_table)
        try:
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {final_table_sql} AS
                SELECT {', '.join(select_parts)}
                FROM {result_table_sql} src {joins}
                """
            )
            self.conn.execute(f"DROP TABLE {result_table_sql}")
            self.conn.execute(
                f"ALTER TABLE {final_table_sql} RENAME TO {self.qident(self._RESULT_TABLE)}"
            )
        finally:
            self.conn.execute(f"DROP TABLE IF EXISTS {final_table_sql}")

    def _build_passthrough_projection(
        self,
        source_alias: str,
        extra_cols: Optional[List[str]] = None,
    ) -> List[str]:
        """Build the non-residual projection for result-replacement helpers."""
        return [
            f"{source_alias}.{self.qident(col)}"
            for col in self._non_resid_columns(extra_cols)
        ]

    def _run_direct_two_way(self, resid_cols: List[str], rtol: Optional[float] = None) -> None:
        """Exact two-FE absorption: level-sized solve plus one CTAS, no sweeps."""
        rtol = self.tolerance if rtol is None else rtol
        a_col, b_col = sorted(
            (spec["fe_col"] for spec in self._map_fe_code_order),
            key=lambda c: -self._fe_level_counts[c],
        )
        q, res = self.qident, self.qident(self._RESULT_TABLE)
        spec_by_col = {s["fe_col"]: s for s in self._fe_code_map}
        gamma_tbl = self._tmp("_dw_gamma")
        gamma_df_name = self._tmp("_dw_gamma_df")
        tmp = [gamma_tbl]
        use_dicts = (
            self._fe_dicts_ready
            and a_col in spec_by_col
            and b_col in spec_by_col
        )
        if use_dicts:
            da_tbl, da_code = spec_by_col[a_col]["dict_table"], spec_by_col[a_col]["code_col"]
            db_tbl, db_code = spec_by_col[b_col]["dict_table"], spec_by_col[b_col]["code_col"]
        else:
            da_tbl, da_code = self._tmp("_dw_a"), "code"
            db_tbl, db_code = self._tmp("_dw_b"), "code"
            tmp.extend([da_tbl, db_tbl])
        self._drop_tables_if_exist(tmp)
        try:
            if not use_dicts:
                for name, col in ((da_tbl, a_col), (db_tbl, b_col)):
                    self.conn.execute(
                        f"CREATE TABLE {q(name)} AS SELECT {q(col)}, "
                        f"CAST(ROW_NUMBER() OVER (ORDER BY {q(col)}) - 1 AS INTEGER) AS code "
                        f"FROM (SELECT DISTINCT {q(col)} FROM {res}) t"
                    )
            joins = (
                f"JOIN {q(da_tbl)} da ON src.{q(a_col)} = da.{q(a_col)} "
                f"JOIN {q(db_tbl)} db ON src.{q(b_col)} = db.{q(b_col)}"
            )
            da_ref, db_ref = f"da.{q(da_code)}", f"db.{q(db_code)}"
            cells = self.conn.execute(
                f"SELECT CAST({da_ref} AS INTEGER) AS ca, CAST({db_ref} AS INTEGER) AS cb, "
                f"COUNT(*) AS c FROM {res} src {joins} GROUP BY 1, 2"
            ).fetchnumpy()
            ca = np.asarray(cells["ca"], dtype=np.int64)
            cb = np.asarray(cells["cb"], dtype=np.int64)
            c = np.asarray(cells["c"])
            n_a = np.bincount(ca, weights=c).astype(np.float64)
            n_b = np.bincount(cb, weights=c).astype(np.float64)
            R = len(n_b)

            # Center around global mean to prevent catastrophic cancellation when mean(y) >> sd(y).
            means_0 = self.conn.execute(
                "SELECT " + ", ".join(f"AVG({q(r)})" for r in resid_cols) + f" FROM {res}"
            ).fetchone()
            centered = [
                f"(src.{q(r)} - ({float(means_0[i] or 0.0):.17e}))"
                for i, r in enumerate(resid_cols)
            ]

            # B_b = sum over b of (x - mean_a(x)): a-demeaned in a window, no S_t - N'(S_i/n_i).
            inner = ", ".join(
                f"{centered[i]} - AVG({centered[i]}) OVER (PARTITION BY {da_ref}) AS {q(f'_v{i}')}"
                for i in range(len(resid_cols))
            )
            outer = ", ".join(f"SUM({q(f'_v{i}')})" for i in range(len(resid_cols)))
            rows = self.conn.execute(
                f"SELECT cb, {outer} FROM (SELECT CAST({db_ref} AS INTEGER) AS cb, {inner} "
                f"FROM {res} src {joins}) GROUP BY cb ORDER BY cb"
            ).fetchall()
            B = np.array([r[1:] for r in rows], dtype=np.float64).reshape(R, len(resid_cols))
            N = sp.csr_matrix((c.astype(np.float64), (ca, cb)), shape=(len(n_a), R))
            A = np.diag(n_b) - (N.T @ sp.diags(1.0 / n_a) @ N).toarray()
            gamma = solve_reduced(A, n_b, B)

            gamma_df = pd.DataFrame(gamma, columns=[f"_g{i}" for i in range(len(resid_cols))])
            gamma_df["code"] = np.arange(R, dtype=np.int32)
            self.conn.register(gamma_df_name, gamma_df)
            try:
                self.conn.execute(f"CREATE TABLE {q(gamma_tbl)} AS SELECT * FROM {q(gamma_df_name)}")
            finally:
                self.conn.unregister(gamma_df_name)
            sd = self._get_pre_demean_sd_array(resid_cols)

            gidx = {r: i for i, r in enumerate(resid_cols)}
            select_parts = self._build_passthrough_projection("src")
            for r in self._resid_name_map.values():
                if r in gidx:
                    idx = gidx[r]
                    e = f"({centered[idx]} - g.{q(f'_g{idx}')})"
                    select_parts.append(f"{e} - AVG({e}) OVER (PARTITION BY {da_ref}) AS {q(r)}")
                else:
                    select_parts.append(f"src.{q(r)}")
            self._replace_result_with_select(
                select_parts, joins + f" JOIN {q(gamma_tbl)} g ON CAST({db_ref} AS INTEGER) = g.code"
            )

            # post-solve guard: remaining b-group means relative to each input column's SD
            means = self.conn.execute(
                "SELECT " + ", ".join(f"AVG({q(r)})" for r in resid_cols)
                + f" FROM {self.qident(self._RESULT_TABLE)} GROUP BY {q(b_col)}"
            ).fetchnumpy()
            err = max(
                float(np.nanmax(np.abs(np.asarray(v, dtype=np.float64)))) / sd[i]
                for i, v in enumerate(means.values())
            )
            if not (err <= rtol):
                raise RuntimeError(
                    f"direct two-way solve left relative group means {err:.2e} > {rtol:.1e}"
                )
        finally:
            self._drop_tables_if_exist(tmp)
        self.n_iterations = 1
        self.converged = True
        self.demean_method = "direct"
        logger.debug("Applied exact direct two-way solve (R=%d)", R)

    def _run_sql_pcg(self, resid_cols: List[str]) -> None:
        """Absorb any number of FEs: eliminate the largest, Jacobi-PCG on the rest.

        Level-sized vectors live in numpy; each matvec is two scans of a codes-only cell
        table (clustered by the eliminated FE) in DuckDB, all k columns at once.
        """
        q, res, k = self.qident, self.qident(self._RESULT_TABLE), len(resid_cols)
        cols = sorted((s["fe_col"] for s in self._map_fe_code_order), key=lambda c: -self._fe_level_counts[c])
        a_col, rest = cols[0], cols[1:]
        L = [self._fe_level_counts[c] for c in rest]
        off = np.concatenate([[0], np.cumsum(L)]).astype(int)
        R, m = int(off[-1]), len(rest)
        spec_by_col = {s["fe_col"]: s for s in self._fe_code_map}
        all_cols = [a_col] + rest
        use_dicts = self._fe_dicts_ready and all(c in spec_by_col for c in all_cols)
        pcg_cells = self._tmp("_pcg_cells")
        pcg_g = self._tmp("_pcg_g")
        pcg_s = self._tmp("_pcg_s")
        pcg_g_df = self._tmp("_pcg_g_df")
        pcg_cells_sql, pcg_g_sql, pcg_s_sql = q(pcg_cells), q(pcg_g), q(pcg_s)
        tmp = [pcg_cells, pcg_g, pcg_s]
        if use_dicts:
            dict_refs = [(spec_by_col[col]["dict_table"], spec_by_col[col]["code_col"]) for col in all_cols]
        else:
            dict_refs = [(self._tmp(f"_pcg_d{i}"), "code") for i in range(m + 1)]
            tmp.extend(t for t, _ in dict_refs)
        self._drop_tables_if_exist(tmp)
        try:
            if not use_dicts:
                for i, col in enumerate(all_cols):
                    self.conn.execute(
                        f"CREATE TABLE {dict_refs[i][0]} AS SELECT {q(col)}, "
                        f"CAST(ROW_NUMBER() OVER (ORDER BY {q(col)}) - 1 AS INTEGER) AS code "
                        f"FROM (SELECT DISTINCT {q(col)} FROM {res}) t"
                    )
            # level l_f = global index of an FE level (code + offset); ca = code of the eliminated FE
            joins = " ".join(
                f"JOIN {q(tbl)} d{i} ON src.{q(col)} = d{i}.{q(col)}"
                for i, (col, (tbl, _)) in enumerate(zip(all_cols, dict_refs))
            )
            d0_ref = f"CAST(d0.{q(dict_refs[0][1])} AS INTEGER)"
            lvl_exprs = [
                f"CAST(d{i + 1}.{q(dict_refs[i + 1][1])} AS INTEGER) + {off[i]}"
                for i in range(m)
            ]
            lvl = ", ".join(f"{expr} AS l{i}" for i, expr in enumerate(lvl_exprs))
            self.conn.execute(
                f"CREATE TABLE {pcg_cells_sql} AS SELECT {d0_ref} AS ca, {lvl}, COUNT(*)::DOUBLE AS c "
                f"FROM {res} src {joins} GROUP BY ALL ORDER BY ca"
            )
            n_l, diag = np.zeros(R), np.zeros(R)
            for i in range(m):
                got = self.conn.execute(
                    f"WITH na AS (SELECT ca, SUM(c) AS n FROM {pcg_cells_sql} GROUP BY ca) "
                    f"SELECT l{i} AS l, SUM(nla) AS n, SUM(nla * nla / n) AS d FROM ("
                    f"SELECT ca, l{i}, SUM(c) AS nla FROM {pcg_cells_sql} GROUP BY ca, l{i}) t "
                    "JOIN na USING (ca) GROUP BY l" + str(i)
                ).fetchnumpy()
                n_l[got["l"]], diag[got["l"]] = got["n"], got["d"]
            diag = n_l - diag  # Jacobi diagonal A_ll = n_l - sum_a N_la^2 / n_a

            means_0 = self.conn.execute(
                "SELECT " + ", ".join(f"AVG({q(r)})" for r in resid_cols) + f" FROM {res}"
            ).fetchone()
            centered = [
                f"(src.{q(r)} - ({float(means_0[j] or 0.0):.17e}))"
                for j, r in enumerate(resid_cols)
            ]

            # right-hand side: sum over level l of the a-demeaned values, without cancellation
            inner = ", ".join(
                f"{centered[j]} - AVG({centered[j]}) OVER (PARTITION BY {d0_ref}) AS v{j}"
                for j in range(len(resid_cols))
            )
            lv = ", ".join(f"{expr} AS l{i}" for i, expr in enumerate(lvl_exprs))
            outer = ", ".join(f"SUM(v{j}) AS s{j}" for j in range(k))
            if m == 1:
                rows = self.conn.execute(
                    f"SELECT l0 AS l, {outer} FROM "
                    f"(SELECT {lvl_exprs[0]} AS l0, {inner} FROM {res} src {joins}) t "
                    "GROUP BY l0"
                ).fetchdf()
            else:
                rows = self.conn.execute(
                    f"WITH t AS MATERIALIZED (SELECT {lv}, {inner} FROM {res} src {joins}) "
                    + " UNION ALL ".join(f"SELECT l{i} AS l, {outer} FROM t GROUP BY l{i}" for i in range(m))
                ).fetchdf()
            b = np.zeros((R, k))
            b[rows["l"].to_numpy(dtype=int)] = rows[[f"s{j}" for j in range(k)]].to_numpy(dtype=np.float64)

            free = diag > 1e-10 * n_l
            inv_m = np.where(free, 1.0 / np.where(free, diag, 1.0), 0.0)[:, None]
            sd = self._get_pre_demean_sd_array(resid_cols)

            tsum = lambda j: " + ".join(f"g{i}.g{j}" for i in range(m))
            gjoin = " ".join(f"JOIN {pcg_g_sql} g{i} ON c.l{i} = g{i}.lvl" for i in range(m))

            def store(g):
                gdf = pd.DataFrame(g, columns=[f"g{j}" for j in range(k)])
                gdf.insert(0, "lvl", np.arange(R))
                self.conn.register(pcg_g_df, gdf)
                try:
                    self.conn.execute(f"CREATE OR REPLACE TABLE {pcg_g_sql} AS SELECT * FROM {q(pcg_g_df)}")
                finally:
                    self.conn.unregister(pcg_g_df)

            def matvec(g):
                store(g)
                self.conn.execute(
                    f"CREATE OR REPLACE TABLE {pcg_s_sql} AS SELECT c.ca, "
                    + ", ".join(f"SUM(c.c * ({tsum(j)})) / SUM(c.c) AS s{j}" for j in range(k))
                    + f" FROM {pcg_cells_sql} c {gjoin} GROUP BY c.ca"
                )
                out = np.zeros((R, k))
                sum_exprs = ", ".join(f"SUM(c.c * (({tsum(j)}) - s.s{j}))" for j in range(k))
                if m == 1:
                    got = self.conn.execute(
                        f"SELECT c.l0 AS l, {sum_exprs} "
                        f"FROM {pcg_cells_sql} c {gjoin} JOIN {pcg_s_sql} s USING (ca) GROUP BY c.l0"
                    ).fetchdf()
                else:
                    l_cols = ", ".join(f"c.l{i}" for i in range(m))
                    grouping_sets = ", ".join(f"(c.l{i})" for i in range(m))
                    got = self.conn.execute(
                        f"SELECT COALESCE({l_cols}) AS l, {sum_exprs} "
                        f"FROM {pcg_cells_sql} c {gjoin} JOIN {pcg_s_sql} s USING (ca) "
                        f"GROUP BY GROUPING SETS ({grouping_sets})"
                    ).fetchdf()
                out[got["l"].to_numpy(dtype=int)] = got.iloc[:, 1:].to_numpy(dtype=np.float64)
                return out

            pcg_max = max(200, 2 * R) if self.max_iterations == 1000 else self.max_iterations
            g = pcg(matvec, b, free, inv_m, n_l, 0.1 * self.tolerance * sd, pcg_max)
            store(g)

            select_parts = self._build_passthrough_projection("src")
            gidx = {r: j for j, r in enumerate(resid_cols)}
            gj_joins = " ".join(
                f"JOIN {pcg_g_sql} g{i} ON {lvl_exprs[i]} = g{i}.lvl" for i in range(m)
            )
            for r in self._resid_name_map.values():
                if r in gidx:
                    idx = gidx[r]
                    e = f"({centered[idx]} - " + "(" + " + ".join(f"g{i}.g{idx}" for i in range(m)) + "))"
                    select_parts.append(f"{e} - AVG({e}) OVER (PARTITION BY {d0_ref}) AS {q(r)}")
                else:
                    select_parts.append(f"src.{q(r)}")
            self._replace_result_with_select(select_parts, joins + " " + gj_joins)

            # post-solve guard: remaining group means of every swept FE, relative to input SD
            err = 0.0
            for col in rest:
                means = self.conn.execute(
                    "SELECT " + ", ".join(f"AVG({q(r)})" for r in resid_cols)
                    + f" FROM {self.qident(self._RESULT_TABLE)} GROUP BY {q(col)}"
                ).fetchdf()
                err = max(err, *(float(np.nanmax(np.abs(means.iloc[:, i].to_numpy(dtype=np.float64)))) / sd[i]
                                 for i in range(k)))
            if not (err <= self.tolerance):
                raise RuntimeError(f"SQL PCG left relative group means {err:.2e} > {self.tolerance:.1e}")
        finally:
            self._drop_tables_if_exist(tmp)
        self.n_iterations = 1
        self.converged = True
        self.demean_method = "pcg-sql"
        logger.debug("Applied SQL PCG (R=%d, %d eliminated-FE levels)", R, self._fe_level_counts[a_col])

    def _memory_limit_bytes(self) -> Optional[int]:
        """Effective DuckDB memory_limit in bytes, or None if unreadable."""
        try:
            raw = self.conn.execute("SELECT current_setting('memory_limit')").fetchone()[0]
            units = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
                     "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}
            parts = str(raw).upper().replace(" ", "").rstrip("B")
            import re
            match = re.fullmatch(r"([0-9.]+)([KMGT]?I?)", parts)
            if match:
                suffix = (match.group(2) + "B") if match.group(2) else "B"
                return int(float(match.group(1)) * units[suffix])
        except Exception:
            pass
        return None

    def _run_oneway_exact(self, resid_cols: List[str]) -> None:
        """Demean exactly in one pass for a single remaining FE dimension."""
        fe_col = self._map_fe_code_order[0]["fe_col"] if self._map_fe_code_order else self.fe_cols[0]
        fe_sql = self.qident(fe_col)
        active_resid_cols = set(resid_cols)
        select_parts = self._build_passthrough_projection("src")
        for resid_col in self._resid_name_map.values():
            resid_sql = self.qident(resid_col)
            if resid_col in active_resid_cols:
                select_parts.append(
                    f"src.{resid_sql} - AVG(src.{resid_sql}) OVER "
                    f"(PARTITION BY src.{fe_sql}) AS {resid_sql}"
                )
            else:
                select_parts.append(f"src.{resid_sql}")

        self._replace_result_with_select(select_parts)
        self.n_iterations = 1
        self.converged = True
        logger.debug("Applied exact one-way FE shortcut")

    def _run_balanced_cartesian_exact(self, resid_cols: List[str]) -> None:
        """Demean exactly for complete one-observation-per-cell FE grids."""
        active_resid_cols = set(resid_cols)
        n_fe = len(self.fe_cols)
        partition_clauses = [
            f"PARTITION BY src.{self.qident(fe_col)}" for fe_col in self.fe_cols
        ]

        select_parts = self._build_passthrough_projection("src")
        for resid_col in self._resid_name_map.values():
            resid_sql = self.qident(resid_col)
            if resid_col in active_resid_cols:
                fe_mean_terms = " + ".join(
                    f"AVG(src.{resid_sql}) OVER ({partition_clause})"
                    for partition_clause in partition_clauses
                )
                select_parts.append(
                    f"src.{resid_sql} - ({fe_mean_terms}) + "
                    f"{n_fe - 1} * AVG(src.{resid_sql}) OVER () AS {resid_sql}"
                )
            else:
                select_parts.append(f"src.{resid_sql}")

        self._replace_result_with_select(select_parts)
        self.n_iterations = 1
        self.converged = True
        logger.debug("Applied exact balanced Cartesian FE shortcut")

    def _build_convergence_sql(
        self,
        resid_cols: List[str],
        source_relation: str,
        scales: Optional[List[float]] = None,
    ) -> str:
        """Build SQL for the maximum remaining FE-group mean, relative to ``scales``."""
        scales = scales or [1.0] * len(resid_cols)
        avg_aliases = [f"_avg_{idx}" for idx, _ in enumerate(resid_cols)]
        averages = ", ".join(
            f"AVG({self.qident(resid_col)}) AS {self.qident(avg_aliases[idx])}"
            for idx, resid_col in enumerate(resid_cols)
        )
        grouping_sets = ", ".join(
            f"({self.qident(spec['code_col'])})" for spec in self._fe_code_map
        )
        return (
            "SELECT MAX(ABS(avg_val)) AS max_group_mean FROM ("
            "SELECT UNNEST(["
            + ", ".join(
                f"{self.qident(alias)} / {scales[idx]!r}"
                for idx, alias in enumerate(avg_aliases)
            )
            + "]) AS avg_val FROM (SELECT "
            + averages
            + f" FROM {source_relation} GROUP BY GROUPING SETS ({grouping_sets})) _agg"
            ") _means"
        )

    def _measure_max_group_mean(self, conv_sql_exact: str) -> float:
        """Execute the exact convergence query and return ``inf`` on NULL."""
        result = self.conn.execute(conv_sql_exact).fetchone()
        if result is None or result[0] is None:
            return float("inf")
        return float(result[0])

    def _finalize_result_from_source(self, source_table: str) -> None:
        """Rebuild ``_duckreg_demeaned_data`` without the internal row-id column."""
        result_table_sql = self.qident(self._RESULT_TABLE)
        source_table_sql = self.qident(source_table)
        final_table = self._tmp("_result_final")
        final_table_sql = self.qident(final_table)

        select_parts = [self.qident(col) for col in self._non_resid_columns()]
        select_parts.extend(
            self.qident(resid_col) for resid_col in self._resid_name_map.values()
        )

        try:
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {final_table_sql} AS
                SELECT {', '.join(select_parts)}
                FROM {source_table_sql}
                """
            )
            if source_table == self._RESULT_TABLE:
                self.conn.execute(f"DROP TABLE {result_table_sql}")
                self.conn.execute(
                    f"ALTER TABLE {final_table_sql} RENAME TO {self.qident(self._RESULT_TABLE)}"
                )
            else:
                self.conn.execute(
                    f"""
                    CREATE OR REPLACE TABLE {result_table_sql} AS
                    SELECT *
                    FROM {final_table_sql}
                    """
                )
        finally:
            self.conn.execute(f"DROP TABLE IF EXISTS {final_table_sql}")
        logger.debug(
            "Finalized %s from %s without exposing %s",
            self._RESULT_TABLE,
            source_table,
            self._ROW_ID_COL,
        )

    def _run_probe(self, resid_cols: List[str], max_sweeps: int) -> int:
        """Run up to *max_sweeps* MAP sweeps; return sweeps run and set ``self.converged``."""
        result_table_sql = self.qident(self._RESULT_TABLE)
        row_id_sql = self.qident(self._ROW_ID_COL)
        fe_store_name = self._tmp("_fe_store")
        resid_store_name = self._tmp("_resid_store")
        resid_new_name = self._tmp("_resid_new")
        fe_store_sql = self.qident(fe_store_name)
        resid_store_sql = self.qident(resid_store_name)
        resid_new_sql = self.qident(resid_new_name)

        self._drop_tables_if_exist(self._known_tables())
        self.converged = False
        sweeps_done = 0

        try:
            fe_select_parts = [row_id_sql]
            fe_select_parts.extend(
                self.qident(col) for col in self._non_resid_columns()
            )
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {fe_store_sql} AS
                SELECT {', '.join(fe_select_parts)}
                FROM {result_table_sql}
                """
            )

            for spec in self._fe_code_map:
                fe_sql = self.qident(spec["fe_col"])
                dict_table_sql = self.qident(spec["dict_table"])
                code_sql = self.qident(spec["code_col"])
                self.conn.execute(
                    f"""
                    CREATE OR REPLACE TABLE {dict_table_sql} AS
                    SELECT {fe_sql},
                           CAST(ROW_NUMBER() OVER (ORDER BY {fe_sql}) - 1 AS UINTEGER)
                               AS {code_sql}
                    FROM (SELECT DISTINCT {fe_sql} FROM {fe_store_sql}) t
                    """
                )
            self._fe_dicts_ready = True

            code_select = ", ".join(
                f"d{idx}.{self.qident(spec['code_col'])}"
                for idx, spec in enumerate(self._fe_code_map)
            )
            resid_select = ", ".join(
                f"src.{self.qident(resid_col)}" for resid_col in resid_cols
            )
            code_joins = " ".join(
                f"JOIN {self.qident(spec['dict_table'])} d{idx} "
                f"ON src.{self.qident(spec['fe_col'])} = d{idx}.{self.qident(spec['fe_col'])}"
                for idx, spec in enumerate(self._fe_code_map)
            )
            self.conn.execute(
                f"""
                CREATE OR REPLACE TABLE {resid_store_sql} AS
                SELECT src.{row_id_sql}, {code_select}, {resid_select}
                FROM {result_table_sql} src
                {code_joins}
                """
            )

            avg_exprs = ", ".join(
                f"AVG({self.qident(resid_col)}) AS {self.qident(f'_avg_{idx}')}"
                for idx, resid_col in enumerate(resid_cols)
            )
            carry_code_select = ", ".join(
                f"r.{self.qident(spec['code_col'])}" for spec in self._fe_code_map
            )
            conv_sql_exact = self._build_convergence_sql(resid_cols, resid_store_sql)
            min_check = min(5, max_sweeps)
            err_2 = None

            for iteration in range(max_sweeps):
                for spec in self._map_fe_code_order:
                    code_sql = self.qident(spec["code_col"])
                    sub_exprs = ", ".join(
                        f"r.{self.qident(resid_col)} - m.{self.qident(f'_avg_{idx}')}"
                        f" AS {self.qident(resid_col)}"
                        for idx, resid_col in enumerate(resid_cols)
                    )
                    self.conn.execute(
                        f"""
                        CREATE OR REPLACE TABLE {resid_new_sql} AS
                        SELECT r.{row_id_sql}, {carry_code_select}, {sub_exprs}
                        FROM {resid_store_sql} r
                        JOIN (
                            SELECT {code_sql}, {avg_exprs}
                            FROM {resid_store_sql}
                            GROUP BY {code_sql}
                        ) m USING ({code_sql})
                        """
                    )
                    self.conn.execute(f"DROP TABLE {resid_store_sql}")
                    self.conn.execute(
                        f"ALTER TABLE {resid_new_sql} RENAME TO "
                        f"{resid_store_sql}"
                    )

                sweeps_done = iteration + 1
                if iteration == 0:
                    sds = self.conn.execute(
                        "SELECT "
                        + ", ".join(f"STDDEV_POP({self.qident(c)})" for c in resid_cols)
                        + f" FROM {resid_store_sql}"
                    ).fetchone()
                    scales = [float(v) if v and math.isfinite(v) and v > 0 else 1.0 for v in sds]
                    conv_sql_exact = self._build_convergence_sql(
                        resid_cols, resid_store_sql, scales
                    )

                if max_sweeps >= 4 and sweeps_done == 2:
                    err_2 = self._measure_max_group_mean(conv_sql_exact)
                    logger.debug(
                        "Probe iteration %d: exact max_group_mean=%.2e",
                        sweeps_done,
                        err_2,
                    )
                    if err_2 < self.tolerance:
                        self.n_iterations = sweeps_done
                        self.converged = True
                        self.demean_method = "probe"
                        break
                    continue

                if max_sweeps >= 4 and sweeps_done == 3:
                    err_3 = self._measure_max_group_mean(conv_sql_exact)
                    logger.debug(
                        "Probe iteration %d: exact max_group_mean=%.2e",
                        sweeps_done,
                        err_3,
                    )
                    if err_3 < self.tolerance:
                        self.n_iterations = sweeps_done
                        self.converged = True
                        self.demean_method = "probe"
                        break
                    rate = err_3 / max(err_2, 1e-30)
                    if rate > 0.5 and (rate >= 1.0 or err_3 * (rate ** (max_sweeps - 3)) > self.tolerance):
                        logger.debug(
                            "Probe aborting early at sweep %d (rate=%.3f, err_2=%.2e, err_3=%.2e)",
                            sweeps_done,
                            rate,
                            err_2,
                            err_3,
                        )
                        break
                    continue

                if sweeps_done < min_check and sweeps_done < max_sweeps:
                    continue

                max_group_mean = self._measure_max_group_mean(conv_sql_exact)
                logger.debug(
                    "Probe iteration %d: exact max_group_mean=%.2e",
                    sweeps_done,
                    max_group_mean,
                )
                if max_group_mean < self.tolerance:
                    self.n_iterations = sweeps_done
                    self.converged = True
                    self.demean_method = "probe"
                    logger.debug(
                        "Probe converged after %d sweep(s) with exact max_group_mean=%.2e",
                        sweeps_done,
                        max_group_mean,
                    )
                    break
        finally:
            if self.converged and self._table_exists(fe_store_name) and self._table_exists(resid_store_name):
                output_exprs = ", ".join(
                    f"f.{self.qident(col)}" for col in self._non_resid_columns()
                )
                active_resid_cols = set(resid_cols)
                all_resid_cols = set(self._resid_name_map.values())
                if active_resid_cols == all_resid_cols:
                    resid_exprs = ", ".join(
                        f"r.{self.qident(resid_col)}"
                        for resid_col in self._resid_name_map.values()
                    )
                    self.conn.execute(
                        f"""
                        CREATE OR REPLACE TABLE {result_table_sql} AS
                        SELECT {output_exprs}, {resid_exprs}
                        FROM {fe_store_sql} f
                        JOIN {resid_store_sql} r
                          ON f.{row_id_sql} = r.{row_id_sql}
                        """
                    )
                else:
                    resid_exprs = ", ".join(
                        (
                            f"r.{self.qident(resid_col)}"
                            if resid_col in active_resid_cols
                            else f"src.{self.qident(resid_col)}"
                        )
                        for resid_col in self._resid_name_map.values()
                    )
                    self.conn.execute(
                        f"""
                        CREATE OR REPLACE TABLE {result_table_sql} AS
                        SELECT {output_exprs}, {resid_exprs}
                        FROM {fe_store_sql} f
                        JOIN {resid_store_sql} r
                          ON f.{row_id_sql} = r.{row_id_sql}
                        JOIN {result_table_sql} src
                          ON f.{row_id_sql} = src.{row_id_sql}
                        """
                    )
            drop_list = [fe_store_name, resid_store_name, resid_new_name]
            if self.converged:
                self._fe_dicts_ready = False
                drop_list.extend(spec["dict_table"] for spec in self._fe_code_map)
            self._drop_tables_if_exist(drop_list)
        return sweeps_done

    def _compute_fe_levels(self) -> None:
        """Count distinct levels across all FE dimensions in one query."""
        if not self.fe_cols:
            self._fe_total_levels = 0
            logger.debug("No FE dimensions provided; df_correction set to 0")
            return

        if self._fe_level_counts:
            self._fe_total_levels = sum(self._fe_level_counts.values())
        else:
            result_table_sql = self.qident(self._RESULT_TABLE)
            sum_expr = " + ".join(
                f"COUNT(DISTINCT {self.qident(fe_col)})" for fe_col in self.fe_cols
            )
            result = self.conn.execute(
                f"SELECT {sum_expr} AS total FROM {result_table_sql}"
            ).fetchone()
            self._fe_total_levels = result[0] or 0
        logger.debug(
            "FE levels: %d total across %d dim(s)",
            self._fe_total_levels,
            len(self.fe_cols),
        )

    def _validate_fe_nesting(self) -> None:
        """Validate declared nesting metadata on the filtered working sample."""
        if not self.fe_nesting:
            return

        result_table_sql = self.qident(self._RESULT_TABLE)
        for nesting in self.fe_nesting:
            child_sql = self.qident(nesting.child_sql_name)
            parent_sql = self.qident(nesting.parent_sql_name)
            row = self.conn.execute(
                f"""
                SELECT MAX(parent_count)
                FROM (
                    SELECT {child_sql}, COUNT(DISTINCT {parent_sql}) AS parent_count
                    FROM {result_table_sql}
                    GROUP BY {child_sql}
                ) _nest_check
                """
            ).fetchone()
            if row is not None and row[0] is not None and int(row[0]) > 1:
                raise ValueError(
                    f"{nesting.child_name} is not nested in {nesting.parent_name}. "
                    f"Some {nesting.child_name} values map to multiple {nesting.parent_name} values."
                )
