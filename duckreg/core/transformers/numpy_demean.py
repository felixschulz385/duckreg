"""Exact in-memory alternating-projection fixed-effect transformer."""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from .base import FETransformer
from .two_way_solve import MAX_DENSE_LEVELS, PROBE_SWEEPS, demean_pcg, demean_two_way

logger = logging.getLogger(__name__)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class NumpyDemeanTransformer(FETransformer):
    """Absorb fixed effects with compact codes and vectorized group reductions."""

    _RESULT_TABLE = "_numpy_demeaned_data"

    def __init__(
        self,
        *args,
        fe_nesting: Optional[List] = None,
        carry_cols: Optional[List[str]] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        singleton_pruning: str = "iterative",
        fe_order: str = "input",
        drop_constant_variables: bool = False,
        residual_type: str = "DOUBLE",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if singleton_pruning not in {"iterative", "one_pass"}:
            raise ValueError(
                f"singleton_pruning must be 'iterative' or 'one_pass'; got {singleton_pruning!r}"
            )
        if fe_order not in {"input", "ascending_groups", "descending_groups"}:
            raise ValueError(
                "fe_order must be 'input', 'ascending_groups', or 'descending_groups'; "
                f"got {fe_order!r}"
            )
        if residual_type not in {"DOUBLE", "FLOAT"}:
            raise ValueError(
                f"residual_type must be 'DOUBLE' or 'FLOAT'; got {residual_type!r}"
            )
        if residual_type == "FLOAT" and tolerance < 1e-7:
            raise ValueError(
                "residual_type='FLOAT' requires tolerance >= 1e-7; "
                f"got {tolerance:.2e}"
            )
        self.fe_nesting = list(fe_nesting or [])
        self.carry_cols = list(carry_cols or [])
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables
        self.residual_type = residual_type
        self.n_iterations = 0
        self.converged: Optional[bool] = None
        self.demean_method = "map"
        self._resid_name_map = {}
        self._fe_total_levels = 0
        self._frame = None

    def _non_resid_columns(self) -> List[str]:
        cols = list(self.fe_cols)
        if self.cluster_col:
            cols.append(self.cluster_col)
        cols.extend(self.carry_cols)
        return list(dict.fromkeys(cols))

    def _validate_fe_nesting(self, frame: pd.DataFrame) -> None:
        if not self.fe_nesting or len(frame) == 0:
            return
        for nesting in self.fe_nesting:
            parents_per_child = frame.groupby(
                nesting.child_sql_name, dropna=False
            )[nesting.parent_sql_name].nunique(dropna=False)
            if not parents_per_child.empty and int(parents_per_child.max()) > 1:
                raise ValueError(
                    f"{nesting.child_name} is not nested in {nesting.parent_name}. "
                    f"Some {nesting.child_name} values map to multiple {nesting.parent_name} values."
                )

    def fit_transform(self, variables: List[str], where_clause: str = "") -> str:
        self._resid_name_map = {v: f"_resid_{i}" for i, v in enumerate(variables)}
        selected = list(dict.fromkeys(self._non_resid_columns() + variables))
        projection = ", ".join(_q(c) for c in selected)
        null_filter = " AND ".join(f"{_q(c)} IS NOT NULL" for c in selected)
        if where_clause:
            combined_where = f"{where_clause} AND {null_filter}" if null_filter else where_clause
        else:
            combined_where = f"WHERE {null_filter}" if null_filter else ""
        frame = self.conn.execute(
            f"SELECT {projection} FROM {self.table_name} {combined_where}"
        ).fetchdf()
        before = len(frame)

        if self.remove_singletons and self.fe_cols:
            while len(frame):
                keep = np.ones(len(frame), dtype=bool)
                for fe in self.fe_cols:
                    keep &= frame.groupby(fe, dropna=False)[fe].transform("size").to_numpy() > 1
                if keep.all():
                    break
                frame = frame.loc[keep].reset_index(drop=True)
                if self.singleton_pruning == "one_pass":
                    break
        self.n_rows_dropped_singletons = before - len(frame)
        self._n_obs = len(frame)
        self._validate_fe_nesting(frame)

        codes = []
        counts = []
        for fe in self.fe_cols:
            code, levels = pd.factorize(frame[fe], sort=True)
            code = code.astype(np.int32, copy=False)
            codes.append(code)
            counts.append(np.bincount(code, minlength=len(levels)).astype(np.float64))
        self._fe_total_levels = sum(len(c) for c in counts)

        dtype = np.float32 if self.residual_type == "FLOAT" else np.float64
        values = frame[variables].to_numpy(dtype=dtype, copy=True)
        active_indices = list(range(values.shape[1]))
        if self.drop_constant_variables and len(frame) and codes:
            kept = []
            for j in active_indices:
                col = values[:, j]
                if np.all(col == col[0]):
                    values[:, j] = 0.0
                else:
                    kept.append(j)
            active_indices = kept

        if len(frame) and codes and active_indices:
            order = list(range(len(codes)))
            if self.fe_order == "ascending_groups":
                order.sort(key=lambda idx: (len(counts[idx]), idx))
            elif self.fe_order == "descending_groups":
                order.sort(key=lambda idx: (-len(counts[idx]), idx))
            # Drop FEs spanned by a finer FE (parent levels are unions of child levels).
            dropped = set()
            for c in range(len(codes)):
                for p in range(len(codes)):
                    if p == c or p in dropped or c in dropped or len(counts[p]) > len(counts[c]):
                        continue
                    pairs = np.unique(codes[c].astype(np.int64) * len(counts[p]) + codes[p])
                    if len(pairs) == len(counts[c]):
                        dropped.add(p)
            ordered_pairs = [(codes[i], counts[i]) for i in order if i not in dropped]

            # Two FEs: sweep a few times first (near-balanced panels converge in ~6, where the
            # exact solve would cost more); if not converged, finish exactly from there.
            probe = PROBE_SWEEPS > 0 and len(ordered_pairs) >= 2
            if len(ordered_pairs) == 1:
                code, count = ordered_pairs[0]
                for j in active_indices:
                    sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                    values[:, j] -= (sums / count)[code]
                self.n_iterations = 1
                self.converged = True
            else:
                self.converged = False
                last_max_mean = float("inf")
                # Within-scale per variable, set after the first sweep (relative tolerance).
                inv_scale = np.ones(values.shape[1])
                for iteration in range(PROBE_SWEEPS if probe else self.max_iterations):
                    max_sweep_mean = 0.0
                    for code, count in ordered_pairs:
                        for j in active_indices:
                            sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                            means = sums / count
                            step_max = float(np.max(np.abs(means)))
                            step_max *= inv_scale[j]
                            if step_max > max_sweep_mean:
                                max_sweep_mean = step_max
                            values[:, j] -= means[code]
                    if iteration == 0:
                        for j in active_indices:
                            sd = float(np.std(values[:, j]))
                            inv_scale[j] = 1.0 / sd if np.isfinite(sd) and sd > 0 else 1.0
                    self.n_iterations = iteration + 1
                    last_max_mean = max_sweep_mean
                    if max_sweep_mean <= self.tolerance:
                        # Exact verification pass across all dimensions before stopping.
                        max_mean = 0.0
                        for code, count in ordered_pairs:
                            for j in active_indices:
                                sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                                max_mean = max(
                                    max_mean,
                                    float(np.max(np.abs(sums / count))) * inv_scale[j],
                                )
                        last_max_mean = max_mean
                        if max_mean <= self.tolerance:
                            self.converged = True
                            break
                if not self.converged and probe:
                    # partially demeaned values are still x minus an FE-spanned part: exact
                    cur = values[:, active_indices].astype(np.float64)
                    if len(ordered_pairs) == 2 and min(len(c) for _, c in ordered_pairs) <= MAX_DENSE_LEVELS:
                        values[:, active_indices] = demean_two_way(
                            ordered_pairs[0][0], ordered_pairs[1][0], cur, self.tolerance
                        )
                        self.demean_method = "direct"
                    else:
                        values[:, active_indices] = demean_pcg(
                            [c for c, _ in ordered_pairs], cur, self.tolerance
                        )
                        self.demean_method = "pcg-memory"
                    self.converged = True
                elif not self.converged:
                    raise RuntimeError(
                        f"NumPy MAP did not converge after {self.max_iterations} iterations "
                        f"(max relative group mean={last_max_mean:.2e}, "
                        f"tolerance={self.tolerance:.2e}). Raise max_iterations or tolerance; "
                        "weakly connected fixed-effect graphs converge slowly."
                    )
        else:
            self.n_iterations = 0
            self.converged = True

        for j, variable in enumerate(variables):
            frame[self._resid_name_map[variable]] = values[:, j]
        keep_cols = self._non_resid_columns()
        result = frame[keep_cols + list(self._resid_name_map.values())]
        self._frame = result
        try:
            self.conn.unregister(self._RESULT_TABLE)
        except Exception:
            pass
        self.conn.register(self._RESULT_TABLE, result)
        self._fitted = True
        return self._RESULT_TABLE

    def transform_query(self, variables: List[str]) -> str:
        missing = [v for v in variables if v not in self._resid_name_map]
        if missing:
            raise ValueError(f"Unknown transformed variable(s): {missing}")
        return ", ".join(
            f"{_q(self._resid_name_map[v])} AS {_q(v)}" for v in variables
        )

    def residual_column_name(self, variable: str) -> str:
        if variable not in self._resid_name_map:
            raise ValueError(f"Unknown transformed variable: {variable}")
        return self._resid_name_map[variable]

    @property
    def n_obs(self) -> int:
        if self._n_obs is None:
            raise RuntimeError("fit_transform() has not been called")
        return self._n_obs

    @property
    def df_correction(self) -> int:
        return self._fe_total_levels

    @property
    def extra_regressors(self) -> List[str]:
        return []

    @property
    def has_intercept(self) -> bool:
        return False
