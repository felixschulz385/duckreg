"""Exact in-memory alternating-projection fixed-effect transformer."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import FETransformer
from .two_way_solve import MAX_DENSE_LEVELS, PROBE_SWEEPS, demean_pcg, demean_two_way

logger = logging.getLogger(__name__)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def absorb_arrays(
    values: np.ndarray,
    codes: List[np.ndarray],
    counts: List[np.ndarray],
    fe_names: List[str],
    var_names: List[str],
    *,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
    order: str = "input",
    drop_constant: bool = False,
):
    """Absorb fixed effects out of ``values`` in-place and return solver metadata."""
    if order not in {"input", "ascending_groups", "descending_groups"}:
        raise ValueError(
            "order must be 'input', 'ascending_groups', or 'descending_groups'; "
            f"got {order!r}"
        )
    n_obs = len(values)
    pre_demean_ss: Dict[str, float] = {}
    pre_demean_sd: Dict[str, float] = {}
    for j, var in enumerate(var_names):
        col = values[:, j]
        ss = float(np.sum((col - col.mean()) ** 2)) if n_obs > 0 else 0.0
        if not np.isfinite(ss) or ss < 0.0:
            ss = 0.0
        pre_demean_ss[var] = ss
        sd = float(np.sqrt(ss / n_obs)) if n_obs > 0 and ss > 0.0 else 1.0
        pre_demean_sd[var] = sd if np.isfinite(sd) and sd > 0.0 else 1.0

    active_indices = list(range(values.shape[1]))
    if drop_constant and n_obs and codes:
        kept = []
        for j in active_indices:
            col = values[:, j]
            if np.all(col == col[0]):
                values[:, j] = 0.0
            else:
                kept.append(j)
        active_indices = kept

    ordered_pairs = []
    redundant = set()
    if n_obs and codes:
        fe_order = list(range(len(codes)))
        if order == "ascending_groups":
            fe_order.sort(key=lambda idx: (len(counts[idx]), idx))
        elif order == "descending_groups":
            fe_order.sort(key=lambda idx: (-len(counts[idx]), idx))
        # Drop FEs spanned by a finer FE (parent levels are unions of child levels).
        dropped = set()
        if len(codes) >= 2:
            for c in range(len(codes)):
                for p in range(len(codes)):
                    if p == c or p in dropped or c in dropped or len(counts[p]) > len(counts[c]):
                        continue
                    first = np.empty(len(counts[c]), dtype=codes[p].dtype)
                    first[codes[c]] = codes[p]
                    if np.all(first[codes[c]] == codes[p]):
                        dropped.add(p)
        redundant = {fe_names[p] for p in dropped}
        ordered_pairs = [(codes[i], counts[i]) for i in fe_order if i not in dropped]

    n_iterations = 0
    converged = True
    demean_method = "probe"
    if n_obs and codes and active_indices:
        # Two+ FEs: sweep up to PROBE_SWEEPS times first (near-balanced panels converge
        # in ~6, where the exact solve costs more); if not converged, finish via direct
        # two-way solve or Jacobi-PCG.
        if len(ordered_pairs) == 1:
            code, count = ordered_pairs[0]
            for j in active_indices:
                sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                values[:, j] -= (sums / count)[code]
            n_iterations = 1
        else:
            converged = False
            probe_sweeps = (
                min(PROBE_SWEEPS, max_iterations)
                if PROBE_SWEEPS > 0 and max_iterations > 0
                else 0
            )
            # Within-scale per variable, set after the first sweep (relative tolerance).
            inv_scale = np.ones(values.shape[1])
            err_2 = None
            for iteration in range(probe_sweeps):
                max_sweep_mean = 0.0
                for code, count in ordered_pairs:
                    for j in active_indices:
                        sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                        means = sums / count
                        step_max = float(np.max(np.abs(means))) * inv_scale[j]
                        if step_max > max_sweep_mean:
                            max_sweep_mean = step_max
                        values[:, j] -= means[code]
                if iteration == 0:
                    for j in active_indices:
                        sd = float(np.std(values[:, j]))
                        inv_scale[j] = 1.0 / sd if np.isfinite(sd) and sd > 0 else 1.0
                n_iterations = iteration + 1
                if max_sweep_mean <= tolerance:
                    # Exact verification pass across all dimensions before stopping.
                    max_mean = 0.0
                    for code, count in ordered_pairs:
                        for j in active_indices:
                            sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                            max_mean = max(
                                max_mean,
                                float(np.max(np.abs(sums / count))) * inv_scale[j],
                            )
                    if max_mean <= tolerance:
                        converged = True
                        break
                if probe_sweeps >= 4:
                    if iteration == 1:
                        err_2 = max_sweep_mean
                    elif iteration == 2:
                        err_3 = max_sweep_mean
                        rate = err_3 / max(err_2, 1e-30)
                        if rate > 0.5 and (rate >= 1.0 or err_3 * (rate ** (probe_sweeps - 3)) > tolerance):
                            break
            if not converged:
                cur = values[:, active_indices].astype(np.float64)
                input_sd = np.array(
                    [pre_demean_sd[var_names[j]] for j in active_indices],
                    dtype=np.float64,
                )
                if len(ordered_pairs) == 2 and min(len(c) for _, c in ordered_pairs) <= MAX_DENSE_LEVELS:
                    values[:, active_indices] = demean_two_way(
                        ordered_pairs[0][0],
                        ordered_pairs[1][0],
                        cur,
                        tolerance,
                        input_sd=input_sd,
                    )
                    demean_method = "direct"
                else:
                    pcg_max = None if max_iterations == 1000 else max_iterations
                    values[:, active_indices] = demean_pcg(
                        [c for c, _ in ordered_pairs],
                        cur,
                        tolerance,
                        max_iter=pcg_max,
                        input_sd=input_sd,
                    )
                    demean_method = "pcg-memory"
                n_iterations += 1
                converged = True

    return (
        values,
        pre_demean_ss,
        pre_demean_sd,
        frozenset(redundant),
        n_iterations,
        converged,
        demean_method,
    )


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
        self.fe_nesting = list(fe_nesting or [])
        self.carry_cols = list(carry_cols or [])
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.singleton_pruning = singleton_pruning
        self.fe_order = fe_order
        self.drop_constant_variables = drop_constant_variables
        self.n_iterations = 0
        self.converged: Optional[bool] = None
        self.demean_method = "probe"
        self.pre_demean_ss: Dict[str, float] = {}
        self.pre_demean_sd: Dict[str, float] = {}
        self._resid_name_map = {}
        self._fe_total_levels = 0
        self._fe_level_counts: Dict[str, int] = {}
        self._nested_fe_parents: Optional[set] = None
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
        self.n_iterations = 0
        self.converged = None
        self.demean_method = "probe"
        self._fe_level_counts = {}
        self._nested_fe_parents = None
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

        cached_codes = None
        cached_counts = None
        if self.remove_singletons and self.fe_cols:
            while len(frame):
                keep = np.ones(len(frame), dtype=bool)
                pass_codes = []
                pass_counts = []
                for fe in self.fe_cols:
                    code, levels = pd.factorize(frame[fe], sort=False, use_na_sentinel=False)
                    code = code.astype(np.int32, copy=False)
                    cnt = np.bincount(code, minlength=len(levels))
                    keep &= cnt[code] > 1
                    pass_codes.append(code)
                    pass_counts.append(cnt)
                if keep.all():
                    cached_codes = pass_codes
                    cached_counts = [c.astype(np.float64) for c in pass_counts]
                    break
                frame = frame.loc[keep].reset_index(drop=True)
                if self.singleton_pruning == "one_pass":
                    break
        self.n_rows_dropped_singletons = before - len(frame)
        self._n_obs = len(frame)
        self._validate_fe_nesting(frame)

        if cached_codes is not None:
            codes = cached_codes
            counts = cached_counts
        else:
            codes = []
            counts = []
            for fe in self.fe_cols:
                code, levels = pd.factorize(frame[fe], sort=False, use_na_sentinel=False)
                code = code.astype(np.int32, copy=False)
                codes.append(code)
                counts.append(np.bincount(code, minlength=len(levels)).astype(np.float64))
        self._fe_level_counts = {fe: len(c) for fe, c in zip(self.fe_cols, counts)}
        self._fe_total_levels = sum(len(c) for c in counts)

        values = frame[variables].to_numpy(dtype=np.float64, copy=True)
        (
            values,
            self.pre_demean_ss,
            self.pre_demean_sd,
            redundant,
            self.n_iterations,
            self.converged,
            self.demean_method,
        ) = absorb_arrays(
            values,
            codes,
            counts,
            self.fe_cols,
            variables,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            order=self.fe_order,
            drop_constant=self.drop_constant_variables,
        )
        self._nested_fe_parents = set(redundant) if (len(frame) and codes) else None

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
