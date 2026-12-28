"""In-memory fixed-effect absorption."""

import logging
from typing import Dict, List

import numpy as np

from .two_way_solve import MAX_DENSE_LEVELS, demean_reduced

logger = logging.getLogger(__name__)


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
        if len(ordered_pairs) == 1:
            code, count = ordered_pairs[0]
            for j in active_indices:
                sums = np.bincount(code, weights=values[:, j], minlength=len(count))
                values[:, j] -= (sums / count)[code]
            n_iterations = 1
        else:
            # Eliminate the largest FE and solve for the rest, exactly or by Jacobi-PCG.
            cur = values[:, active_indices]
            input_sd = np.array(
                [pre_demean_sd[var_names[j]] for j in active_indices],
                dtype=np.float64,
            )
            sizes = [len(count) for _, count in ordered_pairs]
            exact = sum(sizes) - max(sizes) <= MAX_DENSE_LEVELS
            values[:, active_indices] = demean_reduced(
                [code for code, _ in ordered_pairs],
                cur,
                tolerance,
                exact=exact,
                max_iter=None if max_iterations == 1000 else max_iterations,
                input_sd=input_sd,
            )
            demean_method = "direct" if exact else "pcg-memory"
            n_iterations = 1

    return (
        values,
        pre_demean_ss,
        pre_demean_sd,
        frozenset(redundant),
        n_iterations,
        converged,
        demean_method,
    )
