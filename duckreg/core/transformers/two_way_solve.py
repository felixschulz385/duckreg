"""Exact two-way fixed-effect absorption by eliminating the larger FE (Schur complement)."""

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components

# shortcut: dense Cholesky of the R x R reduced system, fine to ~10k levels (5 s, 0.8 GB);
# larger R needs the banded/PCG paths from the demeaning plan (section 10.5).
MAX_DENSE_LEVELS = 10_000
# MAP sweeps tried before the exact solve: near-balanced panels converge in ~6 sweeps.
PROBE_SWEEPS = 8


def _group_mean(code: np.ndarray, count: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per-level means of each column, shape (levels, k)."""
    out = np.empty((len(count), values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = np.bincount(code, weights=values[:, j], minlength=len(count))
    return out / count[:, None]


def solve_reduced(n_a, n_b, ca, cb, c, B):
    """Solve ``A gamma = B`` for the smaller FE after eliminating the larger one.

    ``(ca, cb, c)`` is the cell table (distinct code pairs with counts), ``n_*`` the level
    counts, ``B`` the (R, k) right-hand side. Returns gamma with one level per connected
    component pinned to 0 (a shift within a component is undone by re-projecting on ``a``).
    """
    R = len(n_b)
    if R > MAX_DENSE_LEVELS:
        raise ValueError(f"direct two-way solve needs <= {MAX_DENSE_LEVELS} levels in the smaller FE; got {R}")
    N = sp.csr_matrix((c.astype(np.float64), (ca, cb)), shape=(len(n_a), R))
    A = np.diag(n_b) - (N.T @ sp.diags(1.0 / n_a) @ N).toarray()

    # A is a graph Laplacian: singular, one null vector per connected component. Pin one b level each.
    _, comp = connected_components(sp.bmat([[None, N], [N.T, None]], format="csr"), directed=False)
    pinned = np.unique(comp[len(n_a):], return_index=True)[1]
    free = np.setdiff1d(np.arange(R), pinned)
    gamma = np.zeros_like(B)
    if len(free):
        gamma[free] = cho_solve(cho_factor(A[np.ix_(free, free)]), B[free])
    return gamma


def demean_two_way(code_a, code_b, values, rtol=1e-8):
    """Return ``values`` with both FEs partialled out, exactly (no iteration).

    ``code_*`` are dense 0-based int codes. The FE with fewer levels is solved densely;
    the other is eliminated analytically. ``values`` is (n, k) float64 and is not modified.
    Raises ``RuntimeError`` if the post-solve group means exceed ``rtol`` of each input column's SD.
    """
    if len(np.unique(code_a)) < len(np.unique(code_b)):
        code_a, code_b = code_b, code_a
    n_a = np.bincount(code_a).astype(np.float64)
    n_b = np.bincount(code_b).astype(np.float64)
    R = len(n_b)
    x = values - values.mean(axis=0)
    # B without cancellation: sum over b of the a-demeaned values.
    xa = x - _group_mean(code_a, n_a, x)[code_a]
    B = np.column_stack([np.bincount(code_b, weights=xa[:, j], minlength=R) for j in range(x.shape[1])])

    # cell table: one row per distinct (a, b) pair
    key = code_a.astype(np.int64) * R + code_b
    cells, c = np.unique(key, return_counts=True)
    gamma = solve_reduced(n_a, n_b, cells // R, cells % R, c, B)

    x1 = x - gamma[code_b]
    out = x1 - _group_mean(code_a, n_a, x1)[code_a]

    # post-solve guard: remaining b-group means, relative to each input column's SD
    # (the output SD can be rounding noise for a column the FEs absorb entirely)
    sd = x.std(axis=0)
    sd[~(sd > 0)] = 1.0
    err = np.abs(_group_mean(code_b, n_b, out)).max(axis=0) / sd
    if err.max() > rtol:
        raise RuntimeError(f"direct two-way solve left relative group means {err.max():.2e} > {rtol:.1e}")
    return out
