"""Exact two-way fixed-effect absorption by eliminating the larger FE (Schur complement)."""

from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components

# shortcut: dense Cholesky of the R x R reduced system, fine to <= 2k levels (< 0.1 s, 32 MB);
# larger sparse graphs run much faster and in minimal RAM on PCG.
MAX_DENSE_LEVELS = 2_000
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
        gamma[free] = cho_solve(cho_factor(A[np.ix_(free, free)], overwrite_a=True), B[free])
    return gamma


def _resolve_input_sd(x: np.ndarray, input_sd: Optional[np.ndarray]) -> np.ndarray:
    """Return per-column positive finite SDs, defaulting to ``x.std(axis=0)``."""
    if input_sd is None:
        sd = x.std(axis=0)
    else:
        sd = np.array(input_sd, dtype=np.float64, copy=True).reshape(-1)
        if sd.shape != (x.shape[1],):
            raise ValueError(f"input_sd shape {sd.shape} must match values columns ({x.shape[1]},)")
    sd[~(np.isfinite(sd) & (sd > 0))] = 1.0
    return sd


def demean_two_way(code_a, code_b, values, rtol=1e-8, input_sd: Optional[np.ndarray] = None):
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
    sd = _resolve_input_sd(x, input_sd)
    err = np.abs(_group_mean(code_b, n_b, out)).max(axis=0) / sd
    if not (err.max() <= rtol):
        raise RuntimeError(f"direct two-way solve left relative group means {err.max():.2e} > {rtol:.1e}")
    return out


def pcg(matvec, b, free, inv_m, n_l, stop, max_iter):
    """Jacobi-preconditioned CG for ``A g = b`` on all columns of ``b`` at once.

    ``free`` masks levels fixed at 0, ``inv_m`` is the inverse Jacobi diagonal (R, 1), ``stop`` the
    per-column bound on ``max |r| / n_l`` (group-mean units). Raises ``RuntimeError`` at the cap.
    """
    g = np.zeros_like(b)
    r = b * free[:, None]
    z = inv_m * r
    p = z.copy()
    rz = (r * z).sum(axis=0)
    for _ in range(max_iter):
        if (np.max(np.abs(r) / n_l[:, None], axis=0) <= stop).all():
            return g
        Ap = matvec(p) * free[:, None]
        pAp = (p * Ap).sum(axis=0)
        alpha = rz / np.where(pAp > 0, pAp, np.inf)
        g += alpha * p
        r -= alpha * Ap
        z = inv_m * r
        rz_new = (r * z).sum(axis=0)
        p = z + (rz_new / np.where(rz > 0, rz, np.inf)) * p
        rz = rz_new
    raise RuntimeError(f"PCG did not converge after {max_iter} iterations")


def demean_pcg(codes, values, rtol=1e-8, max_iter=None, input_sd: Optional[np.ndarray] = None):
    """Absorb any number of FEs: eliminate the largest analytically, run Jacobi-PCG on the rest.

    ``codes`` are dense 0-based int codes (one array per FE), ``values`` is (n, k) float64 and
    is not modified. All k columns share each matvec. Raises ``RuntimeError`` if the iteration
    cap is hit or the post-solve group means exceed ``rtol`` of each input column's SD.
    """
    order = np.argsort([-(c.max() + 1) for c in codes], kind="stable")
    code_a, rest = codes[order[0]], [codes[i] for i in order[1:]]
    n_a = np.bincount(code_a).astype(np.float64)
    L = [int(c.max()) + 1 for c in rest]
    off = np.concatenate([[0], np.cumsum(L)])
    R = int(off[-1])
    n_l = np.concatenate([np.bincount(c, minlength=l) for c, l in zip(rest, L)]).astype(np.float64)

    def mean_a(t):
        return np.column_stack(
            [np.bincount(code_a, weights=t[:, j], minlength=len(n_a)) for j in range(t.shape[1])]
        )[code_a] / n_a[code_a][:, None]

    def d_rest(g):  # (R, k) -> (n, k)
        return sum(g[off[f] + rest[f]] for f in range(len(rest)))

    def d_rest_t(t):  # (n, k) -> (R, k)
        return np.vstack([
            np.column_stack([np.bincount(c, weights=t[:, j], minlength=l) for j in range(t.shape[1])])
            for c, l in zip(rest, L)
        ])

    def matvec(g):
        t = d_rest(g)
        return d_rest_t(t - mean_a(t))

    x = values - values.mean(axis=0)
    sd = _resolve_input_sd(x, input_sd)
    b = d_rest_t(x - mean_a(x))

    # Jacobi diagonal: A_ll = n_l - sum_a N_la^2 / n_a. Levels with A_ll ~ 0 are fixed at 0.
    diag = n_l.copy()
    for f, (c, l) in enumerate(zip(rest, L)):
        cells, cnt = np.unique(code_a.astype(np.int64) * l + c, return_counts=True)
        diag[off[f]:off[f + 1]] -= np.bincount(cells % l, weights=cnt**2 / n_a[cells // l], minlength=l)
    free = diag > 1e-10 * n_l
    inv_m = np.where(free, 1.0 / np.where(free, diag, 1.0), 0.0)[:, None]

    g = pcg(matvec, b, free, inv_m, n_l, 0.1 * rtol * sd, max_iter or max(200, 2 * R))

    t = x - d_rest(g)
    out = t - mean_a(t)
    err = max(
        (np.abs(np.column_stack([np.bincount(c, weights=out[:, j], minlength=l) for j in range(out.shape[1])])
                / np.bincount(c, minlength=l)[:, None]).max(axis=0) / sd).max()
        for c, l in zip(rest, L)
    )
    if not (err <= rtol):
        raise RuntimeError(f"PCG left relative group means {err:.2e} > {rtol:.1e}")
    return out
