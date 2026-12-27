"""Fixed-effect absorption by eliminating the largest FE and solving for the levels of the others."""

from typing import Callable, List, Optional, Sequence
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_solve
from scipy.linalg.lapack import dpstrf

# shortcut: dense Cholesky of the R x R reduced system, fine to <= 2k levels (~0.1 s, 32 MB);
# larger sparse graphs run much faster and in minimal RAM on PCG.
MAX_DENSE_LEVELS = 2_000
# MAP sweeps tried before PCG in SQL, which is slow: near-balanced panels converge in ~6 sweeps.
# A solve in memory takes less time than the sweeps, so it runs without them.
PROBE_SWEEPS = 8


def solve_reduced(A, n_l, B):
    """Solve the singular, consistent system ``A gamma = B`` exactly by pivoted Cholesky.

    ``A`` is the dense (R, R) system left after eliminating the largest FE, ``n_l`` the rows per
    level, ``B`` the (R, k) right-hand side. Undetermined levels get gamma = 0; the choice of
    levels does not affect the residuals.
    """
    # Unit scale per level, so that one rank tolerance fits levels of any size.
    s = 1.0 / np.sqrt(n_l)
    U, piv, rank, info = dpstrf(np.asfortranarray(A * s[:, None] * s), tol=1e-10, overwrite_a=1)
    if info < 0:
        raise RuntimeError(f"pivoted Cholesky rejected argument {-info}")
    keep = piv[:rank] - 1
    gamma = np.zeros_like(B)
    if rank:
        gamma[keep] = s[keep, None] * cho_solve((U[:rank, :rank], False), s[keep, None] * B[keep])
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


def _cell_counts(code_a, code_b, n_levels_a: int, n_levels_b: int) -> sp.csr_matrix:
    """Rows per pair of levels, built from sorted pairs of codes rather than one entry per row."""
    cells, count = np.unique(code_a.astype(np.int64) * n_levels_b + code_b, return_counts=True)
    return sp.csr_matrix(
        (count.astype(np.float64), (cells // n_levels_b, cells % n_levels_b)),
        shape=(n_levels_a, n_levels_b),
    )


def solve_levels(
    cells: Callable[[int, int], sp.csr_matrix],
    b: np.ndarray,
    m: int,
    *,
    exact: bool,
    stop: np.ndarray,
    max_iter: Optional[int] = None,
) -> np.ndarray:
    """Level effects of FEs ``1..m`` after eliminating FE 0, from cell counts held in memory.

    ``cells(f, h)`` returns the rows per pair of levels of FEs ``f`` and ``h``; ``b`` is the
    (R, k) right-hand side, levels stacked in the order of the FEs. ``stop``: see :func:`pcg`.
    """
    # A = G - N' W, with G = Dr'Dr and N = D1'Dr as cell counts and W = diag(1/n_a) N
    parts = [cells(0, f) for f in range(1, m + 1)]
    n_a = np.asarray(parts[0].sum(axis=1)).ravel()
    n_rest = [np.asarray(part.sum(axis=0)).ravel() for part in parts]
    n_l = np.concatenate(n_rest)
    N = sp.hstack(parts, format="csr")
    del parts
    blocks: List[list] = [[None] * m for _ in range(m)]
    for f in range(m):
        blocks[f][f] = sp.diags(n_rest[f])
        for h in range(f + 1, m):
            blocks[f][h] = cells(f + 1, h + 1)
            blocks[h][f] = blocks[f][h].T
    G = sp.bmat(blocks, format="csr")

    if exact:
        S = sp.csr_matrix(sp.diags(1.0 / np.sqrt(n_a)) @ N)  # N' W = S' S
        del N
        if S.nnz > 0.25 * S.shape[0] * S.shape[1]:
            S = S.toarray()  # most pairs of levels occur: the dense product is far faster
            cross = S.T @ S
        else:
            cross = (S.T @ S).toarray()
        return solve_reduced(G.toarray() - cross, n_l, b)
    W = sp.csr_matrix(sp.diags(1.0 / n_a) @ N)
    NT = N.T.tocsr()
    # Levels that the eliminated FE already determines (A_ll ~ 0) are fixed at 0.
    diag = n_l - np.asarray(N.multiply(W).sum(axis=0)).ravel()
    free = diag > 1e-10 * n_l
    inv_m = np.where(free, 1.0 / np.where(free, diag, 1.0), 0.0)[:, None]
    return pcg(lambda p: G @ p - NT @ (W @ p), b, free, inv_m, n_l, stop,
               max_iter or max(200, 2 * len(n_l)))


def demean_reduced(
    codes: Sequence[np.ndarray],
    values: np.ndarray,
    rtol: float = 1e-8,
    *,
    exact: bool,
    max_iter: Optional[int] = None,
    input_sd: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return ``values`` with two or more FEs partialled out.

    Eliminates the FE with most levels and solves for the levels of the others, by pivoted
    Cholesky (``exact``) or Jacobi-PCG. ``codes`` are dense 0-based int codes (one array per FE);
    ``values`` is (n, k) float64 and is not modified. Raises ``RuntimeError`` if the iteration cap
    is hit or the group means left exceed ``rtol`` of each input column's SD.
    """
    counts = [np.bincount(c).astype(np.float64) for c in codes]
    order = sorted(range(len(codes)), key=lambda i: -len(counts[i]))
    code_a, n_a = codes[order[0]], counts[order[0]]
    rest, n_rest = [codes[i] for i in order[1:]], [counts[i] for i in order[1:]]
    L = [len(n) for n in n_rest]
    off = np.concatenate([[0], np.cumsum(L)])
    n_l = np.concatenate(n_rest)

    # One column at a time: only the result needs memory of the size of ``values``.
    mean = values.mean(axis=0)
    sd = _resolve_input_sd(values, input_sd)

    def sweep_a(t):
        return t - (np.bincount(code_a, weights=t) / n_a)[code_a]

    def sum_rest(t):
        return np.concatenate([np.bincount(c, weights=t) for c in rest])

    # b from a-demeaned rows, not from totals, which would cancel
    b = np.column_stack([sum_rest(sweep_a(values[:, j] - mean[j])) for j in range(values.shape[1])])

    ordered = [code_a] + rest
    g = solve_levels(
        lambda f, h: _cell_counts(ordered[f], ordered[h], len(counts[order[f]]), len(counts[order[h]])),
        b, len(rest), exact=exact, stop=0.1 * rtol * sd, max_iter=max_iter,
    )

    out = np.empty(values.shape)
    err = 0.0
    for j in range(values.shape[1]):
        t = values[:, j] - mean[j]
        for f, c in enumerate(rest):
            t -= g[off[f]:off[f + 1], j][c]
        out[:, j] = t = sweep_a(t)
        # Relative to the input SD: the output SD is rounding noise for a column the FEs absorb.
        # np.maximum keeps a NaN, so that the guard below also catches it.
        err = np.maximum(err, np.abs(sum_rest(t) / n_l).max() / sd[j])
    if not (err <= rtol):
        solver = "direct solve" if exact else "PCG"
        raise RuntimeError(f"{solver} left relative group means {err:.2e} > {rtol:.1e}")
    return out
