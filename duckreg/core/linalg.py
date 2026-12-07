"""
Linear algebra operations with numerical stability.

Extracted from LinAlgHelper for reuse across modules.
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)

DEFAULT_ALPHA = 0.0
_FALLBACK_ALPHA = 1e-8


def safe_solve(
    A: np.ndarray,
    b: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    multiplier: int = 10
) -> np.ndarray:
    """
    Safely solve linear system Ax = b with fallback regularization.
    """
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        reg = max(alpha, _FALLBACK_ALPHA) * multiplier
        logger.warning("Singular matrix in solve; falling back to ridge regularization (%.2e)", reg)
        regularized_A = A + reg * np.eye(A.shape[0])
        return np.linalg.solve(regularized_A, b)


def collinear_columns(XtX: np.ndarray, tol: float = 1e-12) -> list:
    """Indices of columns of ``XtX`` that are linear combinations of earlier columns.

    Columns are scanned in order (later ones are reported, as fixest drops them).
    A column is flagged when it has (numerically) no variation, e.g. a regressor
    that a fixed effect absorbs, or when the share of its sum of squares not
    explained by the earlier kept columns is below ``tol``.
    """
    XtX = np.asarray(XtX, dtype=np.float64)
    d = np.diag(XtX)
    if d.size == 0:
        return []
    # shortcut: 1e-24 catches float noise on exact/direct FE solves, but 3+ FE iterative solves at tol=1e-8 can leave ~N*tol^2
    floor = max(1e-24 * max(float(d.max()), 0.0), 1e-24)
    kept, flagged = [], []
    for j in range(d.size):
        if d[j] <= floor:
            flagged.append(j)
            continue
        if kept:
            b = XtX[kept, j]
            coef = np.linalg.lstsq(XtX[np.ix_(kept, kept)], b, rcond=None)[0]
            if d[j] - float(b @ coef) <= tol * d[j]:
                flagged.append(j)
                continue
        kept.append(j)
    return flagged


def select_full_rank_columns(
    XtX: np.ndarray,
    coef_names: Optional[Sequence[str]] = None,
    tol: float = 1e-12,
) -> Tuple[List[int], List[str]]:
    """Return ``(kept_indices, dropped_names)`` for a full-rank subset of ``XtX``.

    Columns are scanned left-to-right (matching ``fixest`` / ``pyfixest``).
    Raises ``ValueError`` if all columns are collinear or absorbed.
    """
    n_cols = int(np.asarray(XtX).shape[0])
    if n_cols == 0:
        return [], []
    bad = set(collinear_columns(XtX, tol=tol))
    kept = [i for i in range(n_cols) if i not in bad]
    if not kept:
        names = (
            [coef_names[i] for i in range(n_cols)]
            if coef_names is not None
            else [f"column {i}" for i in range(n_cols)]
        )
        raise ValueError(
            f"All regressors are perfectly collinear or absorbed by fixed effects: {names}."
        )
    dropped = [
        coef_names[i] if coef_names is not None else f"column {i}"
        for i in sorted(bad)
    ]
    return kept, dropped


def raise_if_collinear(XtX: np.ndarray, coef_names=None, tol: float = 1e-12) -> None:
    """Raise ValueError naming collinear columns of ``XtX`` (no silent ridge/pinv)."""
    bad = collinear_columns(XtX, tol=tol)
    if bad:
        names = [coef_names[i] if coef_names else f"column {i}" for i in bad]
        raise ValueError(
            f"Perfectly collinear regressors: {names}. Drop them, e.g. the redundant "
            "dummy, or a variable that is constant within the fixed effects."
        )


def safe_inv(A: np.ndarray, use_pinv: bool = False) -> np.ndarray:
    """
    Safely invert matrix with fallback to pseudo-inverse.
    
    Parameters
    ----------
    A : np.ndarray
        Matrix to invert (n, n)
    use_pinv : bool
        If True, fall back to pseudo-inverse on failure
        
    Returns
    -------
    np.ndarray
        Inverse matrix
        
    Raises
    ------
    np.linalg.LinAlgError
        If inversion fails and use_pinv=False
    """
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        if use_pinv:
            logger.debug("Using pseudo-inverse due to singular matrix")
            return np.linalg.pinv(A)
        raise
