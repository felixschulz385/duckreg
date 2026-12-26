"""
Linear algebra operations with numerical stability.

Extracted from LinAlgHelper for reuse across modules.
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np
import logging
import warnings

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


def collinear_columns(
    XtX: np.ndarray,
    tol: float = 1e-12,
    pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
) -> list:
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
    if pre_demean_ss is not None and len(pre_demean_ss) != d.size:
        raise ValueError(
            f"pre_demean_ss length ({len(pre_demean_ss)}) must match XtX columns ({d.size})."
        )
    s = np.where((d > 0.0) & np.isfinite(d), np.sqrt(np.where(d > 0.0, d, 1.0)), 0.0)
    kept, flagged = [], []
    for j in range(d.size):
        if not np.isfinite(d[j]) or d[j] <= 0.0:
            flagged.append(j)
            continue
        if pre_demean_ss is not None and pre_demean_ss[j] is not None:
            pre_ss = pre_demean_ss[j]
            if not np.isfinite(pre_ss) or pre_ss <= 0.0 or d[j] <= tol * pre_ss:
                flagged.append(j)
                continue
        if kept:
            s_kept = s[kept]
            c = (XtX[kept, j] / s_kept) / s[j]
            C_kept = (XtX[np.ix_(kept, kept)] / s_kept[:, None]) / s_kept[None, :]
            if not (np.isfinite(c).all() and np.isfinite(C_kept).all()):
                flagged.append(j)
                continue
            coef = np.linalg.lstsq(C_kept, c, rcond=None)[0]
            if 1.0 - float(c @ coef) <= tol:
                flagged.append(j)
                continue
        kept.append(j)
    return flagged


def select_full_rank_columns(
    XtX: np.ndarray,
    coef_names: Optional[Sequence[str]] = None,
    tol: float = 1e-12,
    pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
) -> Tuple[List[int], List[str]]:
    """Return ``(kept_indices, dropped_names)`` for a full-rank subset of ``XtX``.

    Columns are scanned left-to-right (matching ``fixest`` / ``pyfixest``).
    Raises ``ValueError`` if all columns are collinear or absorbed.
    """
    n_cols = int(np.asarray(XtX).shape[0])
    if n_cols == 0:
        return [], []
    bad = set(collinear_columns(XtX, tol=tol, pre_demean_ss=pre_demean_ss))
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


def drop_collinear_columns(
    XtX: np.ndarray,
    Xty: np.ndarray,
    coef_names: Sequence[str],
    tol: float,
    allow_collinear_drop: bool = True,
    nuisance_prefix_len: int = 0,
    pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int], List[str]]:
    """Drop rank-deficient columns left-to-right, ignoring leading nuisance columns in warnings."""
    n_cols = int(XtX.shape[0])
    bad = set(collinear_columns(XtX, tol=tol, pre_demean_ss=pre_demean_ss))
    kept = [i for i in range(n_cols) if i not in bad]
    if not kept or (n_cols > nuisance_prefix_len and not any(i >= nuisance_prefix_len for i in kept)):
        struct_names = [coef_names[i] for i in range(nuisance_prefix_len, n_cols)]
        raise ValueError(
            f"All regressors are perfectly collinear or absorbed by fixed effects: {struct_names or list(coef_names)}."
        )
    dropped_user = [coef_names[i] for i in sorted(bad) if i >= nuisance_prefix_len]
    if dropped_user:
        if not allow_collinear_drop:
            raise ValueError(f"Perfectly collinear regressors: {dropped_user}.")
        warnings.warn(
            f"The following collinear variable(s) have been dropped: {dropped_user}",
            UserWarning,
            stacklevel=3,
        )
    if bad:
        XtX = XtX[np.ix_(kept, kept)]
        Xty = Xty[kept]
        coef_names = [coef_names[i] for i in kept]
    return XtX, Xty, list(coef_names), kept, dropped_user


def raise_if_collinear(
    XtX: np.ndarray,
    coef_names=None,
    tol: float = 1e-12,
    pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
) -> None:
    """Raise ValueError naming collinear columns of ``XtX`` (no silent ridge/pinv)."""
    bad = collinear_columns(XtX, tol=tol, pre_demean_ss=pre_demean_ss)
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


def solve_centered(S_xx, S_xy, x_means, y_mean, n_obs, drop):
    """OLS with intercept from centered moments; ``y_mean`` may hold several outcomes.

    ``drop(XtX, Xty)`` removes collinear columns and returns
    ``(XtX, Xty, names, kept, dropped)``.  Returns those five followed by
    ``theta, XtX_inv, center_state``, which are all ``None`` if the intercept
    was dropped.  ``XtX`` and ``Xty`` are the kept *centered* moments.
    """
    p = len(x_means)
    y_means = np.atleast_1d(np.asarray(y_mean, dtype=np.float64))
    m = y_means.size
    XtX = np.zeros((1 + p, 1 + p), dtype=np.float64)
    XtX[0, 0] = float(n_obs)
    XtX[1:, 1:] = S_xx
    Xty = np.vstack([float(n_obs) * y_means, np.reshape(S_xy, (p, m))])
    XtX, Xty, names, kept, dropped = drop(XtX, Xty.reshape(-1) if m == 1 else Xty)
    if 0 not in kept:
        return XtX, Xty, names, kept, dropped, None, None, None

    k = len(kept)
    x_means = x_means[[i - 1 for i in kept if i > 0]]
    beta_1 = np.asarray(safe_solve(XtX[1:, 1:], Xty[1:], 0.0), dtype=np.float64)
    if m == 1:
        beta_1 = beta_1.reshape(-1)
        theta = np.concatenate(([float(y_means[0] - x_means @ beta_1)], beta_1))
    else:
        theta = np.vstack([y_means.reshape(1, -1) - x_means.reshape(1, -1) @ beta_1, beta_1])

    # Bread in centered coordinates, mapped back to the raw intercept by T
    B_c = np.zeros((k, k), dtype=np.float64)
    B_c[0, 0] = 1.0 / n_obs
    T = np.eye(k, dtype=np.float64)
    if k > 1:
        B_c[1:, 1:] = safe_inv(XtX[1:, 1:], use_pinv=True)
        T[0, 1:] = -x_means
    XtX_inv = T @ B_c @ T.T
    XtX_inv = 0.5 * (XtX_inv + XtX_inv.T)
    center_state = {
        "x_means": x_means,
        "y_mean": float(y_means[0]) if m == 1 else y_means,
        "B_c": B_c,
        "T": T,
        "beta_1": beta_1,
    }
    return XtX, Xty, names, kept, dropped, theta, XtX_inv, center_state
