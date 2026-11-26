"""
Linear algebra operations with numerical stability.

Extracted from LinAlgHelper for reuse across modules.
"""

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
