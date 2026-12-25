"""
In-memory OLS estimation using numpy.
"""

import numpy as np
import logging
import warnings
from typing import List, Sequence, Tuple, Optional, Dict, Any

from ..linalg import safe_solve, safe_inv
from ..vcov import VcovSpec
from .. import compute_sufficient_stats_numpy, compute_residual_aggregates_numpy
from ..suffstats import SuffStats
from ..residual_aggregates import stratum_within_ss
from .base import (
    DEFAULT_ALPHA,
    BaseFitter,
    FitterResult,
    _validate_and_prepare_data,
    _compute_weighted_matrices,
    _drop_collinear_columns,
    compute_vcov_dispatch,
    _resolve_vcov_spec,
)

logger = logging.getLogger(__name__)


class NumpyFitter(BaseFitter):
    """In-memory OLS estimation using numpy."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, se_type: str = "stata", collin_tol: float = 1e-12):
        super().__init__(alpha=alpha, se_type=se_type, collin_tol=collin_tol)
        self._last_result: Optional[FitterResult] = None

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        coef_names: Optional[List[str]] = None,
        cluster_ids: Optional[np.ndarray] = None,
        residuals: Optional[np.ndarray] = None,
        coefficients: Optional[np.ndarray] = None,
        k_fe: int = 0,
        n_fe: int = 0,
        sum_y_sq: Optional[np.ndarray] = None,
        within_ss: Optional[np.ndarray] = None,
        allow_collinear_drop: bool = True,
        nuisance_prefix_len: int = 0,
        pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
        residual_X: Optional[np.ndarray] = None,
    ) -> FitterResult:
        """Fit WLS model using numpy."""
        X, y, weights, n_rows, n_obs = _validate_and_prepare_data(X, y, weights)

        XtX, Xty, n_obs, sum_y, sum_y_sq_total, coef_names_ss = compute_sufficient_stats_numpy(
            X=X, y=y, weights=weights, coef_names=coef_names, alpha=self.alpha,
            sum_y_sq=sum_y_sq,
        )

        if coef_names is None:
            coef_names = coef_names_ss

        kept_indices = list(range(XtX.shape[0]))
        dropped_collinear: List[str] = []
        if coefficients is None and not self.alpha:
            XtX, Xty, coef_names, kept_indices, dropped_collinear = _drop_collinear_columns(
                XtX, Xty, coef_names, self.collin_tol, allow_collinear_drop,
                nuisance_prefix_len=nuisance_prefix_len,
                pre_demean_ss=pre_demean_ss,
            )

        theta = (np.asarray(coefficients) if coefficients is not None
                 else safe_solve(XtX, Xty, self.alpha))
        theta = np.asarray(theta, dtype=np.float64)
        if theta.ndim == 2 and theta.shape[1] == 1:
            theta = theta.reshape(-1)

        # rss and tss from per-stratum residuals: the sum(y^2) - theta'X'y shortcut
        # cancels catastrophically when mean(y) >> sd(y). Columns of y are outcomes.
        Xf, yf, wf = (np.asarray(a, dtype=np.float64) for a in (X, y, weights))
        if residual_X is not None:
            X_resid_src = np.asarray(residual_X, dtype=np.float64)
            if X_resid_src.ndim == 1:
                X_resid_src = X_resid_src.reshape(-1, 1)
            if X_resid_src.shape != Xf.shape:
                raise ValueError(
                    f"residual_X shape {X_resid_src.shape} must match X shape {Xf.shape}."
                )
        else:
            X_resid_src = Xf
        X_kept = X_resid_src[:, kept_indices] if len(kept_indices) < X_resid_src.shape[1] else X_resid_src
        w_col = wf.reshape(-1, 1)
        within = stratum_within_ss(yf[:, 0], wf, within_ss, sum_y_sq) if yf.shape[1] == 1 else None
        within_total = 0.0 if within is None else float(within.sum())
        resid = yf - (X_kept @ theta).reshape(yf.shape)
        rss = within_total + np.sum(w_col * resid ** 2, axis=0)
        mean_y = np.sum(w_col * yf, axis=0) / n_obs
        tss = within_total + np.sum(w_col * (yf - mean_y) ** 2, axis=0)
        ratio = np.divide(rss, tss, out=np.ones_like(tss), where=tss > 0)
        r_squared = np.where(tss > 0, np.maximum(0.0, 1.0 - ratio), 0.0)
        if rss.size == 1:
            rss, r_squared = float(rss[0]), float(r_squared[0])

        result = FitterResult(
            coefficients=theta,
            coef_names=coef_names,
            n_obs=n_obs,
            vcov=None,
            se_type="none",
            r_squared=r_squared,
            rss=rss,
            XtX=XtX,
            Xty=np.asarray(Xty),
            n_clusters=None,
            vcov_meta={},
            dropped_collinear=dropped_collinear,
            kept_indices=kept_indices,
        )
        self._last_result = result
        return result

    # ------------------------------------------------------------------
    # fit_vcov
    # ------------------------------------------------------------------

    def fit_vcov(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        coefficients: Optional[np.ndarray] = None,
        coef_names: Optional[List[str]] = None,
        cluster_ids: Optional[np.ndarray] = None,
        vcov_spec: VcovSpec = None,
        k_fe: int = 0,
        n_fe: int = 0,
        k_fe_nested: int = 0,
        n_fe_fully_nested: int = 0,
        existing_result: Optional[FitterResult] = None,
        Z: Optional[np.ndarray] = None,
        is_iv: bool = False,
        residual_X: Optional[np.ndarray] = None,
        vcov_type: Optional[str] = None,
        ssc_config: Optional[Dict[str, Any]] = None,
        sum_y_sq: Optional[np.ndarray] = None,
        within_ss: Optional[np.ndarray] = None,
        k_reg: Optional[int] = None,
        vcov_slice: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        """Compute variance-covariance matrix."""
        vcov_spec = _resolve_vcov_spec(vcov_spec, vcov_type, ssc_config, cluster_ids is not None)

        result = existing_result or self._last_result
        X, y, weights, n_rows, n_obs = _validate_and_prepare_data(X, y, weights)

        # Slice X (and residual_X if passed) to kept columns when collinearity dropped columns.
        # Note: Z in 2SLS has its own column set and is NOT sliced by kept_indices.
        if result is not None and result.kept_indices is not None:
            kept = result.kept_indices
            if X.shape[1] > len(kept):
                X = X[:, kept]
            if residual_X is not None and residual_X.shape[1] > len(kept):
                residual_X = residual_X[:, kept]
        n_features = X.shape[1]

        if coefficients is None:
            if result and result.coefficients is not None:
                theta = result.coefficients.flatten()
            else:
                raise ValueError("coefficients must be provided or available in existing_result")
        else:
            theta = coefficients.flatten()

        if result and result.XtX_inv is not None:
            XtX_inv = result.XtX_inv
        else:
            if result and result.XtX is not None:
                XtX = result.XtX
            else:
                XtX, _ = _compute_weighted_matrices(X, y, weights, self.alpha)
            XtX_inv = safe_inv(XtX, use_pinv=True)

        if residual_X is not None:
            residuals = y.flatten() - residual_X @ theta
        else:
            residuals = result.residuals if result and result.residuals is not None else None

        return compute_vcov_dispatch(
            X=X, y=y, weights=weights,
            coefficients=theta, residuals=residuals,
            XtX_inv=XtX_inv, vcov_spec=vcov_spec,
            cluster_ids=cluster_ids,
            k_fe=k_fe, n_fe=n_fe,
            k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
            Z=Z, is_iv=is_iv, alpha=self.alpha, sum_y_sq=sum_y_sq,
            within_ss=within_ss, k_reg=k_reg, vcov_slice=vcov_slice,
        )


__all__ = ['NumpyFitter']
