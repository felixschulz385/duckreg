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

        pos = wf > 0
        can_center = (
            coefficients is None
            and not self.alpha
            and Xf.shape[1] > 1
            and n_obs > 0
            and bool(np.any(pos))
            and bool(np.all(Xf[:, 0] == 1.0))
        )
        if can_center:
            sqrt_w = np.sqrt(np.maximum(wf, 0.0)).reshape(-1, 1)
            X1w = Xf[:, 1:] * sqrt_w
            diag_x = np.sum(X1w ** 2, axis=0)
            xbar_p1 = (wf @ Xf[:, 1:]) / n_obs
            x_offset = bool(np.any((diag_x > 0.0) & (n_obs * (xbar_p1 ** 2) > 0.99 * diag_x)))
            yw = yf * sqrt_w
            sum_y_sq_col = np.sum(yw ** 2, axis=0)
            if yf.shape[1] == 1:
                within = stratum_within_ss(yf[:, 0], wf, within_ss, sum_y_sq)
                if within is not None:
                    sum_y_sq_col = sum_y_sq_col + float(within.sum())
            ybar_p1 = (wf @ yf) / n_obs
            y_offset = bool(np.any((sum_y_sq_col > 0.0) & (n_obs * (ybar_p1 ** 2) > 0.99 * sum_y_sq_col)))
            can_center = x_offset or y_offset

        if can_center:
            return self._fit_centered(
                Xf=Xf,
                yf=yf,
                wf=wf,
                pos=pos,
                n_obs=n_obs,
                coef_names=coef_names,
                sum_y_sq=sum_y_sq,
                within_ss=within_ss,
                allow_collinear_drop=allow_collinear_drop,
                nuisance_prefix_len=nuisance_prefix_len,
                pre_demean_ss=pre_demean_ss,
                X_resid_src=X_resid_src,
                has_residual_X=residual_X is not None,
            )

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

    def _fit_centered(
        self,
        Xf: np.ndarray,
        yf: np.ndarray,
        wf: np.ndarray,
        pos: np.ndarray,
        n_obs: int,
        coef_names: Optional[List[str]],
        sum_y_sq: Optional[np.ndarray],
        within_ss: Optional[np.ndarray],
        allow_collinear_drop: bool,
        nuisance_prefix_len: int,
        pre_demean_ss: Optional[Sequence[Optional[float]]],
        X_resid_src: np.ndarray,
        has_residual_X: bool,
    ) -> FitterResult:
        """Fit unpenalized WLS with intercept via shifted/centered normal equations."""
        k_full = Xf.shape[1]
        p = k_full - 1
        m = yf.shape[1]
        if coef_names is None:
            coef_names = [f"x{i}" for i in range(k_full)]
        else:
            coef_names = list(coef_names)

        first_pos = int(np.flatnonzero(pos)[0])
        X1 = Xf[:, 1:]
        x_ref = X1[first_pos]
        dx = X1 - x_ref
        x_shift = (wf @ dx) / n_obs
        x_means = x_ref + x_shift
        X1_c = dx - x_shift

        X1_pos = X1[pos]
        is_const = np.max(X1_pos, axis=0) == np.min(X1_pos, axis=0)
        if np.any(is_const):
            X1_c[:, is_const] = 0.0

        y_ref = yf[first_pos]
        dy = yf - y_ref
        y_shift = (wf @ dy) / n_obs
        y_means = y_ref + y_shift
        y_c = dy - y_shift

        sqrt_w = np.sqrt(np.maximum(wf, 0.0)).reshape(-1, 1)
        X1w = X1_c * sqrt_w
        yw = y_c * sqrt_w
        S_xx = X1w.T @ X1w
        S_xy = X1w.T @ yw

        XtX_c = np.zeros((k_full, k_full), dtype=np.float64)
        XtX_c[0, 0] = float(n_obs)
        XtX_c[1:, 1:] = S_xx
        if m == 1:
            Xty_c = np.empty(k_full, dtype=np.float64)
            Xty_c[0] = float(n_obs) * float(y_means[0])
            Xty_c[1:] = S_xy.reshape(-1)
        else:
            Xty_c = np.empty((k_full, m), dtype=np.float64)
            Xty_c[0, :] = float(n_obs) * y_means
            Xty_c[1:, :] = S_xy

        XtX_c, Xty_c, coef_names, kept_indices, dropped_collinear = _drop_collinear_columns(
            XtX_c, Xty_c, coef_names, self.collin_tol, allow_collinear_drop,
            nuisance_prefix_len=nuisance_prefix_len,
            pre_demean_ss=pre_demean_ss,
        )

        has_kept_intercept = 0 in kept_indices
        k_kept = len(kept_indices)
        kept_slopes = [i - 1 for i in kept_indices if i > 0]
        x_means_kept = x_means[kept_slopes]

        if has_kept_intercept:
            S_xx_kept = XtX_c[1:, 1:]
            S_xy_kept = Xty_c[1:]
            if kept_slopes:
                beta_1 = safe_solve(S_xx_kept, S_xy_kept, 0.0)
                if m == 1:
                    beta_1 = np.asarray(beta_1, dtype=np.float64).reshape(-1)
                    beta_0 = float(y_means[0] - x_means_kept @ beta_1)
                    theta = np.concatenate(([beta_0], beta_1))
                else:
                    beta_1 = np.asarray(beta_1, dtype=np.float64)
                    beta_0 = y_means.reshape(1, -1) - x_means_kept.reshape(1, -1) @ beta_1
                    theta = np.vstack([beta_0, beta_1])
            else:
                beta_1 = np.zeros((0,), dtype=np.float64) if m == 1 else np.zeros((0, m), dtype=np.float64)
                theta = (
                    np.array([float(y_means[0])], dtype=np.float64)
                    if m == 1 else y_means.reshape(1, -1)
                )

            B_c = np.zeros((k_kept, k_kept), dtype=np.float64)
            B_c[0, 0] = 1.0 / n_obs
            if k_kept > 1:
                B_c[1:, 1:] = safe_inv(S_xx_kept, use_pinv=True)
            T = np.eye(k_kept, dtype=np.float64)
            if k_kept > 1:
                T[0, 1:] = -x_means_kept
            XtX_inv = T @ B_c @ T.T
            XtX_inv = 0.5 * (XtX_inv + XtX_inv.T)

            XtX = np.empty((k_kept, k_kept), dtype=np.float64)
            XtX[0, 0] = float(n_obs)
            if k_kept > 1:
                XtX[0, 1:] = float(n_obs) * x_means_kept
                XtX[1:, 0] = XtX[0, 1:]
                XtX[1:, 1:] = S_xx_kept + float(n_obs) * np.outer(x_means_kept, x_means_kept)
            if m == 1:
                Xty = np.empty(k_kept, dtype=np.float64)
                Xty[0] = float(n_obs) * float(y_means[0])
                if k_kept > 1:
                    Xty[1:] = S_xy_kept + float(n_obs) * x_means_kept * float(y_means[0])
            else:
                Xty = np.empty((k_kept, m), dtype=np.float64)
                Xty[0, :] = float(n_obs) * y_means
                if k_kept > 1:
                    Xty[1:, :] = S_xy_kept + float(n_obs) * np.outer(x_means_kept, y_means)

            if kept_slopes:
                X_resid_c = (
                    X_resid_src[:, [i for i in kept_indices if i > 0]] - x_means_kept
                    if has_residual_X else X1_c[:, kept_slopes]
                )
                fitted_c = (X_resid_c @ beta_1).reshape(yf.shape)
            else:
                fitted_c = np.zeros_like(yf)
            resid = y_c - fitted_c
            center_state = {
                "x_means": x_means_kept,
                "y_mean": float(y_means[0]) if m == 1 else y_means,
                "B_c": B_c,
                "T": T,
                "beta_1": beta_1,
            }
        else:
            # Edge case: intercept dropped via explicit pre_demean_ss
            X_kept_raw = Xf[:, kept_indices]
            Xw_raw = X_kept_raw * sqrt_w
            XtX = Xw_raw.T @ Xw_raw
            Xty = (Xw_raw.T @ (yf * sqrt_w))
            if m == 1:
                Xty = Xty.reshape(-1)
            theta = np.asarray(safe_solve(XtX, Xty, 0.0), dtype=np.float64)
            if theta.ndim == 2 and theta.shape[1] == 1:
                theta = theta.reshape(-1)
            XtX_inv = safe_inv(XtX, use_pinv=True)
            X_resid_kept = X_resid_src[:, kept_indices]
            resid = yf - (X_resid_kept @ theta).reshape(yf.shape)
            center_state = None

        w_col = wf.reshape(-1, 1)
        within = stratum_within_ss(yf[:, 0], wf, within_ss, sum_y_sq) if m == 1 else None
        within_total = 0.0 if within is None else float(within.sum())
        rss = within_total + np.sum(w_col * resid ** 2, axis=0)
        tss = within_total + np.sum(w_col * y_c ** 2, axis=0)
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
            XtX_inv=XtX_inv,
            n_clusters=None,
            vcov_meta={},
            dropped_collinear=dropped_collinear,
            kept_indices=kept_indices,
            center_state=center_state,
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

        cs = result.center_state if result is not None else None
        Xf = np.asarray(X, dtype=np.float64)
        wf = np.asarray(weights, dtype=np.float64)
        pos = wf > 0
        use_centered = (
            cs is not None
            and np.ndim(cs["y_mean"]) == 0
            and not self.alpha
            and n_obs > 0
            and bool(np.any(pos))
            and Xf.shape[1] == 1 + len(cs["x_means"])
            and bool(np.all(Xf[:, 0] == 1.0))
            and (residual_X is None or np.asarray(residual_X).shape[1] == Xf.shape[1])
            and (not (is_iv and Z is not None) or (np.asarray(Z).shape[1] >= 1 and bool(np.all(np.asarray(Z, dtype=np.float64)[:, 0] == 1.0))))
        )

        if use_centered:
            x_means = cs["x_means"]
            y_mean = cs["y_mean"]
            same_theta = (
                coefficients is None
                or (
                    result.coefficients is not None
                    and np.array_equal(theta, np.asarray(result.coefficients, dtype=np.float64).flatten())
                )
            )
            X_c = np.empty_like(Xf, dtype=np.float64)
            X_c[:, 0] = 1.0
            if len(x_means):
                X_c[:, 1:] = Xf[:, 1:] - x_means

            Z_c = Z
            if is_iv and Z is not None:
                Zf = np.asarray(Z, dtype=np.float64)
                Z_c = np.empty_like(Zf, dtype=np.float64)
                Z_c[:, 0] = 1.0
                if Zf.shape[1] > 1:
                    first_pos = int(np.flatnonzero(pos)[0])
                    z_ref = Zf[first_pos, 1:]
                    dz = Zf[:, 1:] - z_ref
                    z_shift = (wf @ dz) / n_obs
                    Z_c[:, 1:] = dz - z_shift

            if residual_X is not None:
                res_src = np.asarray(residual_X, dtype=np.float64)
                res_c = res_src[:, 1:] - x_means if len(x_means) else np.empty((len(Xf), 0), dtype=np.float64)
            else:
                res_c = X_c[:, 1:]

            y_c_flat = np.asarray(y, dtype=np.float64).reshape(-1) - y_mean
            if same_theta:
                beta_1 = cs["beta_1"]
                residuals = y_c_flat - (res_c @ beta_1 if len(x_means) else 0.0)
            else:
                theta_c0 = float(theta[0] + (x_means @ theta[1:] if len(x_means) else 0.0) - y_mean)
                residuals = y_c_flat - theta_c0 - (res_c @ theta[1:] if len(x_means) else 0.0)

            slice_all_slopes = vcov_slice is not None and all(i >= 1 for i in vcov_slice)
            vcov, vcov_meta, aggregates = compute_vcov_dispatch(
                X=X_c, y=y, weights=weights,
                coefficients=theta, residuals=residuals,
                XtX_inv=cs["B_c"], vcov_spec=vcov_spec,
                cluster_ids=cluster_ids,
                k_fe=k_fe, n_fe=n_fe,
                k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
                Z=Z_c, is_iv=is_iv, alpha=self.alpha, sum_y_sq=sum_y_sq,
                within_ss=within_ss, k_reg=k_reg,
                vcov_slice=vcov_slice if slice_all_slopes else None,
            )
            if not slice_all_slopes:
                T = cs["T"]
                vcov = T @ vcov @ T.T
                vcov = 0.5 * (vcov + vcov.T)
                if vcov_slice is not None:
                    idx = np.asarray(vcov_slice, dtype=int)
                    vcov = vcov[np.ix_(idx, idx)]
            aggregates["XtX_inv"] = XtX_inv
            aggregates["theta"] = theta
            return vcov, vcov_meta, aggregates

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
