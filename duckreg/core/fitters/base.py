"""
Base classes and shared helpers for OLS fitters.

Contains:
- DEFAULT_ALPHA
- _resolve_vcov_spec        — centralised VcovSpec builder
- FitterResult              — estimation result container
- _validate_and_prepare_data / _compute_weighted_matrices
- compute_vcov_dispatch     — unified vcov dispatcher
- BaseFitter                — abstract base class
"""

import numpy as np
import logging
import warnings
from abc import ABC, abstractmethod
from typing import List, Sequence, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field

from ..linalg import DEFAULT_ALPHA, collinear_columns, safe_solve, safe_inv
from ..vcov import (
    VcovContext,
    VcovSpec,
    compute_iid_vcov,
    compute_hetero_vcov,
    compute_cluster_vcov,
    compute_twoway_cluster_vcov,
)
from .. import (
    compute_sufficient_stats_numpy,
    compute_sufficient_stats_sql,
    compute_residual_aggregates_numpy,
    compute_residual_aggregates_sql,
)
from ..suffstats import SuffStats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Centralised VcovSpec Resolution
# ---------------------------------------------------------------------------

def _resolve_vcov_spec(
    vcov_spec: Optional[VcovSpec],
    vcov_type: Optional[str],
    ssc_config: Optional[Dict[str, Any]],
    has_clusters: bool,
) -> VcovSpec:
    """Build a VcovSpec from vcov_type/ssc_config when none is supplied directly.

    Single source of truth — previously duplicated in compute_vcov_dispatch,
    NumpyFitter.fit_vcov, and DuckDBFitter.fit_vcov.
    """
    if vcov_spec is not None:
        return vcov_spec
    _vtype = vcov_type or 'HC1'
    if has_clusters and _vtype not in ('CRV1', 'CRV3'):
        _base = VcovSpec.build('CRV1', ssc_config, has_cluster_col=True)
        return VcovSpec(
            vcov_type='CRV',
            vcov_detail='CRV1',
            is_clustered=True,
            cluster_vars=None,
            ssc=_base.ssc,
        )
    return VcovSpec.build(_vtype, ssc_config, has_cluster_col=has_clusters)


def _drop_collinear_columns(
    XtX: np.ndarray,
    Xty: np.ndarray,
    coef_names: Sequence[str],
    tol: float,
    allow_collinear_drop: bool,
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


# ---------------------------------------------------------------------------
# FitterResult
# ---------------------------------------------------------------------------

@dataclass
class FitterResult:
    """Container for estimation results from any fitter.

    Includes optional residual statistics to enable efficient vcov
    recomputation without re-running estimation.
    """
    coefficients: np.ndarray
    coef_names: List[str]
    n_obs: int
    vcov: Optional[np.ndarray] = None
    se_type: str = "none"
    r_squared: Optional[float] = None
    rss: Optional[float] = None
    XtX: Optional[np.ndarray] = None
    Xty: Optional[np.ndarray] = None
    n_clusters: Optional[int] = None
    vcov_meta: Dict[str, Any] = field(default_factory=dict)
    dropped_collinear: List[str] = field(default_factory=list)
    kept_indices: Optional[List[int]] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    center_state: Optional[Dict[str, Any]] = None

    # Residual statistics for vcov recomputation
    XtX_inv: Optional[np.ndarray] = None
    meat: Optional[np.ndarray] = None
    scores: Optional[np.ndarray] = None
    cluster_scores: Optional[np.ndarray] = None
    leverages: Optional[np.ndarray] = None
    residuals: Optional[np.ndarray] = None

    @property
    def standard_errors(self) -> Optional[np.ndarray]:
        """Compute standard errors from vcov if available."""
        if self.vcov is None:
            return None
        return np.sqrt(np.maximum(np.diag(self.vcov), 1e-16))

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        result = {
            "coefficients": self.coefficients,
            "coef_names": self.coef_names,
            "n_obs": self.n_obs,
            "se_type": self.se_type,
        }
        if self.vcov is not None:
            result["vcov"] = self.vcov
            result["standard_errors"] = self.standard_errors
        if self.r_squared is not None:
            result["r_squared"] = self.r_squared
        if self.rss is not None:
            result["rss"] = self.rss
        if self.XtX is not None:
            result["XtX"] = self.XtX
        if self.Xty is not None:
            result["Xty"] = self.Xty
        if self.n_clusters is not None:
            result["n_clusters"] = self.n_clusters
        if self.vcov_meta:
            result["vcov_meta"] = self.vcov_meta
        if self.dropped_collinear:
            result["dropped_collinear"] = list(self.dropped_collinear)
        for attr in ['XtX_inv', 'meat', 'scores', 'cluster_scores', 'leverages', 'residuals']:
            val = getattr(self, attr)
            if val is not None:
                result[attr] = val
        result.update(self.extra)
        return result


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _validate_and_prepare_data(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Validate and prepare input arrays.

    Returns
    -------
    Tuple of (X, y, weights, n_rows, n_obs)
    """
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    weights = weights.flatten()
    n_rows = X.shape[0]
    n_obs = int(weights.sum())
    return X, y, weights, n_rows, n_obs


def _compute_weighted_matrices(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute X'WX and X'Wy with Tikhonov regularization.

    Returns
    -------
    Tuple of (XtX, Xty)
    """
    sqrt_w = np.sqrt(weights).reshape(-1, 1)
    Xw = X * sqrt_w
    yw = y * sqrt_w
    XtX = Xw.T @ Xw
    if alpha:
        XtX = XtX + alpha * np.eye(X.shape[1])
    Xty = Xw.T @ yw
    return XtX, Xty


# ---------------------------------------------------------------------------
# Unified vcov dispatcher
# ---------------------------------------------------------------------------

def compute_vcov_dispatch(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    coefficients: np.ndarray,
    residuals: Optional[np.ndarray],
    XtX_inv: np.ndarray = None,
    vcov_spec: VcovSpec = None,
    cluster_ids: Optional[np.ndarray] = None,
    k_fe: int = 0,
    n_fe: int = 0,
    k_fe_nested: int = 0,
    n_fe_fully_nested: int = 0,
    Z: Optional[np.ndarray] = None,
    is_iv: bool = False,
    alpha: float = DEFAULT_ALPHA,
    vcov_type: Optional[str] = None,
    ssc_config: Optional[Dict[str, Any]] = None,
    sum_y_sq: Optional[np.ndarray] = None,
    within_ss: Optional[np.ndarray] = None,
    k_reg: Optional[int] = None,
    vcov_slice: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Unified variance-covariance computation dispatcher.

    Parameters
    ----------
    X : np.ndarray  (n, k)
    y : np.ndarray  (n,)
    weights : np.ndarray  frequency weights (n,)
    coefficients : np.ndarray  (k,)
    residuals : np.ndarray, optional  — computed as y - X@theta if None
    XtX_inv : np.ndarray  (k, k)
    vcov_spec : VcovSpec
    cluster_ids : np.ndarray, optional
    k_fe, n_fe : fixed effects parameters
    Z : np.ndarray, optional  instrument matrix (n, m)
    is_iv : bool
    alpha : float  regularization for IV matrices

    Returns
    -------
    Tuple of (vcov, vcov_meta, aggregates)
    """
    vcov_spec = _resolve_vcov_spec(vcov_spec, vcov_type, ssc_config, cluster_ids is not None)

    # Guard against Decimal-typed arrays from DuckDB fetchall() results
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    n_rows, n_features = X.shape
    k_eff = n_features if k_reg is None else k_reg
    n_obs = int(weights.sum())
    theta = coefficients.flatten()

    if residuals is None:
        residuals = y.flatten() - X @ theta
    else:
        residuals = residuals.flatten()

    aggregates = {'XtX_inv': XtX_inv, 'residuals': residuals, 'theta': theta}

    # IV matrices
    tXZ = tZZinv = tZX = None
    if is_iv and Z is not None:
        Zf = np.asarray(Z, dtype=np.float64)
        if (
            not alpha
            and n_obs > 0
            and Zf.ndim == 2
            and Zf.shape[1] > 1
            and bool(np.any(weights > 0))
            and bool(np.all(Zf[:, 0] == 1.0))
        ):
            diag_z = np.sum((Zf[:, 1:] ** 2) * weights.reshape(-1, 1), axis=0)
            zbar_p1 = (weights @ Zf[:, 1:]) / n_obs
            if np.any((diag_z > 0.0) & (n_obs * (zbar_p1 ** 2) > 0.99 * diag_z)):
                first_pos = int(np.flatnonzero(weights > 0)[0])
                z_ref = Zf[first_pos, 1:]
                dz = Zf[:, 1:] - z_ref
                z_shift = (weights @ dz) / n_obs
                Z = np.empty_like(Zf, dtype=np.float64)
                Z[:, 0] = 1.0
                Z[:, 1:] = dz - z_shift
                Zf = Z
        sqrt_w = np.sqrt(weights).reshape(-1, 1)
        Xw, Zw = X * sqrt_w, Zf * sqrt_w
        tXZ = Xw.T @ Zw
        tZZ = Zw.T @ Zw
        if alpha:
            tZZ = tZZ + alpha * np.eye(Zf.shape[1])
        tZZinv = safe_inv(tZZ, use_pinv=True)
        tZX = tXZ.T
        aggregates.update({'tXZ': tXZ, 'tZZinv': tZZinv, 'tZX': tZX})

    # Dispatch
    if vcov_spec.vcov_type == 'CRV':
        agg = compute_residual_aggregates_numpy(
            theta=theta, X=X, y=y, weights=weights, residuals=residuals,
            cluster_ids=cluster_ids, compute_rss=False, compute_cluster_scores=True,
            Z=Z, is_iv=is_iv,
        )
        context = VcovContext(
            N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
            k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
        )
        if 'cluster_scores_twoway' in agg:
            (cs1, g1), (cs2, g2), (cs12, g12) = agg['cluster_scores_twoway']
            vcov, vcov_meta = compute_twoway_cluster_vcov(
                bread=XtX_inv, context=context,
                meat_1=cs1.T @ cs1, G1=g1,
                meat_2=cs2.T @ cs2, G2=g2,
                meat_12=cs12.T @ cs12, G12=g12,
                ssc_config=vcov_spec.ssc,
                is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                slice_indices=vcov_slice,
            )
        else:
            vcov, vcov_meta = compute_cluster_vcov(
                bread=XtX_inv, cluster_scores=agg['cluster_scores'],
                context=context, G=agg['n_clusters'], ssc_config=vcov_spec.ssc,
                is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
            )
            aggregates['cluster_scores'] = agg['cluster_scores']
        aggregates['n_clusters'] = agg['n_clusters']

    elif vcov_spec.vcov_type == 'iid':
        agg = compute_residual_aggregates_numpy(
            theta=theta, X=X, y=y, weights=weights, residuals=residuals,
            compute_rss=True, Z=Z, is_iv=is_iv, sum_y_sq=sum_y_sq, within_ss=within_ss,
        )
        context = VcovContext(
            N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
            k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
        )
        vcov, vcov_meta = compute_iid_vcov(
            bread=XtX_inv, rss=agg['rss'], context=context,
            ssc_config=vcov_spec.ssc, is_iv=is_iv,
            tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
        )
        aggregates['rss'] = agg['rss']

    else:
        # Heteroskedastic (HC1 / HC2 / HC3)
        agg = compute_residual_aggregates_numpy(
            theta=theta, X=X, y=y, weights=weights, residuals=residuals,
            XtX_inv=XtX_inv, compute_rss=False, compute_meat=True,
            Z=Z, is_iv=is_iv, sum_y_sq=sum_y_sq, within_ss=within_ss,
            hc_type=vcov_spec.vcov_detail,
        )
        vcov, vcov_meta = compute_hetero_vcov(
            bread=XtX_inv, meat=agg['meat'],
            vcov_type_detail=vcov_spec.vcov_detail,
            ssc_config=vcov_spec.ssc,
            N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
            k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
            is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
        )
        aggregates['meat'] = agg['meat']

    if vcov_slice is not None and vcov.shape[0] != len(vcov_slice):
        idx = np.asarray(vcov_slice, dtype=int)
        vcov = vcov[np.ix_(idx, idx)]
    return vcov, vcov_meta, aggregates


# ---------------------------------------------------------------------------
# Abstract Base Fitter
# ---------------------------------------------------------------------------

class BaseFitter(ABC):
    """Abstract base class for OLS fitters.

    Canonical Interface
    -------------------
    - X, y, weights : core data (always frequency weights)
    - coefficients, residuals : optional pre-computed values
    - vcov_type : SE type ("iid", "HC1", "HC2", "HC3")
    - ssc_config : small sample correction configuration
    - k_fe, n_fe : fixed effects parameters
    - cluster_ids (numpy) / cluster_col (duckdb) : clustering
    - Z (numpy) / z_cols (duckdb) : instruments for IV
    - is_iv : flag for IV estimation
    """

    def __init__(self, alpha: float = DEFAULT_ALPHA, se_type: str = "stata", collin_tol: float = 1e-12):
        self.alpha = alpha
        self.se_type = se_type
        self.collin_tol = collin_tol

    @abstractmethod
    def fit(self, **kwargs) -> 'FitterResult':
        """Fit the model and return a FitterResult."""
        pass


__all__ = [
    'DEFAULT_ALPHA',
    '_resolve_vcov_spec',
    'FitterResult',
    '_validate_and_prepare_data',
    '_compute_weighted_matrices',
    'compute_vcov_dispatch',
    'BaseFitter',
]
