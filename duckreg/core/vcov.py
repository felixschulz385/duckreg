"""
Consolidated variance-covariance computation utilities.

This module provides the single source of truth for:
- Small sample corrections (SSC)
- Sandwich variance computation
- IID, heteroskedastic, and cluster-robust standard errors
- VCOV specification parsing and validation

Follows pyfixest conventions for vcov computation.
All vcov functions return (vcov, vcov_meta) for consistent metadata tracking.

Architecture:
- Configuration: SSCConfig, VcovContext for parameter management
- Parsing: parse_vcov_specification for input validation
- Core computations: compute_*_vcov functions for variance estimation
- Helpers: Supporting functions for bread, meat, scores
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import logging
import warnings
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ============================================================================
# Type Aliases and Configuration Classes
# ============================================================================

# Type aliases for clarity


@dataclass
class SSCConfig:
    """Small sample correction configuration.
    
    Matches pyfixest's SSC options for consistent behavior.
    
    Attributes
    ----------
    kadj : bool
        Whether to adjust for number of parameters (N-1)/(N-k)
    kfixef : str
        How to count fixed effects: "none", "nonnested", or "full"
    Gadj : bool
        Whether to apply cluster adjustment G/(G-1)
    Gdf : str
        Cluster df adjustment: "conventional" or "min"
    """
    kadj: bool = True
    kfixef: str = "nonnested"
    Gadj: bool = True
    Gdf: str = "conventional"

    @classmethod
    def default(cls) -> "SSCConfig":
        """Return a default SSCConfig instance."""
        return cls()

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "SSCConfig":
        """Create from dictionary with defaults."""
        if d is None:
            return cls()
        return cls(
            kadj=d.get('kadj', True),
            kfixef=d.get('kfixef', 'nonnested'),
            Gadj=d.get('Gadj', True),
            Gdf=d.get('Gdf', 'conventional')
        )
    
    @classmethod
    def for_formula(
        cls,
        has_fixef: bool = False,
        is_clustered: bool = False,
        is_iv: bool = False,
    ) -> "SSCConfig":
        """Auto-determine SSC settings from formula properties.

        Matches pyfixest defaults: ``Gdf='min'`` when clustering is present.
        ``kfixef='nonnested'`` is always used — nesting detection in
        ``_compute_fe_nesting`` adjusts ``dfk`` correctly for FE levels nested
        inside cluster variables.
        """
        return cls(
            kadj=True,
            kfixef='nonnested',
            Gadj=True,
            Gdf='min' if is_clustered else 'conventional',
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'kadj': self.kadj,
            'kfixef': self.kfixef,
            'Gadj': self.Gadj,
            'Gdf': self.Gdf
        }


@dataclass
class VcovContext:
    """Context for variance-covariance computation.
    
    Groups related parameters to simplify function signatures.
    
    Attributes
    ----------
    N : int
        Number of observations
    k : int
        Number of parameters
    k_fe : int
        Number of fixed effect levels
    n_fe : int
        Number of fixed effect variables
    k_fe_nested : int
        Number of nested fixed effect levels
    n_fe_fully_nested : int
        Number of fully nested FE dimensions
    """
    N: int
    k: int
    k_fe: int = 0
    n_fe: int = 0
    k_fe_nested: int = 0
    n_fe_fully_nested: int = 0


@dataclass(frozen=True)
class VcovSpec:
    """
    Fully-parsed, validated vcov specification.
    Created ONCE at the duckreg() API boundary.
    Passed as a single typed object through all layers.
    Never re-parsed or re-defaulted downstream.
    """
    vcov_type: str                     # broad: 'iid' | 'hetero' | 'CRV' | 'HAC'
    vcov_detail: str                   # specific: 'iid' | 'HC1' | 'HC2' | 'HC3' | 'CRV1' | 'CRV3'
    is_clustered: bool
    cluster_vars: Optional[List[str]]  # logical column names; None if not clustered
    ssc: SSCConfig                     # resolved, non-None SSCConfig

    @classmethod
    def build(
        cls,
        se_method: str,
        ssc_config: Optional[Dict[str, Any]] = None,
        has_fixef: bool = False,
        is_iv: bool = False,
        has_cluster_col: bool = False,
    ) -> "VcovSpec":
        """
        Parse se_method string into a validated VcovSpec.
        This is the single place where validation and defaulting happens.
        Raises VcovTypeNotSupportedError or ValueError on invalid input.

        When ``ssc_config`` is *None* (the default), SSC settings are
        auto-determined from formula properties via ``SSCConfig.for_formula()``.
        Pass an explicit ``ssc_config`` only for component-level testing or
        legacy callers; the high-level ``duckreg()`` API no longer exposes it.
        """
        vcov_type, vcov_detail, is_clustered, cluster_vars = \
            parse_vcov_specification(
                se_method, has_fixef=has_fixef, is_iv=is_iv,
                has_cluster_col=has_cluster_col,
            )
        if ssc_config is not None:
            ssc = SSCConfig.from_dict(ssc_config)
        else:
            ssc = SSCConfig.for_formula(
                has_fixef=has_fixef,
                is_clustered=is_clustered,
                is_iv=is_iv,
            )
        return cls(
            vcov_type=vcov_type,
            vcov_detail=vcov_detail,
            is_clustered=is_clustered,
            cluster_vars=cluster_vars,
            ssc=ssc,
        )

    @property
    def needs_cluster_data(self) -> bool:
        return self.is_clustered


# ============================================================================
# Exceptions
# ============================================================================

class VcovTypeNotSupportedError(Exception):
    """Raised when an unsupported vcov type is requested."""
    pass


# ============================================================================
# VCOV Specification Parsing and Validation
# ============================================================================

def parse_vcov_specification(
    vcov: str | Dict[str, str],
    has_fixef: bool = False,
    is_iv: bool = False,
    has_cluster_col: bool = False,
) -> tuple[str, str | list[str], bool, List[str] | None]:
    """
    Deparse the vcov argument to extract standard error computation details.

    Parameters
    ----------
    vcov : Union[str, Dict[str, str]]
        The vcov argument. Can be:
        - A string like "iid", "hetero", "HC1", "CRV1", "NW", "DK"
        - A dict like {"CRV1": "cluster_var"} or {"NW": "lag=4"}
    has_fixef : bool
        Whether the regression has fixed effects. Used for validation.
    is_iv : bool
        Whether the regression is an IV regression. Used for validation.
    has_cluster_col : bool
        Whether the caller supplies the cluster variable separately, so that
        a bare "CRV1" is valid.

    Returns
    -------
    Tuple[str, str | List[str], bool, List[str] | None]
        - vcov_type : str
            Broad category: "iid", "hetero", "CRV", "HAC", or "nid"
        - vcov_type_detail : str or list
            Specific type: "iid", "hetero", "HC1", "HC2", "HC3", "CRV1", "CRV3", "NW", "DK", "nid"
        - is_clustered : bool
            Whether clustering is used (True for CRV types)
        - clustervar : list[str] or None
            Names of cluster variables (only for CRV types)

    Raises
    ------
    VcovTypeNotSupportedError
        If HC2/HC3 with fixed effects or IV, or if cluster variables are provided
        with non-clustering vcov types (e.g., {"HC1": "state"})
    TypeError
        If vcov is not a string or dict
    ValueError
        If the vcov type is unknown, or "CRV1" names no cluster variable
    """
    
    # Parse input
    if isinstance(vcov, dict):
        vcov_type_detail = next(iter(vcov.keys()))
        deparse_vcov = next(iter(vcov.values())).split("+")
        if isinstance(deparse_vcov, str):
            deparse_vcov = [deparse_vcov]
        deparse_vcov = [x.strip() for x in deparse_vcov]
    elif isinstance(vcov, str):
        vcov_type_detail = vcov.strip()
        deparse_vcov = []
    elif isinstance(vcov, list):
        vcov_type_detail = vcov[0] if vcov else "iid"
        deparse_vcov = vcov[1:] if len(vcov) > 1 else []
    else:
        raise TypeError("arg vcov must be a dict, string or list")

    # Classify vcov type
    if vcov_type_detail == "iid":
        vcov_type = "iid"
        is_clustered = False
        clustervar = None
        # Validate: no cluster variables for non-cluster SE type
        if deparse_vcov:
            raise VcovTypeNotSupportedError(
                f"Cluster variable(s) provided: {deparse_vcov}, "
                f"but vcov type is '{vcov_type_detail}' (non-clustering). "
                f"Use 'CRV1' for cluster-robust standard errors."
            )
    
    elif vcov_type_detail in ["hetero", "HC1", "HC2", "HC3"]:
        vcov_type = "hetero"
        is_clustered = False
        clustervar = None
        # Validate: no cluster variables for non-cluster SE type
        if deparse_vcov:
            raise VcovTypeNotSupportedError(
                f"Cluster variable(s) provided: {deparse_vcov}, "
                f"but vcov type is '{vcov_type_detail}' (non-clustering). "
                f"Use 'CRV1' for cluster-robust standard errors."
            )
        
        # Validate HC2/HC3 restrictions
        if vcov_type_detail in ["HC2", "HC3"]:
            if has_fixef:
                raise VcovTypeNotSupportedError(
                    f"{vcov_type_detail} standard errors are not supported for "
                    "regressions with fixed effects."
                )
            if is_iv:
                raise VcovTypeNotSupportedError(
                    f"{vcov_type_detail} standard errors are not supported for IV regressions."
                )
    
    elif vcov_type_detail == "CRV1":
        vcov_type = "CRV"
        is_clustered = True
        clustervar = [v for v in deparse_vcov if v] or None
        if not clustervar and not has_cluster_col:
            raise ValueError(
                "CRV1 needs a cluster variable, e.g. {'CRV1': 'cluster_col'}."
            )
        if clustervar and any("^" in var for var in clustervar):
            clustervar = [var.replace("^", "_") for var in clustervar]
            warnings.warn(
                f"The '^' character in cluster variable names has been replaced by '_'. "
                f"Cluster variable(s): {list(dict.fromkeys(clustervar))}",
                UserWarning
            )
        if clustervar:
            clustervar = list(dict.fromkeys(clustervar)) or None
        if clustervar and len(clustervar) > 2:
            raise VcovTypeNotSupportedError(
                f"Three-way or higher clustering is not supported: {clustervar}. "
                f"Provide one or two cluster variables, e.g. {{'CRV1': '{clustervar[0]} + {clustervar[1]}'}}."
            )

    elif vcov_type_detail in ["CRV3", "NW", "DK", "nid"]:
        raise VcovTypeNotSupportedError(
            f"vcov type '{vcov_type_detail}' is not supported. "
            f"Supported types: iid, hetero, HC1, HC2, HC3, CRV1."
        )
    
    else:
        raise ValueError(
            f"Unknown vcov type '{vcov_type_detail}'. "
            f"Supported types: iid, hetero, HC1, HC2, HC3, CRV1"
        )

    return vcov_type, vcov_type_detail, is_clustered, clustervar


# ============================================================================
# Small Sample Correction (SSC)
# ============================================================================

def compute_ssc(
    ssc_config: SSCConfig,
    context: VcovContext,
    G: int = 1,
    vcov_type: str = "iid",
    vcov_sign: int = 1
) -> Tuple[float, int, int]:
    """
    Compute small sample correction (SSC) for variance-covariance matrix.
    
    Implements fixest-style SSC computation with support for:
    - Degrees of freedom adjustments for fixed effects
    - Cluster adjustments
    - Multiple vcov types (iid, HC, cluster-robust)
    
    Parameters
    ----------
    ssc_config : SSCConfig
        SSC configuration object
    context : VcovContext
        Computation context with N, k, and FE parameters
    G : int
        Number of clusters (default 1 for non-clustered)
    vcov_type : str
        Type of vcov ("iid", "hetero", "HC0", "HC1", "cluster", "CRV", "HAC")
    vcov_sign : int
        Sign multiplier for vcov (typically 1 or -1)
        
    Returns
    -------
    Tuple[float, int, int]
        - ssc: float, the small sample correction factor
        - dfk: int, degrees of freedom for parameters
        - dft: int, total degrees of freedom for t-tests
    """
    # Adjust fixed effects count: subtract one for each FE except the first
    # See: https://github.com/lrberge/fixest/issues/554
    k_fe_adj = context.k_fe - (context.n_fe - 1) if context.n_fe > 1 else context.k_fe
    
    # Compute dfk based on kfixef rule
    if ssc_config.kfixef == "none":
        dfk = context.k
    elif ssc_config.kfixef == "nonnested":
        if context.n_fe == 0:
            dfk = context.k
        elif context.k_fe_nested == 0:
            dfk = context.k + k_fe_adj
        else:
            dfk = context.k + k_fe_adj - context.k_fe_nested + context.n_fe_fully_nested
    elif ssc_config.kfixef == "full":
        dfk = context.k + k_fe_adj if context.n_fe > 0 else context.k
    else:
        raise ValueError(f"kfixef must be 'none', 'nonnested', or 'full', got: {ssc_config.kfixef}")
    
    # Compute base adjustment value
    adj_value = 1.0
    if ssc_config.kadj:
        if context.N <= dfk:
            warnings.warn(
                f"No residual degrees of freedom (N={context.N} <= dfk={dfk}); "
                "small-sample variance adjustment is undefined and set to NaN.",
                UserWarning,
                stacklevel=2,
            )
            adj_value = float("nan")
        elif vcov_type in ("hetero", "HC0"):
            adj_value = context.N / (context.N - dfk)
        else:
            adj_value = (context.N - 1) / (context.N - dfk)
    
    # Apply cluster adjustments for CRV/HAC
    G_adj_value = 1.0
    if vcov_type in ("CRV", "cluster", "CRV1", "HAC") and ssc_config.Gadj:
        if ssc_config.Gdf not in ("conventional", "min"):
            raise ValueError(f"Gdf must be 'conventional' or 'min', got: {ssc_config.Gdf}")
        G_adj_value = G / (G - 1) if G > 1 else 1.0

    # Compute total SSC
    ssc = adj_value * G_adj_value * vcov_sign
    
    # Compute degrees of freedom for t-statistics
    if vcov_type in ("iid", "hetero", "HC0", "HC1", "HAC-TS"):
        dft = context.N - dfk
    else:  # CRV, cluster, HAC
        dft = G - 1
    
    return ssc, dfk, dft


# ============================================================================
# IID (Homoskedastic) Variance
# ============================================================================

def compute_iid_vcov(
    bread: np.ndarray,
    rss: float,
    context: VcovContext,
    ssc_config: SSCConfig = None,
    is_iv: bool = False,
    tXZ: Optional[np.ndarray] = None,
    tZZinv: Optional[np.ndarray] = None,
    tZX: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute classical IID (homoskedastic) variance-covariance matrix.
    
    Matches pyfixest's vcov() method for vcov_type == "iid".
    
    vcov = ssc * bread * sigma^2
    where sigma^2 = rss / (N - 1)
    
    For IV: applies IV correction to meat before sandwich computation.
    
    Parameters
    ----------
    bread : np.ndarray
        (X'X)^{-1}, shape (k, k)
    rss : float
        Residual sum of squares: sum(u_hat^2)
    context : VcovContext
        Computation context (N, k, FE parameters)
    ssc_config : SSCConfig
        SSC configuration (required; use SSCConfig.default() for defaults)
    is_iv : bool
        Whether this is IV regression
    tXZ, tZZinv, tZX : np.ndarray, optional
        IV matrices for sandwich computation
        
    Returns
    -------
    Tuple[np.ndarray, Dict[str, Any]]
        (vcov matrix, metadata dict)
    """
    if ssc_config is None:
        ssc_config = SSCConfig.default()

    ssc, dfk, dft = compute_ssc(ssc_config, context, G=1, vcov_type="iid", vcov_sign=1)
    
    sigma2 = rss / max(1, context.N - 1)
    
    # For iid variance, simply scale bread by sigma^2 (same for OLS and IV)
    # The bread matrix already contains IV structure (X'P_Z X)^{-1} if is_iv=True
    vcov = ssc * bread * sigma2
    
    # Symmetrize
    vcov = 0.5 * (vcov + vcov.T)
    
    vcov_meta = {
        'ssc': ssc,
        'dfk': dfk,
        'dft': dft,
        'vcov_type': 'iid',
        'vcov_type_detail': 'iid',
        'sigma2': sigma2
    }
    
    return vcov, vcov_meta


# ============================================================================
# Heteroskedastic-Robust Variance
# ============================================================================

def compute_hetero_vcov(
    bread: np.ndarray,
    meat: np.ndarray,
    N: int,
    k: Optional[int] = None,
    vcov_type_detail: str = "HC1",
    ssc_config: SSCConfig = None,
    k_fe: int = 0,
    n_fe: int = 0,
    k_fe_nested: int = 0,
    n_fe_fully_nested: int = 0,
    is_iv: bool = False,
    tXZ: Optional[np.ndarray] = None,
    tZZinv: Optional[np.ndarray] = None,
    tZX: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Heteroskedasticity-robust sandwich from a pre-computed meat matrix.

    Matches pyfixest's vcov() method for vcov_type == "hetero". The HC2/HC3
    leverage adjustment is already inside ``meat`` (the fitters build it
    per stratum, which is exact because x is constant within a stratum).

    Note that HC2 and HC3 retain pyfixest's ``N / (N - dfk)`` small-sample
    multiplier (via ``compute_ssc(..., vcov_type="hetero")``), unlike
    MacKinnon-White / R ``sandwich`` / ``statsmodels`` which omit that
    multiplier for HC2 and HC3.

    Parameters
    ----------
    bread : (k, k) ``(X'X)^{-1}`` (or the IV bread)
    meat : (k, k) ``sum_i s_i s_i'``
    N : number of observations
    ssc_config : SSC configuration (None means defaults)
    is_iv, tXZ, tZZinv, tZX : IV matrices; applies the IV correction to ``meat``

    Returns
    -------
    (vcov matrix, metadata dict)
    """
    if k is None:
        k = bread.shape[0]
    if ssc_config is None:
        ssc_config = SSCConfig.default()

    context = VcovContext(
        N=N, k=k, k_fe=k_fe, n_fe=n_fe,
        k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
    )
    # for hetero, G = N (fixest convention)
    ssc, dfk, dft = compute_ssc(ssc_config, context, G=N, vcov_type="hetero", vcov_sign=1)

    if is_iv and tXZ is not None and tZZinv is not None and tZX is not None:
        meat = tXZ @ tZZinv @ meat @ tZZinv @ tZX

    vcov = ssc * (bread @ meat @ bread)
    vcov = 0.5 * (vcov + vcov.T)

    vcov_meta = {
        'ssc': ssc,
        'dfk': dfk,
        'dft': dft,
        'vcov_type': 'hetero',
        'vcov_type_detail': vcov_type_detail,
    }
    return vcov, vcov_meta


# ============================================================================
# Cluster-Robust Variance
# ============================================================================

def compute_cluster_vcov(
    bread: np.ndarray,
    cluster_scores: Optional[np.ndarray],
    context: VcovContext,
    G: int,
    ssc_config: SSCConfig = None,
    is_iv: bool = False,
    tXZ: Optional[np.ndarray] = None,
    tZZinv: Optional[np.ndarray] = None,
    tZX: Optional[np.ndarray] = None,
    meat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute cluster-robust variance from cluster-level scores or precomputed meat.
    
    Matches pyfixest's vcov() method for vcov_type == "CRV".
    
    For IV: applies IV correction to meat before sandwich computation.
    
    Parameters
    ----------
    bread : np.ndarray
        (X'X)^{-1}, shape (k, k)
    cluster_scores : np.ndarray, optional
        Cluster-level score matrix, shape (G, k)
        Each row is the sum of scores within a cluster
    context : VcovContext
        Computation context (N, k, FE parameters)
    G : int
        Number of clusters
    ssc_config : SSCConfig
        SSC configuration (required; use SSCConfig.default() for defaults)
    is_iv : bool
        Whether this is IV regression
    tXZ, tZZinv, tZX : np.ndarray, optional
        IV matrices for sandwich computation
    meat : np.ndarray, optional
        Pre-computed cluster meat matrix ``sum_g s_g s_g'``, shape (k, k).
        
    Returns
    -------
    Tuple[np.ndarray, Dict[str, Any]]
        (vcov matrix, metadata dict)
    """
    if G < 2:
        raise ValueError("Cluster-robust standard errors require at least 2 clusters.")
    if ssc_config is None:
        ssc_config = SSCConfig.default()

    # Compute meat from cluster scores unless already computed out-of-core
    if meat is None:
        if cluster_scores is None:
            raise ValueError("Either cluster_scores or meat must be provided")
        meat = cluster_scores.T @ cluster_scores
    
    # Apply IV correction if needed
    if is_iv and tXZ is not None and tZZinv is not None and tZX is not None:
        meat = tXZ @ tZZinv @ meat @ tZZinv @ tZX
    
    # Compute SSC
    ssc, dfk, dft = compute_ssc(ssc_config, context, G, vcov_type="CRV", vcov_sign=1)
    
    vcov = ssc * (bread @ meat @ bread)
    # Symmetrize
    vcov = 0.5 * (vcov + vcov.T)
    
    vcov_meta = {
        'ssc': ssc,
        'dfk': dfk,
        'dft': dft,
        'vcov_type': 'cluster',
        'vcov_type_detail': 'CRV1',
        'n_clusters': G
    }
    
    return vcov, vcov_meta


def compute_twoway_cluster_vcov(
    bread: np.ndarray,
    context: VcovContext,
    meat_1: np.ndarray,
    G1: int,
    meat_2: np.ndarray,
    G2: int,
    meat_12: np.ndarray,
    G12: int,
    ssc_config: Optional[SSCConfig] = None,
    is_iv: bool = False,
    tXZ: Optional[np.ndarray] = None,
    tZZinv: Optional[np.ndarray] = None,
    tZX: Optional[np.ndarray] = None,
    slice_indices: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute two-way CRV1 variance via Cameron-Gelbach-Miller (2011):

        V = V_{c1} + V_{c2} - V_{c1 cap c2}.

    With ``Gdf='min'`` (the default), all three terms use ``G = min(G1, G2)``.
    With ``Gdf='conventional'``, each term uses its own cluster count ``G_m``.
    Negative eigenvalues beyond floating-point noise trigger a ``UserWarning``
    and are clamped to zero.
    """
    if min(G1, G2) < 2:
        raise ValueError(
            "Two-way cluster-robust standard errors require at least 2 clusters in each dimension."
        )
    if ssc_config is None:
        ssc_config = SSCConfig.default()
    if ssc_config.Gdf != "min" and G12 < 2:
        raise ValueError(
            "Two-way cluster-robust standard errors require at least 2 intersection clusters."
        )

    if ssc_config.Gdf == "min":
        g_eff = min(G1, G2)
        ssc, dfk, dft = compute_ssc(ssc_config, context, G=g_eff, vcov_type="CRV", vcov_sign=1)
        meat = ssc * (meat_1 + meat_2 - meat_12)
        ssc_terms = (ssc, ssc, -ssc)
    else:
        ssc1, dfk, _ = compute_ssc(ssc_config, context, G=G1, vcov_type="CRV", vcov_sign=1)
        ssc2, _, _ = compute_ssc(ssc_config, context, G=G2, vcov_type="CRV", vcov_sign=1)
        ssc12, _, _ = compute_ssc(ssc_config, context, G=G12, vcov_type="CRV", vcov_sign=-1)
        meat = ssc1 * meat_1 + ssc2 * meat_2 + ssc12 * meat_12
        ssc = ssc1
        ssc_terms = (ssc1, ssc2, ssc12)
        dft = min(G1, G2) - 1

    # Same meats added with absolute weights: a positive scale for each coefficient
    abs_meat = (
        abs(ssc_terms[0]) * meat_1 + abs(ssc_terms[1]) * meat_2 + abs(ssc_terms[2]) * meat_12
    )
    if is_iv and tXZ is not None and tZZinv is not None and tZX is not None:
        meat = tXZ @ tZZinv @ meat @ tZZinv @ tZX
        abs_meat = tXZ @ tZZinv @ abs_meat @ tZZinv @ tZX

    vcov = bread @ meat @ bread
    vcov = 0.5 * (vcov + vcov.T)
    scale_var = np.diag(bread @ abs_meat @ bread)
    if slice_indices is not None:
        idx = np.asarray(slice_indices, dtype=int)
        vcov = vcov[np.ix_(idx, idx)]
        scale_var = scale_var[idx]

    if np.all(np.isfinite(vcov)):
        eigvals, eigvecs = np.linalg.eigh(vcov)
        min_eig = float(np.min(eigvals)) if eigvals.size else 0.0
        # Unit-free: judge negativity after scaling out each regressor's units
        d = np.sqrt(np.where(scale_var > 0, scale_var, 1.0))
        if vcov.size and np.linalg.eigvalsh(vcov / np.outer(d, d))[0] < -1e-10:
            warnings.warn(
                "Two-way cluster variance-covariance matrix is not positive semi-definite; "
                "negative eigenvalues have been clamped to zero.",
                UserWarning,
                stacklevel=2,
            )
        if min_eig < 0.0:
            eigvals = np.maximum(eigvals, 0.0)
            vcov = (eigvecs * eigvals) @ eigvecs.T
            vcov = 0.5 * (vcov + vcov.T)

    vcov_meta = {
        'ssc': ssc,
        'ssc_terms': ssc_terms,
        'dfk': dfk,
        'dft': dft,
        'vcov_type': 'cluster',
        'vcov_type_detail': 'CRV1',
        'n_clusters': min(G1, G2),
        'n_clusters_by_var': [G1, G2],
        'n_clusters_intersection': G12,
    }
    return vcov, vcov_meta


# ============================================================================
# Helper: Aggregate scores by cluster
# ============================================================================

def _cluster_pair_ids(ids1, ids2) -> np.ndarray:
    """Compact integer pair codes for two cluster vectors (avoids O(G1*G2) bincount)."""
    code1, _ = pd.factorize(np.asarray(ids1).reshape(-1), sort=False, use_na_sentinel=False)
    code2, u2 = pd.factorize(np.asarray(ids2).reshape(-1), sort=False, use_na_sentinel=False)
    g2_stride = len(u2)
    return code1.astype(np.int64) * g2_stride + code2.astype(np.int64)


def compute_cluster_scores(
    scores: np.ndarray,
    cluster_ids: np.ndarray,
    sort: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Aggregate scores by cluster.
    
    Parameters
    ----------
    scores : np.ndarray
        Score matrix (n, k)
    cluster_ids : np.ndarray
        Cluster identifiers (n,)
    sort : bool
        Sort cluster rows by identifier order (default ``True``). Pass ``False``
        when only ``S.T @ S`` is needed.
        
    Returns
    -------
    Tuple[np.ndarray, int]
        (cluster_scores (G, k), G)
    """
    ids = np.asarray(cluster_ids).reshape(-1)
    if len(ids) != len(scores):
        raise ValueError("cluster_ids and scores must have the same number of rows")
    dtype = np.result_type(scores, float)
    if len(ids) == 0:
        return np.empty((0, scores.shape[1]), dtype=dtype), 0
    codes, uniques = pd.factorize(ids, sort=sort, use_na_sentinel=False)
    G = len(uniques)
    if scores.shape[1] == 0:
        return np.empty((G, 0), dtype=dtype), G
    cluster_scores = np.column_stack([
        np.bincount(codes, weights=np.asarray(scores[:, j], dtype=dtype), minlength=G)
        for j in range(scores.shape[1])
    ]).astype(dtype, copy=False)
    
    return cluster_scores, G


# ============================================================================
# Public API Exports
# ============================================================================

__all__ = [
    # Configuration classes
    'SSCConfig',
    'VcovContext',
    'VcovSpec',
    
    # Exceptions
    'VcovTypeNotSupportedError',
    
    # Parsing functions
    'parse_vcov_specification',
    
    # Core computation functions
    'compute_ssc',
    'compute_iid_vcov',
    'compute_hetero_vcov',
    'compute_cluster_vcov',
    'compute_twoway_cluster_vcov',
    
    # Helper functions
    'compute_cluster_scores',
]
