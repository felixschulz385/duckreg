"""Which standard errors to compute: parsing, validation and small-sample corrections (as pyfixest).

The formulas are in ``rust/core/src/vcov.rs``.
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, Any, Optional, List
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


@dataclass(frozen=True)
class VcovSpec:
    """
    Fully-parsed, validated vcov specification.
    Created ONCE at the ols() API boundary.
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
        legacy callers; the high-level ``ols()`` API no longer exposes it.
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
# Public API Exports
# ============================================================================

__all__ = [
    # Configuration classes
    'SSCConfig',
    'VcovSpec',
    
    # Exceptions
    'VcovTypeNotSupportedError',
    
    # Parsing functions
    'parse_vcov_specification',
]
