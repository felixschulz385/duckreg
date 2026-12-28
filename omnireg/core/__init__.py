"""
Core computational utilities for omnireg.

This package contains low-level helpers for:
- Linear algebra operations with numerical stability
- Variance-covariance computation
"""

from .linalg import safe_solve, safe_inv
from .vcov import (
    SSCConfig,
    VcovContext,
    VcovTypeNotSupportedError,
    parse_vcov_specification,
    compute_ssc,
    compute_iid_vcov,
    compute_hetero_vcov,
    compute_cluster_vcov,
    compute_twoway_cluster_vcov,
)

__all__ = [
    # Linear algebra
    'safe_solve',
    'safe_inv',
    # VCOV - Configuration
    'SSCConfig',
    'VcovContext',
    # VCOV - Exceptions
    'VcovTypeNotSupportedError',
    # VCOV - Parsing
    'parse_vcov_specification',
    # VCOV - Core functions
    'compute_ssc',
    'compute_iid_vcov',
    'compute_hetero_vcov',
    'compute_cluster_vcov',
    'compute_twoway_cluster_vcov',
]
