"""Which standard errors to compute: parsing, validation and small-sample corrections (as pyfixest).

The formulas are in ``rust/core/src/vcov.rs``.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass

from .. import _core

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
    vcov_type: str                     # broad: 'iid' | 'hetero' | 'CRV' | 'none'
    vcov_detail: str                   # specific: 'iid' | 'hetero' | 'HC1' | 'HC2' | 'HC3' | 'CRV1' | 'none'
    is_clustered: bool
    cluster_vars: Optional[List[str]]  # simplified terms, e.g. ['firm^year', 'state']; None if not clustered
    ssc: SSCConfig                     # resolved, non-None SSCConfig
    terms: Tuple[Tuple[str, ...], ...] = ()  # column names per term

    @classmethod
    def build(
        cls,
        vcov: str | Dict[str, str],
        ssc_config: Optional[Dict[str, Any]] = None,
        has_fixef: bool = False,
        is_iv: bool = False,
        has_cluster_col: bool = False,
    ) -> "VcovSpec":
        """
        Parse vcov into a validated VcovSpec.
        This is the single place where validation and defaulting happens.
        Raises VcovTypeNotSupportedError, TypeError, or ValueError on invalid input.

        When ``ssc_config`` is *None* (the default), SSC settings are
        auto-determined from formula properties via ``SSCConfig.for_formula()``.
        Pass an explicit ``ssc_config`` only for component-level testing or
        legacy callers; the high-level ``ols()`` API no longer exposes it.
        """
        vcov_type, vcov_detail, is_clustered, cluster_vars, terms = _parse_vcov(
            vcov, has_fixef=has_fixef, is_iv=is_iv, has_cluster_col=has_cluster_col,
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
            terms=terms,
        )

    @property
    def formula(self) -> str:
        """Canonical vcov text for the Rust model_spec builder."""
        return _format_vcov(self.vcov_detail, self.terms)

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

def _to_vcov_text(vcov: str | Dict[str, str]) -> str:
    if isinstance(vcov, str):
        return vcov
    if isinstance(vcov, dict):
        if len(vcov) != 1:
            raise TypeError("vcov dict must have exactly one entry, e.g. {'CRV1': 'firm + year'}")
        method, rhs = next(iter(vcov.items()))
        if not isinstance(method, str) or not isinstance(rhs, str):
            raise TypeError("vcov dict key and value must be strings")
        return f"{method} ~ {rhs}"
    raise TypeError("vcov must be a string or a dict like {'CRV1': 'firm + year'}")


def _format_vcov(method: str, terms: Tuple[Tuple[str, ...], ...]) -> str:
    if not terms:
        return method

    def _quote(name: str) -> str:
        if any(ch in name for ch in "+^~()") or name != name.strip():
            return f"`{name}`"
        return name

    rhs = " + ".join("^".join(_quote(c) for c in term) for term in terms)
    return f"{method} ~ {rhs}"


def _parse_vcov(
    vcov: str | Dict[str, str],
    has_fixef: bool = False,
    is_iv: bool = False,
    has_cluster_col: bool = False,
) -> tuple[str, str, bool, List[str] | None, Tuple[Tuple[str, ...], ...]]:
    text = _to_vcov_text(vcov)
    if has_cluster_col and isinstance(vcov, str) and vcov.strip() == "CRV1":
        return "CRV", "CRV1", True, None, ()
    try:
        parsed = json.loads(_core.parse_vcov(text))
    except NotImplementedError as exc:
        raise VcovTypeNotSupportedError(str(exc)) from None

    method = parsed["method"]
    terms = tuple(tuple(t) for t in parsed["terms"])

    if method == "iid":
        return "iid", "iid", False, None, ()
    if method == "none":
        return "none", "none", False, None, ()
    if method in ("hetero", "HC1", "HC2", "HC3"):
        if method in ("HC2", "HC3"):
            if has_fixef:
                raise VcovTypeNotSupportedError(
                    f"{method} standard errors are not supported for "
                    "regressions with fixed effects."
                )
            if is_iv:
                raise VcovTypeNotSupportedError(
                    f"{method} standard errors are not supported for IV regressions."
                )
        return "hetero", method, False, None, ()
    if method == "CRV1":
        cluster_vars = ["^".join(t) for t in terms] or None
        return "CRV", "CRV1", True, cluster_vars, terms
    raise ValueError(f"Unknown vcov type '{method}'.")


def parse_vcov_specification(
    vcov: str | Dict[str, str],
    has_fixef: bool = False,
    is_iv: bool = False,
    has_cluster_col: bool = False,
) -> tuple[str, str, bool, List[str] | None]:
    """Parse a vcov string or dict via the Rust parser."""
    vcov_type, vcov_detail, is_clustered, cluster_vars, _ = _parse_vcov(
        vcov, has_fixef=has_fixef, is_iv=is_iv, has_cluster_col=has_cluster_col,
    )
    return vcov_type, vcov_detail, is_clustered, cluster_vars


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
