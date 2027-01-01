"""Which standard errors to compute: parsing, validation and small-sample corrections (as pyfixest).

The formulas are in ``rust/core/src/vcov.rs``.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import asdict, dataclass

from .. import _core

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration Classes
# ============================================================================

@dataclass(frozen=True)
class SSCConfig:
    """Small-sample correction, with the names and defaults of ``pyfixest.ssc()``.

    Attributes
    ----------
    k_adj : bool
        Whether to multiply by (N-1)/(N-K), or N/(N-K) for robust errors
    k_fixef : str
        Which levels of the fixed effects K counts: "nonnested", "full" or "none"
    G_adj : bool
        Whether to multiply clustered variances by G/(G-1)
    G_df : str
        G with several cluster terms: "min" (the smallest) or "conventional" (each its own)
    """
    k_adj: bool = True
    k_fixef: str = "nonnested"
    G_adj: bool = True
    G_df: str = "min"

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "SSCConfig":
        """Fill in the defaults; the core checks names and values."""
        options = json.dumps({"ssc": {} if d is None else d})
        return cls(**json.loads(_core.model_spec("y ~ 1", options))["ssc"])

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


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
    ssc: SSCConfig = SSCConfig()
    terms: Tuple[Tuple[str, ...], ...] = ()  # column names per term
    # with near(), dist() or their shorthands: the text as given, which the core reads again with ``panel``
    raw_text: Optional[str] = None
    value_columns: Tuple[str, ...] = ()  # the columns of near() and dist()

    @classmethod
    def build(
        cls,
        vcov: str | Dict[str, str],
        ssc: Optional[Dict[str, Any]] = None,
        has_fixef: bool = False,
        is_iv: bool = False,
        has_cluster_col: bool = False,
        panel: Optional[str] = None,
    ) -> "VcovSpec":
        """
        Parse vcov into a validated VcovSpec.
        This is the single place where validation and defaulting happens.
        Raises VcovTypeNotSupportedError, TypeError, or ValueError on invalid input.
        """
        vcov_type, vcov_detail, is_clustered, cluster_vars, terms, value_columns = _parse_vcov(
            vcov, has_fixef=has_fixef, is_iv=is_iv, has_cluster_col=has_cluster_col, panel=panel,
        )
        return cls(
            vcov_type=vcov_type,
            vcov_detail=vcov_detail,
            is_clustered=is_clustered,
            cluster_vars=cluster_vars,
            ssc=SSCConfig.from_dict(ssc),
            terms=terms,
            raw_text=_to_vcov_text(vcov) if value_columns else None,
            value_columns=value_columns,
        )

    @property
    def formula(self) -> str:
        """Canonical vcov text for the Rust model_spec builder."""
        return self.raw_text or _format_vcov(self.vcov_detail, self.terms)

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
    panel: Optional[str] = None,
) -> tuple[str, str, bool, List[str] | None, Tuple[Tuple[str, ...], ...], Tuple[str, ...]]:
    text = _to_vcov_text(vcov)
    if has_cluster_col and isinstance(vcov, str) and vcov.strip() == "CRV1":
        return "CRV", "CRV1", True, None, (), ()
    try:
        parsed = json.loads(_core.parse_vcov(text, panel))
    except NotImplementedError as exc:
        raise VcovTypeNotSupportedError(str(exc)) from None

    method = parsed["method"]
    terms = tuple(tuple(t) for t in parsed["terms"])

    if method == "iid":
        return "iid", "iid", False, None, (), ()
    if method == "none":
        return "none", "none", False, None, (), ()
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
        return "hetero", method, False, None, (), ()
    if method == "CRV1":
        near, dist = parsed.get("near"), parsed.get("dist")
        labels = [list(t) for t in terms]
        if near:
            lag = "" if near["lag"] is None else f", {near['lag']}"
            for i in near["terms"]:
                labels[i].append(f"near({near['time']}{lag})")
        if dist:
            for i in dist["terms"]:
                labels[i].append(f"dist({dist['lat']}, {dist['lon']}, {dist['km']:.15g})")
        cluster_vars = ["^".join(t) for t in labels] or None
        value_columns = ((near["time"],) if near else ()) + ((dist["lat"], dist["lon"]) if dist else ())
        return "CRV", "CRV1", True, cluster_vars, terms, value_columns
    raise ValueError(f"Unknown vcov type '{method}'.")


def parse_vcov_specification(
    vcov: str | Dict[str, str],
    has_fixef: bool = False,
    is_iv: bool = False,
    has_cluster_col: bool = False,
) -> tuple[str, str, bool, List[str] | None]:
    """Parse a vcov string or dict via the Rust parser."""
    vcov_type, vcov_detail, is_clustered, cluster_vars, _, _ = _parse_vcov(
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
