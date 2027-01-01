"""
.. include:: ../README.md
"""

from ._version import __version__, get_version, get_version_info
from .api import ols, SEMethod
from .utils.api import FEMethod
from .estimators import DuckRegression, DuckMediation
from .core.results import RegressionResults, LocalProjections, FirstStageResults, ModelSummary, MediationResults, MediationEffects

__all__ = [
    # Version
    "__version__",
    "get_version",
    "get_version_info",
    # High-level API
    "ols",
    "SEMethod",
    "FEMethod",
    # Estimators
    "DuckRegression",
    "DuckMediation",
    # Result containers
    "RegressionResults",
    "LocalProjections",
    "FirstStageResults",
    "ModelSummary",
    "MediationResults",
    "MediationEffects",
]
