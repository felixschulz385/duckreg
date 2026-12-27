"""
.. include:: ../README.md
"""

from ._version import __version__, get_version, get_version_info
from .duckreg import duckreg, SEMethod
from .utils.api import FEMethod
from .estimators import DuckRegression, DuckMediation
from .core.results import RegressionResults, FirstStageResults, ModelSummary, MediationResults, MediationEffects

__all__ = [
    # Version
    "__version__",
    "get_version",
    "get_version_info",
    # High-level API
    "duckreg",
    "SEMethod",
    "FEMethod",
    # Estimators
    "DuckRegression",
    "DuckMediation",
    # Result containers
    "RegressionResults",
    "FirstStageResults",
    "ModelSummary",
    "MediationResults",
    "MediationEffects",
]
