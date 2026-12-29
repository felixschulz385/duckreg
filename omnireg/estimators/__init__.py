"""Estimators package for omnireg

Architecture follows OOP best practices:
- base.py: Abstract base class for all estimators
- core/results.py: Data containers (Single Responsibility)
- core/vcov.py: Bootstrap and variance-covariance computation (DRY)
- core/engines: array and DuckDB engines
- utils/summary.py: Unified formatting for regression and 2SLS results
- linear.py: Pipeline shared by all estimators, with mediation on the Python engines
- compiled.py: OLS, fixed effects and 2SLS in the Rust core
- Duck2SLS.py: IV/2SLS estimator
- DuckMediation.py: Parallel mediation estimator on that pipeline
"""

# Base classes and constants
from .base import DuckEstimator, SEMethod

# Result containers
from ..core.results import RegressionResults, FirstStageResults, ModelSummary

# Unified summary formatting
from ..utils.summary import format_summary

# Concrete estimators
from .DuckRegression import DuckRegression
from .Duck2SLS import Duck2SLS
from .DuckFE import DuckFE
from .DuckMediation import DuckMediation

__all__ = [
    # Base classes
    'DuckEstimator',
    'SEMethod',
    # Results
    'RegressionResults',
    'FirstStageResults',
    'ModelSummary',
    # Summary utilities
    'format_summary',
    # Estimators
    'DuckRegression',
    'Duck2SLS',
    'DuckFE',
    'DuckMediation',
]
