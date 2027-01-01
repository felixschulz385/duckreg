"""
Result containers for regression output.

This module follows Single Responsibility Principle - contains only
data containers for storing regression results.

All result containers include omnireg version information for reproducibility.
When bugs are discovered, results from affected versions can be identified.
"""

import json
import math

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

from .. import _core
from .._version import __version__


def _get_timestamp() -> str:
    """Get current ISO timestamp."""
    return datetime.now().isoformat()


@dataclass
class RegressionResults:
    """Container for regression results with computed statistics.
    
    Includes version information for result tracking and reproducibility.
    """
    coefficients: np.ndarray
    coef_names: List[str]
    vcov: Optional[np.ndarray] = None
    n_obs: Optional[int] = None
    n_compressed: Optional[int] = None
    se_type: Optional[str] = None
    df_t: Optional[int] = None
    dropped_collinear: List[str] = field(default_factory=list)
    factor_terms: Dict[str, List[str]] = field(default_factory=dict)
    # rmse, r2, adj_r2, loglik, aic, bic; with fixed effects also within_r2 and adj_within_r2.
    # 2SLS has no loglik, aic and bic. Empty for Mundlak
    fit_stats: Dict[str, float] = field(default_factory=dict)
    # sunab() and etwfe(): "att" and "cohort", each with names, coefficients and std_errors
    aggregates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Version and timestamp for reproducibility
    omnireg_version: str = field(default_factory=lambda: __version__)
    computed_at: str = field(default_factory=_get_timestamp)
    
    @property
    def std_errors(self) -> Optional[np.ndarray]:
        if self.vcov is None:
            return None
        return np.sqrt(np.maximum(np.diag(self.vcov), 0.0))
    
    @property
    def t_stats(self) -> Optional[np.ndarray]:
        se = self.std_errors
        if se is None:
            return None
        coef = self.coefficients.flatten()
        out = np.full_like(coef, np.nan, dtype=float)
        valid = np.isfinite(se) & (se > 0)
        np.divide(coef, se, out=out, where=valid)
        return out

    def _crit(self, level: float) -> float:
        from scipy import stats
        if not 0 < level < 1:
            raise ValueError(f"level must be between 0 and 1, got {level!r}")
        upper = (1 + level) / 2
        if self.df_t is not None:
            if self.df_t <= 0:
                return float("nan")
            return float(stats.t.ppf(upper, self.df_t))
        return float(stats.norm.ppf(upper))

    @property
    def _crit_95(self) -> float:
        return self._crit(0.95)
    
    @property
    def p_values(self) -> Optional[np.ndarray]:
        t = self.t_stats
        if t is None:
            return None
        from scipy import stats
        if self.df_t is not None:
            if self.df_t <= 0:
                return np.full_like(t, np.nan, dtype=float)
            return 2 * stats.t.sf(np.abs(t), self.df_t)
        return 2 * stats.norm.sf(np.abs(t))
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame"""
        data = {'coefficient': self.coefficients.flatten()}
        if self.std_errors is not None:
            crit = self._crit_95
            data['std_error'] = self.std_errors
            data['t_stat'] = self.t_stats
            data['p_value'] = self.p_values
            data['ci_lower'] = self.coefficients.flatten() - crit * self.std_errors
            data['ci_upper'] = self.coefficients.flatten() + crit * self.std_errors
        return pd.DataFrame(data, index=self.coef_names)
    
    def to_tidy_df(self) -> pd.DataFrame:
        """Convert to tidy (long format) DataFrame.
        
        Each coefficient becomes a row with variable name, estimate, and stats.
        Useful for plotting and data analysis.
        
        Returns:
            DataFrame with columns: variable, estimate, std_error, t_stat, p_value, ci_lower, ci_upper
        """
        data = {
            'variable': self.coef_names,
            'estimate': self.coefficients.flatten(),
        }
        if self.std_errors is not None:
            crit = self._crit_95
            data['std_error'] = self.std_errors
            data['t_stat'] = self.t_stats
            data['p_value'] = self.p_values
            data['ci_lower'] = self.coefficients.flatten() - crit * self.std_errors
            data['ci_upper'] = self.coefficients.flatten() + crit * self.std_errors
        return pd.DataFrame(data)

    def tidy(self) -> pd.DataFrame:
        """Return coefficient results as a tidy DataFrame."""
        return self.to_tidy_df()

    def coef(self) -> pd.Series:
        """Return coefficient estimates indexed by variable name."""
        return pd.Series(self.coefficients.flatten(), index=self.coef_names, name="estimate")

    def se(self) -> pd.Series:
        """Return standard errors indexed by variable name."""
        if self.std_errors is None:
            return pd.Series(dtype=float, name="std_error")
        return pd.Series(self.std_errors, index=self.coef_names, name="std_error")

    def tstat(self) -> pd.Series:
        """Return t-statistics indexed by variable name."""
        if self.t_stats is None:
            return pd.Series(dtype=float, name="t_stat")
        return pd.Series(self.t_stats, index=self.coef_names, name="t_stat")

    def pvalue(self) -> pd.Series:
        """Return p-values indexed by variable name."""
        if self.p_values is None:
            return pd.Series(dtype=float, name="p_value")
        return pd.Series(self.p_values, index=self.coef_names, name="p_value")

    def confint(self, level: float = 0.95) -> pd.DataFrame:
        """Return confidence intervals indexed by variable name."""
        crit = self._crit(level)
        if self.std_errors is None:
            return pd.DataFrame(columns=["ci_lower", "ci_upper"], index=self.coef_names)
        values = np.column_stack(
            [
                self.coefficients.flatten() - crit * self.std_errors,
                self.coefficients.flatten() + crit * self.std_errors,
            ]
        )
        return pd.DataFrame(values, index=self.coef_names, columns=["ci_lower", "ci_upper"])

    def test(self, hypothesis: Optional[str] = None, level: float = 0.95) -> pd.DataFrame:
        """Test a linear or nonlinear null hypothesis on the fitted coefficients.

        Returns a one-row DataFrame with columns ``hypothesis``, ``estimate``,
        ``std_error``, ``statistic``, ``df1``, ``df2``, ``p_value``, ``ci_lower``,
        and ``ci_upper``. ``statistic`` is a t-statistic for one restriction and
        an F-statistic for several (for which ``estimate``, ``std_error``, and
        the interval are NaN). Without ``hypothesis``, all non-intercept
        coefficients are tested jointly.
        """
        from scipy import stats

        crit = self._crit(level)
        if hypothesis is not None and not isinstance(hypothesis, str):
            raise TypeError(f"hypothesis must be a string or None, got {type(hypothesis).__name__}")
        clean = lambda x: float(x) if math.isfinite(float(x)) else None
        req = {
            "hypothesis": hypothesis,
            "coef_names": list(self.coef_names),
            "coefficients": [clean(v) for v in self.coefficients.flatten()],
            "vcov": None if self.vcov is None else [[clean(v) for v in row] for row in self.vcov],
            "factor_terms": {k: list(v) for k, v in self.factor_terms.items()},
            "dropped_collinear": list(self.dropped_collinear),
        }
        res = json.loads(_core.test_coef(json.dumps(req, allow_nan=False)))
        df1 = int(res["df1"])
        df2 = self.df_t
        stat = np.nan if res["statistic"] is None else float(res["statistic"])
        if df1 == 1:
            est = float(res["estimate"])
            se = float(res["std_error"])
            if not math.isfinite(stat):
                p_val = np.nan
            elif df2 is None:
                p_val = float(2 * stats.norm.sf(abs(stat)))
            elif df2 <= 0:
                p_val = np.nan
            else:
                p_val = float(2 * stats.t.sf(abs(stat), df2))
            lo, hi = est - crit * se, est + crit * se
        else:
            est = se = lo = hi = np.nan
            if not math.isfinite(stat):
                p_val = np.nan
            elif df2 is None:
                p_val = float(stats.chi2.sf(df1 * stat, df1))
            elif df2 <= 0:
                p_val = np.nan
            else:
                p_val = float(stats.f.sf(stat, df1, df2))
        return pd.DataFrame([{
            "hypothesis": "all coefficients = 0" if hypothesis is None else hypothesis,
            "estimate": est,
            "std_error": se,
            "statistic": stat,
            "df1": df1,
            "df2": np.nan if df2 is None else df2,
            "p_value": p_val,
            "ci_lower": lo,
            "ci_upper": hi,
        }])
    
    def aggregate(self, by: str = "att") -> pd.DataFrame:
        """Average the effects of ``sunab()`` or ``etwfe()`` in another way, without a new fit.

        ``"att"`` is the average effect on the treated, ``"cohort"`` gives one
        average per cohort, both over the periods from the treatment on.
        ``"period"`` returns the reported averages by relative period. The
        columns are those of ``tidy()``.
        """
        if not self.aggregates:
            raise ValueError("aggregate() needs a model with sunab() or etwfe(), such as 'y ~ sunab(cohort, year) | firm + year'")
        if by == "period":
            key = next(k for k in self.factor_terms if k.startswith(("sunab(", "etwfe(")))
            table = self.tidy()
            return table[table["variable"].isin(self.factor_terms[key])].reset_index(drop=True)
        if by not in self.aggregates:
            raise ValueError(f"by must be 'att', 'cohort' or 'period', got {by!r}")
        found = self.aggregates[by]
        ses = found["std_errors"]
        return RegressionResults(
            np.array(found["coefficients"], dtype=float),
            found["names"],
            vcov=None if ses is None else np.diag(np.square(np.array(ses, dtype=float))),
            df_t=self.df_t,
        ).tidy()

    def to_string(self, precision: int = 4) -> str:
        """Generate a printable text summary of results.
        
        Args:
            precision: Number of decimal places to display
            
        Returns:
            Formatted string suitable for printing/console output
        """
        lines = []
        lines.append("=" * 80)
        lines.append("REGRESSION RESULTS")
        lines.append("=" * 80)
        
        if self.n_obs is not None:
            lines.append(f"Number of observations: {self.n_obs:,}")
        if self.n_compressed is not None:
            lines.append(f"Compressed rows: {self.n_compressed:,}")
        if self.se_type is not None:
            lines.append(f"Standard error type: {self.se_type}")
        
        lines.append("-" * 80)
        
        # Build results table
        from ..utils.summary import format_coef_table

        lines.extend(
            format_coef_table(
                coef_names=self.coef_names,
                coefs=self.coefficients.flatten(),
                ses=self.std_errors,
                t_stats=self.t_stats,
                p_vals=self.p_values,
                precision=precision,
            )
        )
        if self.std_errors is not None:
            lines.append("Significance codes: *** p<0.001, ** p<0.01, * p<0.05, . p<0.10")
        if self.dropped_collinear:
            lines.append(f"Dropped (collinear): {', '.join(self.dropped_collinear)}")
        if self.fit_stats:
            from ..utils.summary import format_fit_stats

            lines.append(format_fit_stats(self.fit_stats, precision))
        
        lines.append("=" * 80)
        return "\n".join(lines)
    
    def print_summary(self, precision: int = 4):
        """Print regression results summary to console.
        
        Args:
            precision: Number of decimal places to display
        """
        print(self.to_string(precision=precision))

    def to_dict(self) -> Dict[str, Any]:
        """Convert to exhaustive dictionary for JSON serialization.
        
        Includes all information needed to reconstruct results and track provenance:
        - Coefficient estimates and names
        - Sample size information
        - Variance-covariance matrix and derived statistics
        - Version information for reproducibility
        
        Returns:
            Dictionary with all result data, suitable for JSON storage
        """
        result = {
            # Versioning for reproducibility
            'omnireg_version': self.omnireg_version,
            'computed_at': self.computed_at,
            # Core results
            'coefficients': self.coefficients.flatten().tolist(),
            'coef_names': self.coef_names,
            'n_obs': self.n_obs,
            'n_compressed': self.n_compressed,
            'fit_stats': dict(self.fit_stats),
        }
        if self.vcov is not None:
            crit = self._crit_95
            result.update({
                'vcov': self.vcov.tolist(),
                'std_errors': self.std_errors.tolist(),
                't_statistics': self.t_stats.tolist(),
                'p_values': self.p_values.tolist(),
                'se_type': self.se_type,
                'df_t': self.df_t,
                # Confidence intervals
                'ci_lower': (self.coefficients.flatten() - crit * self.std_errors).tolist(),
                'ci_upper': (self.coefficients.flatten() + crit * self.std_errors).tolist(),
            })
        if self.dropped_collinear:
            result['dropped_collinear'] = list(self.dropped_collinear)
        if self.factor_terms:
            result['factor_terms'] = {k: list(v) for k, v in self.factor_terms.items()}
        if self.aggregates:
            result['aggregates'] = self.aggregates
        return result


@dataclass
class LocalProjections:
    """The fits of an outcome ``lp(y, 0:5)``, one per horizon."""

    fits: Dict[int, Any]  # horizon -> fitted model

    def tidy(self) -> pd.DataFrame:
        """The coefficients of all fits, with the horizon in the first column."""
        tables = [fit.tidy() for fit in self.fits.values()]
        for horizon, table in zip(self.fits, tables):
            table.insert(0, "horizon", horizon)
        return pd.concat(tables, ignore_index=True)

    def summary(self, precision: int = 4) -> str:
        """The same table as text."""
        return self.tidy().to_string(index=False, float_format=f"%.{precision}f")

    def close(self) -> None:
        """Release the resources of every fit."""
        for fit in self.fits.values():
            fit.close()


@dataclass
class FirstStageResults:
    """Container for first-stage regression results with instrument diagnostics.
    
    Includes version information inherited from underlying RegressionResults.
    """
    endog_var: str
    results: RegressionResults
    instrument_names: List[str]
    
    # joint significance of the instruments; None if their covariance matrix is not usable
    f_statistic: Optional[float] = None
    
    @property
    def omnireg_version(self) -> str:
        """Get omnireg version from underlying results."""
        return self.results.omnireg_version
    
    @property
    def computed_at(self) -> str:
        """Get computation timestamp from underlying results."""
        return self.results.computed_at
    
    @property
    def coefficients(self) -> np.ndarray:
        return self.results.coefficients
    
    @property
    def coef_names(self) -> List[str]:
        return self.results.coef_names
    
    @property
    def vcov(self) -> Optional[np.ndarray]:
        return self.results.vcov
    
    @property
    def n_obs(self) -> Optional[int]:
        return self.results.n_obs
    
    @property
    def f_pvalue(self) -> Optional[float]:
        if self.f_statistic is None:
            return None
        df2 = self.results.df_t
        if df2 is None or df2 <= 0:
            return float("nan")
        from scipy import stats
        n_inst = sum(name in self.instrument_names for name in self.coef_names)
        return float(stats.f.sf(self.f_statistic, n_inst, df2))
    
    @property
    def is_weak_instrument(self) -> Optional[bool]:
        """Check if F < 10 (Stock-Yogo rule of thumb)"""
        f = self.f_statistic
        return f < 10 if f is not None else None
    
    def get_instrument_stats(self) -> Dict[str, Dict[str, float]]:
        """Get individual instrument coefficient statistics"""
        if self.vcov is None:
            return {}
        
        coefs = self.coefficients.flatten()
        se = self.results.std_errors
        t_stats = self.results.t_stats
        p_vals = self.results.p_values
        
        stats = {}
        for i, name in enumerate(self.coef_names):
            if name in self.instrument_names:
                stats[name] = {
                    'coefficient': float(coefs[i]),
                    'std_error': float(se[i]),
                    't_statistic': float(t_stats[i]),
                    'p_value': float(p_vals[i]),
                }
        return stats
    
    def to_tidy_df(self) -> pd.DataFrame:
        """Convert to tidy (long format) DataFrame with instrument flags.
        
        Returns:
            DataFrame with columns: variable, estimate, std_error, t_stat, p_value, 
                                    ci_lower, ci_upper, is_instrument
        """
        df = self.results.to_tidy_df()
        df['is_instrument'] = df['variable'].isin(self.instrument_names)
        return df

    def test(self, hypothesis: Optional[str] = None, level: float = 0.95) -> pd.DataFrame:
        """Test a hypothesis on the first-stage coefficients."""
        return self.results.test(hypothesis, level)
    
    def to_string(self, precision: int = 4) -> str:
        """Generate a printable text summary of first-stage results.
        
        Args:
            precision: Number of decimal places to display
            
        Returns:
            Formatted string suitable for printing/console output
        """
        lines = []
        lines.append("=" * 80)
        lines.append(f"FIRST STAGE RESULTS: {self.endog_var}")
        lines.append("=" * 80)
        
        # Instrument diagnostics
        f_stat = self.f_statistic
        f_pval = self.f_pvalue
        lines.append(
            f"F-statistic: {f_stat:.{precision}f}" if f_stat is not None else "F-statistic: N/A"
        )
        lines.append(
            f"P-value: {f_pval:.{precision}f}" if f_pval is not None else "P-value: N/A"
        )
        if self.is_weak_instrument is not None:
            status = "WEAK (F < 10)" if self.is_weak_instrument else "Strong"
            lines.append(f"Instrument strength: {status}")
        
        lines.append("-" * 80)
        lines.append(self.results.to_string(precision=precision).split("=" * 80)[2].strip("\n"))
        lines.append("=" * 80)
        
        return "\n".join(lines)
    
    def print_summary(self, precision: int = 4):
        """Print first-stage results summary to console.
        
        Args:
            precision: Number of decimal places to display
        """
        print(self.to_string(precision=precision))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to exhaustive dictionary for JSON serialization.
        
        Includes all information needed to reconstruct first-stage results:
        - All underlying regression results (with version info)
        - Instrument diagnostics (F-stat, weak instrument flag)
        - Individual instrument coefficient statistics
        
        Returns:
            Dictionary with all result data, suitable for JSON storage
        """
        return {
            'endogenous_variable': self.endog_var,
            **self.results.to_dict(),
            'instrument_names': self.instrument_names,
            'f_statistic': self.f_statistic,
            'f_pvalue': self.f_pvalue,
            'is_weak_instrument': self.is_weak_instrument,
            'instrument_statistics': self.get_instrument_stats(),
        }

@dataclass
class ModelSummary:
    """Standardized container for complete model output.
    
    This provides a consistent structure for all omnireg estimators,
    making it easy to:
    - Store and retrieve results
    - Compare results across specifications
    - Track provenance and identify buggy versions
    
    The structure is:
    - version_info: Package version and computation timestamp
    - model_spec: What was estimated (formula components)
    - sample_info: Observations and compression statistics  
    - coefficients: Point estimates and inference
    - first_stage: IV diagnostics (if applicable)
    """
    # Version tracking
    omnireg_version: str
    computed_at: str
    
    # Model specification
    estimator_type: str
    outcome_vars: List[str]
    covariate_vars: List[str]
    fe_cols: List[str]
    cluster_col: Optional[str]
    fe_method: Optional[str] = None
    
    # IV-specific (None for OLS)
    endogenous_vars: Optional[List[str]] = None
    instrument_vars: Optional[List[str]] = None
    exogenous_vars: Optional[List[str]] = None
    
    # Sample information
    n_obs: Optional[int] = None
    n_compressed: Optional[int] = None
    n_compression_base_rows: Optional[int] = None
    n_rows_dropped_singletons: Optional[int] = None
    
    # Results
    coefficients: Optional[Dict[str, Any]] = None
    first_stage: Optional[Dict[str, Any]] = None
    dropped_collinear: List[str] = field(default_factory=list)
    
    # IV diagnostics
    weak_instruments: Optional[bool] = None
    first_stage_f_stats: Optional[Dict[str, float]] = None
    
    @property
    def compression_ratio(self) -> Optional[float]:
        """Compute compression ratio (fraction of rows saved)."""
        denominator = self.n_compression_base_rows or self.n_obs
        if denominator and self.n_compressed:
            return 1 - self.n_compressed / denominator
        return None
    
    @property
    def is_iv(self) -> bool:
        """Check if this is an IV/2SLS model."""
        return self.endogenous_vars is not None and len(self.endogenous_vars) > 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with standardized structure.
        
        Output structure:
        {
            "version_info": {...},
            "model_spec": {...},
            "sample_info": {...},
            "coefficients": {...},
            "first_stage": {...}  # only for IV
        }
        """
        result = {
            "version_info": {
                "omnireg_version": self.omnireg_version,
                "computed_at": self.computed_at,
            },
            "model_spec": {
                "estimator_type": self.estimator_type,
                "outcome_vars": self.outcome_vars,
                "covariate_vars": self.covariate_vars,
                "fe_cols": self.fe_cols,
                "fe_method": self.fe_method,
                "cluster_col": self.cluster_col,
            },
            "sample_info": {
                "n_obs": self.n_obs,
                "n_compressed": self.n_compressed,
                "n_compression_base_rows": self.n_compression_base_rows,
                "n_rows_dropped_singletons": self.n_rows_dropped_singletons,
                "compression_ratio": self.compression_ratio,
            },
            "coefficients": self.coefficients,
        }
        
        # Add IV-specific fields
        if self.is_iv:
            result["model_spec"].update({
                "endogenous_vars": self.endogenous_vars,
                "instrument_vars": self.instrument_vars,
                "exogenous_vars": self.exogenous_vars,
            })
            result["first_stage"] = self.first_stage
            result["iv_diagnostics"] = {
                "weak_instruments": self.weak_instruments,
                "first_stage_f_stats": self.first_stage_f_stats,
            }
        if self.dropped_collinear:
            result["model_spec"]["dropped_collinear"] = list(self.dropped_collinear)
        return result
    
    @classmethod
    def from_estimator(cls, estimator) -> "ModelSummary":
        """Create ModelSummary from a fitted estimator.
        
        Works with DuckRegression, DuckFE, Duck2SLS, etc.
        """
        from .._version import __version__
        
        # Common fields
        eff_clusters = getattr(estimator, '_effective_cluster_cols', None)
        if eff_clusters:
            cluster_summary = " + ".join(eff_clusters)
        else:
            cluster_summary = getattr(estimator, 'cluster_col', None)
        kwargs = {
            "omnireg_version": __version__,
            "computed_at": _get_timestamp(),
            "estimator_type": estimator.estimator_type,
            "outcome_vars": getattr(estimator, 'outcome_vars', []),
            "covariate_vars": getattr(estimator, 'covariates', []),
            "fe_cols": getattr(estimator, 'fe_cols', []),
            "cluster_col": cluster_summary,
            "fe_method": getattr(estimator, 'fe_method', None),
            "n_obs": getattr(estimator, 'n_obs', None),
            "n_compressed": getattr(estimator, 'n_compressed_rows', None),
            "n_compression_base_rows": getattr(
                estimator,
                'n_compression_base_rows',
                getattr(estimator, 'n_obs', None),
            ),
            "n_rows_dropped_singletons": getattr(estimator, 'n_rows_dropped_singletons', None),
        }
        
        # Coefficients
        if hasattr(estimator, 'results') and estimator.results:
            kwargs["coefficients"] = estimator.results.to_dict()
            kwargs["dropped_collinear"] = list(
                getattr(estimator.results, 'dropped_collinear', []) or []
            )
        elif getattr(estimator, 'dropped_collinear', None):
            kwargs["dropped_collinear"] = list(estimator.dropped_collinear)
        
        # IV-specific
        if hasattr(estimator, 'endogenous_vars'):
            kwargs["endogenous_vars"] = estimator.endogenous_vars
            kwargs["instrument_vars"] = getattr(estimator, 'instrument_vars', [])
            kwargs["exogenous_vars"] = getattr(estimator, 'exogenous_vars', [])
            
            if hasattr(estimator, '_first_stage_results') and estimator._first_stage_results:
                kwargs["first_stage"] = {
                    endog: fs.to_dict() 
                    for endog, fs in estimator._first_stage_results.items()
                }
            
            if hasattr(estimator, 'has_weak_instruments'):
                kwargs["weak_instruments"] = estimator.has_weak_instruments()
            if hasattr(estimator, 'get_first_stage_f_stats'):
                kwargs["first_stage_f_stats"] = estimator.get_first_stage_f_stats()
        
        return cls(**kwargs)


# ============================================================================
# Mediation result containers
# ============================================================================

@dataclass
class MediationEffects:
    """Decomposed mediation effects with delta-method standard errors.

    All arrays are indexed by exposure (rows) and, where applicable, by
    mediator (columns).

    Parameters
    ----------
    exposure_names : List[str]
        Display names of the exposure variables X.
    mediator_names : List[str]
        Display names of the mediator variables M.
    direct : np.ndarray
        Direct effects of each exposure on Y,  shape ``(n_exposures,)``.
    direct_se : np.ndarray or None
        Standard errors of ``direct``.
    indirect : np.ndarray
        Specific indirect effects IE[j, k] = A_k[j] * B[k],
        shape ``(n_exposures, n_mediators)``.
    indirect_se : np.ndarray or None
        Delta-method SEs for ``indirect``.
    total_indirect : np.ndarray
        Total indirect effect per exposure = sum over mediators,
        shape ``(n_exposures,)``.
    total_indirect_se : np.ndarray or None
        Delta-method SEs for ``total_indirect``.
    total : np.ndarray
        Total effect = direct + total_indirect, shape ``(n_exposures,)``.
    total_se : np.ndarray or None
        Delta-method SEs for ``total``.
    """

    exposure_names: List[str]
    mediator_names: List[str]
    direct: np.ndarray
    direct_se: Optional[np.ndarray]
    indirect: np.ndarray          # shape (n_exp, n_med)
    indirect_se: Optional[np.ndarray]
    total_indirect: np.ndarray
    total_indirect_se: Optional[np.ndarray]
    total: np.ndarray
    total_se: Optional[np.ndarray]

    # ------------------------------------------------------------------ #
    # Tidy export                                                          #
    # ------------------------------------------------------------------ #

    def to_tidy_df(self) -> "pd.DataFrame":
        """Return tidy DataFrame with one row per effect estimate.

        Columns: ``effect_type``, ``exposure``, ``mediator`` (where
        applicable), ``estimate``, ``std_error``, ``z_stat``, ``p_value``,
        ``ci_lower``, ``ci_upper``.
        """
        from scipy import stats as _scipy_stats

        crit = float(_scipy_stats.norm.ppf(0.975))
        rows = []

        def _row(etype, exp, med, est, se):
            if se is not None and np.isfinite(se) and se > 0:
                z = est / se
                p = float(2 * _scipy_stats.norm.sf(abs(z)))
                lo, hi = est - crit * se, est + crit * se
            else:
                z = p = lo = hi = np.nan
            return {
                "effect_type": etype,
                "exposure": exp,
                "mediator": med,
                "estimate": float(est),
                "std_error": float(se) if se is not None else np.nan,
                "z_stat": z, "p_value": p,
                "ci_lower": lo, "ci_upper": hi,
            }

        for j, exp in enumerate(self.exposure_names):
            # Direct
            se_de = float(self.direct_se[j]) if self.direct_se is not None else None
            rows.append(_row("direct", exp, "", float(self.direct[j]), se_de))

            # Specific indirect
            for k, med in enumerate(self.mediator_names):
                se_ie = float(self.indirect_se[j, k]) if self.indirect_se is not None else None
                rows.append(_row("indirect", exp, med, float(self.indirect[j, k]), se_ie))

            # Total indirect
            se_tie = float(self.total_indirect_se[j]) if self.total_indirect_se is not None else None
            rows.append(_row("total_indirect", exp, "", float(self.total_indirect[j]), se_tie))

            # Total
            se_te = float(self.total_se[j]) if self.total_se is not None else None
            rows.append(_row("total", exp, "", float(self.total[j]), se_te))

        import pandas as _pd
        return _pd.DataFrame(rows)


@dataclass
class MediationResults:
    """Top-level result container for a fitted :class:`~omnireg.estimators.DuckMediation` model.

    Parameters
    ----------
    mediator_results : Dict[str, RegressionResults]
        Equation-level OLS results keyed by mediator column name.
    outcome_result : RegressionResults
        OLS result for the outcome equation.
    effects : MediationEffects or None
        Decomposed direct / indirect / total effects (``None`` when vcov
        has not yet been computed).
    n_obs : int
        Number of observations used.
    se_type : str or None
        Standard-error type label.
    """

    mediator_results: Dict[str, "RegressionResults"]
    outcome_result: "RegressionResults"
    effects: Optional[MediationEffects]
    n_obs: Optional[int]
    se_type: Optional[str]

    # ------------------------------------------------------------------ #
    # Convenience                                                          #
    # ------------------------------------------------------------------ #

    def equations_df(self) -> "pd.DataFrame":
        """Tidy DataFrame with one row per coefficient across all equations.

        Columns include ``equation``, ``variable``, ``estimate``,
        ``std_error``, ``t_stat``, ``p_value``, ``ci_lower``, ``ci_upper``.
        """
        import pandas as _pd
        frames = []
        # mediator equations
        for med_name, res in self.mediator_results.items():
            df = res.to_tidy_df()
            df.insert(0, "equation", f"mediator:{med_name}")
            frames.append(df)
        # outcome equation
        df_out = self.outcome_result.to_tidy_df()
        df_out.insert(0, "equation", "outcome")
        frames.append(df_out)
        return _pd.concat(frames, ignore_index=True) if frames else _pd.DataFrame()

    def to_tidy_df(self) -> "pd.DataFrame":
        """Combined tidy DataFrame: equation results + effect decomposition.

        Stacks :meth:`equations_df` and, if available,
        :meth:`~MediationEffects.to_tidy_df`.
        """
        import pandas as _pd
        parts = [self.equations_df()]
        if self.effects is not None:
            parts.append(self.effects.to_tidy_df())
        return _pd.concat(parts, ignore_index=True) if parts else _pd.DataFrame()
