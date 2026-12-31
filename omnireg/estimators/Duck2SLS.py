"""Two-stage least squares in the compiled core. Method: ``docs/algorithms/2sls.md``."""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..core.results import FirstStageResults, RegressionResults
from ..core.vcov import VcovSpec
from .compiled import CoreEstimator
from .linear import LinearFitResult


class Duck2SLS(CoreEstimator):
    """Two-Stage Least Squares estimator with optional FE absorption.

    Parameters
    ----------
    db_name, table_name, formula
        Standard DuckEstimator / formula arguments.
    method : str
        FE absorption strategy.  Only ``'demean'`` is supported.
    max_iterations, tolerance
        Forwarded to the fixed-effect solver.
    engine : {'memory', 'duckdb', 'auto'}
        Engine for the whole fit.
    """

    _is_iv = True
    estimator_type = "2SLS"

    def __init__(
        self,
        db_name: str,
        table_name: str,
        formula,
        seed: int = 42,
        compression: int = None,
        duckdb_kwargs: dict = None,
        subset: str = None,
        engine: str = "memory",
        method: str = "demean",
        vcov_spec: Optional[VcovSpec] = None,
        remove_singletons: bool = True,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        **kwargs,
    ):
        if method != "demean":
            raise ValueError(
                f"Duck2SLS: unsupported method {method!r}. Valid option is 'demean'."
            )
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            formula=formula,
            compression=compression,
            duckdb_kwargs=duckdb_kwargs,
            subset=subset,
            engine=engine,
            remove_singletons=remove_singletons,
            vcov_spec=vcov_spec,
            max_iterations=max_iterations,
            tolerance=tolerance,
            **kwargs,
        )
        self.method = method
        # 2SLS never compresses rows
        self.compression = self.resolved_compression = -1
        self.round_strata = None
        self.covariates = []  # reported through exogenous_vars
        self.endogenous_vars = formula.get_endogenous_display_names()
        self.instrument_vars = formula.get_instrument_display_names()
        self.exogenous_vars = [
            v.display_name for v in formula.covariates
            if not v.is_intercept() and v.display_name not in self.endogenous_vars
        ] + [inter.name for inter in formula.interactions]
        self._first_stage_results: Dict[str, FirstStageResults] = {}
        # first-stage (intercept, slopes by regressor), for df_compressed
        self._first_stage_fit: Dict[str, tuple] = {}

    @property
    def first_stage(self) -> Dict[str, FirstStageResults]:
        return self._first_stage_results

    def get_first_stage_f_stats(self) -> Dict[str, Optional[float]]:
        """Get F-statistics for all first stages."""
        return {e: fs.f_statistic for e, fs in self._first_stage_results.items()}

    def has_weak_instruments(self) -> bool:
        """Check if any first stage has weak instruments (F < 10)."""
        return any(
            fs.is_weak_instrument
            for fs in self._first_stage_results.values()
            if fs.is_weak_instrument is not None
        )

    def _read_fit(self, fit, spec, initial_compression, **rows) -> LinearFitResult:
        self._first_stage_results = {}
        self._first_stage_fit = {}
        for endog, first in fit["first_stages"]:
            res = self._linear_result(first)
            names, coefs = res.coef_names, res.coefficients
            const = int("Intercept" in names[:1])
            self._first_stage_fit[endog] = (
                float(coefs[0]) if const else 0.0,
                dict(zip(names[const:], coefs[const:])),
            )
            self._first_stage_results[endog] = FirstStageResults(
                endog_var=endog,
                results=RegressionResults(
                    coefficients=coefs.reshape(-1, 1),
                    coef_names=names,
                    vcov=res.vcov,
                    n_obs=res.n_obs,
                    se_type=res.se_type,
                    df_t=first["df_t"],
                    dropped_collinear=list(fit["dropped_collinear"]),
                    factor_terms=dict(res.factor_terms),
                    fit_stats=res.fit_stats,
                ),
                instrument_names=fit["instruments"],
                f_statistic=first.get("f_statistic"),
            )
        return super()._read_fit(fit, spec, initial_compression, **rows)

    def _build_df_compressed(self, retained, outcome, regressors, clusters) -> pd.DataFrame:
        """One row per observation, with the first-stage fitted values."""
        df = super()._build_df_compressed(retained, outcome, regressors, clusters)
        values = retained.patterns()["values"]
        for endog, (const, slopes) in self._first_stage_fit.items():
            fitted = np.full(len(df), const)
            for name, b in slopes.items():
                fitted += b * np.asarray(values[name], dtype=np.float64)
            sql = next(v.sql_name for v in self.formula.endogenous if v.display_name == endog)
            df[f"fitted_{sql}"] = fitted
        return df
