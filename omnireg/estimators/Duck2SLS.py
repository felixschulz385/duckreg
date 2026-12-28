"""Two-stage least squares on the engine contract.

The pipeline is that of OLS and fixed effects (``linear.py``); only the step that
turns the prepared frame into estimates differs (``fit_iv``). Method:
``docs/algorithms/2sls.md``.
"""

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ..core.results import FirstStageResults, RegressionResults
from ..core.spec import from_formula
from ..core.vcov import VcovSpec
from .linear import LinearFitResult, _LinearEstimator, fit_iv


class Duck2SLS(_LinearEstimator):
    """Two-Stage Least Squares estimator with optional FE absorption.

    Parameters
    ----------
    db_name, table_name, formula
        Standard DuckEstimator / formula arguments.
    method : str
        FE absorption strategy.  Only ``'demean'`` is supported.
    max_iterations, tolerance
        Forwarded to the fixed-effect solver.
    engine : {'numpy', 'duckdb', 'auto'}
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
        engine: str = "numpy",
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

    def _fit_frame(
        self, engine, frame, outcome: str, regressors: Sequence[str], *, intercept: bool, **kwargs
    ) -> LinearFitResult:
        spec = from_formula(self.formula, vcov="iid")
        second, first, instruments = fit_iv(
            engine,
            frame,
            outcome,
            [t.name for t in spec.exogenous],
            [t.name for t in spec.endogenous],
            [t.name for t in spec.instruments],
            intercept=intercept,
            **kwargs,
        )
        self._first_stage_results = {}
        self._first_stage_fit = {}
        for endog, fit in first.items():
            names, coefs = fit.coef_names, fit.coefficients
            self._first_stage_fit[endog] = (
                float(coefs[0]) if intercept else 0.0,
                dict(zip(names[int(intercept):], coefs[int(intercept):])),
            )
            meta = fit.vcov_meta or {}
            self._first_stage_results[endog] = FirstStageResults(
                endog_var=endog,
                results=RegressionResults(
                    coefficients=coefs.reshape(-1, 1),
                    coef_names=names,
                    vcov=fit.vcov,
                    n_obs=fit.n_obs,
                    se_type=fit.se_type,
                    df_t=int(meta["dft"]) if meta.get("dft") is not None else None,
                    dropped_collinear=list(second.dropped_collinear),
                    fit_stats=fit.fit_stats,
                ),
                instrument_names=instruments,
            )
        return second

    def _build_df_compressed(self, engine, frame, outcome, regressors, clusters) -> pd.DataFrame:
        """One row per observation, with the first-stage fitted values."""
        df = super()._build_df_compressed(engine, frame, outcome, regressors, clusters)
        values = engine.patterns(frame)["values"]
        for endog, (const, slopes) in self._first_stage_fit.items():
            fitted = np.full(len(df), const)
            for name, b in slopes.items():
                fitted += b * np.asarray(values[name], dtype=np.float64)
            sql = next(v.sql_name for v in self.formula.endogenous if v.display_name == endog)
            df[f"fitted_{sql}"] = fitted
        return df
