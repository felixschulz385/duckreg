"""Pooled OLS regression estimator."""

from .linear import _LinearEstimator


class DuckRegression(_LinearEstimator):
    """Pooled OLS regression without fixed effects."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.n_rows_dropped_singletons = 0
        if self.fe_cols:
            raise ValueError(
                "DuckRegression is for pooled OLS only (no fixed effects). "
                "Use DuckFE for fixed effects estimation."
            )
        if not self.has_intercept and not self.covariates:
            raise ValueError("Cannot fit no-intercept regression with no covariates.")
