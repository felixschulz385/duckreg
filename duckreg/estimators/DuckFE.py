"""Unified fixed-effects OLS estimator."""

from typing import Any, Dict

from .linear import _LinearEstimator


class DuckFE(_LinearEstimator):
    """Fixed-effects OLS estimator supporting iterative demeaning and Mundlak."""

    def __init__(
        self,
        *args,
        method: str = "iterative_demean",
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        singleton_pruning: str = "iterative",
        fe_order: str = "input",
        drop_constant_variables: bool = False,
        **kwargs,
    ):
        super().__init__(
            *args,
            max_iterations=max_iterations,
            tolerance=tolerance,
            singleton_pruning=singleton_pruning,
            fe_order=fe_order,
            drop_constant_variables=drop_constant_variables,
            **kwargs,
        )
        if method not in ("iterative_demean", "mundlak"):
            raise ValueError(
                f"Unknown method {method!r}. "
                "Only 'iterative_demean' and 'mundlak' are supported."
            )
        if not self.fe_cols:
            raise ValueError("DuckFE requires at least one fixed effect.")
        if not self.covariates:
            raise ValueError("Fixed-effects regression requires at least one covariate.")

        self.method = method

    def as_dict(self) -> Dict[str, Any]:
        result = super().as_dict()
        result["model_spec"]["estimator_type"] = "DuckFE"
        result["model_spec"]["fe_method"] = self.method
        if self.demean_method is not None:
            result.setdefault("estimation_info", {}).update(
                {
                    "n_iterations": self.map_iterations,
                    "tolerance": self.tolerance,
                    "singleton_pruning": self.singleton_pruning,
                    "fe_order": self.fe_order,
                    "drop_constant_variables": self.drop_constant_variables,
                    "max_iterations": self.max_iterations,
                    "converged": self._converged,
                    "demean_method": self.demean_method,
                    "demean_iterations": self.map_iterations,
                }
            )
        return result
