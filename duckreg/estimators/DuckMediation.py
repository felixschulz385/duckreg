"""Parallel linear mediation on the engine contract.

The pipeline is that of OLS, fixed effects, and 2SLS (``linear.py``); only
the step that turns the prepared frame into estimates differs
(``fit_mediation``). Method: ``docs/algorithms/mediation.md``.
"""

import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.results import MediationResults, RegressionResults
from ..core.spec import ModelSpec, SampleSpec, Term, _parse
from ..core.vcov import VcovSpec
from ..utils.formula_parser import (
    _EXPR_COLUMN_RE,
    _FORMULA_FUNCTION_NAMES,
    _SQL_RESERVED_WORDS,
    _make_sql_safe_name,
    _translate_formula_expression_to_sql,
)
from .linear import LinearFitResult, _LinearEstimator, fit_mediation


# ============================================================================
# EquationSpec — kept for backwards compatibility (exported in __all__)
# ============================================================================


@dataclass
class EquationSpec:
    """Description of a single regression equation."""

    name: str
    dependent: str
    regressors: List[str]
    has_intercept: bool = field(default=True)
    exposure_indices: List[int] = field(default_factory=list)
    mediator_indices: List[int] = field(default_factory=list)
    display_map: Dict[str, str] = field(default_factory=dict)
    fe_correction: int = 0
    n_fe: int = 0

    @property
    def coef_names(self) -> List[str]:
        """Human-readable coefficient names (intercept first if present)."""
        names = ["Intercept"] if self.has_intercept else []
        for col in self.regressors:
            names.append(self.display_map.get(col, col))
        return names

    @property
    def n_params(self) -> int:
        """Total number of parameters including intercept."""
        return len(self.regressors) + int(self.has_intercept)

    def intercept_offset(self) -> int:
        """Offset to add to regressor index to get parameter index."""
        return 1 if self.has_intercept else 0


class DuckMediation(_LinearEstimator):
    """System-of-equations linear mediation estimator.

    Fits a parallel mediation system (no mediator-to-mediator paths)
    on the engine contract with optional fixed-effect absorption.
    """

    _allows_no_formula = True

    @staticmethod
    def _col_alias(name: str) -> str:
        """Return the SQL-safe alias for a column name or parenthesised expression."""
        return _make_sql_safe_name(name) if name.startswith("(") else name

    @staticmethod
    def _raw_term(raw: str) -> Term:
        if raw.startswith("("):
            alias = _make_sql_safe_name(raw)
            sql_expr = _translate_formula_expression_to_sql(raw)
            expr = _parse(raw, sql_expr)
            if expr[0] == "sql":
                stripped = re.sub(r"'(?:''|[^'])*'", " ", raw)
                cols = {
                    ident
                    for ident in _EXPR_COLUMN_RE.findall(stripped)
                    if ident.upper() not in _SQL_RESERVED_WORDS
                    and ident.lower() not in _FORMULA_FUNCTION_NAMES
                }
                expr = ("sql", expr[1], *sorted(cols))
            return Term(alias, expr)
        return Term(raw, ("col", raw))

    def __init__(
        self,
        db_name: str,
        table_name: str,
        outcome: str,
        exposures: List[str],
        mediators: Optional[List[str]] = None,
        controls: Optional[List[str]] = None,
        fe_cols: Optional[List[str]] = None,
        fe_method: str = "demean",
        cluster_col: Optional[str] = None,
        vcov_spec: Optional[VcovSpec] = None,
        fitter: str = "numpy",
        subset: Optional[str] = None,
        seed: int = 42,
        remove_singletons: bool = True,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        duckdb_kwargs: Optional[Dict] = None,
        formula=None,
        has_intercept: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            formula=formula,
            compression=-1,
            duckdb_kwargs=duckdb_kwargs,
            subset=subset,
            fitter=fitter,
            remove_singletons=remove_singletons,
            vcov_spec=vcov_spec,
            max_iterations=max_iterations,
            tolerance=tolerance,
            **kwargs,
        )
        # Mediation never compresses rows
        self.compression = self.resolved_compression = -1
        self.round_strata = None

        self._exposures_raw = list(exposures)
        self._mediators_raw = list(mediators or [])
        self._controls_raw = list(controls or [])
        self.fe_cols = list(fe_cols or [])
        self.cluster_col = cluster_col
        self.fe_method = fe_method if self.fe_cols else None
        self._no_fe_has_intercept = (
            bool(getattr(formula, "has_intercept", True))
            if has_intercept is None
            else bool(has_intercept)
        )
        self.has_intercept = self._no_fe_has_intercept

        if formula is not None:
            out_var = formula.outcomes[0]
            self.outcome_col = out_var.sql_name
            exp_vars = [v for v in formula.covariates if not v.is_intercept()]
            self.exposures_sql = [v.sql_name for v in exp_vars] + [
                inter.sql_name for inter in formula.interactions
            ]
            self._exposure_names = [v.display_name for v in exp_vars] + [
                inter.name for inter in formula.interactions
            ]
            self.mediators_sql = [v.sql_name for v in formula.mediators]
            self._mediator_names = [v.display_name for v in formula.mediators]
            self.controls_sql = [self._col_alias(v) for v in self._controls_raw]
            self._control_names = list(self.controls_sql)
            self._med_sql_map = {v.display_name: v.sql_name for v in formula.mediators}
        else:
            self.outcome_col = outcome
            self.exposures_sql = [self._col_alias(v) for v in self._exposures_raw]
            self.mediators_sql = [self._col_alias(v) for v in self._mediators_raw]
            self.controls_sql = [self._col_alias(v) for v in self._controls_raw]
            self._exposure_names = list(self.exposures_sql)
            self._mediator_names = list(self.mediators_sql)
            self._control_names = list(self.controls_sql)
            self._med_sql_map = {m: m for m in self.mediators_sql}

        self.outcome_vars = [outcome]
        self.covariates = self.exposures_sql + self.mediators_sql + self.controls_sql
        self.strata_cols = list(self.covariates)

        if self.fe_method is not None and self.fe_method != "demean":
            raise ValueError(
                f"DuckMediation: fe_method must be 'demean', got {self.fe_method!r}."
            )
        if (
            not self.fe_cols
            and not self._no_fe_has_intercept
            and not self.exposures_sql
            and not self.controls_sql
        ):
            raise ValueError(
                "No-intercept mediation requires at least one exposure or control "
                "variable when no fixed effects are present."
            )

        self.mediation_results: Optional[MediationResults] = None

    @property
    def _df_correction(self) -> int:
        return self._k_fe

    def _build_spec(
        self,
        vcov_label: str,
        clusters_arg: Tuple[str, ...],
        subset_clean: Optional[str],
        singleton_mode: str,
    ) -> ModelSpec:
        if self.formula is not None:
            spec = super()._build_spec(vcov_label, clusters_arg, subset_clean, singleton_mode)
            if self._controls_raw:
                spec = replace(
                    spec,
                    exogenous=(
                        *spec.exogenous,
                        *(self._raw_term(r) for r in self._controls_raw),
                    ),
                )
            if self.has_intercept != spec.intercept:
                spec = replace(spec, intercept=self.has_intercept)
            if self.fe_cols and self.fe_method is None and spec.effects:
                spec = replace(spec, effects=(), nested=())
            return spec

        def _split_cell(name: str) -> Term:
            if "^" in name:
                parts = [p.strip() for p in name.split("^")]
                return Term("_".join(parts), ("cell", *(("col", p) for p in parts)))
            return Term(name, ("col", name))

        effects = (
            tuple(_split_cell(fe) for fe in self.fe_cols)
            if (self.fe_cols and self.fe_method == "demean")
            else ()
        )
        return ModelSpec(
            outcomes=(self._raw_term(self.outcome_col),),
            exogenous=tuple(
                self._raw_term(r) for r in (*self._exposures_raw, *self._controls_raw)
            ),
            mediators=tuple(self._raw_term(r) for r in self._mediators_raw),
            effects=effects,
            clusters=tuple(_split_cell(c) for c in clusters_arg),
            intercept=self._no_fe_has_intercept,
            vcov=vcov_label,
            sample=SampleSpec(
                _parse(subset_clean, subset_clean, is_subset=True) if subset_clean else None,
                singleton_mode,
            ),
        )

    def _fit_frame(
        self, engine, frame, outcome: str, regressors: Sequence[str], *, intercept: bool, **kwargs
    ) -> LinearFitResult:
        med_fit = fit_mediation(
            engine,
            frame,
            outcome,
            self._exposure_names,
            self._mediator_names,
            self._control_names,
            intercept=intercept,
            **kwargs,
        )
        if med_fit.outcome.n_obs == 0:
            self.mediation_results = None
            return med_fit.outcome

        def _to_reg_res(fit: LinearFitResult) -> RegressionResults:
            meta = fit.vcov_meta or {}
            return RegressionResults(
                coefficients=fit.coefficients.reshape(-1, 1),
                coef_names=fit.coef_names,
                vcov=fit.vcov,
                n_obs=fit.n_obs,
                se_type=fit.se_type,
                df_t=int(meta["dft"]) if meta.get("dft") is not None else None,
                dropped_collinear=list(fit.dropped_collinear),
            )

        med_results = {
            self._med_sql_map.get(m, m): _to_reg_res(fit)
            for m, fit in med_fit.mediators.items()
        }
        out_res = _to_reg_res(med_fit.outcome)
        self.mediation_results = MediationResults(
            mediator_results=med_results,
            outcome_result=out_res,
            effects=med_fit.effects,
            n_obs=med_fit.outcome.n_obs,
            se_type=med_fit.outcome.se_type,
        )
        self._results = None
        return replace(med_fit.outcome, dropped_collinear=list(med_fit.dropped_collinear))

    @property
    def results(self):
        """Return the outcome-equation :class:`RegressionResults` or ``None``."""
        if self.mediation_results is not None:
            return self.mediation_results.outcome_result
        return None

    def as_dict(self) -> Dict[str, Any]:
        """Return a structured summary dictionary matching DuckEstimator.as_dict()."""
        from .._version import __version__
        from ..core.results import _get_timestamp

        out: Dict[str, Any] = {
            "version_info": {
                "duckreg_version": __version__,
                "computed_at": _get_timestamp(),
            },
            "model_spec": {
                "estimator_type": self.__class__.__name__,
                "outcome": self.outcome_col,
                "exposures": self.exposures_sql,
                "mediators": self.mediators_sql,
                "controls": self.controls_sql,
                "fe_cols": self.fe_cols,
                "fe_method": self.fe_method,
                "cluster_col": " + ".join(self._effective_cluster_cols) or None,
            },
            "sample_info": {
                "n_obs": self.n_obs,
                "n_rows_dropped_singletons": self.n_rows_dropped_singletons,
            },
        }

        if self.dropped_collinear:
            out["model_spec"]["dropped_collinear"] = list(self.dropped_collinear)

        if self.mediation_results is not None:
            eq_section = {}
            for med, res in self.mediation_results.mediator_results.items():
                eq_section[f"mediator:{med}"] = res.to_dict()
            if self.mediation_results.outcome_result is not None:
                eq_section["outcome"] = self.mediation_results.outcome_result.to_dict()
            out["equations"] = eq_section

            if self.mediation_results.effects is not None:
                out["effects"] = self.mediation_results.effects.to_tidy_df().to_dict(
                    orient="records"
                )

        return out

    def tidy(self):
        """Combined tidy DataFrame: equation results + effect decomposition."""
        if self.mediation_results is None:
            raise ValueError("No results available. Call fit() first.")
        return self.mediation_results.to_tidy_df()

    def summary(self, precision: int = 4, include_diagnostics: bool = True) -> str:
        """Return formatted mediation results as a human-readable string."""
        if self.mediation_results is None:
            raise ValueError("No results available. Call fit() first.")

        width = 80
        lines: List[str] = [
            "=" * width,
            "MEDIATION ANALYSIS RESULTS",
            "=" * width,
        ]
        spec = self.as_dict()["model_spec"]
        lines.append(f"Outcome  : {spec['outcome']}")
        lines.append(f"Exposures: {', '.join(spec['exposures'])}")
        lines.append(f"Mediators: {', '.join(spec['mediators']) or '(none)'}")
        if spec["controls"]:
            lines.append(f"Controls : {', '.join(spec['controls'])}")
        if spec["fe_cols"]:
            lines.append(f"FE       : {', '.join(spec['fe_cols'])} ({spec['fe_method']})")
        if spec["cluster_col"]:
            lines.append(f"Cluster  : {spec['cluster_col']}")
        if spec.get("dropped_collinear"):
            lines.append(f"Dropped  : {', '.join(spec['dropped_collinear'])} (collinear)")
        lines.append(f"SE type  : {self.mediation_results.se_type or '?'}")
        n = self.n_obs or 0
        n_drop = self.n_rows_dropped_singletons or 0
        lines.append(f"N        : {n:,}" + (f"  ({n_drop:,} singletons removed)" if n_drop else ""))
        lines.append("")

        from ..utils.summary import format_coef_table, significance_stars

        def _append_eq(title: str, res: RegressionResults):
            lines.append(f"  {title}")
            lines.append("  " + "-" * (width - 2))
            lines.extend(
                format_coef_table(
                    coef_names=res.coef_names,
                    coefs=res.coefficients.flatten(),
                    ses=res.std_errors,
                    t_stats=res.t_stats,
                    p_vals=res.p_values,
                    precision=precision,
                    indent="  ",
                    name_width=32,
                    col_width=precision + 8,
                    coef_label="Estimate",
                    p_label="p-val",
                    show_na_when_no_se=True,
                    rule_width=width,
                    footer_rule=False,
                )
            )
            lines.append("")

        lines.append("EQUATION RESULTS")
        lines.append("-" * width)
        for med, res in self.mediation_results.mediator_results.items():
            _append_eq(f"Mediator equation: {med}", res)
        if self.mediation_results.outcome_result is not None:
            _append_eq("Outcome equation", self.mediation_results.outcome_result)

        if self.mediation_results.effects is not None:
            lines.append("MEDIATION EFFECTS")
            lines.append("-" * width)
            eff = self.mediation_results.effects
            efmt = f"{{:<36}} {{:>{precision+8}}} {{:>{precision+8}}} {{:>10}} {{:>10}} {{:>3}}"
            ehdr = efmt.format("Effect", "Estimate", "Std. Error", "z-stat", "p-val", "")
            lines.append("  " + ehdr)
            lines.append("  " + "-" * (width - 2))
            tidy = eff.to_tidy_df()
            for _, row in tidy.iterrows():
                label = f"[{row['effect_type']}] {row['exposure']}"
                if row.get("mediator"):
                    label += f" → {row['mediator']}"
                se_v = row["std_error"]
                z_v = row["z_stat"]
                p_v = row["p_value"]
                sig = significance_stars(p_v)
                lines.append("  " + efmt.format(
                    label[:35],
                    f"{row['estimate']:.{precision}f}",
                    f"{se_v:.{precision}f}" if np.isfinite(se_v) else "N/A",
                    f"{z_v:.{precision}f}" if np.isfinite(z_v) else "N/A",
                    f"{p_v:.{precision}f}" if np.isfinite(p_v) else "N/A",
                    sig,
                ))
            lines.append("")
        lines.append("=" * width)
        return "\n".join(lines)
