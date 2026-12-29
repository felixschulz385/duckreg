"""2SLS in Python, the reference for the compiled core. It goes with the Python engines."""

import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from omnireg.core.engines.contract import INTERCEPT, Gram
from omnireg.core.linalg import (
    drop_collinear_columns,
    safe_inv,
    safe_solve,
    select_full_rank_columns,
    solve_centered,
)
from omnireg.core.results import FirstStageResults, RegressionResults
from omnireg.core.spec import from_formula
from omnireg.core.vcov import VcovContext, VcovSpec
from omnireg.estimators.base import SEMethod
from omnireg.estimators.linear import LinearFitResult, _variance, fit_linear


def fit_iv(
    engine,
    frame,
    outcome: str,
    exogenous: Sequence[str],
    endogenous: Sequence[str],
    instruments: Sequence[str],
    *,
    intercept: bool = True,
    vcov_spec: Optional[VcovSpec] = None,
    no_vcov: bool = False,
    collin_tol: float = 1e-12,
    pre_demean_ss: Optional[Mapping[str, float]] = None,
    **fe_counts: int,
) -> Tuple[LinearFitResult, Dict[str, LinearFitResult], List[str]]:
    """2SLS using only engine operations.

    Returns the second stage, the first stage of every endogenous variable and
    the instruments kept. ``fe_counts`` are the ``k_fe``, ... of ``fit_linear``.
    """
    z_full = [*exogenous, *instruments]
    cols = list(dict.fromkeys([outcome, *endogenous, *z_full]))
    g = engine.gram(frame, cols)
    n_obs = int(g.n)
    empty = LinearFitResult(np.empty(0), [], [], None, None, SEMethod.NONE, 0)
    if n_obs == 0:
        return empty, {}, []
    means = np.asarray(g.means, dtype=np.float64)
    pos = {c: i for i, c in enumerate(cols)}

    def sub(names):
        idx = [pos[c] for c in names]
        return Gram(n_obs, means[idx], g.cross[np.ix_(idx, idx)])

    def raw(cross, left, right):
        return cross + n_obs * np.outer(left, right)

    # collinear or absorbed exogenous regressors and instruments go once, for both stages
    gz = sub(z_full)
    if intercept:
        XtX = np.zeros((1 + len(z_full), 1 + len(z_full)))
        XtX[0, 0] = n_obs
        XtX[1:, 1:] = gz.cross
        names, pre_ss = ["Intercept", *z_full], None
    else:
        XtX = raw(gz.cross, gz.means, gz.means)
        names = z_full
        pre_ss = None if pre_demean_ss is None else [pre_demean_ss.get(c) for c in z_full]
    kept, dropped = select_full_rank_columns(XtX, names, tol=collin_tol, pre_demean_ss=pre_ss)
    kept = [i - 1 for i in kept if i > 0] if intercept else kept
    kept_exog = [z_full[i] for i in kept if i < len(exogenous)]
    kept_inst = [z_full[i] for i in kept if i >= len(exogenous)]
    if len(kept_inst) < len(endogenous):
        raise ValueError(
            f"Model is underidentified after dropping collinear/FE-absorbed variables "
            f"(dropped: {dropped}; {len(kept_inst)} instrument(s) remain for "
            f"{len(endogenous)} endogenous variable(s))."
        )
    if dropped:
        warnings.warn(
            f"The following collinear variable(s) have been dropped: {dropped}",
            UserWarning,
            stacklevel=2,
        )
    z = [*kept_exog, *kept_inst]

    first = {
        d: fit_linear(
            engine, frame, d, z, intercept=intercept, vcov_spec=vcov_spec, no_vcov=no_vcov,
            collin_tol=collin_tol, pre_demean_ss=pre_demean_ss, gram=sub([d, *z]), **fe_counts,
        )
        for d in endogenous
    }

    # second stage: the regressors are X_hat = Z L, so every moment follows from the Gram
    regressors = [*kept_exog, *endogenous]
    coef_names = (["Intercept"] if intercept else []) + regressors
    L = np.zeros((len(z), len(regressors)))
    L[: len(kept_exog), : len(kept_exog)] = np.eye(len(kept_exog))
    for j, d in enumerate(endogenous):
        L[:, len(kept_exog) + j] = first[d].coefficients[int(intercept):]
    gz = sub(z)
    idx_z = [pos[c] for c in z]
    z_y = g.cross[idx_z, pos[outcome]]
    y_mean = float(means[pos[outcome]])
    S_xx = L.T @ gz.cross @ L
    S_xx = 0.5 * (S_xx + S_xx.T)
    S_xy = L.T @ z_y
    # with an intercept the mean of X_hat is that of the actual values, without one it is L'z_bar
    x_means = np.array([means[pos[c]] for c in regressors]) if intercept else L.T @ means[idx_z]

    def drop(XtX, Xty, pre=None):
        return drop_collinear_columns(
            XtX, Xty, coef_names, collin_tol, allow_collinear_drop=False, pre_demean_ss=pre
        )

    if intercept:
        *_, theta, _, state = solve_centered(S_xx, S_xy, x_means, y_mean, n_obs, drop)
        beta, bread, T = state["beta_1"], state["B_c"], state["T"]
        score_cols = (INTERCEPT, *z)
        L = np.block([
            [np.ones((1, 1)), np.zeros((1, L.shape[1]))],
            [np.zeros((L.shape[0], 1)), L],
        ])
        centers = {c: float(means[pos[c]]) for c in (outcome, *z, *endogenous)}
    else:
        XtX = raw(S_xx, x_means, x_means)
        Xty = S_xy + n_obs * x_means * y_mean
        pre_ss = None if pre_demean_ss is None else [pre_demean_ss.get(c) for c in regressors]
        drop(XtX, Xty, pre_ss)
        theta = beta = np.asarray(safe_solve(XtX, Xty), dtype=np.float64).reshape(-1)
        bread, T = safe_inv(XtX), None
        score_cols, centers = tuple(z), {}

    vcov, vcov_meta, se_type = None, None, SEMethod.NONE
    if not (no_vcov or vcov_spec is None):
        resid = {outcome: 1.0}
        for name, b in zip(regressors, beta):  # residuals use the actual endogenous values
            resid[name] = resid.get(name, 0.0) - float(b)
        context = VcovContext(N=n_obs, k=len(coef_names), **fe_counts)
        vcov, vcov_meta, se_type = _variance(
            engine, frame, vcov_spec, context, bread, score_cols, resid, centers, T=T, L=L
        )
    second = LinearFitResult(theta, coef_names, dropped, vcov, vcov_meta, se_type, n_obs)
    return second, first, kept_inst


def fit_frame(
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
            ),
            instrument_names=instruments,
        )
    return second
