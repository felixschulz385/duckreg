"""Unified OLS and fixed-effects estimator built on the engine contract."""

from __future__ import annotations

import copy
import logging
import re
import uuid
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.engines.array import ArrayEngine, _combine
from ..core.engines.contract import INTERCEPT, Gram, Scores
from ..core.engines.duckdb_engine import DuckDBEngine, _has_sql, _source_relation_sql, _sql
from ..core.linalg import (
    collinear_columns,
    drop_collinear_columns,
    safe_inv,
    safe_solve,
    select_full_rank_columns,
    solve_centered,
)
from ..core.results import MediationEffects
from ..core.loaders import load, row_count
from ..core.session import duckdb_memory_budget, sample_distinct_ratio
from ..core.spec import ModelSpec, SampleSpec, Term, columns, from_formula
from ..core.transformers.mundlak import MundlakTransformer
from ..core.vcov import (
    VcovContext,
    VcovSpec,
    VcovTypeNotSupportedError,
    compute_cluster_vcov,
    compute_hetero_vcov,
    compute_iid_vcov,
    compute_twoway_cluster_vcov,
)
from ..utils.formula_parser import TransformType, quote_identifier
from ..utils.resources import detect_memory_cap
from .base import DuckEstimator, SEMethod

logger = logging.getLogger(__name__)

_SIZE = re.compile(r"\s*\d+(\.\d*)?\s*([KMGT]I?)?B\s*", re.IGNORECASE)


@dataclass(frozen=True)
class LinearFitResult:
    """Numerical output of ``fit_linear``."""

    coefficients: np.ndarray
    coef_names: List[str]
    dropped_collinear: List[str]
    vcov: Optional[np.ndarray]
    vcov_meta: Optional[Dict[str, Any]]
    se_type: str
    n_obs: int
    kept_indices: List[int]
    _score_state: Optional[tuple] = field(default=None, repr=False)
    fit_stats: Dict[str, float] = field(default_factory=dict)


def _fit_stats(
    g: Gram,
    resid: Sequence[float],
    *,
    intercept: bool,
    k: int,
    tss: Optional[float] = None,
    k_fe: int = 0,
    n_fe: int = 0,
) -> Dict[str, float]:
    """R², adjusted and within R², and RMSE, defined as in ``fixest``.

    One exception: without an intercept, ``fixest`` multiplies 1 - R² by n / (n - 1).

    ``resid`` are the coefficients of the residual on the columns of ``g``, outcome
    first. ``tss`` is the outcome's sum of squares around its mean before absorption.
    """
    # shortcut: the difference of cross-products is only exact to about 1e-10 of the
    # outcome's variation; sum squared residuals in the engine if near-perfect fits matter
    resid = np.asarray(resid, dtype=np.float64)
    n = int(g.n)
    means = np.asarray(g.means, dtype=np.float64)
    ssr = float(resid @ g.cross @ resid)
    if not intercept:
        ssr += n * float(resid @ means) ** 2
    ssr = max(ssr, 0.0)
    if n_fe:
        k_all, df_null = k + k_fe - (n_fe - 1), n - 1
    else:
        tss, k_all, df_null = float(g.cross[0, 0]), k, n - int(intercept)

    def r2(null: Optional[float], adjust: float = 1.0) -> float:
        return 1.0 - ssr / null * adjust if null else float("nan")

    def ratio(a: int, b: int) -> float:
        return a / b if b > 0 else float("nan")

    stats = {"rmse": float(np.sqrt(ssr / n)), "r2": r2(tss), "adj_r2": r2(tss, ratio(df_null, n - k_all))}
    if n_fe:
        within = float(g.cross[0, 0]) + n * float(means[0]) ** 2
        if tss and within <= 1e-12 * tss:  # the fixed effects explain the outcome
            within = 0.0
        df_fe = n - (k_all - k)
        stats["within_r2"] = r2(within)
        stats["adj_within_r2"] = r2(within, ratio(df_fe, df_fe - k))
    return stats


def fit_linear(
    engine,
    frame,
    outcome: str,
    regressors: Sequence[str],
    *,
    intercept: bool = True,
    nuisance_prefix_len: int = 0,
    vcov_spec: Optional[VcovSpec] = None,
    no_vcov: bool = False,
    collin_tol: float = 1e-12,
    pre_demean_ss: Optional[Mapping[str, float]] = None,
    k_fe: int = 0,
    n_fe: int = 0,
    k_fe_nested: int = 0,
    n_fe_fully_nested: int = 0,
    gram: Optional[Gram] = None,
) -> LinearFitResult:
    """Estimate OLS and sandwich variance using only engine operations."""
    regressors = list(regressors)
    cols = [outcome, *regressors]
    g = engine.gram(frame, cols) if gram is None else gram
    n_obs = int(g.n)
    if n_obs == 0:
        return LinearFitResult(np.empty(0, dtype=np.float64), [], [], None, None, "none", 0, [])

    y_mean = float(g.means[0])
    x_means = np.asarray(g.means[1:], dtype=np.float64)
    S_xy = np.asarray(g.cross[1:, 0], dtype=np.float64)
    S_xx = np.asarray(g.cross[1:, 1:], dtype=np.float64)
    full_names = (["Intercept"] if intercept else []) + regressors

    def _drop(XtX, Xty, pre_ss=None):
        return drop_collinear_columns(
            XtX,
            Xty,
            full_names,
            collin_tol,
            allow_collinear_drop=True,
            nuisance_prefix_len=nuisance_prefix_len,
            pre_demean_ss=pre_ss,
        )

    if intercept:
        _, _, kept_names, kept_indices, dropped, theta_full, _, center_state = solve_centered(
            S_xx, S_xy, x_means, y_mean, n_obs, _drop
        )
        kept_x_idx = [i - 1 for i in kept_indices if i > 0]
        kept_x = [regressors[j] for j in kept_x_idx]
        beta_slopes = np.asarray(center_state["beta_1"], dtype=np.float64).reshape(-1)
        bread = center_state["B_c"]
        T = center_state["T"]
        centers = {outcome: y_mean}
        for name, j in zip(kept_x, kept_x_idx):
            centers[name] = float(x_means[j])
        score_cols = (INTERCEPT, *kept_x)
        resid: Dict[str, float] = {outcome: 1.0}
        for name, b in zip(kept_x, beta_slopes):
            resid[name] = resid.get(name, 0.0) - float(b)
    else:
        XtX = S_xx + float(n_obs) * np.outer(x_means, x_means)
        Xty = S_xy + float(n_obs) * x_means * y_mean
        pre_ss = [pre_demean_ss.get(r) for r in regressors] if pre_demean_ss is not None else None
        XtX, Xty, kept_names, kept_indices, dropped = _drop(XtX, Xty, pre_ss=pre_ss)
        theta_full = np.asarray(safe_solve(XtX, Xty), dtype=np.float64).reshape(-1)
        bread = safe_inv(XtX)
        kept_x = [regressors[i] for i in kept_indices]
        T = None
        centers = {}
        score_cols = tuple(kept_x)
        resid = {outcome: 1.0}
        for name, b in zip(kept_x, theta_full):
            resid[name] = resid.get(name, 0.0) - float(b)

    slice_idx = (
        [pos for pos, orig in enumerate(kept_indices) if orig >= nuisance_prefix_len]
        if nuisance_prefix_len > 0
        else None
    )
    reported_theta = theta_full[slice_idx] if slice_idx is not None else theta_full
    reported_names = (
        [kept_names[p] for p in slice_idx] if slice_idx is not None else list(kept_names)
    )
    k_eff = len(reported_names)
    # Mundlak's extra regressors stand in for the fixed effects, so its residuals are not comparable
    fit_stats = {} if nuisance_prefix_len else _fit_stats(
        g, [resid.get(c, 0.0) for c in cols], intercept=intercept, k=k_eff,
        tss=None if pre_demean_ss is None else pre_demean_ss.get(outcome), k_fe=k_fe, n_fe=n_fe,
    )

    if no_vcov or vcov_spec is None:
        return LinearFitResult(
            reported_theta, reported_names, dropped, None, None, SEMethod.NONE, n_obs, kept_indices,
            _score_state=(bread, score_cols, resid, centers), fit_stats=fit_stats,
        )

    context = VcovContext(
        N=n_obs,
        k=k_eff,
        k_fe=k_fe,
        n_fe=n_fe,
        k_fe_nested=k_fe_nested,
        n_fe_fully_nested=n_fe_fully_nested,
    )
    vcov, vcov_meta, se_type = _variance(
        engine, frame, vcov_spec, context, bread, score_cols, resid, centers,
        T=T, kept_indices=kept_indices, slice_idx=slice_idx,
    )
    return LinearFitResult(
        reported_theta, reported_names, dropped, vcov, vcov_meta, se_type, n_obs, kept_indices,
        _score_state=(bread, score_cols, resid, centers), fit_stats=fit_stats,
    )


def _variance(
    engine,
    frame,
    vcov_spec: VcovSpec,
    context: VcovContext,
    bread: np.ndarray,
    score_cols: Sequence[str],
    resid: Mapping[str, float],
    centers: Mapping[str, float],
    *,
    T: Optional[np.ndarray] = None,
    L: Optional[np.ndarray] = None,
    kept_indices: Sequence[int] = (),
    slice_idx: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """Sandwich variance from engine meats.

    With ``L`` the regressors are ``score_cols @ L`` (the second stage of 2SLS),
    so every meat of the score columns becomes ``L' M L``.
    """
    ssc = vcov_spec.ssc

    def meats(by=((),), **leverage):
        parts = engine.meat(
            frame, Scores(tuple(score_cols), dict(resid), centers=dict(centers), **leverage), by=by
        )
        return [(m.matrix if L is None else L.T @ m.matrix @ L, m.n_groups) for m in parts]

    slice_all_slopes = slice_idx is not None and all(kept_indices[p] > 0 for p in slice_idx)

    if vcov_spec.vcov_type == "iid":
        rss = float(engine.meat(frame, Scores((INTERCEPT,), dict(resid), centers=dict(centers)))[0].matrix[0, 0])
        vcov, vcov_meta = compute_iid_vcov(bread, rss, context, ssc)
    elif vcov_spec.vcov_type == "hetero":
        power = {"HC2": 0.5, "HC3": 1.0}.get(vcov_spec.vcov_detail, 0.0)
        lev_kwargs = {"leverage": bread, "power": power} if power else {}
        vcov, vcov_meta = compute_hetero_vcov(
            bread,
            meats(**lev_kwargs)[0][0],
            context.N,
            k=context.k,
            vcov_type_detail=vcov_spec.vcov_detail,
            ssc_config=ssc,
            k_fe=context.k_fe,
            n_fe=context.n_fe,
            k_fe_nested=context.k_fe_nested,
            n_fe_fully_nested=context.n_fe_fully_nested,
        )
    elif vcov_spec.vcov_type == "CRV":
        clusters = tuple(vcov_spec.cluster_vars or ())
        if len(clusters) == 1:
            ((matrix, n_groups),) = meats(by=((clusters[0],),))
            vcov, vcov_meta = compute_cluster_vcov(bread, matrix, context, n_groups, ssc)
        else:
            c1, c2 = clusters[0], clusters[1]
            parts = meats(by=((c1,), (c2,), (c1, c2)))
            vcov, vcov_meta = compute_twoway_cluster_vcov(
                bread,
                context,
                *(value for part in parts for value in part),
                ssc_config=ssc,
                slice_indices=slice_idx if (T is None or slice_all_slopes) else None,
            )
    else:
        raise VcovTypeNotSupportedError(f"Unsupported vcov_type {vcov_spec.vcov_type!r}.")

    if T is not None and not slice_all_slopes:
        vcov = T @ vcov @ T.T
        vcov = 0.5 * (vcov + vcov.T)
    if slice_idx is not None and vcov.shape[0] != len(slice_idx):
        idx = np.asarray(slice_idx, dtype=int)
        vcov = vcov[np.ix_(idx, idx)]

    vcov_meta["ssc_kfixef"] = ssc.kfixef
    return vcov, vcov_meta, vcov_meta.get("vcov_type_detail", vcov_spec.vcov_detail)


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
    empty = LinearFitResult(np.empty(0), [], [], None, None, SEMethod.NONE, 0, [])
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

    resid = {outcome: 1.0}
    for name, b in zip(regressors, beta):  # residuals use the actual endogenous values
        resid[name] = resid.get(name, 0.0) - float(b)
    # as in fixest since 0.13: R² uses the second-stage residuals y - X_hat b, RMSE those with the actual values
    k = len(coef_names)
    slopes_z = L[int(intercept):, int(intercept):] @ beta
    fit_stats = _fit_stats(
        sub([outcome, *z]), [1.0, *(-slopes_z)], intercept=intercept, k=k,
        tss=None if pre_demean_ss is None else pre_demean_ss.get(outcome),
        k_fe=fe_counts.get("k_fe", 0), n_fe=fe_counts.get("n_fe", 0),
    )
    actual = _fit_stats(sub([outcome, *regressors]), [1.0, *(-np.asarray(beta))], intercept=intercept, k=k)
    fit_stats["rmse"] = actual["rmse"]
    vcov, vcov_meta, se_type = None, None, SEMethod.NONE
    if not (no_vcov or vcov_spec is None):
        context = VcovContext(N=n_obs, k=len(coef_names), **fe_counts)
        vcov, vcov_meta, se_type = _variance(
            engine, frame, vcov_spec, context, bread, score_cols, resid, centers, T=T, L=L
        )
    second = LinearFitResult(
        theta, coef_names, dropped, vcov, vcov_meta, se_type, n_obs, list(range(len(coef_names))),
        fit_stats=fit_stats,
    )
    return second, first, kept_inst


@dataclass(frozen=True)
class MediationFitResult:
    """Numerical output of ``fit_mediation``."""

    outcome: LinearFitResult
    mediators: Dict[str, LinearFitResult]
    effects: Optional[MediationEffects]
    dropped_collinear: List[str] = field(default_factory=list)


def fit_mediation(
    engine,
    frame,
    outcome: str,
    exposures: Sequence[str],
    mediators: Sequence[str],
    controls: Sequence[str] = (),
    *,
    intercept: bool = True,
    vcov_spec: Optional[VcovSpec] = None,
    no_vcov: bool = False,
    collin_tol: float = 1e-12,
    pre_demean_ss: Optional[Mapping[str, float]] = None,
    **fe_counts: int,
) -> MediationFitResult:
    """Parallel linear mediation using only engine operations."""
    exposures = list(exposures)
    mediators = list(mediators)
    controls = list(controls)
    cols = list(dict.fromkeys([outcome, *exposures, *mediators, *controls]))
    mat_table = None
    work_frame = frame
    if (
        mediators
        and not no_vcov
        and vcov_spec is not None
        and isinstance(engine, DuckDBEngine)
        and getattr(frame, "is_view", False)
    ):
        # Materialize pooled DuckDB view once so multi-equation meat scans avoid re-reading Parquet.
        mat_table = engine._create(f"SELECT * FROM {frame.table}")
        work_frame = copy.copy(frame)
        work_frame.table = mat_table
        work_frame.is_view = False

    try:
        return _fit_mediation_on_frame(
            engine, work_frame, outcome, exposures, mediators, controls, cols,
            intercept=intercept, vcov_spec=vcov_spec, no_vcov=no_vcov,
            collin_tol=collin_tol, pre_demean_ss=pre_demean_ss, **fe_counts,
        )
    finally:
        if work_frame is not frame and work_frame._n_obs is not None:
            frame._n_obs = work_frame._n_obs
        if mat_table is not None:
            engine.conn.execute(f"DROP TABLE IF EXISTS {mat_table}")


def _effect_se(positive: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """Square root of ``positive + cross``; NaN where the sum is negative beyond rounding."""
    var = positive + cross
    return np.sqrt(np.where(var < -1e-10 * positive, np.nan, np.maximum(var, 0.0)))


def _fit_mediation_on_frame(
    engine,
    frame,
    outcome: str,
    exposures: List[str],
    mediators: List[str],
    controls: List[str],
    cols: List[str],
    *,
    intercept: bool,
    vcov_spec: Optional[VcovSpec],
    no_vcov: bool,
    collin_tol: float,
    pre_demean_ss: Optional[Mapping[str, float]],
    **fe_counts: int,
) -> MediationFitResult:
    g = engine.gram(frame, cols)
    n_obs = int(g.n)
    empty = LinearFitResult(np.empty(0, dtype=np.float64), [], [], None, None, SEMethod.NONE, 0, [])
    if n_obs == 0:
        return MediationFitResult(empty, {}, None, [])
    means = np.asarray(g.means, dtype=np.float64)
    pos = {c: i for i, c in enumerate(cols)}

    def sub(names):
        idx = [pos[c] for c in names]
        return Gram(n_obs, means[idx], g.cross[np.ix_(idx, idx)])

    def check_collinear(regressors: List[str], n_focal: int) -> Tuple[List[str], List[str]]:
        offset = int(intercept)
        sg = sub(regressors)
        if intercept:
            XtX = np.zeros((1 + len(regressors), 1 + len(regressors)), dtype=np.float64)
            XtX[0, 0] = n_obs
            XtX[1:, 1:] = sg.cross
            pre_ss = None
        else:
            XtX = sg.cross + float(n_obs) * np.outer(sg.means, sg.means)
            pre_ss = None if pre_demean_ss is None else [pre_demean_ss.get(c) for c in regressors]
        bad = set(collinear_columns(XtX, tol=collin_tol, pre_demean_ss=pre_ss))
        if intercept and 0 in bad:
            raise ValueError("Intercept is collinear; cannot estimate mediation equation.")
        bad_focal = [
            regressors[i - offset] for i in sorted(bad) if offset <= i < offset + n_focal
        ]
        if bad_focal:
            raise ValueError(
                f"Exposure or mediator variable(s) are collinear or absorbed by "
                f"fixed effects: {bad_focal}."
            )
        dropped = [
            regressors[i - offset] for i in sorted(bad) if i >= offset + n_focal
        ]
        kept = [
            regressors[i] for i in range(len(regressors)) if (i + offset) not in bad
        ]
        if not intercept and not kept:
            raise ValueError(
                f"All regressors are perfectly collinear or absorbed by fixed effects: {regressors}."
            )
        return kept, dropped

    med_kept, med_dropped = (
        check_collinear([*exposures, *controls], len(exposures)) if mediators else ([], [])
    )
    out_kept, out_dropped = check_collinear(
        [*exposures, *mediators, *controls], len(exposures) + len(mediators)
    )
    dropped_all = list(dict.fromkeys([*med_dropped, *out_dropped]))
    if dropped_all:
        warnings.warn(
            f"The following collinear variable(s) have been dropped: {dropped_all}",
            UserWarning,
            stacklevel=2,
        )

    med_fits = {
        m: replace(
            fit_linear(
                engine, frame, m, med_kept, intercept=intercept, vcov_spec=vcov_spec,
                no_vcov=no_vcov, collin_tol=collin_tol, pre_demean_ss=pre_demean_ss,
                gram=sub([m, *med_kept]), **fe_counts,
            ),
            dropped_collinear=list(med_dropped),
        )
        for m in mediators
    }
    out_fit = replace(
        fit_linear(
            engine, frame, outcome, out_kept, intercept=intercept, vcov_spec=vcov_spec,
            no_vcov=no_vcov, collin_tol=collin_tol, pre_demean_ss=pre_demean_ss,
            gram=sub([outcome, *out_kept]), **fe_counts,
        ),
        dropped_collinear=list(out_dropped),
    )

    ne, nm = len(exposures), len(mediators)
    offset = int(intercept)
    A = (
        np.column_stack([med_fits[m].coefficients[offset : offset + ne] for m in mediators])
        if nm and ne
        else np.zeros((ne, nm), dtype=np.float64)
    )
    out_coefs = out_fit.coefficients
    B = out_coefs[offset + ne : offset + ne + nm] if nm else np.zeros(0, dtype=np.float64)
    DE = out_coefs[offset : offset + ne] if ne else np.zeros(0, dtype=np.float64)
    IE = A * B[np.newaxis, :]
    TIE = IE.sum(axis=1)
    TE = DE + TIE

    if no_vcov or vcov_spec is None or out_fit.vcov is None:
        effects = MediationEffects(
            exposure_names=exposures, mediator_names=mediators,
            direct=DE, direct_se=None, indirect=IE, indirect_se=None,
            total_indirect=TIE, total_indirect_se=None, total=TE, total_se=None,
        )
        return MediationFitResult(out_fit, med_fits, effects, dropped_all)

    out_vcov = out_fit.vcov
    de_se = (
        np.sqrt(np.maximum(0.0, np.diag(out_vcov)[offset : offset + ne]))
        if ne else np.zeros(0, dtype=np.float64)
    )
    A_var = (
        np.column_stack([np.diag(med_fits[m].vcov)[offset : offset + ne] for m in mediators])
        if nm and ne
        else np.zeros((ne, nm), dtype=np.float64)
    )

    ab_cov = None
    if vcov_spec.vcov_type == "CRV" and nm > 0 and ne > 0:
        clusters = tuple(vcov_spec.cluster_vars or ())
        by = (
            ((clusters[0],),)
            if len(clusters) == 1
            else ((clusters[0],), (clusters[1],), (clusters[0], clusters[1]))
        )
        out_bread, out_cols, out_resid, out_centers = out_fit._score_state
        out_terms = (
            (out_fit.vcov_meta["ssc"],) if len(clusters) == 1 else out_fit.vcov_meta["ssc_terms"]
        )
        right = Scores(out_cols, out_resid, centers=out_centers)
        p_idx = list(range(offset, offset + ne))
        q_idx = list(range(offset, offset + ne + nm))
        ab_cov = np.zeros((ne, nm, len(out_coefs)), dtype=np.float64)
        for k, m in enumerate(mediators):
            mf = med_fits[m]
            m_bread, m_cols, m_resid, m_centers = mf._score_state
            m_terms = (
                (mf.vcov_meta["ssc"],) if len(clusters) == 1 else mf.vcov_meta["ssc_terms"]
            )
            weights = [np.sign(a) * np.sqrt(abs(a * b)) for a, b in zip(m_terms, out_terms)]
            meats = engine.meat(frame, Scores(m_cols, m_resid, centers=m_centers), right, by=by)
            ab_cov[:, k, q_idx] = sum(
                w * (m_bread[p_idx, :] @ mp.matrix @ out_bread[:, q_idx])
                for w, mp in zip(weights, meats)
            )

    if nm == 0 or ne == 0:
        med_part = np.zeros(ne, dtype=np.float64)
    elif nm == 1:
        med_part = np.where(np.isfinite(A_var[:, 0]), np.maximum((B[0] ** 2) * A_var[:, 0], 0.0), np.nan)
    else:
        first_med = med_fits[mediators[0]]
        m_bread, m_cols, _, _ = first_med._score_state
        resid_comb: Dict[str, float] = {}
        centers_comb: Dict[str, float] = {}
        for k, m in enumerate(mediators):
            bk = float(B[k])
            _, _, r_k, c_k = med_fits[m]._score_state
            for col_name, coef_val in r_k.items():
                resid_comb[col_name] = resid_comb.get(col_name, 0.0) + bk * coef_val
            centers_comb.update(c_k)
        B_p = m_bread[offset : offset + ne, :]
        meta0 = first_med.vcov_meta
        if vcov_spec.vcov_type == "iid":
            rss_comb = float(
                engine.meat(frame, Scores((INTERCEPT,), resid_comb, centers=centers_comb))[0].matrix[0, 0]
            )
            raw_var = float(meta0["ssc"]) * np.diag(m_bread)[offset : offset + ne] * (
                rss_comb / max(1, n_obs - 1)
            )
        elif vcov_spec.vcov_type == "hetero":
            power = {"HC2": 0.5, "HC3": 1.0}.get(vcov_spec.vcov_detail, 0.0)
            lev_kw = {"leverage": m_bread, "power": power} if power else {}
            M = engine.meat(
                frame, Scores(m_cols, resid_comb, centers=centers_comb, **lev_kw)
            )[0].matrix
            raw_var = float(meta0["ssc"]) * np.einsum("ij,jk,ik->i", B_p, M, B_p)
        else:
            clusters = tuple(vcov_spec.cluster_vars or ())
            if len(clusters) == 1:
                M = engine.meat(
                    frame, Scores(m_cols, resid_comb, centers=centers_comb), by=((clusters[0],),)
                )[0].matrix
                raw_var = float(meta0["ssc"]) * np.einsum("ij,jk,ik->i", B_p, M, B_p)
            else:
                c1, c2 = clusters[0], clusters[1]
                parts = engine.meat(
                    frame, Scores(m_cols, resid_comb, centers=centers_comb),
                    by=((c1,), (c2,), (c1, c2)),
                )
                w1, w2, w12 = meta0["ssc_terms"]
                M = w1 * parts[0].matrix + w2 * parts[1].matrix + w12 * parts[2].matrix
                raw_var = np.einsum("ij,jk,ik->i", B_p, M, B_p)
        med_part = np.where(np.isfinite(raw_var), np.maximum(raw_var, 0.0), np.nan)

    IE_var = np.zeros((ne, nm), dtype=np.float64)
    TIE_var = np.zeros(ne, dtype=np.float64)
    TE_var = np.zeros(ne, dtype=np.float64)
    # covariances between the equations, which can make a two-way clustered variance negative
    IE_cross, TIE_cross, TE_cross = np.zeros((ne, nm)), np.zeros(ne), np.zeros(ne)
    for j in range(ne):
        for k in range(nm):
            b_i = offset + ne + k
            IE_var[j, k] = B[k] ** 2 * A_var[j, k] + A[j, k] ** 2 * float(out_vcov[b_i, b_i])
            if ab_cov is not None:
                IE_cross[j, k] = 2.0 * A[j, k] * B[k] * ab_cov[j, k, b_i]
        g = np.zeros(len(out_coefs), dtype=np.float64)
        g[offset + ne : offset + ne + nm] = A[j, :]
        TIE_var[j] = med_part[j] + float(g @ out_vcov @ g)
        if ab_cov is not None:
            TIE_cross[j] = 2.0 * float(B @ ab_cov[j] @ g)
        g_te = g.copy()
        g_te[offset + j] = 1.0
        TE_var[j] = med_part[j] + float(g_te @ out_vcov @ g_te)
        if ab_cov is not None:
            TE_cross[j] = 2.0 * float(B @ ab_cov[j] @ g_te)

    ie_se, tie_se, te_se = (
        _effect_se(IE_var, IE_cross), _effect_se(TIE_var, TIE_cross), _effect_se(TE_var, TE_cross)
    )
    if any(
        (np.isnan(se) & np.isfinite(var)).any()
        for se, var in ((ie_se, IE_var), (tie_se, TIE_var), (te_se, TE_var))
    ):
        warnings.warn(
            "The variance of at least one mediation effect is negative; its standard error is NaN.",
            UserWarning,
            stacklevel=2,
        )
    effects = MediationEffects(
        exposure_names=exposures,
        mediator_names=mediators,
        direct=DE,
        direct_se=de_se,
        indirect=IE,
        indirect_se=ie_se,
        total_indirect=TIE,
        total_indirect_se=tie_se,
        total=TE,
        total_se=te_se,
    )
    return MediationFitResult(out_fit, med_fits, effects, dropped_all)


def _dedupe_terms(terms: Sequence[Term]) -> List[Term]:
    """Deduplicate identical Term entries while preserving conflicts for prepare()."""
    seen: Dict[str, Term] = {}
    out: List[Term] = []
    for t in terms:
        prev = seen.get(t.name)
        if prev is not None and prev.expr == t.expr:
            continue
        seen[t.name] = t
        out.append(t)
    return out


def _distinct_ratio(arrays: Sequence[np.ndarray], seed: int) -> float:
    """Share of distinct rows in a seeded sample, sized as in ``sample_distinct_ratio``."""
    n = len(arrays[0])
    if n > 200_000:  # blocks of neighbouring rows, as DuckDB samples large tables
        starts = np.random.default_rng(seed).choice(n // 2048, min(24, n // 2048), replace=False) * 2048
        rows = (starts[:, None] + np.arange(2048)).ravel()
    elif n > 100_000:
        rows = np.random.default_rng(seed).choice(n, 100_000, replace=False)
    else:
        rows = slice(None)
    ids = _combine([pd.factorize(a[rows])[0] for a in arrays])
    return len(np.unique(ids)) / len(ids) if len(ids) else 0.0


class _LinearEstimator(DuckEstimator):
    """Shared engine-backed pipeline for DuckRegression, DuckFE, Duck2SLS and DuckMediation."""

    _CLUSTER_ALIAS = "__cluster__"
    _is_iv = False
    _allows_no_formula = False

    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        formula=None,
        compression: Any = "auto",
        duckdb_kwargs: dict = None,
        subset: str = None,
        engine: str = "numpy",
        remove_singletons: bool = True,
        vcov_spec: Optional[VcovSpec] = None,
        **kwargs,
    ):
        if formula is None and not self._allows_no_formula:
            raise ValueError("Formula object is required")

        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            compression=compression,
            duckdb_kwargs=duckdb_kwargs,
            engine=engine,
            remove_singletons=remove_singletons,
            **kwargs,
        )

        self.formula = formula
        self.subset = subset
        self.vcov_spec = vcov_spec
        self.ssc_config = vcov_spec.ssc.to_dict() if vcov_spec is not None else None

        if formula is not None:
            self.outcome_vars = formula.get_outcome_names()
            if not self.outcome_vars:
                raise ValueError("No outcome variables provided")
            self.covariates = [
                v.name for v in self.formula.covariates if not v.is_intercept()
            ] + [i.name for i in self.formula.interactions]
            self.strata_cols = [
                v.sql_name for v in self.formula.covariates if not v.is_intercept()
            ] + [i.sql_name for i in self.formula.interactions]
            self.fe_cols = formula.get_fe_names()
            self.has_intercept = bool(getattr(formula, "has_intercept", True))
        else:
            self.outcome_vars = []
            self.covariates = []
            self.strata_cols = []
            self.fe_cols = []
            self.has_intercept = True
        self.cluster_col = None

        self._boolean_cols: Optional[set] = None
        self.n_compressed_rows: Optional[int] = None
        self.n_compression_base_rows: Optional[int] = None
        self._results = None
        self.vcov_meta: Optional[Dict[str, Any]] = None
        self._df_compressed: Optional[pd.DataFrame] = None
        self._data_fetched: bool = False
        self._retained_state: Optional[tuple] = None
        self._live_cleanup: List[tuple] = []
        self._integer_columns: Optional[set] = None  # known when NumPy read the source itself
        self._k_fe: int = 0
        self._fe_nesting_cache: Tuple[int, int] = (0, 0)
        self.demean_method: Optional[str] = None
        self._converged: Optional[bool] = None

    def get_vcov_fe_params(self) -> Tuple[int, int, int, int]:
        """Return (k_fe, n_fe, k_fe_nested, n_fe_fully_nested)."""
        return (self._k_fe, len(self.fe_cols), *self._fe_nesting_cache)

    @property
    def nobs(self) -> int:
        return getattr(self, "n_obs", 0)

    @property
    def df_compressed(self) -> Optional[pd.DataFrame]:
        if self._df_compressed is not None:
            return self._df_compressed
        if self._closed:
            raise RuntimeError(
                "Compressed data were released when fitting completed. "
                "Refit with retain_compressed=True to preserve df_compressed."
            )
        if self._retained_state is not None:
            engine, frame, outcome, regressors, clusters = self._retained_state
            self._df_compressed = self._build_df_compressed(
                engine, frame, outcome, regressors, clusters
            )
            self._data_fetched = True
        return self._df_compressed

    @df_compressed.setter
    def df_compressed(self, value: Optional[pd.DataFrame]) -> None:
        self._df_compressed = value
        self._data_fetched = value is not None

    def prepare_data(self):
        raise NotImplementedError("Use fit()")

    def compress_data(self):
        raise NotImplementedError("Use fit()")

    def estimate(self) -> np.ndarray:
        raise NotImplementedError("Use fit()")

    def fit_vcov(self, se_method: str = SEMethod.HC1):
        raise NotImplementedError("Use fit()")

    def _cleanup_tracked(self, keep_retained: bool = False) -> None:
        retained_frame = self._retained_state[1] if (keep_retained and self._retained_state) else None
        retained_mundlak = (
            MundlakTransformer._RESULT_TABLE
            if (keep_retained and self._retained_state and getattr(self, "method", None) == "mundlak")
            else None
        )
        remaining = []
        for kind, obj, eng in reversed(self._live_cleanup):
            if kind == "frame" and obj is retained_frame:
                remaining.append((kind, obj, eng))
                continue
            if kind == "table" and obj == retained_mundlak:
                remaining.append((kind, obj, eng))
                continue
            try:
                if kind == "frame":
                    eng.drop(obj)
                elif self.conn is not None:
                    self.conn.execute(f"DROP {kind.upper()} IF EXISTS {quote_identifier(obj)}")
            except Exception:
                pass
        self._live_cleanup = list(reversed(remaining))

    def close(self):
        if self._closed:
            return
        try:
            self._cleanup_tracked(keep_retained=False)
            self._retained_state = None
        finally:
            super().close()

    def _warn_nonfinite(self, count: int) -> None:
        if count and not self._nonfinite_counted:
            self._nonfinite_counted = True
            warnings.warn(
                f"Dropped {count} row(s) with non-finite transformed values "
                "(e.g. log of zero or of a negative number).",
                UserWarning,
                stacklevel=2,
            )

    def _build_df_compressed(
        self,
        engine,
        frame,
        outcome: str,
        regressors: Sequence[str],
        clusters: Sequence[str],
    ) -> pd.DataFrame:
        p = engine.patterns(frame)
        n = p["n"]
        term_to_sql: Dict[str, str] = {}
        if self.formula is not None:
            for var in (
                *self.formula.outcomes,
                *self.formula.covariates,
                *self.formula.fixed_effects,
                *self.formula.endogenous,
                *self.formula.instruments,
                *self.formula.mediators,
            ):
                term_to_sql[var.display_name] = var.sql_name
            for inter in self.formula.interactions:
                term_to_sql[inter.name] = inter.sql_name
            for mfe in self.formula.merged_fes:
                term_to_sql[mfe.name] = mfe.sql_name

        reg_set = set(regressors)
        data: Dict[str, Any] = {}
        for r in regressors:
            data[term_to_sql.get(r, r)] = p["values"][r]
        for idx, c in enumerate(clusters):
            c_sql = term_to_sql.get(c, c)
            if c in reg_set:
                if self.fe_cols or self.compression not in (-1, None):
                    alias = self._CLUSTER_ALIAS if len(clusters) == 1 else f"__cluster_{idx}__"
                    data[alias] = p["by"][c]
            else:
                data[c_sql] = p["by"][c]

        data[self._weight_col] = n
        y_sql = self.formula.outcomes[0].sql_name if self.formula is not None else outcome
        mean_y = np.asarray(p["values"][outcome], dtype=np.float64)
        wss_y = np.asarray(p["within"][outcome], dtype=np.float64)
        data[f"sum_{y_sql}"] = n * mean_y
        data[f"sum_{y_sql}_sq"] = wss_y + n * (mean_y ** 2)
        data[f"sum_{y_sql}_wss"] = wss_y
        return pd.DataFrame(data)

    def _explicit_engine(self) -> Optional[str]:
        return None if self.engine == "auto" else self.engine

    def _source_row_count(self) -> int:
        n_rows = getattr(self, "_source_n_rows", None)
        if n_rows is None:
            n_rows = row_count(self._source)
        if n_rows is not None:
            return int(n_rows)
        src = _source_relation_sql(self.table_name)
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0])

    def _memory_budget(self) -> int:
        if self._conn is not None or not self._read_directly:
            limit = self.conn
        else:  # DuckDB's own default is 80% of memory
            limit = (self.duckdb_kwargs or {}).get("memory_limit") or f"{int(0.8 * detect_memory_cap())}B"
        return min(2 * 1024**3, duckdb_memory_budget(limit))

    def _can_read_directly(self, spec: ModelSpec, terms: Sequence[Term]) -> bool:
        """Whether NumPy may read the source without DuckDB, before looking at the columns."""
        sizes = [(self.duckdb_kwargs or {}).get(k) for k in ("memory_limit", "max_temp_directory_size")]
        if not self._read_directly or not all(s is None or _SIZE.fullmatch(str(s)) for s in sizes):
            return False  # DuckDB reports a wrong setting
        exprs = [t.expr for t in terms] + ([spec.sample.where] if spec.sample.where is not None else [])
        return not any(_has_sql(e) for e in exprs)

    def _read_into_arrays(self, engine, spec: ModelSpec, terms, effects, keys):
        """A NumPy frame read without DuckDB, or None if DuckDB has to read the source."""
        needed = dict.fromkeys(c for t in terms for c in columns(t.expr))
        if spec.sample.where is not None:
            needed.update(dict.fromkeys(columns(spec.sample.where)))
        if not needed:
            return None
        try:
            relation = load(self._source, engine, list(needed))
            frame = engine.prepare(relation, terms, spec.sample, effects=effects, keys=keys)
        except (ImportError, KeyError, NotImplementedError, TypeError) as exc:
            logger.debug("DuckDB reads the source: %s", exc)
            return None
        self._integer_columns = {c for c, v in relation.items() if getattr(v.dtype, "kind", "O") in "biu"}
        return frame

    def _choose_pooled_engine(self, n_rows: int, k_cols: int, n_clusters: int) -> str:
        self.estimated_memory = 3 * int(n_rows) * (8 * (k_cols + 2) + 8 * n_clusters)
        budget = self._memory_budget()
        return "numpy" if (n_rows < 50_000 and self.estimated_memory < budget) else "duckdb"

    def _choose_fe_engine(self, db_frame, fe_names: Sequence[str], n_var_cols: int) -> str:
        n_rows = int(db_frame.n_obs)
        if n_rows == 0:
            return "duckdb"
        fe_bytes = 8 * len(fe_names)
        if fe_names:
            try:
                col_types = {
                    row[0]: str(row[1]).upper()
                    for row in self.conn.execute(f"DESCRIBE {db_frame.table}").fetchall()
                }
                fe_bytes = sum(
                    64
                    if any(
                        t in col_types.get(db_frame.k(fe), "")
                        for t in ("VARCHAR", "CHAR", "TEXT", "STRING", "JSON", "BLOB", "STRUCT")
                    )
                    else 8
                    for fe in fe_names
                )
            except Exception:
                fe_bytes = 64 * len(fe_names)
        row_bytes = max(8, 8 * n_var_cols + fe_bytes)
        self.estimated_memory = 3 * n_rows * row_bytes
        budget = self._memory_budget()
        return "numpy" if self.estimated_memory < budget else "duckdb"

    def _fits_before_filtering(self, n_effects: int, n_var_cols: int) -> bool:
        """Whether even the unfiltered rows fit in memory, with every effect counted as text.

        If not, ``_choose_fe_engine`` decides on the filtered rows.
        """
        n_rows = self._source_row_count()
        self.estimated_memory = 3 * n_rows * (8 * n_var_cols + 64 * n_effects)
        return 0 < self.estimated_memory < self._memory_budget()

    def _sample_filter(self, spec: ModelSpec) -> str:
        """WHERE clause of a pooled fit on the raw source, so that sampling reaches the scan."""
        terms = (*spec.outcomes, *spec.exogenous, *spec.clusters)
        floats = self._get_float_columns()
        parts = [
            f"isfinite({quote_identifier(c)})" if c in floats else f"{quote_identifier(c)} IS NOT NULL"
            for c in dict.fromkeys(c for t in terms for c in columns(t.expr))
        ]
        parts += [
            f"isfinite(CAST({_sql(t.expr)} AS DOUBLE))"
            for t in (*spec.outcomes, *spec.exogenous)
            if t.expr[0] != "col"
        ]
        if spec.sample.where is not None:
            parts.append(_sql(spec.sample.where))
        return f"WHERE {' AND '.join(parts)}" if parts else ""

    def _resolve_compression_setting(
        self,
        spec: ModelSpec,
        engine,
        frame,
        regressors: Sequence[str],
        clusters: Sequence[str],
    ) -> Optional[int]:
        if self.compression != "auto":
            self.resolved_compression = self.compression
            return self.compression

        if not spec.effects and isinstance(engine, ArrayEngine):
            keys = [frame.raw[t.name] for t in (*spec.exogenous, *spec.clusters)]
            ratio = _distinct_ratio(keys, int(self.seed)) if keys else 0.0
            resolved = None if ratio <= 0.75 else -1
        elif not spec.effects:
            keys = [_sql(t.expr) for t in (*spec.exogenous, *spec.clusters)]
            if not keys:
                resolved, ratio = None, 0.0
            else:
                where = self._sample_filter(spec)
                n_rows = getattr(self, "_source_n_rows", None)
                ratio = sample_distinct_ratio(
                    self.conn, self.table_name, keys, where, int(self.seed), n_rows=n_rows
                )
                resolved = None if ratio <= 0.75 else -1
        else:
            sample_keys = [*regressors, *clusters]
            if not sample_keys:
                resolved, ratio = None, 0.0
            elif isinstance(engine, DuckDBEngine):
                key_sqls = [frame.v(r) for r in regressors] + [frame.k(c) for c in clusters]
                ratio = sample_distinct_ratio(
                    self.conn, frame.table, key_sqls, "", int(self.seed), n_rows=frame.n_obs
                )
                resolved = None if ratio <= 0.75 else -1
            else:
                ratio = _distinct_ratio(
                    [frame.x[r] for r in regressors] + [frame.raw[c] for c in clusters], int(self.seed)
                )
                resolved = None if ratio <= 0.75 else -1

        self.compression = self.resolved_compression = resolved
        self.round_strata = None
        self.metadata["compression_sample_ratio"] = ratio
        return resolved

    def _validate_nested(self, engine, frame, spec: ModelSpec) -> None:
        for child_name, parent_term in spec.nested:
            if engine.count_groups(frame, [child_name, parent_term.name]) > engine.count_groups(
                frame, [child_name]
            ):
                raise ValueError(
                    f"{child_name} is not nested in {parent_term.name}. "
                    f"Some {child_name} values map to multiple {parent_term.name} values."
                )

    def _fe_nesting_stats(
        self,
        engine,
        frame,
        fe_names: Sequence[str],
        levels_map: Mapping[str, int],
        redundant: frozenset,
        clusters: Sequence[str],
    ) -> Tuple[int, int]:
        if not fe_names or self._no_vcov:
            return 0, 0
        already = set()
        k_nested = 0
        n_nested = 0
        if len(fe_names) >= 2:
            for fe in fe_names:
                if fe in redundant:
                    already.add(fe)
                    n_nested += 1
                    k_nested += int(levels_map[fe])
        if clusters:
            for fe in fe_names:
                if fe in already:
                    continue
                for c in clusters:
                    if fe == c or engine.count_groups(frame, [fe, c]) == levels_map[fe]:
                        already.add(fe)
                        n_nested += 1
                        k_nested += int(levels_map[fe])
                        break
        return k_nested, n_nested

    def _maybe_warn_low_compression(self, regressors: Sequence[str]) -> None:
        if self.compression is not None or self.round_strata is not None:
            return
        if not self.n_obs or self.n_compressed_rows is None:
            return
        if (self.n_compressed_rows / self.n_obs) < 0.95:
            return
        if not self._has_likely_continuous_rhs():
            return
        logger.warning(
            "Weak FE compression after demeaning (%s strata for %s observations). "
            "If the RHS contains continuous covariates, consider setting "
            "compression to improve memory use.",
            self.n_compressed_rows,
            self.n_obs,
        )

    def _has_likely_continuous_rhs(self) -> bool:
        integer_like = {
            "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
            "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
            "BOOLEAN",
        }
        if self.formula is None:
            return True
        if self._integer_columns is not None:
            source_types = dict.fromkeys(self._integer_columns, "BIGINT")
        else:
            src = _source_relation_sql(self.table_name)
            source_types = {
                row[0]: row[1]
                for row in self.conn.execute(
                    f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {src})"
                ).fetchall()
            }
        for var in self.formula.covariates:
            if var.is_intercept():
                continue
            if var.transform != TransformType.NONE or var.is_expr():
                return True
            col_type = source_types.get(var.sql_name)
            if col_type is None or col_type.upper() not in integer_like:
                return True
        return False

    def _build_spec(
        self,
        vcov_label: str,
        clusters_arg: Tuple[str, ...],
        subset_clean: Optional[str],
        singleton_mode: str,
    ) -> ModelSpec:
        return from_formula(
            self.formula,
            vcov=vcov_label,
            clusters=clusters_arg,
            subset=subset_clean,
            singletons=singleton_mode,
        )

    def fit(self, se_method: str = SEMethod.IID):
        logger.debug("fit() START with se_method=%s", se_method)
        self._no_vcov = se_method in (SEMethod.NONE, "none")

        if isinstance(se_method, dict) or (
            self.vcov_spec is None and not self._no_vcov and se_method is not None
        ):
            self.vcov_spec = VcovSpec.build(
                se_method=se_method,
                has_fixef=bool(self.fe_cols),
                is_iv=self._is_iv,
                has_cluster_col=bool(self.cluster_col),
            )
        elif self.vcov_spec is not None and not self._no_vcov:
            effective = self.vcov_spec.vcov_detail
            if effective not in (SEMethod.IID, SEMethod.HC1, SEMethod.CRV1, "HC2", "HC3", "hetero"):
                raise VcovTypeNotSupportedError(
                    f"Unsupported se_method '{effective}'. "
                    "Supported types: iid, hetero, HC1, HC2, HC3, CRV1, none."
                )

        vcov_spec = self.vcov_spec
        if not self._no_vcov and vcov_spec is None:
            vcov_spec = self.vcov_spec = VcovSpec.build(
                SEMethod.HC1, has_fixef=bool(self.fe_cols), is_iv=self._is_iv
            )
        if vcov_spec is not None and vcov_spec.is_clustered and not vcov_spec.cluster_vars:
            if not self.cluster_col:
                raise ValueError("CRV1 needs a cluster variable, e.g. {'CRV1': 'cluster_col'}.")
            vcov_spec = self.vcov_spec = replace(vcov_spec, cluster_vars=[self.cluster_col])

        clusters_arg = tuple(vcov_spec.cluster_vars or ()) if vcov_spec is not None else ()
        if vcov_spec is not None:
            self.ssc_config = vcov_spec.ssc.to_dict()
        vcov_label = vcov_spec.vcov_detail if vcov_spec is not None else SEMethod.HC1
        subset_clean = self.subset.strip() or None if self.subset is not None else None
        singleton_mode = "keep" if not self.remove_singletons else self.singleton_pruning
        spec = self._build_spec(vcov_label, clusters_arg, subset_clean, singleton_mode)

        fe_names = tuple(t.name for t in spec.effects)
        clusters = tuple(t.name for t in spec.clusters)
        if vcov_spec is not None and vcov_spec.is_clustered and list(clusters) != list(vcov_spec.cluster_vars or ()):
            vcov_spec = self.vcov_spec = replace(vcov_spec, cluster_vars=list(clusters))
        nested_parents = tuple(p.name for _, p in spec.nested)
        all_keys = tuple(dict.fromkeys([*fe_names, *clusters, *nested_parents]))
        all_terms = _dedupe_terms([
            *spec.outcomes,
            *spec.exogenous,
            *spec.endogenous,
            *spec.instruments,
            *spec.mediators,
            *spec.effects,
            *spec.clusters,
            *(parent for _, parent in spec.nested),
        ])
        outcome_name = spec.outcomes[0].name
        # the numeric right-hand side: absorbed, fetched and kept together
        cov_names = tuple(dict.fromkeys(
            t.name for t in (*spec.exogenous, *spec.endogenous, *spec.instruments, *spec.mediators)
        ))

        is_fe = bool(spec.effects)
        is_mundlak = is_fe and getattr(self, "method", "iterative_demean") == "mundlak"
        explicit = self._explicit_engine()
        was_auto = explicit is None
        arr_engine = ArrayEngine()
        initial_compression = self.compression

        succeeded = False
        try:
            if is_mundlak:
                fit_res, engine_name = self._fit_mundlak(
                    DuckDBEngine(self.conn),
                    arr_engine,
                    spec,
                    all_terms,
                    all_keys,
                    outcome_name,
                    cov_names,
                    fe_names,
                    clusters,
                    nested_parents,
                    explicit,
                    was_auto,
                    vcov_spec,
                )
            else:
                fit_res, engine_name = self._fit_ols_or_demean(
                    arr_engine,
                    spec,
                    all_terms,
                    all_keys,
                    outcome_name,
                    cov_names,
                    fe_names,
                    clusters,
                    explicit,
                    was_auto,
                    vcov_spec,
                    initial_compression,
                )

            self.point_estimate = fit_res.coefficients
            self.coef_names_ = fit_res.coef_names
            self.dropped_collinear = fit_res.dropped_collinear
            self.vcov = fit_res.vcov
            self.vcov_meta = fit_res.vcov_meta
            self.fit_stats = fit_res.fit_stats
            self._se_type = fit_res.se_type
            self.resolved_engine = engine_name
            if self.n_obs:
                comp_rows = self.n_compressed_rows or self.n_obs
                self.compression_ratio = comp_rows / self.n_obs
            self.metadata.update({
                "resolved_engine": self.resolved_engine,
                "resolved_compression": self.resolved_compression,
                "estimated_memory": self.estimated_memory,
                "compression_ratio": self.compression_ratio,
                "map_iterations": self.map_iterations,
            })
            for setting in ("threads", "memory_limit", "max_temp_directory_size") if self._conn is not None else ():
                try:
                    self.metadata[setting] = self.conn.execute(
                        f"SELECT current_setting('{setting}')"
                    ).fetchone()[0]
                except Exception:
                    pass
            succeeded = True
        finally:
            self._cleanup_tracked(keep_retained=succeeded and self.keep_connection_open and not self.retain_compressed)
            if not self.keep_connection_open:
                self.close()

        logger.debug("fit() END")

    def _fit_ols_or_demean(
        self,
        arr_engine: ArrayEngine,
        spec: ModelSpec,
        all_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        cov_names: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        explicit: Optional[str],
        was_auto: bool,
        vcov_spec: Optional[VcovSpec],
        initial_compression: Any,
    ) -> Tuple[LinearFitResult, str]:
        is_fe = bool(fe_names)
        pre_prepared_db_frame = None
        direct = explicit != "duckdb" and self._can_read_directly(spec, all_terms)

        if explicit is not None:
            engine_name = explicit
        elif is_fe and direct and self._fits_before_filtering(len(fe_names), len(cov_names) + 1):
            engine_name = "numpy"
        elif is_fe:
            direct = False
            db_engine = DuckDBEngine(self.conn)
            keep_sample = SampleSpec(spec.sample.where, "keep")
            pre_prepared_db_frame = db_engine.prepare(
                self.table_name, all_terms, keep_sample, effects=fe_names, keys=all_keys
            )
            self._live_cleanup.append(("frame", pre_prepared_db_frame, db_engine))
            self._warn_nonfinite(pre_prepared_db_frame.dropped["nonfinite"])
            if pre_prepared_db_frame.n_obs == 0:
                self.n_obs = 0
                self._raise_if_no_observations()
            engine_name = self._choose_fe_engine(
                pre_prepared_db_frame, fe_names, len(cov_names) + 1
            )
            if engine_name == "duckdb" and spec.sample.singletons != "keep":
                db_engine.drop(pre_prepared_db_frame)
                pre_prepared_db_frame = None
        else:
            n_rows = self._source_row_count()
            engine_name = self._choose_pooled_engine(
                n_rows, len(cov_names) + int(spec.intercept), len(clusters)
            )

        if engine_name == "numpy":
            try:
                return (
                    self._run_numpy_ols_or_demean(
                        direct,
                        arr_engine,
                        spec,
                        all_terms,
                        all_keys,
                        outcome_name,
                        cov_names,
                        fe_names,
                        clusters,
                        vcov_spec,
                        initial_compression,
                        pre_prepared_db_frame,
                    ),
                    "numpy",
                )
            except MemoryError as exc:
                stage = getattr(exc, "_omnireg_stage", "post")
                if not was_auto:
                    raise
                self._cleanup_tracked(keep_retained=False)
                self._integer_columns = None
                pre_prepared_db_frame = None
                if stage == "absorb" and is_fe:
                    self.metadata["numpy_demean_memory_fallback"] = True
                else:
                    self.metadata["numpy_memory_fallback"] = True
                self.compression = initial_compression
                engine_name = "duckdb"

        return (
            self._run_duckdb_ols_or_demean(
                DuckDBEngine(self.conn),
                spec,
                all_terms,
                all_keys,
                outcome_name,
                cov_names,
                fe_names,
                clusters,
                vcov_spec,
                initial_compression,
                pre_prepared_db_frame,
            ),
            "duckdb",
        )

    def _run_numpy_ols_or_demean(
        self,
        direct: bool,
        arr_engine: ArrayEngine,
        spec: ModelSpec,
        all_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        cov_names: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        vcov_spec: Optional[VcovSpec],
        initial_compression: Any,
        pre_prepared_db_frame=None,
    ) -> LinearFitResult:
        is_fe = bool(fe_names)
        try:
            frame = self._read_into_arrays(arr_engine, spec, all_terms, fe_names, all_keys) if direct else None
            if frame is not None:
                self._warn_nonfinite(frame.dropped["nonfinite"])
            else:
                db_engine = DuckDBEngine(self.conn)
                db_frame = pre_prepared_db_frame
                if db_frame is None:
                    db_frame = db_engine.prepare(
                        self.table_name,
                        all_terms,
                        SampleSpec(spec.sample.where, "keep"),
                        effects=fe_names,
                        keys=all_keys,
                    )
                    self._live_cleanup.append(("frame", db_frame, db_engine))
                    self._warn_nonfinite(db_frame.dropped["nonfinite"])

                fetched_rel, plain_terms = db_engine.fetch(db_frame)
                db_engine.drop(db_frame)
                frame = arr_engine.prepare(
                    fetched_rel,
                    plain_terms,
                    SampleSpec(where=None, singletons=spec.sample.singletons),
                    effects=fe_names,
                    keys=all_keys,
                )
                del fetched_rel
            self._live_cleanup.append(("frame", frame, arr_engine))
            self.n_rows_dropped_singletons = int(frame.dropped["singletons"])
            if direct and is_fe and self.estimated_memory is not None:  # now for the filtered rows
                key_bytes = sum(8 if frame.raw[fe].dtype.kind in "biuf" else 64 for fe in fe_names)
                self.estimated_memory = 3 * (frame.n_obs + self.n_rows_dropped_singletons) * (
                    8 * (len(cov_names) + 1) + key_bytes
                )
            if frame.n_obs == 0:
                self.n_obs = 0
                self._raise_if_no_observations()

            levels_map: Dict[str, int] = {}
            redundant = frozenset()
            pre_demean_ss = None
            k_fe = 0
            if is_fe:
                self._validate_nested(arr_engine, frame, spec)
                absorbed = arr_engine.absorb(
                    frame,
                    fe_names,
                    [outcome_name, *cov_names],
                    max_iterations=self.max_iterations,
                    tolerance=self.tolerance,
                    order=self.fe_order,
                    drop_constant=self.drop_constant_variables,
                )
                frame = absorbed.frame
                self._live_cleanup.append(("frame", frame, arr_engine))
                levels_map = absorbed.levels
                redundant = absorbed.redundant
                pre_demean_ss = absorbed.ss_before
                self.map_iterations = absorbed.iterations
                self.demean_method = absorbed.method
                self._converged = absorbed.converged
                k_fe = sum(levels_map.values())
                self._k_fe = k_fe
        except MemoryError as exc:
            exc._omnireg_stage = "absorb"
            raise

        self.n_obs = int(frame.n_obs)
        k_fe_nested, n_fe_fully_nested = self._fe_nesting_stats(
            arr_engine, frame, fe_names, levels_map, redundant, clusters
        )
        self._fe_nesting_cache = (k_fe_nested, n_fe_fully_nested)

        comp = self._resolve_compression_setting(spec, arr_engine, frame, cov_names, clusters)
        if comp != -1:
            digits = None if comp is None else int(comp)
            compressed = arr_engine.compress(
                frame, keys=cov_names, cols=[outcome_name], by=clusters, digits=digits
            )
            arr_engine.drop(frame)
            frame = compressed
            self._live_cleanup.append(("frame", frame, arr_engine))

        self.n_compressed_rows = int(frame.n_patterns)
        self.n_compression_base_rows = self.n_obs
        if is_fe and initial_compression is None:
            self._maybe_warn_low_compression(cov_names)

        res = self._fit_frame(
            arr_engine,
            frame,
            outcome_name,
            cov_names,
            intercept=(spec.intercept and not is_fe),
            vcov_spec=vcov_spec,
            no_vcov=self._no_vcov,
            collin_tol=self.collin_tol,
            pre_demean_ss=pre_demean_ss,
            k_fe=k_fe,
            n_fe=len(fe_names),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
        )
        self._finalize_frame_retention(arr_engine, frame, outcome_name, cov_names, clusters)
        return res

    def _run_duckdb_ols_or_demean(
        self,
        db_engine: DuckDBEngine,
        spec: ModelSpec,
        all_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        cov_names: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        vcov_spec: Optional[VcovSpec],
        initial_compression: Any,
        pre_prepared_db_frame=None,
    ) -> LinearFitResult:
        is_fe = bool(fe_names)
        if not is_fe and self.compression == "auto":
            self._resolve_compression_setting(spec, db_engine, None, cov_names, clusters)

        frame = pre_prepared_db_frame
        if frame is None:
            frame = db_engine.prepare(
                self.table_name,
                all_terms,
                spec.sample,
                effects=fe_names,
                keys=all_keys,
            )
            self._live_cleanup.append(("frame", frame, db_engine))
            self._warn_nonfinite(frame.dropped["nonfinite"])

        self.n_rows_dropped_singletons = int(frame.dropped["singletons"])
        if is_fe and spec.sample.singletons != "keep" and frame.n_obs == 0:
            self.n_obs = 0
            self._raise_if_no_observations()

        levels_map: Dict[str, int] = {}
        redundant = frozenset()
        pre_demean_ss = None
        k_fe = 0
        if is_fe:
            self._validate_nested(db_engine, frame, spec)
            absorbed = db_engine.absorb(
                frame,
                fe_names,
                [outcome_name, *cov_names],
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
                order=self.fe_order,
                drop_constant=self.drop_constant_variables,
            )
            frame = absorbed.frame
            self._live_cleanup.append(("frame", frame, db_engine))
            if frame.n_obs == 0:
                self.n_obs = 0
                self._raise_if_no_observations()
            levels_map = absorbed.levels
            redundant = absorbed.redundant
            pre_demean_ss = absorbed.ss_before
            self.map_iterations = absorbed.iterations
            self.demean_method = absorbed.method
            self._converged = absorbed.converged
            k_fe = sum(levels_map.values())
            self._k_fe = k_fe

        k_fe_nested, n_fe_fully_nested = self._fe_nesting_stats(
            db_engine, frame, fe_names, levels_map, redundant, clusters
        )
        self._fe_nesting_cache = (k_fe_nested, n_fe_fully_nested)

        comp = self._resolve_compression_setting(spec, db_engine, frame, cov_names, clusters)
        if comp != -1:
            digits = None if comp is None else int(comp)
            compressed = db_engine.compress(
                frame, keys=cov_names, cols=[outcome_name], by=clusters, digits=digits
            )
            db_engine.drop(frame)
            frame = compressed
            self._live_cleanup.append(("frame", frame, db_engine))
            if frame.n_obs == 0:
                self.n_obs = 0
                self._raise_if_no_observations()

        res = self._fit_frame(
            db_engine,
            frame,
            outcome_name,
            cov_names,
            intercept=(spec.intercept and not is_fe),
            vcov_spec=vcov_spec,
            no_vcov=self._no_vcov,
            collin_tol=self.collin_tol,
            pre_demean_ss=pre_demean_ss,
            k_fe=k_fe,
            n_fe=len(fe_names),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
        )
        if res.n_obs == 0:
            self.n_obs = 0
            self._raise_if_no_observations()

        self.n_obs = res.n_obs
        self.n_compressed_rows = int(frame.n_patterns)
        self.n_compression_base_rows = self.n_obs
        if is_fe and initial_compression is None:
            self._maybe_warn_low_compression(cov_names)
        self._finalize_frame_retention(db_engine, frame, outcome_name, cov_names, clusters)
        return res

    def _fit_mundlak(
        self,
        db_engine: DuckDBEngine,
        arr_engine: ArrayEngine,
        spec: ModelSpec,
        all_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        cov_names: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        nested_parents: Tuple[str, ...],
        explicit: Optional[str],
        was_auto: bool,
        vcov_spec: Optional[VcovSpec],
    ) -> Tuple[LinearFitResult, str]:
        cov_set = set(cov_names)
        primary_cluster = clusters[0] if (clusters and clusters[0] not in cov_set) else None
        carry_cols = [
            c for c in (*clusters[1:], *nested_parents) if c not in cov_set and c not in fe_names
        ]
        # Construct MundlakTransformer early so >2 FE error matches legacy validation order.
        prep_view = f"_omnireg_mk_{uuid.uuid4().hex}"
        transformer = MundlakTransformer(
            conn=self.conn,
            table_name=prep_view,
            fe_cols=list(fe_names),
            cluster_col=primary_cluster,
            remove_singletons=self.remove_singletons,
            covariate_cols=list(cov_names),
            carry_cols=carry_cols,
        )
        self._live_cleanup.append(("table", MundlakTransformer._RESULT_TABLE, db_engine))
        self._live_cleanup.append(("table", MundlakTransformer._FILTERED_TABLE, db_engine))

        prep_frame = db_engine.prepare(
            self.table_name,
            all_terms,
            SampleSpec(spec.sample.where, "keep"),
            effects=fe_names,
            keys=all_keys,
        )
        self._live_cleanup.append(("frame", prep_frame, db_engine))
        self._warn_nonfinite(prep_frame.dropped["nonfinite"])

        proj = ", ".join(
            f"{prep_frame.k(t.name) if t.name in prep_frame.k_col else prep_frame.v(t.name)} AS {quote_identifier(t.name)}"
            for t in all_terms
        )
        self.conn.execute(f"CREATE TEMP VIEW {prep_view} AS SELECT {proj} FROM {prep_frame.table}")
        self._live_cleanup.append(("view", prep_view, db_engine))
        transformer.fit_transform([outcome_name, *cov_names], where_clause="")
        self.conn.execute(f"DROP VIEW IF EXISTS {prep_view}")
        db_engine.drop(prep_frame)

        extra = list(transformer.extra_regressors)
        regressors = (*extra, *cov_names)
        nuisance_prefix_len = 1 + len(extra)
        self.map_iterations = 0
        self.demean_method = "mundlak"
        self._converged = bool(transformer.converged)
        self.n_rows_dropped_singletons = 0

        mundlak_terms = _dedupe_terms([
            Term(outcome_name, ("col", outcome_name)),
            *(Term(r, ("col", r)) for r in regressors),
            *(Term(fe, ("col", fe)) for fe in fe_names),
            *(Term(c, ("col", c)) for c in clusters),
            *(Term(p, ("col", p)) for p in nested_parents),
        ])

        initial_compression = self.compression
        n_rows = int(transformer.n_obs)
        engine_name = (
            explicit
            if explicit is not None
            else self._choose_pooled_engine(n_rows, 1 + len(regressors), len(clusters))
        )

        if engine_name == "numpy":
            try:
                return (
                    self._run_mundlak_on_numpy(
                        db_engine,
                        arr_engine,
                        spec,
                        mundlak_terms,
                        all_keys,
                        outcome_name,
                        regressors,
                        fe_names,
                        clusters,
                        nuisance_prefix_len,
                        transformer.df_correction,
                        vcov_spec,
                    ),
                    "numpy",
                )
            except MemoryError:
                if not was_auto:
                    raise
                self.metadata["numpy_memory_fallback"] = True
                self.compression = initial_compression
                self._cleanup_mundlak_frames_only(db_engine, arr_engine)
                engine_name = "duckdb"

        return (
            self._run_mundlak_on_duckdb(
                db_engine,
                spec,
                mundlak_terms,
                all_keys,
                outcome_name,
                regressors,
                fe_names,
                clusters,
                nuisance_prefix_len,
                transformer.df_correction,
                vcov_spec,
            ),
            "duckdb",
        )

    def _cleanup_mundlak_frames_only(self, db_engine: DuckDBEngine, arr_engine: ArrayEngine) -> None:
        kept = []
        for kind, obj, eng in self._live_cleanup:
            if kind == "frame":
                try:
                    eng.drop(obj)
                except Exception:
                    pass
            else:
                kept.append((kind, obj, eng))
        self._live_cleanup = kept

    def _mundlak_levels_and_nesting(self, engine, frame, fe_names, total_levels, clusters, spec):
        self._validate_nested(engine, frame, spec)
        if len(fe_names) == 1:
            levels_map = {fe_names[0]: int(total_levels)}
        else:
            levels_map = {fe: engine.count_groups(frame, [fe]) for fe in fe_names}
        k_fe_nested, n_fe_fully_nested = self._fe_nesting_stats(
            engine, frame, fe_names, levels_map, frozenset(), clusters
        )
        self._fe_nesting_cache = (k_fe_nested, n_fe_fully_nested)
        self._k_fe = int(total_levels)
        return int(total_levels), k_fe_nested, n_fe_fully_nested

    def _run_mundlak_on_numpy(
        self,
        db_engine: DuckDBEngine,
        arr_engine: ArrayEngine,
        spec: ModelSpec,
        mundlak_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        regressors: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        nuisance_prefix_len: int,
        total_levels: int,
        vcov_spec: Optional[VcovSpec],
    ) -> LinearFitResult:
        db_frame = db_engine.prepare(
            MundlakTransformer._RESULT_TABLE,
            mundlak_terms,
            SampleSpec(where=None, singletons="keep"),
            effects=fe_names,
            keys=all_keys,
        )
        self._live_cleanup.append(("frame", db_frame, db_engine))
        fetched, plain_terms = db_engine.fetch(db_frame)
        db_engine.drop(db_frame)

        frame = arr_engine.prepare(
            fetched,
            plain_terms,
            SampleSpec(where=None, singletons="keep"),
            effects=fe_names,
            keys=all_keys,
        )
        del fetched
        self._live_cleanup.append(("frame", frame, arr_engine))
        self.n_obs = int(frame.n_obs)

        k_fe, k_fe_nested, n_fe_fully_nested = self._mundlak_levels_and_nesting(
            arr_engine, frame, fe_names, total_levels, clusters, spec
        )
        comp = self._resolve_compression_setting(spec, arr_engine, frame, regressors, clusters)
        if comp != -1:
            digits = None if comp is None else int(comp)
            compressed = arr_engine.compress(
                frame, keys=regressors, cols=[outcome_name], by=clusters, digits=digits
            )
            arr_engine.drop(frame)
            frame = compressed
            self._live_cleanup.append(("frame", frame, arr_engine))

        self.n_compressed_rows = int(frame.n_patterns)
        self.n_compression_base_rows = self.n_obs
        res = self._fit_frame(
            arr_engine,
            frame,
            outcome_name,
            regressors,
            intercept=True,
            nuisance_prefix_len=nuisance_prefix_len,
            vcov_spec=vcov_spec,
            no_vcov=self._no_vcov,
            collin_tol=self.collin_tol,
            k_fe=k_fe,
            n_fe=len(fe_names),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
        )
        self.conn.execute(f"DROP TABLE IF EXISTS {MundlakTransformer._RESULT_TABLE}")
        self._finalize_frame_retention(arr_engine, frame, outcome_name, regressors, clusters)
        return res

    def _run_mundlak_on_duckdb(
        self,
        db_engine: DuckDBEngine,
        spec: ModelSpec,
        mundlak_terms: List[Term],
        all_keys: Tuple[str, ...],
        outcome_name: str,
        regressors: Tuple[str, ...],
        fe_names: Tuple[str, ...],
        clusters: Tuple[str, ...],
        nuisance_prefix_len: int,
        total_levels: int,
        vcov_spec: Optional[VcovSpec],
    ) -> LinearFitResult:
        frame = db_engine.prepare(
            MundlakTransformer._RESULT_TABLE,
            mundlak_terms,
            SampleSpec(where=None, singletons="keep"),
            effects=fe_names,
            keys=all_keys,
        )
        self._live_cleanup.append(("frame", frame, db_engine))
        self.n_obs = int(frame.n_obs)

        k_fe, k_fe_nested, n_fe_fully_nested = self._mundlak_levels_and_nesting(
            db_engine, frame, fe_names, total_levels, clusters, spec
        )
        comp = self._resolve_compression_setting(spec, db_engine, frame, regressors, clusters)
        if comp != -1:
            digits = None if comp is None else int(comp)
            compressed = db_engine.compress(
                frame, keys=regressors, cols=[outcome_name], by=clusters, digits=digits
            )
            db_engine.drop(frame)
            self.conn.execute(f"DROP TABLE IF EXISTS {MundlakTransformer._RESULT_TABLE}")
            frame = compressed
            self._live_cleanup.append(("frame", frame, db_engine))

        self.n_compressed_rows = int(frame.n_patterns)
        self.n_compression_base_rows = self.n_obs
        res = self._fit_frame(
            db_engine,
            frame,
            outcome_name,
            regressors,
            intercept=True,
            nuisance_prefix_len=nuisance_prefix_len,
            vcov_spec=vcov_spec,
            no_vcov=self._no_vcov,
            collin_tol=self.collin_tol,
            k_fe=k_fe,
            n_fe=len(fe_names),
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
        )
        self._finalize_frame_retention(db_engine, frame, outcome_name, regressors, clusters)
        return res

    def _fit_frame(self, engine, frame, outcome: str, regressors: Sequence[str], **kwargs) -> LinearFitResult:
        """The estimation step on a prepared (and absorbed) frame."""
        return fit_linear(engine, frame, outcome, regressors, **kwargs)

    def _finalize_frame_retention(
        self,
        engine,
        frame,
        outcome: str,
        regressors: Sequence[str],
        clusters: Sequence[str],
    ) -> None:
        if self.retain_compressed:
            self._df_compressed = self._build_df_compressed(
                engine, frame, outcome, regressors, clusters
            )
            self._data_fetched = True
            engine.drop(frame)
        elif self.keep_connection_open:
            self._retained_state = (engine, frame, outcome, tuple(regressors), tuple(clusters))
        else:
            engine.drop(frame)
