"""Mediation in Python, the reference for the compiled core. It goes with the Python engines."""

import copy
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from omnireg.core.engines.contract import INTERCEPT, Gram, Scores
from omnireg.core.engines.duckdb_engine import DuckDBEngine
from omnireg.core.linalg import collinear_columns
from omnireg.core.results import MediationEffects, MediationResults, RegressionResults
from omnireg.core.vcov import VcovSpec
from omnireg.estimators.base import SEMethod
from omnireg.estimators.linear import LinearFitResult, fit_linear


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
    empty = LinearFitResult(np.empty(0, dtype=np.float64), [], [], None, None, SEMethod.NONE, 0)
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


def fit_frame(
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
