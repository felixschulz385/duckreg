"""
Out-of-core OLS estimation using DuckDB sufficient statistics.
"""

import numpy as np
import logging
import warnings
from typing import List, Sequence, Tuple, Optional, Dict, Any, Union

import duckdb

from ..linalg import safe_solve, safe_inv
from ..vcov import (
    VcovContext,
    VcovSpec,
    compute_iid_vcov,
    compute_hetero_vcov,
    compute_cluster_vcov,
    compute_twoway_cluster_vcov,
)
from .. import (
    compute_sufficient_stats_sql,
    compute_residual_aggregates_sql,
)
from ..suffstats import SuffStats, compute_cross_sufficient_stats_sql
from .base import (
    DEFAULT_ALPHA,
    BaseFitter,
    FitterResult,
    _drop_collinear_columns,
    _resolve_vcov_spec,
)
from .numpy_fitter import NumpyFitter

logger = logging.getLogger(__name__)


class DuckDBFitter(BaseFitter):
    """Out-of-core OLS estimation using DuckDB sufficient statistics."""

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        alpha: float = DEFAULT_ALPHA,
        se_type: str = "stata",
        collin_tol: float = 1e-12,
    ):
        super().__init__(alpha=alpha, se_type=se_type, collin_tol=collin_tol)
        self.conn = conn
        self._last_result: Optional[FitterResult] = None
        self._ss_cols_cache: Dict[Tuple[str, str, str], Tuple[Optional[str], Optional[str]]] = {}

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def _resolve_ss_cols(
        self, table_name: str, y_col: str, weight_col: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """Find the within-stratum SS columns of ``y_col`` in ``table_name``.

        Returns ``(within_ss_col, sum_y_sq_col)``: the stable ``<y>_wss`` column when
        present, else the legacy ``<y>_sq`` column. Raises when neither exists and
        some stratum holds more than one observation, because the residual SS would
        silently miss all within-stratum variance (SEs too small).
        """
        from ...utils.formula_parser import quote_identifier
        key = (table_name, y_col, weight_col)
        if key in self._ss_cols_cache:
            return self._ss_cols_cache[key]
        y_bare = y_col.strip('"').strip("'")
        present = {
            r[0] for r in self.conn.execute(
                f"SELECT column_name FROM (DESCRIBE SELECT * FROM {quote_identifier(table_name)})"
            ).fetchall()
        }
        wss, sq = f"{y_bare}_wss", f"{y_bare}_sq"
        if wss in present:
            return self._ss_cols_cache.setdefault(key, (wss, None))
        if sq in present:
            return self._ss_cols_cache.setdefault(key, (None, sq))
        max_n = self.conn.execute(
            f"SELECT MAX({quote_identifier(weight_col)}) FROM {quote_identifier(table_name)}"
        ).fetchone()[0]
        if max_n is not None and max_n > 1:
            raise ValueError(
                f"Table '{table_name}' has strata with count > 1 but no '{wss}' or '{sq}' "
                f"column; the within-stratum variance of '{y_bare}' cannot be recovered. "
                f"Compress with SUM(y*y) and COUNT(*)*VAR_POP(y) alongside SUM(y)."
            )
        return self._ss_cols_cache.setdefault(key, (None, None))

    def fit(
        self,
        table_name: str,
        x_cols: List[str],
        y_col: str,
        weight_col: str = "count",
        add_intercept: bool = True,
        cluster_col: Optional[str] = None,
        coefficients: Optional[np.ndarray] = None,
        residual_x_cols: Optional[List[str]] = None,
        coef_names: Optional[List[str]] = None,
        allow_collinear_drop: bool = True,
        nuisance_prefix_len: int = 0,
        pre_demean_ss: Optional[Sequence[Optional[float]]] = None,
        compute_fit_stats: bool = True,
    ) -> FitterResult:
        """Fit WLS model using DuckDB sufficient statistics."""
        XtX, Xty, n_obs, sum_y, sum_y_sq, ss_coef_names = compute_sufficient_stats_sql(
            conn=self.conn, table_name=table_name, x_cols=x_cols,
            y_col=y_col, weight_col=weight_col, add_intercept=add_intercept,
            alpha=self.alpha, sum_y_sq_col=f"{y_col}_sq",
        )
        effective_names = list(coef_names) if coef_names is not None else ss_coef_names

        if residual_x_cols is not None and len(residual_x_cols) != len(x_cols):
            raise ValueError(
                f"residual_x_cols length ({len(residual_x_cols)}) must match x_cols length ({len(x_cols)})."
            )

        kept_indices = list(range(XtX.shape[0]))
        dropped_collinear: List[str] = []
        if coefficients is None and not self.alpha:
            XtX, Xty, effective_names, kept_indices, dropped_collinear = _drop_collinear_columns(
                XtX, Xty, effective_names, self.collin_tol, allow_collinear_drop,
                nuisance_prefix_len=nuisance_prefix_len,
                pre_demean_ss=pre_demean_ss,
            )

        offset = 1 if add_intercept else 0
        kept_add_intercept = (0 in kept_indices) if add_intercept else False
        rss_source_cols = residual_x_cols if residual_x_cols is not None else x_cols
        kept_rss_cols = [rss_source_cols[i - offset] for i in kept_indices if not (add_intercept and i == 0)]

        theta = (coefficients.flatten() if coefficients is not None
                 else safe_solve(XtX, Xty, self.alpha))

        rss: Optional[float] = None
        r_squared: Optional[float] = None
        if compute_fit_stats:
            # rss and tss from per-stratum residuals, not sum(y^2) - theta'X'y, which
            # cancels catastrophically when mean(y) >> sd(y).
            within_col, sq_col = self._resolve_ss_cols(table_name, y_col, weight_col)
            # One scan for both: per-stratum SS around the fit (rss) and around ybar (tss).
            from ..sql_builders import build_exact_stratum_ss_expr, build_residual_expr
            from ...utils.formula_parser import quote_identifier
            mean_y = sum_y / n_obs
            q_y, q_w = quote_identifier(y_col), quote_identifier(weight_col)
            if within_col or sq_col:
                ss_kw = dict(sum_y_col=y_col, sum_y_sq_col=sq_col, weight_col=weight_col,
                             within_ss_col=within_col)
                rss_expr = build_exact_stratum_ss_expr(
                    theta=theta, x_cols=kept_rss_cols, add_intercept=kept_add_intercept, **ss_kw)
                tss_expr = build_exact_stratum_ss_expr(
                    theta=np.array([mean_y]), x_cols=[], add_intercept=True, **ss_kw)
            else:  # observation-level table: no within-stratum variance
                all_x = ["1"] + list(kept_rss_cols) if kept_add_intercept else list(kept_rss_cols)
                rss_expr = f"POW({build_residual_expr(theta, all_x, y_col, weight_col)}, 2) * {q_w}"
                tss_expr = f"POW({q_y} / {q_w} - ({mean_y:.17e}), 2) * {q_w}"
            rss, tss = (float(v) for v in self.conn.execute(
                f"SELECT SUM({rss_expr}), SUM({tss_expr}) FROM {quote_identifier(table_name)}"
            ).fetchone())
            r_squared = max(0.0, 1.0 - rss / tss) if tss > 0 else 0.0

        result = FitterResult(
            coefficients=theta,
            coef_names=effective_names,
            n_obs=n_obs,
            vcov=None,
            se_type="none",
            r_squared=r_squared,
            rss=rss,
            XtX=XtX,
            Xty=Xty,
            n_clusters=None,
            vcov_meta={},
            dropped_collinear=dropped_collinear,
            kept_indices=kept_indices,
        )
        self._last_result = result
        return result

    # ------------------------------------------------------------------
    # fit_vcov
    # ------------------------------------------------------------------

    def fit_vcov(
        self,
        table_name: str,
        x_cols: List[str],
        y_col: str,
        weight_col: str = "count",
        add_intercept: bool = True,
        coefficients: Optional[np.ndarray] = None,
        cluster_col: Union[str, Sequence[str], None] = None,
        vcov_spec: VcovSpec = None,
        residual_x_cols: Optional[List[str]] = None,
        k_fe: int = 0,
        n_fe: int = 0,
        k_fe_nested: int = 0,
        n_fe_fully_nested: int = 0,
        existing_result: Optional[FitterResult] = None,
        z_cols: Optional[List[str]] = None,
        is_iv: bool = False,
        vcov_type: Optional[str] = None,
        ssc_config: Optional[Dict[str, Any]] = None,
        k_reg: Optional[int] = None,
        vcov_slice: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        """Compute variance-covariance matrix using DuckDB SQL."""
        vcov_spec = _resolve_vcov_spec(vcov_spec, vcov_type, ssc_config, bool(cluster_col))

        result = existing_result or self._last_result

        if result is not None and result.kept_indices is not None:
            kept = result.kept_indices
            offset = 1 if add_intercept else 0
            full_len = len(x_cols) + offset
            if full_len > len(kept):
                x_cols = [x_cols[i - offset] for i in kept if not (add_intercept and i == 0)]
                if residual_x_cols is not None and len(residual_x_cols) + offset > len(kept):
                    residual_x_cols = [
                        residual_x_cols[i - offset]
                        for i in kept
                        if not (add_intercept and i == 0)
                    ]
                if add_intercept:
                    add_intercept = 0 in kept

        if result and result.XtX is not None:
            XtX = result.XtX
            Xty = result.Xty
            n_obs = result.n_obs
            coef_names = result.coef_names
        else:
            sum_y_sq_col = f"{y_col}_sq"
            XtX, Xty, n_obs, _, _, coef_names = compute_sufficient_stats_sql(
                conn=self.conn, table_name=table_name, x_cols=x_cols,
                y_col=y_col, weight_col=weight_col, add_intercept=add_intercept,
                alpha=self.alpha, sum_y_sq_col=sum_y_sq_col,
            )

        n_features = XtX.shape[0]
        k_eff = n_features if k_reg is None else k_reg

        theta = (coefficients.flatten() if coefficients is not None
                 else result.coefficients.flatten() if result and result.coefficients is not None
                 else safe_solve(XtX, Xty, self.alpha))

        XtX_inv = (result.XtX_inv if result and result.XtX_inv is not None
                   else safe_inv(XtX, use_pinv=True))

        aggregates = {'XtX_inv': XtX_inv, 'theta': theta}

        # IV matrices
        tXZ = tZZinv = tZX = None
        if is_iv and z_cols is not None:
            iv_stats = compute_cross_sufficient_stats_sql(
                conn=self.conn, table_name=table_name,
                x_cols=x_cols, z_cols=z_cols,
                weight_col=weight_col, add_intercept=add_intercept,
            )
            tXZ = iv_stats['tXZ']
            tZZ = iv_stats['tZZ']
            if self.alpha:
                tZZ = tZZ + self.alpha * np.eye(tZZ.shape[0])
            tZZinv = safe_inv(tZZ, use_pinv=True)
            tZX = tXZ.T
            aggregates.update({'tXZ': tXZ, 'tZZinv': tZZinv, 'tZX': tZX})

        # Dispatch
        if vcov_spec.vcov_type == "CRV":
            agg = compute_residual_aggregates_sql(
                theta=theta, conn=self.conn, table_name=table_name,
                x_cols=x_cols, y_col=y_col, weight_col=weight_col,
                cluster_col=cluster_col, add_intercept=add_intercept,
                residual_x_cols=residual_x_cols,
                compute_rss=False, compute_cluster_meat=True,
                z_cols=z_cols, is_iv=is_iv,
            )
            context = VcovContext(
                N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
            )
            if 'meat_twoway' in agg:
                (m1, g1), (m2, g2), (m12, g12) = agg['meat_twoway']
                vcov, vcov_meta = compute_twoway_cluster_vcov(
                    bread=XtX_inv, context=context,
                    meat_1=m1, G1=g1, meat_2=m2, G2=g2, meat_12=m12, G12=g12,
                    ssc_config=vcov_spec.ssc,
                    is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                    slice_indices=vcov_slice,
                )
            else:
                vcov, vcov_meta = compute_cluster_vcov(
                    bread=XtX_inv, cluster_scores=None,
                    context=context, G=agg['n_clusters'], ssc_config=vcov_spec.ssc,
                    is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                    meat=agg['meat'],
                )
                aggregates['meat'] = agg['meat']
            aggregates['n_clusters'] = agg['n_clusters']

        elif vcov_spec.vcov_type == 'iid':
            # fit() already computed the exact rss for these coefficients.
            can_reuse_rss = (
                self.alpha == 0
                and result is not None
                and result.rss is not None
                and residual_x_cols is None
                and not is_iv
                and (
                    coefficients is None
                    or np.allclose(theta, result.coefficients.flatten())
                )
            )
            if can_reuse_rss:
                rss = result.rss
            else:
                within_col, sq_col = (None, None) if is_iv else self._resolve_ss_cols(
                    table_name, y_col, weight_col)
                rss = compute_residual_aggregates_sql(
                    theta=theta, conn=self.conn, table_name=table_name,
                    x_cols=x_cols, y_col=y_col, weight_col=weight_col,
                    add_intercept=add_intercept,
                    residual_x_cols=residual_x_cols, compute_rss=True,
                    is_iv=is_iv, within_ss_col=within_col, sum_y_sq_col=sq_col,
                )['rss']
            context = VcovContext(
                N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
            )
            vcov, vcov_meta = compute_iid_vcov(
                bread=XtX_inv, rss=rss, context=context,
                ssc_config=vcov_spec.ssc, is_iv=is_iv,
                tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
            )
            aggregates['rss'] = rss

        else:
            compute_lev = vcov_spec.vcov_detail in ["HC2", "HC3"]
            within_col, sq_col = (None, None) if is_iv else self._resolve_ss_cols(
                table_name, y_col, weight_col)

            agg = compute_residual_aggregates_sql(
                theta=theta, conn=self.conn, table_name=table_name,
                x_cols=x_cols, y_col=y_col, weight_col=weight_col,
                add_intercept=add_intercept, residual_x_cols=residual_x_cols,
                XtX_inv=XtX_inv if compute_lev else None,
                compute_rss=False,
                compute_meat=True,
                z_cols=z_cols, is_iv=is_iv,
                sum_y_sq_col=sq_col, within_ss_col=within_col,
                hc_type=vcov_spec.vcov_detail if compute_lev else None,
            )
            vcov, vcov_meta = compute_hetero_vcov(
                bread=XtX_inv, meat=agg['meat'],
                vcov_type_detail=vcov_spec.vcov_detail,
                ssc_config=vcov_spec.ssc,
                N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
                is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
            )
            aggregates['meat'] = agg['meat']

        if vcov_slice is not None and vcov.shape[0] != len(vcov_slice):
            idx = np.asarray(vcov_slice, dtype=int)
            vcov = vcov[np.ix_(idx, idx)]
        return vcov, vcov_meta, aggregates


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_fitter(
    fitter_type: str = "numpy",
    conn: Optional[duckdb.DuckDBPyConnection] = None,
    **kwargs,
) -> BaseFitter:
    """Get an instance of a fitter class based on type."""
    if fitter_type == "numpy":
        return NumpyFitter(**kwargs)
    elif fitter_type == "duckdb":
        if conn is None:
            raise ValueError("conn must be provided for DuckDB fitter")
        return DuckDBFitter(conn, **kwargs)
    else:
        raise ValueError(f"Unknown fitter type: {fitter_type!r}")


# ---------------------------------------------------------------------------
# Convenience functions (backward compatible)
# ---------------------------------------------------------------------------

def wls(X: np.ndarray, y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Weighted least squares with frequency weights."""
    N = np.sqrt(n).reshape(-1, 1)
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    return np.linalg.lstsq(X * N, y * N, rcond=None)[0]


def ridge_closed_form(X: np.ndarray, y: np.ndarray, n: np.ndarray, lam: float) -> np.ndarray:
    """Ridge regression in augmented-data form."""
    k = X.shape[1]
    N = np.sqrt(n).reshape(-1, 1)
    Xtilde = np.vstack([X * N, np.sqrt(lam) * np.eye(k)])
    ytilde = np.vstack([y * N, np.zeros((k, 1))])
    return np.linalg.lstsq(Xtilde, ytilde, rcond=None)[0]


def ridge_closed_form_batch(
    X: np.ndarray, y: np.ndarray, n: np.ndarray, lambda_grid: np.ndarray,
) -> np.ndarray:
    """Optimized ridge regression for multiple lambda values."""
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    XtX = X.T @ (X * n.reshape(-1, 1))
    Xty = X.T @ (y * n.reshape(-1, 1))
    eigenvalues, eigenvectors = np.linalg.eigh(XtX)
    projected = eigenvectors.T @ Xty
    lambdas = np.asarray(lambda_grid, dtype=float).reshape(-1, 1, 1)
    denom = eigenvalues.reshape(1, -1, 1) + lambdas
    # This is algebraically identical to the existing augmented least-squares
    # convention: every coefficient, including an intercept column, is penalized.
    path = np.einsum("ij,ljm->lim", eigenvectors, projected[None, :, :] / denom)
    return path[:, :, 0] if path.shape[2] == 1 else path


def wls_duckdb(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    x_cols: List[str],
    y_col: str,
    weight_col: str = "count",
    add_intercept: bool = True,
    cluster_col: Optional[str] = None,
    se_type: str = "stata",
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """Weighted least squares using DuckDB sufficient statistics."""
    fitter = DuckDBFitter(conn=conn, alpha=alpha, se_type=se_type)
    result = fitter.fit(
        table_name=table_name, x_cols=x_cols, y_col=y_col,
        weight_col=weight_col, add_intercept=add_intercept,
        cluster_col=cluster_col,
    )
    vcov, vcov_meta, _ = fitter.fit_vcov(
        table_name=table_name, x_cols=x_cols, y_col=y_col,
        weight_col=weight_col, add_intercept=add_intercept,
        cluster_col=cluster_col, coefficients=result.coefficients,
        existing_result=result,
    )
    result.vcov = vcov
    result.se_type = vcov_meta.get('vcov_type_detail', se_type)
    result.vcov_meta = vcov_meta
    return result.to_dict()


__all__ = [
    'DuckDBFitter',
    'get_fitter',
    'wls',
    'wls_duckdb',
    'ridge_closed_form',
    'ridge_closed_form_batch',
]
