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

        if (
            add_intercept
            and x_cols
            and self.alpha == 0
            and coefficients is None
            and n_obs > 0
        ):
            xbar_p1 = XtX[0, 1:] / n_obs
            ybar_p1 = sum_y / n_obs
            diag_x = np.diag(XtX)[1:]
            x_offset = bool(np.any((diag_x > 0.0) & (n_obs * (xbar_p1 ** 2) > 0.99 * diag_x)))
            y_offset = bool(sum_y_sq > 0.0 and n_obs * (ybar_p1 ** 2) > 0.99 * sum_y_sq)
            if x_offset or y_offset:
                return self._fit_centered(
                    table_name=table_name,
                    x_cols=x_cols,
                    y_col=y_col,
                    weight_col=weight_col,
                    n_obs=n_obs,
                    xbar_p1=xbar_p1,
                    ybar_p1=ybar_p1,
                    raw_XtX=XtX,
                    raw_Xty=Xty,
                    effective_names=effective_names,
                    residual_x_cols=residual_x_cols,
                    allow_collinear_drop=allow_collinear_drop,
                    nuisance_prefix_len=nuisance_prefix_len,
                    pre_demean_ss=pre_demean_ss,
                    compute_fit_stats=compute_fit_stats,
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

    @staticmethod
    def _centered_moments_sql(
        conn: duckdb.DuckDBPyConnection,
        table_name: str,
        x_cols: List[str],
        y_col: Optional[str],
        weight_col: str,
        xbar_p1: np.ndarray,
        ybar_p1: float,
        n_obs: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, float]:
        """Compute compensated centered (S_xx, S_xy, x_means, y_mean) in one SQL scan."""
        from ...utils.formula_parser import quote_identifier

        p = len(x_cols)
        q_table = quote_identifier(table_name)
        q_w = quote_identifier(weight_col)

        inner_parts = [
            f"CAST({quote_identifier(col)} AS DOUBLE) - ({float(xbar_p1[i]):.17e}) AS __cx{i}"
            for i, col in enumerate(x_cols)
        ]
        if y_col is not None:
            q_y = quote_identifier(y_col)
            inner_parts.append(
                f"(CAST({q_y} AS DOUBLE) / CAST({q_w} AS DOUBLE)) - ({float(ybar_p1):.17e}) AS __cy"
            )
        inner_parts.append(f"CAST({q_w} AS DOUBLE) AS __w")

        agg_parts = []
        for i in range(p):
            for j in range(i, p):
                agg_parts.append(f"SUM(__cx{i} * __cx{j} * __w)")
        if y_col is not None:
            for i in range(p):
                agg_parts.append(f"SUM(__cx{i} * __cy * __w)")
        for i in range(p):
            agg_parts.append(f"SUM(__cx{i} * __w)")
        if y_col is not None:
            agg_parts.append("SUM(__cy * __w)")
        for i in range(p):
            agg_parts.append(
                f"(MIN(__cx{i}) FILTER (WHERE __w > 0) = MAX(__cx{i}) FILTER (WHERE __w > 0))"
            )

        row = conn.execute(
            f"WITH _c AS (SELECT {', '.join(inner_parts)} FROM {q_table}) "
            f"SELECT {', '.join(agg_parts)} FROM _c"
        ).fetchone()

        S_xx = np.zeros((p, p), dtype=np.float64)
        idx = 0
        for i in range(p):
            for j in range(i, p):
                val = 0.0 if row[idx] is None else float(row[idx])
                S_xx[i, j] = val
                S_xx[j, i] = val
                idx += 1
        S_xy: Optional[np.ndarray] = None
        if y_col is not None:
            S_xy = np.array(
                [0.0 if row[idx + i] is None else float(row[idx + i]) for i in range(p)],
                dtype=np.float64,
            )
            idx += p
        drift_x = np.array(
            [0.0 if row[idx + i] is None else float(row[idx + i]) for i in range(p)],
            dtype=np.float64,
        )
        idx += p
        drift_y = 0.0
        if y_col is not None:
            drift_y = 0.0 if row[idx] is None else float(row[idx])
            idx += 1
        is_const = [bool(row[idx + i]) for i in range(p)]

        delta_x = drift_x / n_obs
        delta_y = drift_y / n_obs
        x_means = xbar_p1 + delta_x
        y_mean = float(ybar_p1 + delta_y)
        S_xx = S_xx - float(n_obs) * np.outer(delta_x, delta_x)
        if S_xy is not None:
            S_xy = S_xy - float(n_obs) * delta_x * delta_y
        for j in range(p):
            if is_const[j]:
                S_xx[j, :] = 0.0
                S_xx[:, j] = 0.0
                if S_xy is not None:
                    S_xy[j] = 0.0
        return S_xx, S_xy, x_means, y_mean

    def _fit_centered(
        self,
        table_name: str,
        x_cols: List[str],
        y_col: str,
        weight_col: str,
        n_obs: int,
        xbar_p1: np.ndarray,
        ybar_p1: float,
        raw_XtX: np.ndarray,
        raw_Xty: np.ndarray,
        effective_names: List[str],
        residual_x_cols: Optional[List[str]],
        allow_collinear_drop: bool,
        nuisance_prefix_len: int,
        pre_demean_ss: Optional[Sequence[Optional[float]]],
        compute_fit_stats: bool,
    ) -> FitterResult:
        """Fit unpenalized WLS with intercept via two-pass compensated centered SQL stats."""
        from ..sql_builders import build_within_ss_expr
        from ...utils.formula_parser import quote_identifier

        p = len(x_cols)
        q_table = quote_identifier(table_name)
        q_y = quote_identifier(y_col)
        q_w = quote_identifier(weight_col)

        S_xx, S_xy, x_means, y_mean = self._centered_moments_sql(
            conn=self.conn,
            table_name=table_name,
            x_cols=x_cols,
            y_col=y_col,
            weight_col=weight_col,
            xbar_p1=xbar_p1,
            ybar_p1=ybar_p1,
            n_obs=n_obs,
        )

        XtX_c = np.zeros((1 + p, 1 + p), dtype=np.float64)
        XtX_c[0, 0] = float(n_obs)
        XtX_c[1:, 1:] = S_xx
        Xty_c = np.empty(1 + p, dtype=np.float64)
        Xty_c[0] = float(n_obs) * y_mean
        Xty_c[1:] = S_xy

        XtX_c, Xty_c, effective_names, kept_indices, dropped_collinear = _drop_collinear_columns(
            XtX_c, Xty_c, effective_names, self.collin_tol, allow_collinear_drop,
            nuisance_prefix_len=nuisance_prefix_len,
            pre_demean_ss=pre_demean_ss,
        )

        has_kept_intercept = 0 in kept_indices
        k_kept = len(kept_indices)
        kept_slopes = [i - 1 for i in kept_indices if i > 0]
        x_means_kept = x_means[kept_slopes]
        rss_source_cols = residual_x_cols if residual_x_cols is not None else x_cols
        kept_rss_cols = [rss_source_cols[i - 1] for i in kept_indices if i > 0]

        if has_kept_intercept:
            S_xx_kept = XtX_c[1:, 1:]
            S_xy_kept = Xty_c[1:]
            if kept_slopes:
                beta_1 = np.asarray(safe_solve(S_xx_kept, S_xy_kept, 0.0), dtype=np.float64).reshape(-1)
                beta_0 = float(y_mean - x_means_kept @ beta_1)
                theta = np.concatenate(([beta_0], beta_1))
            else:
                beta_1 = np.zeros((0,), dtype=np.float64)
                theta = np.array([y_mean], dtype=np.float64)

            B_c = np.zeros((k_kept, k_kept), dtype=np.float64)
            B_c[0, 0] = 1.0 / n_obs
            if k_kept > 1:
                B_c[1:, 1:] = safe_inv(S_xx_kept, use_pinv=True)
            T = np.eye(k_kept, dtype=np.float64)
            if k_kept > 1:
                T[0, 1:] = -x_means_kept
            XtX_inv = T @ B_c @ T.T
            XtX_inv = 0.5 * (XtX_inv + XtX_inv.T)
            center_state = {
                "x_means": x_means_kept,
                "y_mean": y_mean,
                "B_c": B_c,
                "T": T,
                "beta_1": beta_1,
            }
        else:
            raw_kept_XtX = raw_XtX[np.ix_(kept_indices, kept_indices)]
            raw_kept_Xty = raw_Xty[kept_indices]
            theta = np.asarray(safe_solve(raw_kept_XtX, raw_kept_Xty, 0.0), dtype=np.float64).reshape(-1)
            XtX_inv = safe_inv(raw_kept_XtX, use_pinv=True)
            center_state = None

        XtX_out = raw_XtX[np.ix_(kept_indices, kept_indices)]
        Xty_out = raw_Xty[kept_indices]

        rss: Optional[float] = None
        r_squared: Optional[float] = None
        if compute_fit_stats:
            within_col, sq_col = self._resolve_ss_cols(table_name, y_col, weight_col)
            cy_expr = f"((CAST({q_y} AS DOUBLE) / CAST({q_w} AS DOUBLE)) - ({y_mean:.17e}))"
            if has_kept_intercept:
                if kept_rss_cols:
                    slope_terms = " + ".join(
                        f"({float(beta_1[i]):.17e}) * (CAST({quote_identifier(col)} AS DOUBLE) - ({float(x_means_kept[i]):.17e}))"
                        for i, col in enumerate(kept_rss_cols)
                    )
                    resid_expr = f"({cy_expr} - ({slope_terms}))"
                else:
                    resid_expr = cy_expr
            else:
                from ..sql_builders import build_residual_expr
                resid_expr = build_residual_expr(theta, list(kept_rss_cols), y_col, weight_col)
            if within_col or sq_col:
                within_expr = build_within_ss_expr(y_col, weight_col, within_col, sq_col)
                rss_expr = f"({within_expr} + CAST({q_w} AS DOUBLE) * POW({resid_expr}, 2))"
                tss_expr = f"({within_expr} + CAST({q_w} AS DOUBLE) * POW({cy_expr}, 2))"
            else:
                rss_expr = f"POW({resid_expr}, 2) * CAST({q_w} AS DOUBLE)"
                tss_expr = f"POW({cy_expr}, 2) * CAST({q_w} AS DOUBLE)"
            rss, tss = (
                float(v)
                for v in self.conn.execute(
                    f"SELECT SUM({rss_expr}), SUM({tss_expr}) FROM {q_table}"
                ).fetchone()
            )
            r_squared = max(0.0, 1.0 - rss / tss) if tss > 0 else 0.0

        result = FitterResult(
            coefficients=theta,
            coef_names=effective_names,
            n_obs=n_obs,
            vcov=None,
            se_type="none",
            r_squared=r_squared,
            rss=rss,
            XtX=XtX_out,
            Xty=Xty_out,
            XtX_inv=XtX_inv,
            n_clusters=None,
            vcov_meta={},
            dropped_collinear=dropped_collinear,
            kept_indices=kept_indices,
            center_state=center_state,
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
        iv_matrices: Optional[Dict[str, Any]] = None,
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

        cs = result.center_state if result is not None else None
        use_centered = (
            cs is not None
            and not self.alpha
            and add_intercept
            and len(x_cols) == len(cs["x_means"])
            and (residual_x_cols is None or len(residual_x_cols) == len(x_cols))
        )
        if use_centered:
            return self._fit_vcov_centered(
                table_name=table_name,
                x_cols=x_cols,
                y_col=y_col,
                weight_col=weight_col,
                theta=theta,
                coefficients=coefficients,
                result=result,
                XtX_inv=XtX_inv,
                n_obs=n_obs,
                k_eff=k_eff,
                cluster_col=cluster_col,
                vcov_spec=vcov_spec,
                residual_x_cols=residual_x_cols,
                k_fe=k_fe,
                n_fe=n_fe,
                k_fe_nested=k_fe_nested,
                n_fe_fully_nested=n_fe_fully_nested,
                z_cols=z_cols,
                is_iv=is_iv,
                vcov_slice=vcov_slice,
                aggregates=aggregates,
                iv_matrices=iv_matrices,
            )

        # IV matrices
        tXZ = tZZinv = tZX = None
        active_table = table_name
        active_z_cols = z_cols
        z_view_name = None
        if is_iv and z_cols is not None:
            use_precomputed_iv = (
                iv_matrices is not None
                and "z_means" not in iv_matrices
                and not self.alpha
                and "tXZ" in iv_matrices
                and "tZZinv" in iv_matrices
                and "tZX" in iv_matrices
            )
            if use_precomputed_iv:
                tXZ = iv_matrices["tXZ"]
                tZZinv = iv_matrices["tZZinv"]
                tZX = iv_matrices["tZX"]
            else:
                iv_stats = compute_cross_sufficient_stats_sql(
                    conn=self.conn, table_name=table_name,
                    x_cols=x_cols, z_cols=z_cols,
                    weight_col=weight_col, add_intercept=add_intercept,
                )
                tXZ = iv_stats['tXZ']
                tZZ = iv_stats['tZZ']
                if not self.alpha and add_intercept and z_cols and n_obs > 0:
                    diag_z = np.diag(tZZ)[1:]
                    zbar_p1 = tZZ[0, 1:] / n_obs
                    if np.any((diag_z > 0.0) & (n_obs * (zbar_p1 ** 2) > 0.99 * diag_z)):
                        from ...utils.formula_parser import quote_identifier
                        _, _, z_means, _ = self._centered_moments_sql(
                            conn=self.conn,
                            table_name=table_name,
                            x_cols=z_cols,
                            y_col=None,
                            weight_col=weight_col,
                            xbar_p1=zbar_p1,
                            ybar_p1=0.0,
                            n_obs=n_obs,
                        )
                        z_view_name = "_centered_z_vcov_view"
                        cz_cols = []
                        cz_selects = ["*"]
                        for i, col in enumerate(z_cols):
                            alias = f"__duckreg_cz_{i}"
                            cz_selects.append(
                                f"CAST({quote_identifier(col)} AS DOUBLE) - ({float(z_means[i]):.17e}) AS {alias}"
                            )
                            cz_cols.append(alias)
                        self.conn.execute(
                            f"CREATE OR REPLACE TEMP VIEW {z_view_name} AS "
                            f"SELECT {', '.join(cz_selects)} FROM {quote_identifier(table_name)}"
                        )
                        active_table = z_view_name
                        active_z_cols = cz_cols
                        iv_stats = compute_cross_sufficient_stats_sql(
                            conn=self.conn, table_name=active_table,
                            x_cols=x_cols, z_cols=active_z_cols,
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
        try:
            if vcov_spec.vcov_type == "CRV":
                agg = compute_residual_aggregates_sql(
                    theta=theta, conn=self.conn, table_name=active_table,
                    x_cols=x_cols, y_col=y_col, weight_col=weight_col,
                    cluster_col=cluster_col, add_intercept=add_intercept,
                    residual_x_cols=residual_x_cols,
                    compute_rss=False, compute_cluster_meat=True,
                    z_cols=active_z_cols, is_iv=is_iv,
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
                        theta=theta, conn=self.conn, table_name=active_table,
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
                    theta=theta, conn=self.conn, table_name=active_table,
                    x_cols=x_cols, y_col=y_col, weight_col=weight_col,
                    add_intercept=add_intercept, residual_x_cols=residual_x_cols,
                    XtX_inv=XtX_inv if compute_lev else None,
                    compute_rss=False,
                    compute_meat=True,
                    z_cols=active_z_cols, is_iv=is_iv,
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
        finally:
            if z_view_name is not None:
                self.conn.execute(f"DROP VIEW IF EXISTS {z_view_name}")

        if vcov_slice is not None and vcov.shape[0] != len(vcov_slice):
            idx = np.asarray(vcov_slice, dtype=int)
            vcov = vcov[np.ix_(idx, idx)]
        return vcov, vcov_meta, aggregates

    def _fit_vcov_centered(
        self,
        table_name: str,
        x_cols: List[str],
        y_col: str,
        weight_col: str,
        theta: np.ndarray,
        coefficients: Optional[np.ndarray],
        result: FitterResult,
        XtX_inv: np.ndarray,
        n_obs: int,
        k_eff: int,
        cluster_col: Union[str, Sequence[str], None],
        vcov_spec: VcovSpec,
        residual_x_cols: Optional[List[str]],
        k_fe: int,
        n_fe: int,
        k_fe_nested: int,
        n_fe_fully_nested: int,
        z_cols: Optional[List[str]],
        is_iv: bool,
        vcov_slice: Optional[List[int]],
        aggregates: Dict[str, Any],
        iv_matrices: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        """Compute VCOV in centered coordinates via a virtual TEMP VIEW, then transform back."""
        from ..sql_builders import build_within_ss_expr
        from ...utils.formula_parser import quote_identifier

        cs = result.center_state
        x_means = cs["x_means"]
        y_mean = cs["y_mean"]
        B_c = cs["B_c"]
        T = cs["T"]
        slice_all_slopes = vcov_slice is not None and all(i >= 1 for i in vcov_slice)

        same_theta = (
            coefficients is None
            or (
                result.coefficients is not None
                and np.array_equal(theta, np.asarray(result.coefficients, dtype=np.float64).flatten())
            )
        )
        if same_theta:
            theta_c = np.concatenate(([0.0], cs["beta_1"]))
        else:
            c0 = float(theta[0] + (x_means @ theta[1:] if len(x_means) else 0.0) - y_mean)
            theta_c = np.concatenate(([c0], theta[1:]))

        def _finalize(vcov_c: np.ndarray) -> np.ndarray:
            if slice_all_slopes:
                if vcov_c.shape[0] != len(vcov_slice):
                    idx = np.asarray(vcov_slice, dtype=int)
                    return vcov_c[np.ix_(idx, idx)]
                return vcov_c
            vcov_raw = T @ vcov_c @ T.T
            vcov_raw = 0.5 * (vcov_raw + vcov_raw.T)
            if vcov_slice is not None:
                idx = np.asarray(vcov_slice, dtype=int)
                return vcov_raw[np.ix_(idx, idx)]
            return vcov_raw

        can_reuse_rss = (
            vcov_spec.vcov_type == "iid"
            and self.alpha == 0
            and result.rss is not None
            and residual_x_cols is None
            and not is_iv
            and same_theta
        )
        if can_reuse_rss:
            context = VcovContext(
                N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
            )
            vcov_c, vcov_meta = compute_iid_vcov(
                bread=B_c, rss=result.rss, context=context,
                ssc_config=vcov_spec.ssc, is_iv=False,
            )
            aggregates["rss"] = result.rss
            return _finalize(vcov_c), vcov_meta, aggregates

        within_col, sq_col = (None, None)
        if not is_iv and vcov_spec.vcov_type != "CRV":
            within_col, sq_col = self._resolve_ss_cols(table_name, y_col, weight_col)

        q_table = quote_identifier(table_name)
        q_y = quote_identifier(y_col)
        q_w = quote_identifier(weight_col)

        use_precomputed_iv = (
            is_iv
            and iv_matrices is not None
            and "z_means" in iv_matrices
            and "tXZ" in iv_matrices
            and "tZZinv" in iv_matrices
            and "tZX" in iv_matrices
        )
        z_means = None
        if is_iv and z_cols:
            if use_precomputed_iv:
                z_means = iv_matrices["z_means"]
            else:
                z_exprs = [
                    f"SUM(CAST({quote_identifier(c)} AS DOUBLE) * CAST({q_w} AS DOUBLE)) / SUM(CAST({q_w} AS DOUBLE))"
                    for c in z_cols
                ]
                z_row = self.conn.execute(
                    f"SELECT {', '.join(z_exprs)} FROM {q_table}"
                ).fetchone()
                z_means = np.array([float(v) for v in z_row], dtype=np.float64)

        view_name = "_centered_vcov_view"
        w_col = "__duckreg_w"
        cy_col = "__duckreg_cy"
        select_parts = [
            f"CAST({q_w} AS DOUBLE) AS {w_col}",
            f"CAST({q_y} AS DOUBLE) - ({float(y_mean):.17e}) * CAST({q_w} AS DOUBLE) AS {cy_col}",
        ]
        cx_cols = []
        for i, col in enumerate(x_cols):
            alias = f"__duckreg_cx_{i}"
            select_parts.append(
                f"CAST({quote_identifier(col)} AS DOUBLE) - ({float(x_means[i]):.17e}) AS {alias}"
            )
            cx_cols.append(alias)

        crx_cols = None
        if residual_x_cols is not None:
            crx_cols = []
            for i, col in enumerate(residual_x_cols):
                alias = f"__duckreg_crx_{i}"
                select_parts.append(
                    f"CAST({quote_identifier(col)} AS DOUBLE) - ({float(x_means[i]):.17e}) AS {alias}"
                )
                crx_cols.append(alias)

        cz_cols = None
        if is_iv and z_cols is not None:
            cz_cols = []
            for i, col in enumerate(z_cols):
                alias = f"__duckreg_cz_{i}"
                select_parts.append(
                    f"CAST({quote_identifier(col)} AS DOUBLE) - ({float(z_means[i]):.17e}) AS {alias}"
                )
                cz_cols.append(alias)

        cy_wss_col = None
        if within_col or sq_col:
            cy_wss_col = "__duckreg_cy_wss"
            select_parts.append(
                f"({build_within_ss_expr(y_col, weight_col, within_col, sq_col)}) AS {cy_wss_col}"
            )

        cl_arg: Union[str, List[str], None] = None
        if cluster_col is not None:
            cl_list = [cluster_col] if isinstance(cluster_col, str) else list(cluster_col)
            seen_cl: Dict[str, str] = {}
            mapped_cl: List[str] = []
            for col in cl_list:
                key = col.casefold()
                if key not in seen_cl:
                    alias = f"__duckreg_cl_{len(seen_cl)}"
                    seen_cl[key] = alias
                    select_parts.append(f"{quote_identifier(col)} AS {alias}")
                mapped_cl.append(seen_cl[key])
            cl_arg = mapped_cl[0] if isinstance(cluster_col, str) else mapped_cl

        self.conn.execute(
            f"CREATE OR REPLACE TEMP VIEW {view_name} AS "
            f"SELECT {', '.join(select_parts)} FROM {q_table}"
        )
        try:
            tXZ = tZZinv = tZX = None
            if is_iv and cz_cols is not None:
                if use_precomputed_iv:
                    tXZ = iv_matrices["tXZ"]
                    tZZinv = iv_matrices["tZZinv"]
                    tZX = iv_matrices["tZX"]
                else:
                    iv_stats = compute_cross_sufficient_stats_sql(
                        conn=self.conn, table_name=view_name,
                        x_cols=cx_cols, z_cols=cz_cols,
                        weight_col=w_col, add_intercept=True,
                    )
                    tXZ = iv_stats["tXZ"]
                    tZZ = iv_stats["tZZ"]
                    tZZinv = safe_inv(tZZ, use_pinv=True)
                    tZX = tXZ.T

            if vcov_spec.vcov_type == "CRV":
                agg = compute_residual_aggregates_sql(
                    theta=theta_c, conn=self.conn, table_name=view_name,
                    x_cols=cx_cols, y_col=cy_col, weight_col=w_col,
                    cluster_col=cl_arg, add_intercept=True,
                    residual_x_cols=crx_cols,
                    compute_rss=False, compute_cluster_meat=True,
                    z_cols=cz_cols, is_iv=is_iv,
                )
                context = VcovContext(
                    N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                    k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
                )
                if "meat_twoway" in agg:
                    (m1, g1), (m2, g2), (m12, g12) = agg["meat_twoway"]
                    vcov_c, vcov_meta = compute_twoway_cluster_vcov(
                        bread=B_c, context=context,
                        meat_1=m1, G1=g1, meat_2=m2, G2=g2, meat_12=m12, G12=g12,
                        ssc_config=vcov_spec.ssc,
                        is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                        slice_indices=vcov_slice if slice_all_slopes else None,
                    )
                else:
                    vcov_c, vcov_meta = compute_cluster_vcov(
                        bread=B_c, cluster_scores=None,
                        context=context, G=agg["n_clusters"], ssc_config=vcov_spec.ssc,
                        is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                        meat=agg["meat"],
                    )
                    aggregates["meat"] = agg["meat"]
                aggregates["n_clusters"] = agg["n_clusters"]

            elif vcov_spec.vcov_type == "iid":
                rss = compute_residual_aggregates_sql(
                    theta=theta_c, conn=self.conn, table_name=view_name,
                    x_cols=cx_cols, y_col=cy_col, weight_col=w_col,
                    add_intercept=True,
                    residual_x_cols=crx_cols, compute_rss=True,
                    is_iv=is_iv, within_ss_col=cy_wss_col, sum_y_sq_col=None,
                )["rss"]
                context = VcovContext(
                    N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                    k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
                )
                vcov_c, vcov_meta = compute_iid_vcov(
                    bread=B_c, rss=rss, context=context,
                    ssc_config=vcov_spec.ssc, is_iv=is_iv,
                    tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                )
                aggregates["rss"] = rss

            else:
                compute_lev = vcov_spec.vcov_detail in ["HC2", "HC3"]
                agg = compute_residual_aggregates_sql(
                    theta=theta_c, conn=self.conn, table_name=view_name,
                    x_cols=cx_cols, y_col=cy_col, weight_col=w_col,
                    add_intercept=True, residual_x_cols=crx_cols,
                    XtX_inv=B_c if compute_lev else None,
                    compute_rss=False, compute_meat=True,
                    z_cols=cz_cols, is_iv=is_iv,
                    sum_y_sq_col=None, within_ss_col=cy_wss_col,
                    hc_type=vcov_spec.vcov_detail if compute_lev else None,
                )
                vcov_c, vcov_meta = compute_hetero_vcov(
                    bread=B_c, meat=agg["meat"],
                    vcov_type_detail=vcov_spec.vcov_detail,
                    ssc_config=vcov_spec.ssc,
                    N=n_obs, k=k_eff, k_fe=k_fe, n_fe=n_fe,
                    k_fe_nested=k_fe_nested, n_fe_fully_nested=n_fe_fully_nested,
                    is_iv=is_iv, tXZ=tXZ, tZZinv=tZZinv, tZX=tZX,
                )
                aggregates["meat"] = agg["meat"]
        finally:
            self.conn.execute(f"DROP VIEW IF EXISTS {view_name}")

        aggregates["XtX_inv"] = XtX_inv
        aggregates["theta"] = theta
        return _finalize(vcov_c), vcov_meta, aggregates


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
