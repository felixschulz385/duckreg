use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::engine::{count_groups, gram, meat, SqlFrame};
use crate::host::{Connection, Error, Result};
use crate::linalg::{collinear_columns, matmul, safe_inv, safe_solve, symmetrize};
use crate::spec::{ModelSpec, INTERCEPT_MARKER};

#[derive(Serialize)]
pub struct FitResultJson {
    pub coef_names: Vec<String>,
    pub coefficients: Vec<Option<f64>>,
    pub vcov: Option<Vec<Vec<Option<f64>>>>,
    pub n_obs: usize,
    pub df_t: Option<i64>,
    pub se_type: String,
    pub dropped_collinear: Vec<String>,
    pub method: String,
    pub warnings: Vec<String>,
}

fn opt_f64(v: f64) -> Option<f64> {
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

fn slice_square(mat: &[f64], dim: usize, indices: &[usize]) -> Vec<f64> {
    let m = indices.len();
    let mut out = vec![0.0f64; m * m];
    for (ri, &i) in indices.iter().enumerate() {
        for (cj, &j) in indices.iter().enumerate() {
            out[ri * m + cj] = mat[i * dim + j];
        }
    }
    out
}

pub fn compute_fe_nesting_stats(
    conn: &mut dyn Connection,
    frame: &mut SqlFrame,
    spec: &ModelSpec,
    levels_map: &HashMap<String, usize>,
    redundant: &HashSet<String>,
) -> Result<(usize, usize)> {
    let n_fe = spec.effects.len();
    if n_fe == 0 || spec.vcov == "none" {
        return Ok((0, 0));
    }
    let mut already_nested = HashSet::new();
    let mut k_fe_nested = 0usize;
    let mut n_fe_fully_nested = 0usize;
    if n_fe >= 2 {
        for fe in &spec.effects {
            if redundant.contains(&fe.name) {
                already_nested.insert(fe.name.clone());
                n_fe_fully_nested += 1;
                k_fe_nested += levels_map.get(&fe.name).copied().unwrap_or(0);
            }
        }
    }
    if let Some(c_name) = spec.clusters.first().map(|c| c.name.as_str()) {
        for fe in &spec.effects {
            if already_nested.contains(&fe.name) {
                continue;
            }
            let fe_lvl = levels_map.get(&fe.name).copied().unwrap_or(0);
            if fe.name == c_name
                || count_groups(conn, frame, &[fe.name.clone(), c_name.to_string()])? == fe_lvl
            {
                already_nested.insert(fe.name.clone());
                n_fe_fully_nested += 1;
                k_fe_nested += fe_lvl;
            }
        }
    }
    Ok((k_fe_nested, n_fe_fully_nested))
}

#[allow(clippy::too_many_arguments)]
pub fn fit_linear(
    conn: &mut dyn Connection,
    frame: &mut SqlFrame,
    spec: &ModelSpec,
    levels_map: &HashMap<String, usize>,
    k_fe_nested: usize,
    n_fe_fully_nested: usize,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<FitResultJson> {
    let outcome = &spec.outcomes[0].name;
    let regressors: Vec<String> = spec.exogenous.iter().map(|t| t.name.clone()).collect();
    let mut cols = Vec::with_capacity(1 + regressors.len());
    cols.push(outcome.clone());
    cols.extend(regressors.iter().cloned());

    let g = gram(conn, frame, &cols)?;
    let n_obs = g.n;
    if n_obs == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression.".into(),
        ));
    }

    let p = regressors.len();
    let y_mean = g.means[0];
    let x_means = &g.means[1..];
    let dim_g = 1 + p;
    let mut s_xy = Vec::with_capacity(p);
    let mut s_xx = vec![0.0f64; p * p];
    for i in 0..p {
        s_xy.push(g.cross[(1 + i) * dim_g]);
        for j in 0..p {
            s_xx[i * p + j] = g.cross[(1 + i) * dim_g + (1 + j)];
        }
    }

    let has_fe = !spec.effects.is_empty();
    let intercept_in_ols = spec.intercept && !has_fe;
    let collin_tol = 1e-12_f64;
    let n_dbl = n_obs as f64;

    let (kept_names, dropped, theta, bread, t_mat, score_cols, centers, resid) = if intercept_in_ols {
        let mut full_names = Vec::with_capacity(1 + p);
        full_names.push("Intercept".to_string());
        full_names.extend(regressors.iter().cloned());

        let dim = 1 + p;
        let mut xtx = vec![0.0f64; dim * dim];
        xtx[0] = n_dbl;
        for i in 0..p {
            for j in 0..p {
                xtx[(1 + i) * dim + (1 + j)] = s_xx[i * p + j];
            }
        }
        let bad: HashSet<usize> = collinear_columns(&xtx, dim, collin_tol, None)?
            .into_iter()
            .collect();
        let kept: Vec<usize> = (0..dim).filter(|i| !bad.contains(i)).collect();
        if kept.is_empty() {
            return Err(Error::Message(format!(
                "All regressors are perfectly collinear: {full_names:?}."
            )));
        }
        let mut bad_sorted: Vec<usize> = bad.iter().copied().collect();
        bad_sorted.sort_unstable();
        let dropped: Vec<String> = bad_sorted.iter().map(|&i| full_names[i].clone()).collect();
        if !dropped.is_empty() {
            warnings.push(format!(
                "The following collinear variable(s) have been dropped: {dropped:?}"
            ));
        }
        let kept_names: Vec<String> = kept.iter().map(|&i| full_names[i].clone()).collect();

        if !bad.contains(&0) {
            let kept_x_idx: Vec<usize> = kept.iter().filter(|&&i| i > 0).map(|&i| i - 1).collect();
            let kept_x: Vec<String> = kept_x_idx.iter().map(|&j| regressors[j].clone()).collect();
            let m = kept_x_idx.len();

            let (beta_1, b_11) = if m > 0 {
                let s_xx_k = slice_square(&s_xx, p, &kept_x_idx);
                let s_xy_k: Vec<f64> = kept_x_idx.iter().map(|&j| s_xy[j]).collect();
                let b1 = safe_solve(&s_xx_k, &s_xy_k, m, warnings)?;
                let inv = safe_inv(&s_xx_k, m)?;
                (b1, inv)
            } else {
                (Vec::new(), Vec::new())
            };

            let mut dot_mx = 0.0f64;
            let mut x_means_k = Vec::with_capacity(m);
            for (pos, &orig_j) in kept_x_idx.iter().enumerate() {
                let xm = x_means[orig_j];
                x_means_k.push(xm);
                dot_mx += xm * beta_1[pos];
            }
            let mut theta = Vec::with_capacity(1 + m);
            theta.push(y_mean - dot_mx);
            theta.extend(beta_1.iter().copied());

            let k_dim = 1 + m;
            let mut b_c = vec![0.0f64; k_dim * k_dim];
            b_c[0] = 1.0 / n_dbl;
            for i in 0..m {
                for j in 0..m {
                    b_c[(1 + i) * k_dim + (1 + j)] = b_11[i * m + j];
                }
            }
            let mut t_mat = vec![0.0f64; k_dim * k_dim];
            for i in 0..k_dim {
                t_mat[i * k_dim + i] = 1.0;
            }
            for j in 0..m {
                t_mat[1 + j] = -x_means_k[j];
            }

            let mut score_cols = Vec::with_capacity(k_dim);
            score_cols.push(INTERCEPT_MARKER.to_string());
            score_cols.extend(kept_x.iter().cloned());

            let mut centers = HashMap::new();
            centers.insert(outcome.clone(), y_mean);
            for (name, xm) in kept_x.iter().zip(x_means_k.iter()) {
                centers.insert(name.clone(), *xm);
            }

            let mut resid = Vec::with_capacity(1 + m);
            resid.push((outcome.clone(), 1.0));
            for (name, &b) in kept_x.iter().zip(beta_1.iter()) {
                resid.push((name.clone(), -b));
            }

            (
                kept_names,
                dropped,
                theta,
                b_c,
                Some(t_mat),
                score_cols,
                centers,
                resid,
            )
        } else {
            // Fallback if intercept somehow dropped
            let mut xtx_raw = vec![0.0f64; dim * dim];
            let mut xty_raw = vec![0.0f64; dim];
            xtx_raw[0] = n_dbl;
            xty_raw[0] = n_dbl * y_mean;
            for i in 0..p {
                xtx_raw[(1 + i) * dim] = n_dbl * x_means[i];
                xtx_raw[1 + i] = n_dbl * x_means[i];
                xty_raw[1 + i] = s_xy[i] + n_dbl * x_means[i] * y_mean;
                for j in 0..p {
                    xtx_raw[(1 + i) * dim + (1 + j)] = s_xx[i * p + j] + n_dbl * x_means[i] * x_means[j];
                }
            }
            let k_dim = kept.len();
            let xtx_k = slice_square(&xtx_raw, dim, &kept);
            let xty_k: Vec<f64> = kept.iter().map(|&i| xty_raw[i]).collect();
            let theta = safe_solve(&xtx_k, &xty_k, k_dim, warnings)?;
            let bread = safe_inv(&xtx_k, k_dim)?;
            let score_cols = kept_names.clone();
            let mut resid = vec![(outcome.clone(), 1.0)];
            for (name, &b) in kept_names.iter().zip(theta.iter()) {
                resid.push((name.clone(), -b));
            }
            (
                kept_names,
                dropped,
                theta,
                bread,
                None,
                score_cols,
                HashMap::new(),
                resid,
            )
        }
    } else {
        let mut xtx = vec![0.0f64; p * p];
        let mut xty = vec![0.0f64; p];
        for i in 0..p {
            xty[i] = s_xy[i] + n_dbl * x_means[i] * y_mean;
            for j in 0..p {
                xtx[i * p + j] = s_xx[i * p + j] + n_dbl * x_means[i] * x_means[j];
            }
        }
        let pre_ss_vec: Option<Vec<Option<f64>>> = pre_demean_ss.map(|map| {
            regressors
                .iter()
                .map(|r| map.get(r).copied())
                .collect()
        });
        let bad: HashSet<usize> = collinear_columns(&xtx, p, collin_tol, pre_ss_vec.as_deref())?
            .into_iter()
            .collect();
        let kept: Vec<usize> = (0..p).filter(|i| !bad.contains(i)).collect();
        if kept.is_empty() {
            return Err(Error::Message(format!(
                "All regressors are perfectly collinear or absorbed by fixed effects: {regressors:?}."
            )));
        }
        let mut bad_sorted: Vec<usize> = bad.iter().copied().collect();
        bad_sorted.sort_unstable();
        let dropped: Vec<String> = bad_sorted.iter().map(|&i| regressors[i].clone()).collect();
        if !dropped.is_empty() {
            warnings.push(format!(
                "The following collinear variable(s) have been dropped: {dropped:?}"
            ));
        }

        let kept_names: Vec<String> = kept.iter().map(|&i| regressors[i].clone()).collect();
        let k_dim = kept.len();
        let xtx_k = slice_square(&xtx, p, &kept);
        let xty_k: Vec<f64> = kept.iter().map(|&i| xty[i]).collect();
        let theta = safe_solve(&xtx_k, &xty_k, k_dim, warnings)?;
        let bread = safe_inv(&xtx_k, k_dim)?;

        let mut resid = Vec::with_capacity(1 + k_dim);
        resid.push((outcome.clone(), 1.0));
        for (name, &b) in kept_names.iter().zip(theta.iter()) {
            resid.push((name.clone(), -b));
        }

        (
            kept_names.clone(),
            dropped,
            theta,
            bread,
            None,
            kept_names,
            HashMap::new(),
            resid,
        )
    };

    let k_eff = kept_names.len();
    let coefs_json: Vec<Option<f64>> = theta.iter().copied().map(opt_f64).collect();

    if spec.vcov == "none" {
        return Ok(FitResultJson {
            coef_names: kept_names,
            coefficients: coefs_json,
            vcov: None,
            n_obs,
            df_t: None,
            se_type: "none".to_string(),
            dropped_collinear: dropped,
            method: method.to_string(),
            warnings: warnings.clone(),
        });
    }

    // Degrees of freedom using pre-compression FE nesting stats
    let n_fe = spec.effects.len();
    let k_fe: usize = spec
        .effects
        .iter()
        .map(|t| levels_map.get(&t.name).copied().unwrap_or(0))
        .sum();
    let k_fe_adj = if n_fe > 1 {
        k_fe.saturating_sub(n_fe - 1)
    } else {
        k_fe
    };

    let cluster_name = spec.clusters.first().map(|c| c.name.as_str());

    let dfk = if n_fe == 0 {
        k_eff
    } else if k_fe_nested == 0 {
        k_eff + k_fe_adj
    } else {
        (k_eff + k_fe_adj + n_fe_fully_nested).saturating_sub(k_fe_nested)
    };

    let mut vcov_mat = vec![0.0f64; k_eff * k_eff];
    let df_t: i64 = if spec.vcov == "CRV1" {
        let cname = cluster_name
            .ok_or_else(|| Error::Message("CRV1 requires a cluster variable".into()))?;
        let m_res = meat(conn, frame, &score_cols, &resid, &centers, Some(cname))?;
        let g_clusters = m_res.n_groups;
        if g_clusters < 2 {
            return Err(Error::Message(
                "Cluster-robust standard errors require at least 2 clusters.".into(),
            ));
        }
        let adj_value = ssc_adj_value(n_obs, dfk, "CRV1", warnings);
        let g_adj = (g_clusters as f64) / ((g_clusters - 1) as f64);
        let ssc = adj_value * g_adj;
        let bm = matmul(&bread, &m_res.matrix, k_eff, k_eff, k_eff);
        let bmb = matmul(&bm, &bread, k_eff, k_eff, k_eff);
        for i in 0..(k_eff * k_eff) {
            vcov_mat[i] = ssc * bmb[i];
        }
        (g_clusters as i64) - 1
    } else if spec.vcov == "iid" {
        let rss_m = meat(
            conn,
            frame,
            &[INTERCEPT_MARKER.to_string()],
            &resid,
            &centers,
            None,
        )?;
        let rss = rss_m.matrix[0];
        let adj_value = ssc_adj_value(n_obs, dfk, "iid", warnings);
        let sigma2 = rss / (n_obs.saturating_sub(1).max(1) as f64);
        for i in 0..(k_eff * k_eff) {
            vcov_mat[i] = adj_value * sigma2 * bread[i];
        }
        (n_obs as i64) - (dfk as i64)
    } else {
        // HC1 or hetero
        let m_res = meat(conn, frame, &score_cols, &resid, &centers, None)?;
        let adj_value = ssc_adj_value(n_obs, dfk, &spec.vcov, warnings);
        let bm = matmul(&bread, &m_res.matrix, k_eff, k_eff, k_eff);
        let bmb = matmul(&bm, &bread, k_eff, k_eff, k_eff);
        for i in 0..(k_eff * k_eff) {
            vcov_mat[i] = adj_value * bmb[i];
        }
        (n_obs as i64) - (dfk as i64)
    };

    symmetrize(&mut vcov_mat, k_eff);
    if let Some(ref t) = t_mat {
        // T @ vcov @ T.T
        let mut t_trans = vec![0.0f64; k_eff * k_eff];
        for i in 0..k_eff {
            for j in 0..k_eff {
                t_trans[j * k_eff + i] = t[i * k_eff + j];
            }
        }
        let tv = matmul(t, &vcov_mat, k_eff, k_eff, k_eff);
        vcov_mat = matmul(&tv, &t_trans, k_eff, k_eff, k_eff);
        symmetrize(&mut vcov_mat, k_eff);
    }

    let mut vcov_rows = Vec::with_capacity(k_eff);
    for i in 0..k_eff {
        let mut row = Vec::with_capacity(k_eff);
        for j in 0..k_eff {
            row.push(opt_f64(vcov_mat[i * k_eff + j]));
        }
        vcov_rows.push(row);
    }

    Ok(FitResultJson {
        coef_names: kept_names,
        coefficients: coefs_json,
        vcov: Some(vcov_rows),
        n_obs,
        df_t: Some(df_t),
        se_type: spec.vcov.clone(),
        dropped_collinear: dropped,
        method: method.to_string(),
        warnings: warnings.clone(),
    })
}

fn ssc_adj_value(n_obs: usize, dfk: usize, vcov_type: &str, warnings: &mut Vec<String>) -> f64 {
    if n_obs <= dfk {
        warnings.push(format!(
            "No residual degrees of freedom (N={n_obs} <= dfk={dfk}); small-sample variance adjustment is undefined and set to NaN."
        ));
        return f64::NAN;
    }
    if matches!(vcov_type, "HC1" | "hetero") {
        (n_obs as f64) / ((n_obs - dfk) as f64)
    } else {
        ((n_obs - 1) as f64) / ((n_obs - dfk) as f64)
    }
}
