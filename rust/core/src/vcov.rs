use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::engine::{Engine, Meat, Scores};
use crate::host::{Error, Result};
use crate::linalg::{collinear_columns, eigh, matmul, safe_inv, safe_solve, symmetrize};
use crate::spec::{ModelSpec, INTERCEPT_MARKER};

#[derive(Serialize)]
pub struct FitResultJson {
    pub coef_names: Vec<String>,
    pub coefficients: Vec<Option<f64>>,
    pub vcov: Option<Vec<Vec<Option<f64>>>>,
    pub n_obs: usize,
    pub df_t: Option<i64>,
    pub se_type: String,
    pub vcov_meta: Option<VcovMeta>,
    pub dropped_collinear: Vec<String>,
    pub method: String,
    #[serde(flatten)]
    pub sizes: Sizes,
    /// Regressors of the regression, with the group means of Mundlak.
    pub regressors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Counts that come out of the preparation of the data.
#[derive(Serialize, Clone, Copy)]
pub struct Sizes {
    /// Rows left after compression; `None` until the observations are counted if there was none.
    pub n_patterns: Option<usize>,
    pub n_dropped_singletons: usize,
    pub n_dropped_nonfinite: usize,
    /// Levels of all fixed effects together.
    pub k_fe: usize,
    pub k_fe_nested: usize,
    pub n_fe_fully_nested: usize,
    /// Share of distinct rows in the sample that decided on compression.
    pub distinct_ratio: Option<f64>,
}

/// How the variance was computed; the fields of `vcov_meta` in the Python package.
#[derive(Serialize, Default)]
pub struct VcovMeta {
    pub ssc: Option<f64>,
    pub dfk: usize,
    pub dft: i64,
    pub vcov_type: &'static str,
    pub vcov_type_detail: String,
    pub sigma2: Option<f64>,
    pub n_clusters: Option<usize>,
    pub n_clusters_by_var: Option<[usize; 2]>,
    pub n_clusters_intersection: Option<usize>,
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

/// Check the nesting that the user declared.
pub fn check_nested(engine: &mut dyn Engine, spec: &ModelSpec) -> Result<()> {
    for (child, parent) in &spec.nested {
        let pairs = engine.count_groups(&[child.clone(), parent.name.clone()])?;
        if pairs > engine.count_groups(std::slice::from_ref(child))? {
            return Err(Error::Message(format!(
                "{child} is not nested in {0}. Some {child} values map to multiple {0} values.",
                parent.name
            )));
        }
    }
    Ok(())
}

pub fn compute_fe_nesting_stats(
    engine: &mut dyn Engine,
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
    for fe in &spec.effects {
        if already_nested.contains(&fe.name) {
            continue;
        }
        let fe_lvl = levels_map.get(&fe.name).copied().unwrap_or(0);
        for c in &spec.clusters {
            if fe.name == c.name
                || engine.count_groups(&[fe.name.clone(), c.name.clone()])? == fe_lvl
            {
                n_fe_fully_nested += 1;
                k_fe_nested += fe_lvl;
                break;
            }
        }
    }
    Ok((k_fe_nested, n_fe_fully_nested))
}

/// `regressors` start with `n_group_means` group means (`Some` for Mundlak), which are estimated
/// with an intercept but not reported.
#[allow(clippy::too_many_arguments)]
pub fn fit_linear(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    regressors: &[String],
    n_group_means: Option<usize>,
    sizes: Sizes,
    collin_tol: f64,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<FitResultJson> {
    let outcome = &spec.outcomes[0].name;
    let mut cols = Vec::with_capacity(1 + regressors.len());
    cols.push(outcome.clone());
    cols.extend(regressors.iter().cloned());

    let g = engine.gram(&cols)?;
    let n_obs = g.n;
    if n_obs == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression.".into(),
        ));
    }

    let sizes = Sizes { n_patterns: sizes.n_patterns.or(Some(n_obs)), ..sizes };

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
    let intercept_in_ols = spec.intercept && !has_fe || n_group_means.is_some();
    // columns before this one, with the intercept, are not reported
    let first_reported = n_group_means.map_or(0, |n| 1 + n);
    let n_dbl = n_obs as f64;

    let (kept_names, dropped, theta, bread, shift, score_cols, centers, resid) = if intercept_in_ols {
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
        let reported = &full_names[first_reported..];
        if kept.is_empty() || !reported.is_empty() && kept.iter().all(|&i| i < first_reported) {
            return Err(Error::Message(format!(
                "All regressors are perfectly collinear or absorbed by fixed effects: {reported:?}."
            )));
        }
        let mut bad_sorted: Vec<usize> = bad.iter().copied().filter(|&i| i >= first_reported).collect();
        bad_sorted.sort_unstable();
        let dropped: Vec<String> = bad_sorted.iter().map(|&i| full_names[i].clone()).collect();
        if !dropped.is_empty() {
            warnings.push(format!(
                "The following collinear variable(s) have been dropped: ['{}']",
                dropped.join("', '")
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
                Some(x_means_k),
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
                "The following collinear variable(s) have been dropped: ['{}']",
                dropped.join("', '")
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

    // the group means and their intercept come first
    let dim = theta.len();
    let hidden = if first_reported == 0 {
        0
    } else {
        let means = &regressors[..first_reported - 1];
        1 + kept_names[1..].iter().take_while(|n| means.contains(n)).count()
    };
    let kept_names = kept_names[hidden..].to_vec();
    let k_eff = kept_names.len();
    let coefs_json: Vec<Option<f64>> = theta[hidden..].iter().copied().map(opt_f64).collect();

    if spec.vcov == "none" {
        return Ok(FitResultJson {
            coef_names: kept_names,
            coefficients: coefs_json,
            vcov: None,
            n_obs,
            df_t: None,
            se_type: "none".to_string(),
            vcov_meta: None,
            dropped_collinear: dropped,
            method: method.to_string(),
            sizes,
            regressors: regressors.to_vec(),
            warnings: warnings.clone(),
        });
    }

    // Degrees of freedom using pre-compression FE nesting stats
    let n_fe = spec.effects.len();
    let Sizes { k_fe, k_fe_nested, n_fe_fully_nested, .. } = sizes;
    let k_fe_adj = if n_fe > 1 {
        k_fe.saturating_sub(n_fe - 1)
    } else {
        k_fe
    };

    let dfk = if n_fe == 0 {
        k_eff
    } else if k_fe_nested == 0 {
        k_eff + k_fe_adj
    } else {
        (k_eff + k_fe_adj + n_fe_fully_nested).saturating_sub(k_fe_nested)
    };

    let reported: Vec<usize> = (hidden..dim).collect();
    let scores = Scores { cols: &score_cols, resid: &resid, centers: &centers, leverage: None };
    let sandwich = |scale: f64, meat: &[f64]| -> Vec<f64> {
        let bm = matmul(&bread, meat, dim, dim, dim);
        let mut v = matmul(&bm, &bread, dim, dim, dim);
        v.iter_mut().for_each(|x| *x *= scale);
        symmetrize(&mut v, dim);
        slice_square(&v, dim, &reported)
    };
    let adj_value = ssc_adj_value(n_obs, dfk, &spec.vcov, warnings);
    let mut meta = VcovMeta {
        ssc: opt_f64(adj_value),
        dfk,
        dft: (n_obs as i64) - (dfk as i64),
        vcov_type: "hetero",
        vcov_type_detail: spec.vcov.clone(),
        ..VcovMeta::default()
    };
    let mut vcov_mat = match (spec.vcov.as_str(), spec.clusters.as_slice()) {
        ("CRV1", [cluster]) => {
            let m = one(engine.meat(&scores, &[vec![cluster.name.clone()]])?)?;
            if m.n_groups < 2 {
                return Err(Error::Message(
                    "Cluster-robust standard errors require at least 2 clusters.".into(),
                ));
            }
            let ssc = adj_value * cluster_adj(m.n_groups);
            meta.vcov_type = "cluster";
            meta.ssc = opt_f64(ssc);
            meta.dft = (m.n_groups as i64) - 1;
            meta.n_clusters = Some(m.n_groups);
            sandwich(ssc, &m.matrix)
        }
        ("CRV1", [c1, c2]) => {
            let (a, b) = (c1.name.clone(), c2.name.clone());
            let parts = engine.meat(&scores, &[vec![a.clone()], vec![b.clone()], vec![a, b]])?;
            let [m1, m2, m12] = <[Meat; 3]>::try_from(parts)
                .map_err(|_| Error::Message("expected three meats".into()))?;
            let g_min = m1.n_groups.min(m2.n_groups);
            if g_min < 2 {
                return Err(Error::Message(
                    "Two-way cluster-robust standard errors require at least 2 clusters in each dimension.".into(),
                ));
            }
            // all three terms use the smaller number of clusters, as fixest does
            let ssc = adj_value * cluster_adj(g_min);
            meta.vcov_type = "cluster";
            meta.ssc = opt_f64(ssc);
            meta.dft = (g_min as i64) - 1;
            meta.n_clusters = Some(g_min);
            meta.n_clusters_by_var = Some([m1.n_groups, m2.n_groups]);
            meta.n_clusters_intersection = Some(m12.n_groups);
            let combine = |sign: f64| -> Vec<f64> {
                (0..dim * dim)
                    .map(|i| m1.matrix[i] + m2.matrix[i] + sign * m12.matrix[i])
                    .collect()
            };
            // the same meats added up give a positive scale for each coefficient
            let scale = sandwich(ssc.abs(), &combine(1.0));
            clamp_negative(sandwich(ssc, &combine(-1.0)), &scale, k_eff, warnings)
        }
        ("iid", _) => {
            let only_e = [INTERCEPT_MARKER.to_string()];
            let rss = one(engine.meat(&Scores { cols: &only_e, ..scores }, &[vec![]])?)?.matrix[0];
            let sigma2 = rss / (n_obs.saturating_sub(1).max(1) as f64);
            meta.vcov_type = "iid";
            meta.sigma2 = opt_f64(sigma2);
            let mut v: Vec<f64> = bread.iter().map(|b| adj_value * sigma2 * b).collect();
            symmetrize(&mut v, dim);
            slice_square(&v, dim, &reported)
        }
        (kind, _) => {
            let leverage = match kind {
                "HC2" => Some((bread.as_slice(), 0.5)),
                "HC3" => Some((bread.as_slice(), 1.0)),
                _ => None,
            };
            let m = one(engine.meat(&Scores { leverage, ..scores }, &[vec![]])?)?;
            sandwich(adj_value, &m.matrix)
        }
    };

    if let (Some(x_means), 0) = (&shift, hidden) {
        uncentre_intercept(&mut vcov_mat, x_means);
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
        df_t: Some(meta.dft),
        se_type: spec.vcov.clone(),
        vcov_meta: Some(meta),
        dropped_collinear: dropped,
        method: method.to_string(),
        sizes,
        regressors: regressors.to_vec(),
        warnings: warnings.clone(),
    })
}

fn one(parts: Vec<Meat>) -> Result<Meat> {
    parts.into_iter().next().ok_or_else(|| Error::Message("the engine returned no meat".into()))
}

fn cluster_adj(groups: usize) -> f64 {
    groups as f64 / (groups - 1) as f64
}

/// The variance in the user's coordinates from the one with centred regressors: the intercept is
/// the centred one minus `x_means` times the slopes. Slopes keep their values, also NaN.
fn uncentre_intercept(v: &mut [f64], x_means: &[f64]) {
    let dim = 1 + x_means.len();
    let old: Vec<f64> = v.to_vec();
    let mut var = old[0];
    for (p, mp) in x_means.iter().enumerate() {
        var -= 2.0 * mp * old[1 + p];
        for (q, mq) in x_means.iter().enumerate() {
            var += mp * mq * old[(1 + p) * dim + 1 + q];
        }
    }
    v[0] = var;
    for j in 1..dim {
        let shift: f64 = x_means.iter().enumerate().map(|(p, m)| m * old[(1 + p) * dim + j]).sum();
        v[j] = old[j] - shift;
        v[j * dim] = v[j];
    }
}

/// Two-way clustering can give a variance matrix that is not positive semi-definite: negative
/// eigenvalues become zero, and a coefficient whose negative variance would become zero gets NaN,
/// because a standard error of zero would claim certainty.
fn clamp_negative(vcov: Vec<f64>, scale: &[f64], k: usize, warnings: &mut Vec<String>) -> Vec<f64> {
    if k == 0 || !vcov.iter().all(|x| x.is_finite()) {
        return vcov;
    }
    let d2: Vec<f64> = (0..k)
        .map(|i| if scale[i * k + i] > 0.0 { scale[i * k + i] } else { 1.0 })
        .collect();
    // unit-free: judge negativity after scaling out the units of each regressor
    let unit: Vec<f64> = (0..k * k).map(|i| vcov[i] / (d2[i / k] * d2[i % k]).sqrt()).collect();
    if eigh(&unit, k).0.iter().any(|&w| w < -1e-10) {
        warnings.push(
            "Two-way cluster variance-covariance matrix is not positive semi-definite; negative eigenvalues have been clamped to zero.".into(),
        );
    }
    let (values, vectors) = eigh(&vcov, k);
    if values.iter().all(|&w| w >= 0.0) {
        return vcov;
    }
    let mut out = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            out[i * k + j] =
                (0..k).map(|l| vectors[i * k + l] * values[l].max(0.0) * vectors[j * k + l]).sum();
        }
    }
    symmetrize(&mut out, k);
    let lost: Vec<usize> = (0..k)
        .filter(|&i| vcov[i * k + i] < -1e-10 * d2[i] && out[i * k + i] <= 1e-12 * d2[i])
        .collect();
    for &i in &lost {
        for j in 0..k {
            out[i * k + j] = f64::NAN;
            out[j * k + i] = f64::NAN;
        }
    }
    out
}

fn ssc_adj_value(n_obs: usize, dfk: usize, vcov_type: &str, warnings: &mut Vec<String>) -> f64 {
    if n_obs <= dfk {
        warnings.push(format!(
            "No residual degrees of freedom (N={n_obs} <= dfk={dfk}); small-sample variance adjustment is undefined and set to NaN."
        ));
        return f64::NAN;
    }
    if matches!(vcov_type, "HC1" | "HC2" | "HC3" | "hetero") {
        (n_obs as f64) / ((n_obs - dfk) as f64)
    } else {
        ((n_obs - 1) as f64) / ((n_obs - dfk) as f64)
    }
}
