use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::dependence::{format_terms, DistSpec};
use crate::engine::{Dist, Engine, Gram, Group, Meat, Near, Scores};
use crate::host::{Error, Result};
use crate::linalg::{collinear_columns, eigh, matmul, safe_inv, safe_solve, symmetrize};
use crate::spec::{GDf, KFixef, ModelSpec, Term, INTERCEPT_MARKER};

#[derive(Serialize, Default)]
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
    /// See `fit_stats`. Empty for Mundlak.
    pub fit_stats: FitStats,
    pub warnings: Vec<String>,
    /// Where the fit ran: `memory` or `duckdb`. Empty for the equations inside a system.
    #[serde(skip_serializing_if = "str::is_empty")]
    pub engine: &'static str,
    /// Bytes that a fit in memory needs, if they were estimated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_memory: Option<f64>,
    /// F statistic of the instruments, in a first stage; `None` without a usable covariance matrix.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f_statistic: Option<f64>,
    /// 2SLS: each endogenous variable with its first stage.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub first_stages: Vec<(String, FitResultJson)>,
    /// 2SLS: the instruments left after collinear ones were dropped.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub instruments: Vec<String>,
    /// Mediation: each mediator with its equation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mediators: Vec<(String, FitResultJson)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effects: Option<EffectsJson>,
    /// Models with factors: the names of the exogenous terms and of the instruments, by level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expanded: Option<(Vec<String>, Vec<String>)>,
    /// Factor terms: canonical name (`i(f)` or `i(f, x)`) to its expanded coefficient names.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub factor_terms: BTreeMap<String, Vec<String>>,
    /// sunab() and etwfe(): the averages `att` and `cohort`, next to those by period in `coefficients`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub aggregates: BTreeMap<&'static str, Averages>,
    /// Rows, or their weight, in each of the `cells` of the model.
    #[serde(skip)]
    pub cell_rows: Vec<f64>,
}

/// Averages of coefficients. The standard errors are `None` without a variance.
#[derive(Serialize)]
pub struct Averages {
    pub names: Vec<String>,
    pub coefficients: Vec<Option<f64>>,
    pub std_errors: Option<Vec<Option<f64>>>,
}

/// Fit statistics by name; `None` where one is not defined.
type FitStats = BTreeMap<&'static str, Option<f64>>;

/// Effects of a mediation model, one row per exposure. The standard errors are `None` without a
/// variance.
#[derive(Serialize)]
pub struct EffectsJson {
    pub direct: Vec<Option<f64>>,
    pub direct_se: Option<Vec<Option<f64>>>,
    /// One column per mediator.
    pub indirect: Vec<Vec<Option<f64>>>,
    pub indirect_se: Option<Vec<Vec<Option<f64>>>>,
    pub total_indirect: Vec<Option<f64>>,
    pub total_indirect_se: Option<Vec<Option<f64>>>,
    pub total: Vec<Option<f64>>,
    pub total_se: Option<Vec<Option<f64>>>,
}

/// What the scores of a fitted equation are made of. The columns of `bread` are those of `cols`,
/// centred if there is an intercept.
pub struct Equation {
    bread: Vec<f64>,
    cols: Vec<String>,
    resid: Vec<(String, f64)>,
    centers: HashMap<String, f64>,
}

impl Equation {
    fn scores(&self) -> Scores<'_> {
        Scores { cols: &self.cols, resid: &self.resid, centers: &self.centers, leverage: None, robust: true }
    }
}

/// Counts that come out of the preparation of the data.
#[derive(Serialize, Clone, Copy, Default)]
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
    /// Sum of the logs of the analytic weights, scaled to a mean of 1; 0 without them.
    #[serde(skip)]
    pub log_weights: f64,
}

/// How the variance was computed; the fields of `vcov_meta` in the Python package.
#[derive(Serialize, Default)]
pub struct VcovMeta {
    /// The factor on the whole variance; `weights` holds factors that differ between products.
    pub ssc: Option<f64>,
    /// Weights of the products from `cluster_terms`, with their own `G / (G - 1)` for `GDf::Conventional`.
    #[serde(skip)]
    weights: Vec<f64>,
    pub dfk: usize,
    pub dft: i64,
    pub vcov_type: &'static str,
    pub vcov_type_detail: String,
    pub sigma2: Option<f64>,
    pub n_clusters: Option<usize>,
    pub n_clusters_by_var: Option<Vec<usize>>,
    pub n_clusters_intersection: Option<usize>,
    /// With near() or dist(): the terms as a formula, with the lag used. With near(): the periods.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formula: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_periods: Option<usize>,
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
        for (i, term) in spec.dependence.iter().enumerate() {
            // pairs with near() or dist() can differ in any effect
            if spec.near.as_ref().is_some_and(|near| near.terms.contains(&i))
                || spec.dist.as_ref().is_some_and(|dist| dist.terms.contains(&i))
            {
                continue;
            }
            if term.len() == 1 && term[0] == fe.name {
                n_fe_fully_nested += 1;
                k_fe_nested += fe_lvl;
                break;
            }
            let mut keys = Vec::with_capacity(1 + term.len());
            keys.push(fe.name.clone());
            keys.extend(term.iter().cloned());
            if engine.count_groups(&keys)? == fe_lvl {
                n_fe_fully_nested += 1;
                k_fe_nested += fe_lvl;
                break;
            }
        }
    }
    Ok((k_fe_nested, n_fe_fully_nested))
}

/// Sum of squared residuals. `coefs` are the coefficients of the residual on the columns of `g`,
/// which is centred if the equation has an intercept.
// shortcut: the difference of cross-products is only exact to about 1e-10 of the outcome's
// variation; sum squared residuals in the engine if near-perfect fits matter
fn ssr(g: &Gram, coefs: &[f64], intercept: bool) -> f64 {
    let dim = coefs.len();
    let centred: f64 = (0..dim * dim).map(|i| coefs[i / dim] * g.cross[i] * coefs[i % dim]).sum();
    let mean: f64 = if intercept { 0.0 } else { coefs.iter().zip(&g.means).map(|(c, m)| c * m).sum() };
    at_least_zero(centred + g.n as f64 * mean * mean)
}

/// RMSE, R², adjusted R², log-likelihood, AIC and BIC, and with fixed effects within R². Defined as
/// in `fixest`, except that without an intercept `fixest` multiplies 1 - R² by n / (n - 1).
///
/// The outcome is the first column of `g`, `k` the number of coefficients, and `tss` the outcome's
/// sum of squares around its mean before the effects were absorbed. With analytic weights the
/// log-likelihood is that of `lm` in R, with weighted residuals; `fixest` leaves them unweighted.
fn fit_stats(g: &Gram, ssr: f64, intercept: bool, k: usize, n_fe: usize, sizes: Sizes, tss: Option<f64>) -> FitStats {
    let n = g.n as f64;
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { f64::NAN };
    let r2 = |null: f64, adjust: f64| opt_f64(1.0 - ratio(ssr, null) * adjust);
    let has_fe = n_fe > 0;
    let tss = if has_fe { tss.unwrap_or(f64::NAN) } else { g.cross[0] };
    let k_all = if has_fe { (k + sizes.k_fe + 1 - n_fe) as f64 } else { k as f64 };
    let df_null = if has_fe || intercept { n - 1.0 } else { n };
    let loglik = (sizes.log_weights - n * ((2.0 * std::f64::consts::PI * ssr / n).ln() + 1.0)) / 2.0;
    let mut out = BTreeMap::from([
        ("rmse", opt_f64((ssr / n).sqrt())),
        ("r2", r2(tss, 1.0)),
        ("adj_r2", r2(tss, ratio(df_null, n - k_all))),
        ("loglik", opt_f64(loglik)),
        ("aic", opt_f64(2.0 * (k_all - loglik))),
        ("bic", opt_f64(n.ln() * k_all - 2.0 * loglik)),
    ]);
    if has_fe {
        let within = g.cross[0] + n * g.means[0] * g.means[0];
        // zero if the fixed effects explain the outcome
        let within = if within <= 1e-12 * tss { 0.0 } else { within };
        let df_fe = n - k_all + k as f64;
        out.insert("within_r2", r2(within, 1.0));
        out.insert("adj_within_r2", r2(within, ratio(df_fe, n - k_all)));
    }
    out
}

/// `regressors` start with `n_group_means` group means (`Some` for Mundlak), which are estimated
/// with an intercept but not reported. `gram` is that of the outcome and the regressors, if known.
#[allow(clippy::too_many_arguments)]
pub fn fit_linear(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    outcome: &str,
    regressors: &[String],
    gram: Option<Gram>,
    n_group_means: Option<usize>,
    sizes: Sizes,
    collin_tol: f64,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<(FitResultJson, Equation)> {
    let mut cols = Vec::with_capacity(1 + regressors.len());
    cols.push(outcome.to_string());
    cols.extend(regressors.iter().cloned());

    let g = match gram {
        Some(g) => g,
        None => engine.gram(&cols)?,
    };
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
            centers.insert(outcome.to_string(), y_mean);
            for (name, xm) in kept_x.iter().zip(x_means_k.iter()) {
                centers.insert(name.clone(), *xm);
            }

            let mut resid = Vec::with_capacity(1 + m);
            resid.push((outcome.to_string(), 1.0));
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
            let mut resid = vec![(outcome.to_string(), 1.0)];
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
        resid.push((outcome.to_string(), 1.0));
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
    let hidden = if first_reported == 0 {
        0
    } else {
        let means = &regressors[..first_reported - 1];
        1 + kept_names[1..].iter().take_while(|n| means.contains(n)).count()
    };
    let kept_names = kept_names[hidden..].to_vec();
    let coefs_json: Vec<Option<f64>> = theta[hidden..].iter().copied().map(opt_f64).collect();

    // Mundlak's group means stand in for the fixed effects, so its residuals are not comparable
    let stats = if n_group_means.is_some() {
        FitStats::new()
    } else {
        let slope = |name: &String| resid[1..].iter().find(|(r, _)| r == name).map_or(0.0, |r| r.1);
        let coefs: Vec<f64> = std::iter::once(1.0).chain(regressors.iter().map(slope)).collect();
        let tss = pre_demean_ss.and_then(|ss| ss.get(outcome).copied());
        let ssr = ssr(&g, &coefs, shift.is_some());
        fit_stats(&g, ssr, shift.is_some(), theta.len(), spec.effects.len(), sizes, tss)
    };

    let equation = Equation { bread, cols: score_cols, resid, centers };
    if spec.vcov == "none" {
        let fit = FitResultJson {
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
            fit_stats: stats,
            warnings: warnings.clone(),
            ..FitResultJson::default()
        };
        return Ok((fit, equation));
    }

    let dim = theta.len();
    let (vcov_rows, meta) = variance(
        engine, spec, sizes, n_obs, &equation.bread, dim, hidden, &equation.scores(), None, shift.as_deref(), warnings,
    )?;

    let fit = FitResultJson {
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
        fit_stats: stats,
        warnings: warnings.clone(),
        ..FitResultJson::default()
    };
    Ok((fit, equation))
}

/// Two-stage least squares, `docs/algorithms/2sls.md`. `columns` are the names of the right-hand
/// side, each once.
#[allow(clippy::too_many_arguments)]
pub fn fit_iv(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    columns: &[String],
    sizes: Sizes,
    collin_tol: f64,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<FitResultJson> {
    let names = |terms: &[Term]| -> Vec<String> { terms.iter().map(|t| t.name.clone()).collect() };
    let outcome = &spec.outcomes[0].name;
    let (exogenous, endogenous) = (names(&spec.exogenous), names(&spec.endogenous));
    let z_full = [exogenous.clone(), names(&spec.instruments)].concat();

    let moments = Moments::new(engine, spec, columns, collin_tol, pre_demean_ss)?;
    let g = &moments.gram;
    let n_obs = g.n;
    let n = n_obs as f64;
    let sizes = Sizes { n_patterns: Some(n_obs), ..sizes };
    let intercept = moments.intercept;
    let first = usize::from(intercept); // columns before the regressors

    // collinear or absorbed exogenous regressors and instruments go once, for both stages
    let gz = moments.sub(&z_full)?;
    let bad = moments.collinear(&moments.normal_matrix(&gz.cross, &gz.means), &z_full)?;
    let (mut kept_exog, mut kept_inst, mut dropped) = (Vec::new(), Vec::new(), Vec::new());
    for (i, name) in z_full.iter().enumerate() {
        let list = if bad.contains(&i) {
            &mut dropped
        } else if i < exogenous.len() {
            &mut kept_exog
        } else {
            &mut kept_inst
        };
        list.push(name.clone());
    }
    if kept_exog.is_empty() && kept_inst.is_empty() && !intercept {
        return Err(Error::Message(format!(
            "All regressors are perfectly collinear or absorbed by fixed effects: {}.",
            name_list(&z_full)
        )));
    }
    if kept_inst.len() < endogenous.len() {
        return Err(Error::Message(format!(
            "Model is underidentified after dropping collinear/FE-absorbed variables (dropped: {}; {} instrument(s) remain for {} endogenous variable(s)).",
            name_list(&dropped),
            kept_inst.len(),
            endogenous.len()
        )));
    }
    if !dropped.is_empty() {
        warnings.push(format!(
            "The following collinear variable(s) have been dropped: {}",
            name_list(&dropped)
        ));
    }
    let z = [kept_exog.clone(), kept_inst.clone()].concat();

    let mut first_stages = Vec::with_capacity(endogenous.len());
    for d in &endogenous {
        let gram = moments.sub(&[std::slice::from_ref(d), z.as_slice()].concat())?;
        let (mut fit, _) = fit_linear(
            engine, spec, d, &z, Some(gram), None, sizes, collin_tol, pre_demean_ss, method, warnings,
        )?;
        fit.warnings.clear(); // reported once, with the second stage
        fit.f_statistic = first_stage_f(&fit, d, &kept_inst, warnings);
        first_stages.push((d.clone(), fit));
    }

    // second stage: the regressors are X_hat = Z L, so every moment follows from the Gram
    let regressors = [kept_exog.clone(), endogenous.clone()].concat();
    let mut coef_names = regressors.clone();
    if intercept {
        coef_names.insert(0, "Intercept".to_string());
    }
    let (p, q) = (z.len(), regressors.len());
    let mut l = vec![0.0f64; p * q];
    for i in 0..kept_exog.len() {
        l[i * q + i] = 1.0;
    }
    for (j, (_, fit)) in first_stages.iter().enumerate() {
        for (i, b) in fit.coefficients[first..].iter().enumerate() {
            l[i * q + kept_exog.len() + j] = b.unwrap_or(f64::NAN);
        }
    }
    let idx_z = moments.at(&z)?;
    let project = |v: &[f64]| -> Vec<f64> {
        (0..q).map(|j| (0..p).map(|i| l[i * q + j] * v[i]).sum()).collect()
    };
    let mut s_xx = congruence(&l, &moments.cross(&idx_z), p, q);
    symmetrize(&mut s_xx, q);
    let z_y: Vec<f64> = idx_z.iter().map(|&i| g.cross[i * moments.cols.len()]).collect();
    let mut s_xy = project(&z_y);
    let y_mean = g.means[0];
    // with an intercept the mean of X_hat is that of the actual values, without one it is L'z_bar
    let x_means = if intercept {
        moments.means(&moments.at(&regressors)?)
    } else {
        project(&moments.means(&idx_z))
    };

    let xtx = moments.normal_matrix(&s_xx, &x_means);
    let bad = moments.collinear(&xtx, &regressors)?;
    if !bad.is_empty() {
        let bad: Vec<String> = bad.iter().map(|&i| regressors[i].clone()).collect();
        return Err(Error::Message(format!("Perfectly collinear regressors: {}.", name_list(&bad))));
    }

    let dim = first + q;
    let mut theta = Vec::with_capacity(dim);
    let beta;
    let bread;
    if intercept {
        beta = safe_solve(&s_xx, &s_xy, q, warnings)?;
        theta.push(y_mean - x_means.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>());
        bread = bordered(1.0 / n, &safe_inv(&s_xx, q)?, q, q);
        l = bordered(1.0, &l, p, q);
    } else {
        for (s, m) in s_xy.iter_mut().zip(&x_means) {
            *s += n * m * y_mean;
        }
        beta = safe_solve(&xtx, &s_xy, q, warnings)?;
        bread = safe_inv(&xtx, q)?;
    }
    theta.extend(&beta);

    // as in fixest since 0.13: R² uses the residuals of the second stage, y - X_hat b, RMSE those
    // with the actual endogenous variables. 2SLS does not maximise a likelihood.
    let residual_ss = |names: &[String], b: &[f64]| -> Result<(Gram, f64)> {
        let gram = moments.sub(&[std::slice::from_ref(outcome), names].concat())?;
        let coefs: Vec<f64> = std::iter::once(1.0).chain(b.iter().map(|b| -b)).collect();
        let ss = ssr(&gram, &coefs, intercept);
        Ok((gram, ss))
    };
    let on_z: Vec<f64> =
        (0..p).map(|i| (0..q).map(|j| l[(first + i) * dim + first + j] * beta[j]).sum()).collect();
    let (gram_z, ssr_second) = residual_ss(&z, &on_z)?;
    let (_, ssr_actual) = residual_ss(&regressors, &beta)?;
    let tss = pre_demean_ss.and_then(|ss| ss.get(outcome).copied());
    let mut stats = fit_stats(&gram_z, ssr_second, intercept, dim, spec.effects.len(), sizes, tss);
    stats.retain(|name, _| !matches!(*name, "loglik" | "aic" | "bic"));
    stats.insert("rmse", opt_f64((ssr_actual / n).sqrt()));

    let (mut vcov, mut meta) = (None, None);
    if spec.vcov != "none" {
        let mut score_cols = z.clone();
        let mut centers = HashMap::new();
        if intercept {
            score_cols.insert(0, INTERCEPT_MARKER.to_string());
            centers.extend(moments.cols.iter().cloned().zip(g.means.iter().copied()));
        }
        // residuals use the actual endogenous values
        let mut resid = vec![(outcome.clone(), 1.0)];
        resid.extend(regressors.iter().cloned().zip(beta.iter().map(|b| -b)));
        let scores = Scores { cols: &score_cols, resid: &resid, centers: &centers, leverage: None, robust: true };
        let shift = intercept.then_some(x_means.as_slice());
        let (v, m) = variance(
            engine, spec, sizes, n_obs, &bread, dim, 0, &scores, Some(&l), shift, warnings,
        )?;
        (vcov, meta) = (Some(v), Some(m));
    }
    let mut seen = HashSet::new();
    warnings.retain(|w| seen.insert(w.clone())); // the stages can repeat each other

    Ok(FitResultJson {
        coef_names,
        coefficients: theta.into_iter().map(opt_f64).collect(),
        vcov,
        n_obs,
        df_t: meta.as_ref().map(|m| m.dft),
        se_type: spec.vcov.clone(),
        vcov_meta: meta,
        dropped_collinear: dropped,
        method: method.to_string(),
        sizes,
        regressors: columns.to_vec(),
        fit_stats: stats,
        warnings: warnings.clone(),
        first_stages,
        instruments: kept_inst,
        ..FitResultJson::default()
    })
}

/// `g' V^-1 g / q`, or `None` when `V` is singular after scaling out the diagonal.
pub(crate) fn wald_stat(g: &[f64], v: &[f64], q: usize) -> Option<f64> {
    // judge singularity after scaling out the units of the restrictions
    let scale: Vec<f64> = (0..q).map(|i| v[i * q + i].max(0.0).sqrt()).collect();
    let scaled: Vec<f64> = (0..q * q).map(|k| v[k] / (scale[k / q] * scale[k % q])).collect();
    if scale.contains(&0.0) || eigh(&scaled, q).0.iter().any(|&e| e <= 1e-12) {
        return None;
    }
    let g: Vec<f64> = g.iter().zip(&scale).map(|(g, s)| g / s).collect();
    let solved = matmul(&safe_inv(&scaled, q).ok()?, &g, q, q, 1);
    opt_f64(g.iter().zip(solved).map(|(g, s)| g * s).sum::<f64>() / q as f64)
}

/// F statistic for the joint significance of the instruments.
fn first_stage_f(fit: &FitResultJson, name: &str, instruments: &[String], warnings: &mut Vec<String>) -> Option<f64> {
    let at: Vec<usize> = (0..fit.coef_names.len()).filter(|&i| instruments.contains(&fit.coef_names[i])).collect();
    let (vcov, q) = (fit.vcov.as_ref()?, at.len());
    let v = at.iter().flat_map(|&i| at.iter().map(move |&j| vcov[i][j])).collect::<Option<Vec<f64>>>()?;
    let b = at.iter().map(|&i| fit.coefficients[i]).collect::<Option<Vec<f64>>>()?;
    if q == 0 {
        return None;
    }
    match wald_stat(&b, &v, q) {
        Some(f) => Some(f),
        None => {
            warnings.push(format!(
                "The first-stage F of '{name}' is not available: the covariance matrix of the instruments' \
                 coefficients is singular, for example because there are too few clusters."
            ));
            None
        }
    }
}

/// Means and cross-products of the outcome and the right-hand side, from which the equations of a
/// system take what they need.
struct Moments<'a> {
    gram: Gram,
    cols: Vec<String>,
    /// Whether the equations have an intercept; their matrices are then centred.
    intercept: bool,
    collin_tol: f64,
    pre_demean_ss: Option<&'a HashMap<String, f64>>,
}

impl<'a> Moments<'a> {
    /// The outcome is the first column.
    fn new(
        engine: &mut dyn Engine,
        spec: &ModelSpec,
        columns: &[String],
        collin_tol: f64,
        pre_demean_ss: Option<&'a HashMap<String, f64>>,
    ) -> Result<Self> {
        let outcome = &spec.outcomes[0].name;
        let mut cols = vec![outcome.clone()];
        cols.extend(columns.iter().filter(|c| *c != outcome).cloned());
        let gram = engine.gram(&cols)?;
        if gram.n == 0 {
            return Err(Error::Message(
                "No observations remain for estimation after filtering/compression.".into(),
            ));
        }
        let intercept = spec.intercept && spec.effects.is_empty();
        Ok(Self { gram, cols, intercept, collin_tol, pre_demean_ss })
    }

    fn at(&self, names: &[String]) -> Result<Vec<usize>> {
        names
            .iter()
            .map(|name| {
                let found = self.cols.iter().position(|c| c == name);
                found.ok_or_else(|| Error::Message(format!("missing column '{name}'")))
            })
            .collect()
    }

    fn means(&self, idx: &[usize]) -> Vec<f64> {
        idx.iter().map(|&i| self.gram.means[i]).collect()
    }

    fn cross(&self, idx: &[usize]) -> Vec<f64> {
        slice_square(&self.gram.cross, self.cols.len(), idx)
    }

    fn sub(&self, names: &[String]) -> Result<Gram> {
        let idx = self.at(names)?;
        Ok(Gram { n: self.gram.n, means: self.means(&idx), cross: self.cross(&idx) })
    }

    /// X'X from centred cross-products `s` and means `m`: with an intercept block-diagonal, without
    /// one uncentred.
    fn normal_matrix(&self, s: &[f64], m: &[f64]) -> Vec<f64> {
        let (n, first, k) = (self.gram.n as f64, usize::from(self.intercept), m.len());
        let dim = first + k;
        let mut out = vec![0.0f64; dim * dim];
        if self.intercept {
            out[0] = n;
        }
        for i in 0..k {
            for j in 0..k {
                let shift = if self.intercept { 0.0 } else { n * m[i] * m[j] };
                out[(first + i) * dim + first + j] = s[i * k + j] + shift;
            }
        }
        out
    }

    /// Which of the regressors `names`, with `xtx` from `normal_matrix`, are collinear or absorbed.
    fn collinear(&self, xtx: &[f64], names: &[String]) -> Result<Vec<usize>> {
        let first = usize::from(self.intercept);
        let before: Option<Vec<Option<f64>>> = self
            .pre_demean_ss
            .filter(|_| !self.intercept)
            .map(|ss| names.iter().map(|c| ss.get(c).copied()).collect());
        let bad = collinear_columns(xtx, first + names.len(), self.collin_tol, before.as_deref())?;
        Ok(bad.into_iter().filter(|&i| i >= first).map(|i| i - first).collect())
    }

    /// Split the regressors of a mediation equation into kept and dropped ones. The first `n_focal`
    /// must not be dropped.
    fn kept_controls(&self, names: &[String], n_focal: usize) -> Result<(Vec<String>, Vec<String>)> {
        let g = self.sub(names)?;
        let bad = self.collinear(&self.normal_matrix(&g.cross, &g.means), names)?;
        let focal: Vec<String> = names[..n_focal].iter().enumerate()
            .filter(|(i, _)| bad.contains(i)).map(|(_, c)| c.clone()).collect();
        if !focal.is_empty() {
            return Err(Error::Message(format!(
                "Exposure or mediator variable(s) are collinear or absorbed by fixed effects: {}.",
                name_list(&focal)
            )));
        }
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        for (i, name) in names.iter().enumerate() {
            if bad.contains(&i) { &mut dropped } else { &mut kept }.push(name.clone());
        }
        if kept.is_empty() && !self.intercept {
            return Err(Error::Message(format!(
                "All regressors are perfectly collinear or absorbed by fixed effects: {}.",
                name_list(names)
            )));
        }
        Ok((kept, dropped))
    }
}

/// Parallel linear mediation, `docs/algorithms/mediation.md`. `columns` are the names of the
/// right-hand side, each once. The result is the outcome equation, with those of the mediators.
#[allow(clippy::too_many_arguments)]
pub fn fit_mediation(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    columns: &[String],
    sizes: Sizes,
    collin_tol: f64,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<FitResultJson> {
    let names = |terms: &[Term]| -> Vec<String> { terms.iter().map(|t| t.name.clone()).collect() };
    let (x, controls) = spec.exogenous.split_at(spec.exogenous.len() - spec.n_controls.unwrap_or(0));
    let (x, controls, mediators) = (names(x), names(controls), names(&spec.mediators));
    let (ne, nm) = (x.len(), mediators.len());
    let moments = Moments::new(engine, spec, columns, collin_tol, pre_demean_ss)?;
    let n_obs = moments.gram.n;

    let (med_kept, med_dropped) = if nm > 0 {
        moments.kept_controls(&[x.clone(), controls.clone()].concat(), ne)?
    } else {
        (Vec::new(), Vec::new())
    };
    let (out_kept, out_dropped) =
        moments.kept_controls(&[x, mediators.clone(), controls].concat(), ne + nm)?;
    let mut dropped = med_dropped.clone();
    dropped.extend(out_dropped.iter().filter(|c| !med_dropped.contains(c)).cloned());
    if !dropped.is_empty() {
        warnings.push(format!(
            "The following collinear variable(s) have been dropped: {}",
            name_list(&dropped)
        ));
    }

    let mut equation = |y: &String, kept: &[String], dropped: &[String], warnings: &mut Vec<String>| {
        let gram = moments.sub(&[std::slice::from_ref(y), kept].concat())?;
        let (mut fit, state) = fit_linear(
            engine, spec, y, kept, Some(gram), None, sizes, collin_tol, pre_demean_ss, method, warnings,
        )?;
        fit.dropped_collinear = dropped.to_vec();
        fit.warnings.clear(); // reported once, with the outcome equation
        Ok::<_, Error>((fit, state))
    };
    let mut med_fits = Vec::with_capacity(nm);
    let mut med_states = Vec::with_capacity(nm);
    for m in &mediators {
        let (fit, state) = equation(m, &med_kept, &med_dropped, warnings)?;
        med_fits.push(fit);
        med_states.push(state);
    }
    let (mut out, out_state) = equation(&spec.outcomes[0].name, &out_kept, &out_dropped, warnings)?;

    // coefficients: exposures come first after the intercept, in the outcome equation then mediators
    let first = usize::from(moments.intercept);
    let coef = |fit: &FitResultJson, i: usize| fit.coefficients[first + i].unwrap_or(f64::NAN);
    let b: Vec<f64> = (0..nm).map(|k| coef(&out, ne + k)).collect();
    let direct: Vec<f64> = (0..ne).map(|j| coef(&out, j)).collect();
    // a[j][k]: effect of exposure j on mediator k
    let a: Vec<Vec<f64>> = (0..ne).map(|j| med_fits.iter().map(|f| coef(f, j)).collect()).collect();
    let indirect: Vec<Vec<f64>> =
        a.iter().map(|row| row.iter().zip(&b).map(|(a, b)| a * b).collect()).collect();
    let total_indirect: Vec<f64> = indirect.iter().map(|row: &Vec<f64>| row.iter().sum()).collect();
    let total = direct.iter().zip(&total_indirect).map(|(d, t)| opt_f64(d + t)).collect();
    let list = |v: &[f64]| -> Vec<Option<f64>> { v.iter().copied().map(opt_f64).collect() };
    let mut effects = EffectsJson {
        direct: list(&direct),
        direct_se: None,
        indirect: indirect.iter().map(|row| list(row)).collect(),
        indirect_se: None,
        total_indirect: list(&total_indirect),
        total_indirect_se: None,
        total,
        total_se: None,
    };

    if let Some(v_out) = &out.vcov {
        let v_out = |i: usize, j: usize| v_out[first + i][first + j].unwrap_or(f64::NAN);
        let v_med = |j: usize, k: usize| -> f64 {
            med_fits[k].vcov.as_ref().and_then(|v| v[first + j][first + j]).unwrap_or(f64::NAN)
        };
        let (by, _) = cluster_terms(&plain_groups(&spec.dependence));
        // all equations have the same sample, and so the same weights
        let weights = out.vcov_meta.as_ref().map_or(&[][..], |m| &m.weights);
        let ssc = |fit: &FitResultJson| fit.vcov_meta.as_ref().and_then(|m| m.ssc).unwrap_or(f64::NAN);

        // cov[j][k][i]: covariance of a[j][k] with coefficient i of exposures and mediators in the
        // outcome equation, from the clusters that both equations share
        let mut cov = vec![vec![vec![0.0f64; ne + nm]; nm]; ne];
        if spec.vcov == "CRV1" && ne > 0 {
            for (k, state) in med_states.iter().enumerate() {
                let cols: Vec<Vec<String>> = by.iter().map(|g| g.cols.clone()).collect();
                let meats = engine.cross_meat(&state.scores(), &out_state.scores(), &cols)?;
                let (p, q) = (state.cols.len(), out_state.cols.len());
                let weight = (ssc(&med_fits[k]) * ssc(&out)).abs().sqrt();
                let meat = weighted_sum(&meats, weights);
                let left = matmul(&state.bread, &meat, p, p, q);
                let full = matmul(&left, &out_state.bread, p, q, q);
                for (j, rows) in cov.iter_mut().enumerate() {
                    for (i, c) in rows[k].iter_mut().enumerate() {
                        *c = weight * full[(first + j) * q + first + i];
                    }
                }
            }
        }

        // variance of sum_k a[j][k] b[k], from the mediator equations together
        let med_part: Vec<f64> = match med_states.as_slice() {
            [] => vec![0.0; ne],
            [_] => (0..ne).map(|j| at_least_zero(b[0] * b[0] * v_med(j, 0))).collect(),
            [state, ..] => {
                // the equations share their regressors, so this is the variance with sum_k b[k] u_k
                let mut resid: Vec<(String, f64)> = Vec::new();
                let mut centers = HashMap::new();
                for (bk, state) in b.iter().zip(&med_states) {
                    for (name, c) in &state.resid {
                        match resid.iter_mut().find(|(n, _)| n == name) {
                            Some((_, sum)) => *sum += bk * c,
                            None => resid.push((name.clone(), bk * c)),
                        }
                    }
                    centers.extend(state.centers.iter().map(|(name, m)| (name.clone(), *m)));
                }
                let dim = state.cols.len();
                let scores = Scores { resid: &resid, centers: &centers, ..state.scores() };
                let scale = ssc(&med_fits[0]);
                let v = if spec.vcov == "iid" {
                    let only_e = [INTERCEPT_MARKER.to_string()];
                    let rss = one(engine.meat(&Scores { cols: &only_e, robust: false, ..scores }, &[Group::default()])?)?.matrix[0];
                    let sigma2 = rss / (n_obs.saturating_sub(1).max(1) as f64);
                    state.bread.iter().map(|b| b * sigma2).collect()
                } else {
                    let leverage = leverage(&spec.vcov, &state.bread);
                    let meats = engine.meat(&Scores { leverage, ..scores }, &by)?;
                    let meats: Vec<Vec<f64>> = meats.into_iter().map(|m| m.matrix).collect();
                    congruence(&state.bread, &weighted_sum(&meats, weights), dim, dim)
                };
                (0..ne).map(|j| at_least_zero(scale * v[(first + j) * (dim + 1)])).collect()
            }
        };

        let mut negative = false;
        let mut se = |positive: f64, cross: f64| -> Option<f64> {
            // clustering in two ways can make the sum negative, which is not a variance
            let var = positive + cross;
            if var < -1e-10 * positive {
                negative |= positive.is_finite();
                return None;
            }
            opt_f64(at_least_zero(var).sqrt())
        };
        let (mut ind, mut tot_ind, mut tot) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..ne {
            ind.push(
                (0..nm)
                    .map(|k| {
                        let (ak, bk) = (a[j][k], b[k]);
                        se(
                            bk * bk * v_med(j, k) + ak * ak * v_out(ne + k, ne + k),
                            2.0 * ak * bk * cov[j][k][ne + k],
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            // gradient in the outcome equation, first without and then with the direct effect
            let mut grad = vec![0.0f64; ne + nm];
            grad[ne..].copy_from_slice(&a[j]);
            for (with_direct, list) in [(0.0, &mut tot_ind), (1.0, &mut tot)] {
                grad[j] = with_direct;
                let (mut positive, mut cross) = (med_part[j], 0.0);
                for (i, gi) in grad.iter().enumerate() {
                    for (l, gl) in grad.iter().enumerate() {
                        positive += if *gi == 0.0 || *gl == 0.0 { 0.0 } else { gi * gl * v_out(i, l) };
                    }
                    cross += 2.0 * gi * b.iter().zip(&cov[j]).map(|(bk, c)| bk * c[i]).sum::<f64>();
                }
                list.push(se(positive, cross));
            }
        }
        if negative {
            warnings.push(
                "The variance of at least one mediation effect is negative; its standard error is NaN.".into(),
            );
        }
        effects.direct_se =
            Some((0..ne).map(|j| opt_f64(at_least_zero(v_out(j, j)).sqrt())).collect());
        effects.indirect_se = Some(ind);
        effects.total_indirect_se = Some(tot_ind);
        effects.total_se = Some(tot);
    }

    let mut seen = HashSet::new();
    warnings.retain(|w| seen.insert(w.clone())); // the equations can repeat each other
    out.warnings.clone_from(warnings);
    out.regressors = columns.to_vec();
    out.mediators = mediators.into_iter().zip(med_fits).collect();
    out.effects = Some(effects);
    Ok(out)
}

/// `max(v, 0)` that keeps NaN.
fn at_least_zero(v: f64) -> f64 {
    if v < 0.0 { 0.0 } else { v }
}

fn plain_groups(terms: &[Vec<String>]) -> Vec<Group> {
    terms.iter().map(|cols| Group { cols: cols.clone(), ..Group::default() }).collect()
}

/// The largest `l` with `l^4 <= periods`, the default lag of `fixest`.
fn default_lag(periods: usize) -> u32 {
    (1..).take_while(|l: &u32| u64::from(*l).pow(4) <= periods as u64).count() as u32
}

/// The terms of the spec with the lag of near(), and the periods, if there is near(). Warns if no two
/// periods are close enough for the lag.
fn dependence_terms(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    warnings: &mut Vec<String>,
) -> Result<(Vec<Group>, Option<usize>)> {
    let mut terms = plain_groups(&spec.dependence);
    if let Some(DistSpec { lat, lon, km, terms: with_dist }) = &spec.dist {
        for &i in with_dist {
            terms[i].dist = Some(Dist { lat: lat.clone(), lon: lon.clone(), km: *km });
        }
    }
    let Some(near) = &spec.near else { return Ok((terms, None)) };
    let periods = engine.periods(&near.time)?;
    let lag = near.lag.unwrap_or_else(|| default_lag(periods.len()));
    if periods.len() < 2 {
        return Err(Error::Message("Standard errors with near(), NW or DK require at least 2 periods.".into()));
    }
    if lag > 0 && periods.windows(2).all(|w| w[1].abs_diff(w[0]) > u64::from(lag)) {
        warnings.push(format!(
            "No two periods of '{}' in the sample are at most {lag} apart, so no pair of different periods \
             counts. Time counts in steps of 1: for data every two years, a lag of 2 reaches the period before.",
            near.time
        ));
    }
    for &i in &near.terms {
        // near(t, L) is 1 for all pairs with equal t
        if !terms[i].cols.contains(&near.time) {
            terms[i].near = Some(Near { time: near.time.clone(), lag });
        }
    }
    Ok((terms, Some(periods.len())))
}

/// Inclusion-exclusion groupings whose meats add up to the clustered meat, with integer weights.
/// Without terms, the observations themselves.
fn cluster_terms(terms: &[Group]) -> (Vec<Group>, Vec<i64>) {
    if terms.is_empty() {
        return (vec![Group::default()], vec![1]);
    }
    let k = terms.len();
    let mut subsets: Vec<usize> = (1usize..1usize << k).collect();
    subsets.sort_by_key(|m| (m.count_ones(), m.trailing_zeros()));
    let mut acc: Vec<(Group, i64)> = Vec::new();
    for mask in subsets {
        let size = mask.count_ones();
        let sign = if size % 2 == 1 { 1i64 } else { -1i64 };
        let mut union = std::collections::BTreeSet::new();
        let (mut near, mut dist) = (None, None);
        for (i, term) in terms.iter().enumerate() {
            if (mask >> i) & 1 == 1 {
                union.extend(term.cols.iter().cloned());
                near = near.or_else(|| term.near.clone()); // one weight, however many terms have it
                dist = dist.or_else(|| term.dist.clone());
            }
        }
        let near = near.filter(|n| !union.contains(&n.time));
        let dist = dist.filter(|d: &Dist| !(union.contains(&d.lat) && union.contains(&d.lon)));
        let group = Group { cols: union.into_iter().collect(), near, dist };
        if let Some((_, w)) = acc.iter_mut().find(|(g, _)| *g == group) {
            *w += sign;
        } else {
            acc.push((group, sign));
        }
    }
    acc.into_iter().filter(|(_, w)| *w != 0).unzip()
}

fn weighted_sum(parts: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; parts[0].len()];
    for (part, w) in parts.iter().zip(weights) {
        out.iter_mut().zip(part).for_each(|(o, p)| *o += w * p);
    }
    out
}

/// The leverage correction of HC2 and HC3.
fn leverage<'a>(vcov: &str, bread: &'a [f64]) -> Option<(&'a [f64], f64)> {
    match vcov {
        "HC2" => Some((bread, 0.5)),
        "HC3" => Some((bread, 1.0)),
        _ => None,
    }
}

fn name_list(names: &[String]) -> String {
    if names.is_empty() { "[]".into() } else { format!("['{}']", names.join("', '")) }
}

/// L'ML, with L of `p` rows and `q` columns.
fn congruence(l: &[f64], m: &[f64], p: usize, q: usize) -> Vec<f64> {
    let ml = matmul(m, l, p, p, q);
    let mut out = vec![0.0f64; q * q];
    for i in 0..p {
        for a in 0..q {
            for b in 0..q {
                out[a * q + b] += l[i * q + a] * ml[i * q + b];
            }
        }
    }
    out
}

/// `a` (`p` x `q`) with a first row and column that are zero but for `corner`.
fn bordered(corner: f64, a: &[f64], p: usize, q: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; (1 + p) * (1 + q)];
    out[0] = corner;
    for i in 0..p {
        out[(1 + i) * (1 + q) + 1..][..q].copy_from_slice(&a[i * q..][..q]);
    }
    out
}

/// The sandwich variance and how it was computed. `bread` has `dim` columns, of which the first
/// `hidden` are not reported. With `map`, a matrix L with one row per score column, the regressors
/// are the score columns times L, so every meat M becomes L'ML (the second stage of 2SLS). `shift`
/// holds the means of the regressors after a centred intercept.
#[allow(clippy::too_many_arguments)]
fn variance(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    sizes: Sizes,
    n_obs: usize,
    bread: &[f64],
    dim: usize,
    hidden: usize,
    scores: &Scores,
    map: Option<&[f64]>,
    shift: Option<&[f64]>,
    warnings: &mut Vec<String>,
) -> Result<(Vec<Vec<Option<f64>>>, VcovMeta)> {
    // Degrees of freedom using pre-compression FE nesting stats
    let n_fe = spec.effects.len();
    let k_eff = dim - hidden;
    let Sizes { k_fe, k_fe_nested, n_fe_fully_nested, .. } = sizes;
    let k_fe_adj = if n_fe > 1 {
        k_fe.saturating_sub(n_fe - 1)
    } else {
        k_fe
    };

    let dfk = match spec.ssc.k_fixef {
        KFixef::None => k_eff,
        KFixef::Full => k_eff + k_fe_adj,
        KFixef::Nonnested => (k_eff + k_fe_adj + n_fe_fully_nested).saturating_sub(k_fe_nested),
    };

    let reported: Vec<usize> = (hidden..dim).collect();
    let sandwich = |scale: f64, meat: &[f64]| -> Vec<f64> {
        let bm = matmul(bread, meat, dim, dim, dim);
        let mut v = matmul(&bm, bread, dim, dim, dim);
        v.iter_mut().for_each(|x| *x *= scale);
        symmetrize(&mut v, dim);
        slice_square(&v, dim, &reported)
    };
    let meats = |engine: &mut dyn Engine, scores: &Scores, by: &[Group]| -> Result<Vec<Meat>> {
        let mut parts = engine.meat(scores, by)?;
        if let Some(l) = map {
            for m in &mut parts {
                m.matrix = congruence(l, &m.matrix, scores.cols.len(), dim);
            }
        }
        Ok(parts)
    };
    let adj_value = ssc_adj_value(n_obs, dfk, spec, warnings);
    let mut meta = VcovMeta {
        ssc: opt_f64(adj_value),
        weights: vec![1.0],
        dfk,
        dft: (n_obs as i64) - (dfk as i64),
        vcov_type: "hetero",
        vcov_type_detail: spec.vcov.clone(),
        ..VcovMeta::default()
    };
    let mut vcov_mat = match spec.vcov.as_str() {
        "CRV1" => {
            let (terms, periods) = dependence_terms(engine, spec, warnings)?;
            let n_terms = terms.len();
            let (by, weights) = cluster_terms(&terms);
            let mut parts = meats(engine, scores, &by)?;
            // a product with near() counts the periods, not its groups
            for (group, part) in by.iter().zip(&mut parts) {
                if let (Some(_), Some(t)) = (&group.near, periods) {
                    part.n_groups = t;
                }
            }
            fn key_set(g: &Group) -> (std::collections::BTreeSet<&str>, bool) {
                (g.cols.iter().map(String::as_str).collect(), g.near.is_some())
            }
            // a term with dist() has no clusters to count
            let counts: Vec<usize> = terms
                .iter()
                .filter(|term| term.dist.is_none())
                .map(|term| {
                    let target = key_set(term);
                    by.iter()
                        .zip(&parts)
                        .find(|(group, _)| group.dist.is_none() && key_set(group) == target)
                        .map_or(0, |(_, m)| m.n_groups)
                })
                .collect();
            let g_min = counts.iter().copied().min();
            if g_min.is_some_and(|g| g < 2) {
                let msg = match n_terms {
                    1 => "Cluster-robust standard errors require at least 2 clusters.",
                    2 => "Two-way cluster-robust standard errors require at least 2 clusters in each dimension.",
                    _ => "Multi-way cluster-robust standard errors require at least 2 clusters in each term.",
                };
                return Err(Error::Message(msg.into()));
            }
            let cluster_adj = |g: usize| if spec.ssc.g_adj { g as f64 / (g - 1) as f64 } else { 1.0 };
            // by default all terms use the smallest number of clusters, as in fixest
            let own_adj = n_terms >= 2 && spec.ssc.g_df == GDf::Conventional;
            let ssc = if own_adj { adj_value } else { adj_value * g_min.map_or(1.0, cluster_adj) };
            meta.weights = weights
                .iter()
                .zip(by.iter().zip(&parts))
                .map(|(&w, (g, m))| w as f64 * if own_adj && g.dist.is_none() { cluster_adj(m.n_groups) } else { 1.0 })
                .collect();
            meta.vcov_type = "cluster";
            meta.ssc = opt_f64(ssc);
            if let Some(g) = g_min {
                meta.dft = (g as i64) - 1;
            }
            meta.n_clusters = g_min;
            if n_terms >= 2 {
                meta.n_clusters_by_var = Some(counts);
            }
            if n_terms == 2 {
                // the product of both terms comes last
                meta.n_clusters_intersection =
                    parts.get(2).filter(|_| by[2].dist.is_none()).map(|m| m.n_groups);
            }
            if periods.is_some() || spec.dist.is_some() {
                meta.formula = Some(format_terms(&terms));
                meta.n_periods = periods;
            }
            if n_terms == 1 && spec.dist.is_none() {
                sandwich(ssc, &parts[0].matrix)
            } else {
                let matrices: Vec<Vec<f64>> = parts.into_iter().map(|m| m.matrix).collect();
                // the same meats with absolute weights give a positive scale for each coefficient; a meat with
                // dist() can be negative itself, so the squares of the scores take its place
                let abs_w: Vec<f64> =
                    meta.weights.iter().zip(&by).map(|(w, g)| if g.dist.is_none() { w.abs() } else { 0.0 }).collect();
                let mut positive = weighted_sum(&matrices, &abs_w);
                if spec.dist.is_some() {
                    let squares = one(meats(engine, scores, &[Group::default()])?)?;
                    positive.iter_mut().zip(&squares.matrix).for_each(|(p, s)| *p += s);
                }
                let scale = sandwich(ssc.abs(), &positive);
                clamp_negative(sandwich(ssc, &weighted_sum(&matrices, &meta.weights)), &scale, k_eff, n_terms, warnings)
            }
        }
        "iid" => {
            let only_e = [INTERCEPT_MARKER.to_string()];
            let rss = one(engine.meat(&Scores { cols: &only_e, robust: false, ..*scores }, &[Group::default()])?)?.matrix[0];
            let sigma2 = rss / (n_obs.saturating_sub(1).max(1) as f64);
            meta.vcov_type = "iid";
            meta.sigma2 = opt_f64(sigma2);
            let mut v: Vec<f64> = bread.iter().map(|b| adj_value * sigma2 * b).collect();
            symmetrize(&mut v, dim);
            slice_square(&v, dim, &reported)
        }
        kind => {
            let leverage = leverage(kind, bread);
            let m = one(meats(engine, &Scores { leverage, ..*scores }, &[Group::default()])?)?;
            sandwich(adj_value, &m.matrix)
        }
    };

    if let (Some(x_means), 0) = (shift, hidden) {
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

    Ok((vcov_rows, meta))
}

fn one(parts: Vec<Meat>) -> Result<Meat> {
    parts.into_iter().next().ok_or_else(|| Error::Message("the engine returned no meat".into()))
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

/// Multi-way clustering can give a variance matrix that is not positive semi-definite: negative
/// eigenvalues become zero, and a coefficient whose negative variance would become zero gets NaN,
/// because a standard error of zero would claim certainty.
fn clamp_negative(
    vcov: Vec<f64>,
    scale: &[f64],
    k: usize,
    n_terms: usize,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    if k == 0 || !vcov.iter().all(|x| x.is_finite()) {
        return vcov;
    }
    let d2: Vec<f64> = (0..k)
        .map(|i| if scale[i * k + i] > 0.0 { scale[i * k + i] } else { 1.0 })
        .collect();
    // unit-free: judge negativity after scaling out the units of each regressor
    let unit: Vec<f64> = (0..k * k).map(|i| vcov[i] / (d2[i / k] * d2[i % k]).sqrt()).collect();
    if eigh(&unit, k).0.iter().any(|&w| w < -1e-10) {
        let label = match n_terms {
            1 => "Conley",
            2 => "Two-way cluster",
            _ => "Multi-way cluster",
        };
        warnings.push(format!(
            "{label} variance-covariance matrix is not positive semi-definite; negative eigenvalues have been clamped to zero."
        ));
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

fn ssc_adj_value(n_obs: usize, dfk: usize, spec: &ModelSpec, warnings: &mut Vec<String>) -> f64 {
    if n_obs <= dfk {
        warnings.push(format!(
            "No residual degrees of freedom (N={n_obs} <= dfk={dfk}); small-sample variance adjustment is undefined and set to NaN."
        ));
        return f64::NAN;
    }
    // only terms with dist(): as for robust errors, like `fixest`
    let no_clusters = spec.dist.as_ref().is_some_and(|dist| dist.terms.len() == spec.dependence.len());
    if !spec.ssc.k_adj {
        1.0
    } else if matches!(spec.vcov.as_str(), "HC1" | "HC2" | "HC3" | "hetero") || no_clusters {
        (n_obs as f64) / ((n_obs - dfk) as f64)
    } else {
        ((n_obs - 1) as f64) / ((n_obs - dfk) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_terms(items: &[&[&str]]) -> Vec<Group> {
        plain_groups(&items.iter().map(|t| t.iter().map(|s| s.to_string()).collect()).collect::<Vec<_>>())
    }

    fn as_map(by: Vec<Group>, weights: Vec<i64>) -> BTreeMap<Vec<String>, i64> {
        by.into_iter().map(|g| g.cols).zip(weights).collect()
    }

    #[test]
    fn cluster_terms_inclusion_exclusion() {
        assert_eq!(cluster_terms(&[]), (vec![Group::default()], vec![1]));
        assert_eq!(
            cluster_terms(&to_terms(&[&["a"]])),
            (to_terms(&[&["a"]]), vec![1])
        );
        assert_eq!(
            cluster_terms(&to_terms(&[&["a"], &["b"]])),
            (to_terms(&[&["a"], &["b"], &["a", "b"]]), vec![1, 1, -1])
        );
        let (by, w) = cluster_terms(&to_terms(&[&["a", "b"], &["b", "c"], &["a", "c"]]));
        assert_eq!(
            as_map(by, w),
            BTreeMap::from([
                (vec!["a".into(), "b".into()], 1),
                (vec!["b".into(), "c".into()], 1),
                (vec!["a".into(), "c".into()], 1),
                (vec!["a".into(), "b".into(), "c".into()], -2),
            ])
        );
        let (by, w) = cluster_terms(&to_terms(&[&["a", "b"], &["b", "c"], &["c", "d"]]));
        assert_eq!(
            as_map(by, w),
            BTreeMap::from([
                (vec!["a".into(), "b".into()], 1),
                (vec!["b".into(), "c".into()], 1),
                (vec!["c".into(), "d".into()], 1),
                (vec!["a".into(), "b".into(), "c".into()], -1),
                (vec!["b".into(), "c".into(), "d".into()], -1),
            ])
        );
    }

    #[test]
    fn default_lag_is_the_fourth_root() {
        for (periods, lag) in [(2, 1), (15, 1), (16, 2), (80, 2), (81, 3)] {
            assert_eq!(default_lag(periods), lag);
        }
    }

    #[test]
    fn near_in_products() {
        let near = |cols: &[&str]| Group {
            cols: cols.iter().map(|s| s.to_string()).collect(),
            near: Some(Near { time: "t".into(), lag: 3 }),
            dist: None,
        };
        let plain = |cols: &[&str]| to_terms(&[cols]).remove(0);
        // the weight of near() once, also in the intersection
        assert_eq!(
            cluster_terms(&[near(&["a"]), near(&["b"])]),
            (vec![near(&["a"]), near(&["b"]), near(&["a", "b"])], vec![1, 1, -1])
        );
        // next to its time near() drops out
        assert_eq!(
            cluster_terms(&[near(&["a"]), plain(&["t"])]),
            (vec![near(&["a"]), plain(&["t"]), plain(&["a", "t"])], vec![1, 1, -1])
        );
    }
}
