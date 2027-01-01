#![forbid(unsafe_code)]

//! OLS, fixed effects, 2SLS and mediation, on the DuckDB connection of the calling language or on its arrays.
//! Plan: `docs/development/design/compiled-core.md`.

mod absorb;
mod arrays;
mod dependence;
mod engine;
mod factor;
mod formula;
mod host;
mod hypothesis;
mod linalg;
mod memory;
mod panel;
mod resources;
mod spatial;
mod spec;
mod vcov;

use std::collections::{BTreeMap, HashMap, HashSet};

pub use arrays::{ArrayColumn, OwnedColumn};
pub use dependence::parse_vcov;
pub use formula::{model_spec, parse_formula};
pub use host::{Column, Connection, Error, Interrupt, Result};
pub use hypothesis::test_coef;

use engine::{
    compress_frame, describe_query, prepare_frame, query_scalar_usize, retain_rows, sample_distinct_ratio,
    sample_filter_for_source, Engine, SqlEngine, TempCleanup, WEIGHT_COLUMN,
};
use factor::Expanded;
use spec::{parse_and_validate_spec, source_relation_sql, Expr, ModelSpec, Term};
pub use spec::{Compression, EngineChoice, Options};
use vcov::{check_nested, compute_fe_nesting_stats, fit_iv, fit_linear, fit_mediation, FitResultJson, Sizes};

const COMPRESSION_RATIO_THRESHOLD: f64 = 0.75;

pub(crate) struct SpecLayout {
    outcome_name: String,
    cov_names: Vec<String>,
    fe_names: Vec<String>,
    clusters: Vec<String>,
    all_keys: Vec<String>,
    all_terms: Vec<Term>,
    is_fe: bool,
    weighted: bool,
    /// Columns that lags still add; none once they are columns of the data.
    lag_columns: usize,
}

fn spec_layout(spec: &ModelSpec) -> SpecLayout {
    let outcome_name = spec.outcomes[0].name.clone();
    let mut cov_names: Vec<String> = Vec::new();
    for t in spec.right_hand_side() {
        // a column can have two roles, such as regressor and instrument; the fit then decides
        if !(spec.is_iv() || spec.is_mediation()) || !cov_names.contains(&t.name) {
            cov_names.push(t.name.clone());
        }
    }
    let fe_names: Vec<String> = spec.effects.iter().map(|t| t.name.clone()).collect();
    let clusters: Vec<String> = spec.clusters.iter().map(|t| t.name.clone()).collect();

    let mut all_keys = Vec::new();
    let mut seen_keys = HashSet::new();
    let parents = spec.nested.iter().map(|(_, parent)| &parent.name);
    for k in fe_names.iter().chain(clusters.iter()).chain(parents) {
        if seen_keys.insert(k.clone()) {
            all_keys.push(k.clone());
        }
    }

    let mut all_terms: Vec<Term> = Vec::new();
    all_terms.extend(spec.outcomes.iter().cloned());
    all_terms.extend(spec.right_hand_side().cloned());
    all_terms.extend(spec.controls.iter().cloned());
    all_terms.extend(spec.effects.iter().cloned());
    all_terms.extend(spec.clusters.iter().cloned());
    all_terms.extend(spec.nested.iter().map(|(_, parent)| parent.clone()));
    all_terms.extend(spec.weights.iter().map(|w| w.term.clone()));

    let is_fe = !fe_names.is_empty();
    SpecLayout {
        outcome_name,
        cov_names,
        fe_names,
        clusters,
        all_keys,
        all_terms,
        is_fe,
        weighted: spec.weights.is_some(),
        lag_columns: panel::shifts(spec).len(),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_fit(
    engine: &mut dyn Engine,
    spec: &ModelSpec,
    regressors: &[String],
    n_group_means: Option<usize>,
    sizes: Sizes,
    options: &Options,
    pre_demean_ss: Option<&HashMap<String, f64>>,
    method: &str,
    warnings: &mut Vec<String>,
) -> Result<FitResultJson> {
    if spec.is_iv() {
        fit_iv(engine, spec, regressors, sizes, options.collin_tol, pre_demean_ss, method, warnings)
    } else if spec.is_mediation() {
        fit_mediation(engine, spec, regressors, sizes, options.collin_tol, pre_demean_ss, method, warnings)
    } else {
        let outcome = &spec.outcomes[0].name;
        Ok(fit_linear(
            engine,
            spec,
            outcome,
            regressors,
            None,
            n_group_means,
            sizes,
            options.collin_tol,
            pre_demean_ss,
            method,
            warnings,
        )?
        .0)
    }
}

fn to_json(fit: &FitResultJson) -> Result<String> {
    serde_json::to_string(fit).map_err(|e| Error::Message(format!("failed to serialize fit result: {e}")))
}

fn filter_factor_terms(
    factor_terms: &BTreeMap<String, Vec<String>>,
    coef_names: &[String],
    dropped: &[String],
) -> BTreeMap<String, Vec<String>> {
    factor_terms
        .iter()
        .filter_map(|(k, members)| {
            let kept: Vec<String> = members
                .iter()
                .filter(|m| coef_names.contains(m) || dropped.contains(m))
                .cloned()
                .collect();
            (!kept.is_empty()).then(|| (k.clone(), kept))
        })
        .collect()
}

fn with_levels(
    mut fit: FitResultJson,
    spec: &ModelSpec,
    Expanded { terms: factor_terms, sunab }: Expanded,
) -> Result<FitResultJson> {
    let names = |terms: &[Term]| terms.iter().map(|t| t.name.clone()).collect();
    fit.expanded = (!factor_terms.is_empty()).then(|| (names(&spec.exogenous), names(&spec.instruments)));
    if let Some(sunab) = sunab {
        sunab.average(&mut fit)?;
    }
    if !factor_terms.is_empty() {
        for (_, fs) in &mut fit.first_stages {
            fs.factor_terms = filter_factor_terms(&factor_terms, &fs.coef_names, &fs.dropped_collinear);
        }
        fit.factor_terms = filter_factor_terms(&factor_terms, &fit.coef_names, &fit.dropped_collinear);
    }
    Ok(fit)
}

fn disambiguate_cluster_names(spec: &mut ModelSpec) {
    let mut reserved: HashMap<String, Expr> = HashMap::new();
    for t in spec
        .outcomes
        .iter()
        .chain(spec.right_hand_side())
        .chain(&spec.effects)
        .chain(spec.nested.iter().map(|(_, p)| p))
        .chain(spec.weights.iter().map(|w| &w.term))
    {
        reserved.entry(t.name.clone()).or_insert_with(|| t.expr.clone());
    }
    let mut used: HashSet<String> = reserved.keys().cloned().collect();
    used.extend(spec.clusters.iter().map(|c| c.name.clone()));
    let mut renamed: HashMap<String, String> = HashMap::new();
    let mut next = 0usize;
    for c in &mut spec.clusters {
        if reserved.get(&c.name).is_some_and(|expr| expr != &c.expr) {
            let fresh = loop {
                let candidate = format!("__cluster_{next}__");
                next += 1;
                if used.insert(candidate.clone()) {
                    break candidate;
                }
            };
            renamed.insert(c.name.clone(), fresh.clone());
            c.name = fresh;
        }
    }
    if !renamed.is_empty() {
        let time = spec.near.iter_mut().map(|near| &mut near.time);
        let place = spec.dist.iter_mut().flat_map(|dist| [&mut dist.lat, &mut dist.lon]);
        for name in spec.dependence.iter_mut().flatten().chain(time).chain(place) {
            if let Some(fresh) = renamed.get(name) {
                *name = fresh.clone();
            }
        }
    }
}

fn read_spec(spec_json: &str, options: &Options) -> Result<ModelSpec> {
    let mut spec = parse_and_validate_spec(spec_json)?;
    disambiguate_cluster_names(&mut spec);
    if options.mundlak {
        if spec.is_iv() || spec.is_mediation() || options.controls.is_some() {
            return Err(Error::Message("fe_method='mundlak' supports neither instruments nor mediators".into()));
        }
        if !(1..=2).contains(&spec.effects.len()) {
            return Err(Error::Message(format!(
                "fe_method='mundlak' supports 1 or 2 fixed effects; got {}. Use fe_method='demean' instead.",
                spec.effects.len()
            )));
        }
        if spec.exogenous.iter().any(|t| matches!(t.expr, Expr::Sunab { .. })) {
            return Err(Error::Unsupported("fe_method='mundlak' supports neither sunab() nor etwfe(); use fe_method='demean'.".into()));
        }
        if spec.weights.is_some() {
            return Err(Error::Message("fe_method='mundlak' does not support weights; use fe_method='demean'.".into()));
        }
        // a panel with singletons is not balanced: that is an error, not a smaller sample
        spec.sample.singletons = "keep".into();
    }
    if let Some(n) = options.controls {
        if spec.is_iv() || n > spec.exogenous.len() {
            return Err(Error::Message(format!("invalid number of controls: {n}")));
        }
        spec.n_controls = Some(n);
    }
    Ok(spec)
}

/// 2SLS and mediation need the values of every column, so their rows are never compressed.
fn compression(spec: &ModelSpec, options: &Options) -> Compression {
    if spec.is_iv() || spec.is_mediation() { Compression::Never } else { options.compression }
}

/// Fit the model in `spec_json` (as written by `omnireg.core.spec.to_json`) on `relation`,
/// a table name or a table expression in SQL such as `read_parquet('x.parquet')`.
///
/// Returns JSON: `coef_names`, `coefficients`, `vcov` (rows), `n_obs`, `df_t`, `se_type`,
/// `dropped_collinear`, `method`, `warnings`. A number that is not finite is `null`.
/// Every temporary object is dropped before it returns, also after an error.
pub fn fit(
    conn: &mut dyn Connection,
    relation: &str,
    spec_json: &str,
    options: &Options,
) -> Result<String> {
    let mut spec = read_spec(spec_json, options)?;
    let mut cleanup = TempCleanup::new();
    let res = panel::shift_in_duckdb(conn, &mut cleanup, relation, &mut spec).and_then(|lagged| {
        let relation = lagged.as_deref().unwrap_or(relation);
        let expanded = factor::expand_in_duckdb(conn, relation, &mut spec)?;
        let fit = match options.engine {
            EngineChoice::Duckdb => fit_in_duckdb(conn, &mut cleanup, relation, &spec, options),
            _ => fit_chosen(conn, &mut cleanup, relation, &spec, options),
        }?;
        to_json(&with_levels(fit, &spec, expanded)?)
    });
    if let (Ok(_), Some(table)) = (&res, &options.retain) {
        cleanup.release(table);
    }
    cleanup.cleanup_all(conn);
    res
}

/// Whether a fit on `n_rows` rows, before any filter, surely fits in memory next to DuckDB with this
/// memory limit, and the estimated bytes. For a caller that can read the data without DuckDB.
pub fn fits_in_memory(spec_json: &str, n_rows: usize, memory_limit: &str) -> Result<(bool, f64)> {
    let spec = parse_and_validate_spec(spec_json)?;
    Ok(memory::fits(&spec, &spec_layout(&spec), n_rows, memory_limit))
}

/// Memory and disk plan for a fit, see `resources::PlanRequest` and `resources::Plan`.
pub fn plan_resources(request_json: &str) -> Result<String> {
    let request = serde_json::from_str(request_json).map_err(|e| Error::Message(format!("invalid request: {e}")))?;
    let plan = resources::plan(&request)?;
    serde_json::to_string(&plan).map_err(|e| Error::Message(format!("failed to serialize the plan: {e}")))
}

/// Memory in bytes and CPUs this process may use, from the `resources::Machine` in `machine_json`.
pub fn machine_limits(machine_json: &str) -> Result<(u64, u64)> {
    let machine: resources::Machine =
        serde_json::from_str(machine_json).map_err(|e| Error::Message(format!("invalid machine: {e}")))?;
    Ok((machine.memory_cap(), machine.threads()))
}

/// The time of near() must be whole numbers and the places of dist() degrees; checked before DuckDB
/// hands the values on. Without `values`, only the types are checked.
fn check_near_and_dist(
    conn: &mut dyn Connection,
    spec: &ModelSpec,
    frame: &engine::SqlFrame,
    values: bool,
) -> Result<()> {
    if spec.vcov == "none" {
        return Ok(());
    }
    if let Some(near) = &spec.near {
        panel::check_near_time(conn, &frame.table, frame.k(&near.time)?, &near.time, values)?;
    }
    if let Some(dist) = &spec.dist {
        engine::check_places(conn, frame, &dist.lat, &dist.lon, values)?;
    }
    Ok(())
}

/// Fit in memory if asked to or if the data are small enough, else in DuckDB.
fn fit_chosen(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    relation: &str,
    spec: &ModelSpec,
    options: &Options,
) -> Result<FitResultJson> {
    let layout = spec_layout(spec);
    let auto = options.engine == EngineChoice::Auto;
    let mut choice = None;
    if auto && !layout.is_fe {
        choice = Some(memory::choose_pooled(conn, relation, spec, &layout, options)?);
    }
    if choice.is_none_or(|(fits, _)| fits) {
        // the fit itself drops singletons
        let mut all_rows = spec.clone();
        all_rows.sample.singletons = "keep".into();
        let mut warnings = Vec::new();
        let terms = layout.all_terms.clone();
        let mut frame =
            prepare_frame(conn, cleanup, relation, terms, &all_rows, &[], &layout.all_keys, &mut warnings)?;
        // the values are checked in memory, without the singletons
        check_near_and_dist(conn, spec, &frame, false)?;
        if auto && layout.is_fe {
            choice = Some(memory::choose_effects(conn, &mut frame, &layout)?);
        }
        if choice.is_none_or(|(fits, _)| fits) {
            let data = memory::fetch(conn, cleanup, &frame, spec, options.retain.is_some())?;
            cleanup.drop_now(conn, frame.temp_kind(), &frame.table);
            let mut rows = Vec::new();
            let retained = options.retain.as_ref().map(|_| &mut rows);
            let mut fit =
                fit_in_memory(conn, &data.columns(), &memory::plain_spec(spec), options, retained, warnings)?;
            fit.sizes.n_dropped_nonfinite += frame.dropped_nonfinite;
            if let Some(table) = &options.retain {
                data.retain(conn, cleanup, table, rows, &layout.clusters, spec.weights.as_ref().is_some_and(|w| w.analytic))?;
            }
            fit.estimated_memory = choice.map(|(_, bytes)| bytes);
            return Ok(fit);
        }
        cleanup.drop_now(conn, frame.temp_kind(), &frame.table);
    }
    let mut fit = fit_in_duckdb(conn, cleanup, relation, spec, options)?;
    fit.estimated_memory = choice.map(|(_, bytes)| bytes);
    Ok(fit)
}

/// Fit the model in `spec_json` on columns already held in memory. `retained` receives the rows of
/// the regression, see `ArrayFrame::retain_rows`.
pub fn fit_arrays(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
    spec_json: &str,
    options: &Options,
    retained: Option<&mut Vec<OwnedColumn>>,
) -> Result<String> {
    let mut spec = read_spec(spec_json, options)?;
    let added = panel::shift_in_memory(host, columns, &mut spec)?;
    let mut lagged = HashMap::new();
    let columns = if added.is_empty() {
        columns
    } else {
        lagged.extend(columns.iter().map(|(name, column)| (name.clone(), column.clone())));
        lagged.extend(added.iter().map(|(name, values)| (name.clone(), ArrayColumn::Float(values))));
        &lagged
    };
    let expanded = factor::expand_in_memory(host, columns, &mut spec)?;
    let fit = fit_in_memory(host, columns, &spec, options, retained, Vec::new())?;
    to_json(&with_levels(fit, &spec, expanded)?)
}

fn fit_in_memory(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
    spec: &ModelSpec,
    options: &Options,
    retained: Option<&mut Vec<OwnedColumn>>,
    mut warnings: Vec<String>,
) -> Result<FitResultJson> {
    let layout = spec_layout(spec);
    let key_bytes = spec.effects.iter().map(|t| if is_text_key(&t.expr, columns) { 64 } else { 8 }).sum();

    let mut frame = arrays::prepare(
        host,
        columns,
        layout.all_terms.clone(),
        spec,
        &layout.fe_names,
        &layout.all_keys,
        &mut warnings,
    )?;

    if layout.is_fe && spec.sample.singletons != "keep" && frame.n_obs == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression: singleton pruning dropped them all.".into(),
        ));
    }

    let estimate = layout
        .is_fe
        .then(|| memory::effects_estimate(&layout, frame.rows() + frame.dropped_singletons, key_bytes));

    let cell_rows = if spec.cells.is_empty() { Vec::new() } else { frame.sums(&spec.cells)? };
    let mut levels_map: HashMap<String, usize> = HashMap::new();
    let mut redundant: HashSet<String> = HashSet::new();
    let mut pre_demean_ss: Option<HashMap<String, f64>> = None;
    let mut regressors = layout.cov_names.clone();
    let mut n_group_means = None;
    let method: String;

    if layout.is_fe {
        let mut absorb_cols = Vec::with_capacity(1 + layout.cov_names.len());
        absorb_cols.push(layout.outcome_name.clone());
        absorb_cols.extend(layout.cov_names.iter().cloned());

        check_nested(&mut frame, spec)?;
        if options.mundlak {
            let (levels, names) =
                arrays::add_group_means(&mut frame, &layout.fe_names, &layout.outcome_name, &regressors)?;
            levels_map = levels;
            n_group_means = Some(names.len());
            regressors.splice(..0, names);
            method = "mundlak".to_string();
        } else {
            let absorbed = arrays::absorb(frame, &layout.fe_names, &absorb_cols, options)?;
            frame = absorbed.frame;
            levels_map = absorbed.levels;
            redundant = absorbed.redundant;
            pre_demean_ss = Some(absorbed.ss_before);
            method = absorbed.method;
        }
    } else {
        method = "ols".to_string();
    }

    let nesting = compute_fe_nesting_stats(&mut frame, spec, &levels_map, &redundant)?;

    let mut sampled_ratio = None;
    let should_compress = match compression(spec, options) {
        Compression::Auto => {
            let ratio = arrays::distinct_ratio(&mut frame, &regressors, &layout.clusters, options.seed)?;
            sampled_ratio = Some(ratio);
            ratio <= COMPRESSION_RATIO_THRESHOLD
        }
        choice => choice != Compression::Never,
    };

    if should_compress {
        if frame.n_obs == 0 {
            return Err(Error::Message(
                "No observations remain for estimation after filtering/compression.".into(),
            ));
        }
        frame = arrays::compress(
            frame,
            &regressors,
            std::slice::from_ref(&layout.outcome_name),
            &layout.clusters,
            match options.compression {
                Compression::Digits(digits) => Some(digits),
                _ => None,
            },
        )?;
    }

    let sizes = Sizes {
        n_patterns: Some(frame.rows()),
        n_dropped_singletons: frame.dropped_singletons,
        n_dropped_nonfinite: frame.dropped_nonfinite,
        k_fe: levels_map.values().sum(),
        k_fe_nested: nesting.0,
        n_fe_fully_nested: nesting.1,
        distinct_ratio: sampled_ratio,
        log_weights: frame.log_weights,
    };

    let mut out = finish_fit(
        &mut frame,
        spec,
        &regressors,
        n_group_means,
        sizes,
        options,
        pre_demean_ss.as_ref(),
        &method,
        &mut warnings,
    )?;
    out.engine = "memory";
    out.cell_rows = cell_rows;
    out.estimated_memory = estimate;
    if let Some(columns) = retained {
        *columns = frame.retain_rows(&regressors, &layout.outcome_name, &layout.clusters);
    }
    Ok(out)
}

/// Whether an effect is text or merged, for the estimate of the memory.
fn is_text_key(expr: &Expr, columns: &HashMap<String, ArrayColumn<'_>>) -> bool {
    let mut names = Vec::new();
    expr.collect_columns(&mut names);
    matches!(expr, Expr::Cell(_)) || names.iter().any(|c| matches!(columns.get(*c), Some(ArrayColumn::Factor { .. })))
}

fn fit_in_duckdb(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    relation: &str,
    spec: &ModelSpec,
    options: &Options,
) -> Result<FitResultJson> {
    let mut warnings: Vec<String> = Vec::new();
    let layout = spec_layout(spec);

    // Pooled models decide on a sample of the source, before any table exists.
    let mut compress = match compression(spec, options) {
        Compression::Auto => None,
        choice => Some(choice != Compression::Never),
    };
    let mut sampled_ratio = None;
    if !layout.is_fe && compress.is_none() {
        let keys_sql: Vec<String> = spec
            .exogenous
            .iter()
            .chain(spec.clusters.iter())
            .chain(spec.weights.iter().map(|w| &w.term))
            .map(|t| t.expr.to_sql())
            .collect();
        if keys_sql.is_empty() {
            sampled_ratio = Some(0.0);
            compress = Some(true);
        } else {
            let src = source_relation_sql(relation);
            let source_types_vec = describe_query(conn, &format!("SELECT * FROM {src}"))?;
            let source_types: HashMap<String, String> = source_types_vec.into_iter().collect();
            let n_rows = match options.n_rows {
                Some(n) => n,
                None => query_scalar_usize(conn, &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {src}"))?,
            };
            let where_sql = sample_filter_for_source(spec, &source_types);
            // If any term is a plain col/expr, keys_sql is valid against src.
            let ratio = sample_distinct_ratio(
                conn,
                &src,
                &keys_sql,
                &where_sql,
                options.seed,
                Some(n_rows),
            )?;
            sampled_ratio = Some(ratio);
            compress = Some(ratio <= COMPRESSION_RATIO_THRESHOLD);
        }
    }

    let mut frame = prepare_frame(
        conn,
        cleanup,
        relation,
        layout.all_terms,
        spec,
        &layout.fe_names,
        &layout.all_keys,
        &mut warnings,
    )?;

    check_near_and_dist(conn, spec, &frame, true)?;

    if layout.is_fe && spec.sample.singletons != "keep" && frame.query_n_obs(conn)? == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression: singleton pruning dropped them all.".into(),
        ));
    }

    let mut cell_rows = Vec::new();
    if !spec.cells.is_empty() {
        let mut engine = SqlEngine { conn: &mut *conn, frame };
        cell_rows = engine.sums(&spec.cells)?;
        frame = engine.frame;
    }
    let mut levels_map: HashMap<String, usize> = HashMap::new();
    let mut redundant: HashSet<String> = HashSet::new();
    let mut pre_demean_ss: Option<HashMap<String, f64>> = None;
    let mut regressors = layout.cov_names.clone();
    let mut n_group_means = None;
    let method: String;

    if layout.is_fe {
        let mut engine = SqlEngine { conn: &mut *conn, frame };
        check_nested(&mut engine, spec)?;
        frame = engine.frame;

        let mut absorb_cols = Vec::with_capacity(1 + layout.cov_names.len());
        absorb_cols.push(layout.outcome_name.clone());
        absorb_cols.extend(layout.cov_names.iter().cloned());

        if options.mundlak {
            let (levels, names) = absorb::add_group_means(
                conn, cleanup, &mut frame, &layout.fe_names, &layout.outcome_name, &regressors,
            )?;
            levels_map = levels;
            n_group_means = Some(names.len());
            regressors.splice(..0, names);
            method = "mundlak".to_string();
        } else {
            let absorbed = absorb::absorb(conn, cleanup, frame, &layout.fe_names, &absorb_cols, options)?;
            frame = absorbed.frame;
            levels_map = absorbed.levels;
            redundant = absorbed.redundant;
            pre_demean_ss = Some(absorbed.ss_before);
            method = absorbed.method;
        }
    } else {
        method = "ols".to_string();
    }

    if spec.is_mediation() && spec.vcov != "none" {
        absorb::materialize(conn, cleanup, &mut frame)?; // each equation reads the rows
    }
    let mut engine = SqlEngine { conn: &mut *conn, frame };
    let nesting = compute_fe_nesting_stats(&mut engine, spec, &levels_map, &redundant)?;
    frame = engine.frame;

    let should_compress = if let Some(choice) = compress {
        choice
    } else {
        let mut sample_keys = Vec::new();
        for r in &regressors {
            sample_keys.push(frame.v(r)?);
        }
        for c in &layout.clusters {
            sample_keys.push(frame.k(c)?.to_string());
        }
        if layout.weighted {
            sample_keys.push(WEIGHT_COLUMN.to_string());
        }
        if sample_keys.is_empty() {
            sampled_ratio = Some(0.0);
            true
        } else {
            let n_rows = frame.query_n_rows(conn)?;
            let ratio = sample_distinct_ratio(
                conn,
                &spec::quote_ident(&frame.table),
                &sample_keys,
                "",
                options.seed,
                Some(n_rows),
            )?;
            sampled_ratio = Some(ratio);
            ratio <= COMPRESSION_RATIO_THRESHOLD
        }
    };

    if should_compress {
        frame = compress_frame(
            conn,
            cleanup,
            frame,
            &regressors,
            std::slice::from_ref(&layout.outcome_name),
            &layout.clusters,
            match options.compression {
                Compression::Digits(digits) => Some(digits),
                _ => None,
            },
        )?;
        if frame.query_n_obs(conn)? == 0 {
            return Err(Error::Message(
                "No observations remain for estimation after filtering/compression.".into(),
            ));
        }
    }
    if let Some(table) = &options.retain {
        retain_rows(conn, cleanup, &frame, table, &regressors, &layout.outcome_name, &layout.clusters)?;
    }
    let sizes = Sizes {
        n_patterns: if should_compress || layout.weighted { Some(frame.query_n_rows(conn)?) } else { None },
        n_dropped_singletons: frame.dropped_singletons,
        n_dropped_nonfinite: frame.dropped_nonfinite,
        k_fe: levels_map.values().sum(),
        k_fe_nested: nesting.0,
        n_fe_fully_nested: nesting.1,
        distinct_ratio: sampled_ratio,
        log_weights: frame.log_weights,
    };

    let mut out = finish_fit(
        &mut SqlEngine { conn, frame },
        spec,
        &regressors,
        n_group_means,
        sizes,
        options,
        pre_demean_ss.as_ref(),
        &method,
        &mut warnings,
    )?;
    out.engine = "duckdb";
    out.cell_rows = cell_rows;
    Ok(out)
}
