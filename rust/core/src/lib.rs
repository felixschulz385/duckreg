#![forbid(unsafe_code)]

//! Trial core: OLS and two-way fixed effects on the DuckDB connection of the calling language.
//! Plan: `docs/development/design/compiled-core.md`.

mod absorb;
mod engine;
mod host;
mod linalg;
mod spec;
mod vcov;

use std::collections::{HashMap, HashSet};

pub use host::{Column, Connection, Error, Interrupt, Result};

use engine::{
    compress_frame, describe_query, prepare_frame, query_scalar_usize, sample_distinct_ratio,
    sample_filter_for_source, SqlEngine, TempCleanup,
};
use spec::{parse_and_validate_spec, source_relation_sql, ModelSpec, Term};
pub use spec::{Compression, Options};
use vcov::{check_nested, compute_fe_nesting_stats, fit_linear, Sizes};

const COMPRESSION_RATIO_THRESHOLD: f64 = 0.75;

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
    let spec = parse_and_validate_spec(spec_json)?;
    let mut cleanup = TempCleanup::new();
    let res = fit_inner(conn, &mut cleanup, relation, &spec, options);
    cleanup.cleanup_all(conn);
    res
}

fn fit_inner(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    relation: &str,
    spec: &ModelSpec,
    options: &Options,
) -> Result<String> {
    let mut warnings: Vec<String> = Vec::new();
    let outcome_name = spec.outcomes[0].name.clone();
    let cov_names: Vec<String> = spec.exogenous.iter().map(|t| t.name.clone()).collect();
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
    all_terms.extend(spec.exogenous.iter().cloned());
    all_terms.extend(spec.effects.iter().cloned());
    all_terms.extend(spec.clusters.iter().cloned());
    all_terms.extend(spec.nested.iter().map(|(_, parent)| parent.clone()));

    let is_fe = !fe_names.is_empty();

    // Pooled models decide on a sample of the source, before any table exists.
    let mut compress = match options.compression {
        Compression::Auto => None,
        choice => Some(choice != Compression::Never),
    };
    if !is_fe && compress.is_none() {
        let keys_sql: Vec<String> = spec
            .exogenous
            .iter()
            .chain(spec.clusters.iter())
            .map(|t| t.expr.to_sql())
            .collect();
        if keys_sql.is_empty() {
            compress = Some(true);
        } else {
            let src = source_relation_sql(relation);
            let source_types_vec = describe_query(conn, &format!("SELECT * FROM {src}"))?;
            let source_types: HashMap<String, String> = source_types_vec.into_iter().collect();
            let n_rows = match query_scalar_usize(
                conn,
                &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {src}"),
            ) {
                Ok(n) => Some(n),
                Err(Error::Message(_)) => None,
                Err(e) => return Err(e),
            };
            let where_sql = sample_filter_for_source(spec, &source_types);
            // If any term is a plain col/expr, keys_sql is valid against src.
            let ratio = sample_distinct_ratio(
                conn,
                &src,
                &keys_sql,
                &where_sql,
                options.seed,
                n_rows,
            )?;
            compress = Some(ratio <= COMPRESSION_RATIO_THRESHOLD);
        }
    }

    let mut frame = prepare_frame(
        conn,
        cleanup,
        relation,
        all_terms,
        spec,
        &fe_names,
        &all_keys,
        &mut warnings,
    )?;

    if is_fe && spec.sample.singletons != "keep" && frame.query_n_obs(conn)? == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after singleton pruning.".into(),
        ));
    }

    let mut levels_map: HashMap<String, usize> = HashMap::new();
    let mut redundant: HashSet<String> = HashSet::new();
    let mut pre_demean_ss: Option<HashMap<String, f64>> = None;
    let method: String;

    if is_fe {
        let mut engine = SqlEngine { conn: &mut *conn, frame };
        check_nested(&mut engine, spec)?;
        frame = engine.frame;

        let mut absorb_cols = Vec::with_capacity(1 + cov_names.len());
        absorb_cols.push(outcome_name.clone());
        absorb_cols.extend(cov_names.iter().cloned());

        let absorbed = absorb::absorb(conn, cleanup, frame, &fe_names, &absorb_cols, options)?;
        frame = absorbed.frame;
        levels_map = absorbed.levels;
        redundant = absorbed.redundant;
        pre_demean_ss = Some(absorbed.ss_before);
        method = absorbed.method;
    } else {
        method = "ols".to_string();
    }

    let mut engine = SqlEngine { conn: &mut *conn, frame };
    let nesting = compute_fe_nesting_stats(&mut engine, spec, &levels_map, &redundant)?;
    frame = engine.frame;

    let should_compress = if let Some(choice) = compress {
        choice
    } else {
        let mut sample_keys = Vec::new();
        for r in &cov_names {
            sample_keys.push(frame.v(r)?);
        }
        for c in &clusters {
            sample_keys.push(frame.k(c)?.to_string());
        }
        if sample_keys.is_empty() {
            true
        } else {
            let n_obs = frame.query_n_obs(conn)?;
            let ratio = sample_distinct_ratio(
                conn,
                &spec::quote_ident(&frame.table),
                &sample_keys,
                "",
                options.seed,
                Some(n_obs),
            )?;
            ratio <= COMPRESSION_RATIO_THRESHOLD
        }
    };

    if should_compress {
        let n_before_comp = frame.query_n_obs(conn)?;
        if n_before_comp == 0 {
            return Err(Error::Message(
                "No observations remain for estimation after filtering.".into(),
            ));
        }
        frame = compress_frame(
            conn,
            cleanup,
            frame,
            &cov_names,
            &[outcome_name],
            &clusters,
            match options.compression {
                Compression::Digits(digits) => Some(digits),
                _ => None,
            },
        )?;
    }
    let sizes = Sizes {
        n_patterns: frame.query_n_patterns(conn)?,
        n_dropped_singletons: frame.dropped_singletons,
        n_dropped_nonfinite: frame.dropped_nonfinite,
        k_fe: levels_map.values().sum(),
        k_fe_nested: nesting.0,
        n_fe_fully_nested: nesting.1,
    };

    let res = fit_linear(
        &mut SqlEngine { conn, frame },
        spec,
        sizes,
        options.collin_tol,
        pre_demean_ss.as_ref(),
        &method,
        &mut warnings,
    )?;

    serde_json::to_string(&res)
        .map_err(|e| Error::Message(format!("failed to serialize fit result: {e}")))
}
