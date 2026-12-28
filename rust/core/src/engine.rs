use std::collections::{HashMap, HashSet};
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::host::{Column, Connection, Error, Result};
use crate::spec::{
    literal_f64, quote_ident, source_relation_sql, Expr, ModelSpec, Term, INTERCEPT_MARKER,
    NAN_SQL,
};

static PREFIX_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempKind {
    View,
    Table,
    Registered,
}

pub struct TempCleanup {
    pub prefix: String,
    objects: Vec<(TempKind, String)>,
}

impl TempCleanup {
    pub fn new() -> Self {
        let seq = PREFIX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let h1 = RandomState::new().hash_one((seq, std::process::id(), Instant::now()));
        let h2 = RandomState::new().hash_one((h1, seq));
        Self {
            prefix: format!("_omnireg_{h1:08x}{h2:08x}_"),
            objects: Vec::new(),
        }
    }

    pub fn name(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefix)
    }

    pub fn track(&mut self, kind: TempKind, name: String) {
        self.objects.push((kind, name));
    }

    pub fn drop_now(&mut self, conn: &mut dyn Connection, kind: TempKind, name: &str) {
        self.objects.retain(|(k, n)| !(*k == kind && n == name));
        let _ = drop_one(conn, kind, name);
    }

    pub fn cleanup_all(&mut self, conn: &mut dyn Connection) {
        let items = std::mem::take(&mut self.objects);
        for (kind, name) in items.into_iter().rev() {
            let _ = drop_one(conn, kind, &name);
        }
    }
}

fn drop_one(conn: &mut dyn Connection, kind: TempKind, name: &str) -> Result<()> {
    match kind {
        TempKind::View => conn.execute(&format!("DROP VIEW IF EXISTS {}", quote_ident(name))),
        TempKind::Table => conn.execute(&format!("DROP TABLE IF EXISTS {}", quote_ident(name))),
        TempKind::Registered => conn.unregister(name),
    }
}

pub struct SqlFrame {
    pub table: String,
    pub is_view: bool,
    pub cols: Vec<String>,
    pub position: HashMap<String, usize>,
    pub k_col: HashMap<String, String>,
    pub v_col: HashMap<String, String>,
    pub numeric: HashSet<String>,
    pub group_keys: HashSet<String>,
    pub keys: Option<Vec<String>>,
    pub off: HashMap<String, f64>,
    pub n_obs: Option<usize>,
    pub dropped_nonfinite: usize,
    pub dropped_singletons: usize,
}

impl SqlFrame {
    pub fn k(&self, name: &str) -> Result<&str> {
        self.k_col
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| Error::Message(format!("missing key column for '{name}'")))
    }

    pub fn v(&self, name: &str) -> Result<String> {
        if let Some(vc) = self.v_col.get(name) {
            Ok(vc.clone())
        } else if let Some(kc) = self.k_col.get(name) {
            Ok(format!("CAST({kc} AS DOUBLE)"))
        } else {
            Err(Error::Message(format!("missing value column for '{name}'")))
        }
    }

    pub fn centred(&self, name: &str, center: f64) -> Result<String> {
        if name == INTERCEPT_MARKER {
            return Ok(if center == 0.0 {
                "1".to_string()
            } else {
                format!("(1 - {})", literal_f64(center))
            });
        }
        let shift = center - self.off.get(name).copied().unwrap_or(0.0);
        let v = self.v(name)?;
        if shift == 0.0 {
            Ok(v)
        } else {
            Ok(format!("({v} - {})", literal_f64(shift)))
        }
    }

    pub fn weight(&self) -> &str {
        if self.keys.is_none() {
            "1"
        } else {
            "n"
        }
    }

    pub fn within(&self, a: &str, b: &str) -> Option<String> {
        let keys = self.keys.as_ref()?;
        if keys.iter().any(|k| k == a) || keys.iter().any(|k| k == b) {
            return None;
        }
        let pa = *self.position.get(a)?;
        let pb = *self.position.get(b)?;
        let (i, j) = if pa <= pb { (pa, pb) } else { (pb, pa) };
        Some(format!("w{i}_{j}"))
    }

    pub fn query_n_obs(&mut self, conn: &mut dyn Connection) -> Result<usize> {
        if let Some(n) = self.n_obs {
            return Ok(n);
        }
        let q = if self.keys.is_some() {
            format!(
                "SELECT CAST(COALESCE(SUM(n), 0) AS DOUBLE) FROM {}",
                quote_ident(&self.table)
            )
        } else {
            format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {}", quote_ident(&self.table))
        };
        let n = query_scalar_usize(conn, &q)?;
        self.n_obs = Some(n);
        Ok(n)
    }

    pub fn temp_kind(&self) -> TempKind {
        if self.is_view {
            TempKind::View
        } else {
            TempKind::Table
        }
    }
}

pub struct Gram {
    pub n: usize,
    pub means: Vec<f64>,
    pub cross: Vec<f64>,
}

pub struct Meat {
    pub matrix: Vec<f64>,
    pub n_groups: usize,
}

pub fn as_numbers(col: &Column) -> Result<&[f64]> {
    match col {
        Column::Number(v) => Ok(v),
        Column::Text(_) => Err(Error::Message("expected DOUBLE column, got VARCHAR".into())),
    }
}

pub fn as_texts(col: &Column) -> Result<&[Option<String>]> {
    match col {
        Column::Text(v) => Ok(v),
        Column::Number(_) => Err(Error::Message("expected VARCHAR column, got DOUBLE".into())),
    }
}

pub fn query_scalar_f64(conn: &mut dyn Connection, sql: &str) -> Result<f64> {
    let cols = conn.query(sql)?;
    let nums = cols
        .first()
        .ok_or_else(|| Error::Message("expected 1 column from scalar query".into()))?;
    let v = as_numbers(nums)?
        .first()
        .copied()
        .ok_or_else(|| Error::Message("expected 1 row from scalar query".into()))?;
    Ok(v)
}

pub fn query_scalar_usize(conn: &mut dyn Connection, sql: &str) -> Result<usize> {
    let v = query_scalar_f64(conn, sql)?;
    if !v.is_finite() || v < 0.0 {
        return Ok(0);
    }
    Ok(v.round() as usize)
}

pub fn describe_query(conn: &mut dyn Connection, sql: &str) -> Result<Vec<(String, String)>> {
    let q = format!("SELECT column_name, column_type FROM (DESCRIBE {sql})");
    let cols = conn.query(&q)?;
    if cols.len() < 2 {
        return Err(Error::Message("DESCRIBE returned fewer than 2 columns".into()));
    }
    let names = as_texts(&cols[0])?;
    let types = as_texts(&cols[1])?;
    let mut out = Vec::with_capacity(names.len());
    for (n, t) in names.iter().zip(types.iter()) {
        out.push((n.clone().unwrap_or_default(), t.clone().unwrap_or_default()));
    }
    Ok(out)
}

fn is_numeric_type(dtype: &str) -> bool {
    let upper = dtype.trim().to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "BOOLEAN"
            | "TINYINT"
            | "SMALLINT"
            | "INTEGER"
            | "BIGINT"
            | "HUGEINT"
            | "UTINYINT"
            | "USMALLINT"
            | "UINTEGER"
            | "UBIGINT"
            | "UHUGEINT"
            | "FLOAT"
            | "DOUBLE"
    ) || upper.starts_with("DECIMAL(")
}

fn is_float_type(dtype: &str) -> bool {
    let upper = dtype.trim().to_ascii_uppercase();
    upper == "FLOAT" || upper == "DOUBLE"
}

pub fn dedupe_terms(terms: Vec<Term>) -> Result<(Vec<String>, HashMap<String, Expr>)> {
    let mut order = Vec::new();
    let mut map: HashMap<String, Expr> = HashMap::new();
    for t in terms {
        if t.name == INTERCEPT_MARKER {
            return Err(Error::Message(format!(
                "term name '{}' is reserved",
                t.name
            )));
        }
        if let Some(prev) = map.get(&t.name) {
            if prev != &t.expr {
                return Err(Error::Message(format!(
                    "term name '{}' is used for two different expressions",
                    t.name
                )));
            }
            continue;
        }
        order.push(t.name.clone());
        map.insert(t.name, t.expr);
    }
    Ok((order, map))
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_frame(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    relation: &str,
    terms: Vec<Term>,
    spec: &ModelSpec,
    effects: &[String],
    keys: &[String],
    warnings: &mut Vec<String>,
) -> Result<SqlFrame> {
    let (term_order, by_name) = dedupe_terms(terms)?;
    let mut group_keys_vec: Vec<String> = Vec::new();
    let mut group_keys: HashSet<String> = HashSet::new();
    for k in effects.iter().chain(keys.iter()) {
        if group_keys.insert(k.clone()) {
            if !by_name.contains_key(k) {
                return Err(Error::Message(format!("no column '{k}' in terms")));
            }
            group_keys_vec.push(k.clone());
        }
    }

    let mut source = source_relation_sql(relation);
    let source_types_vec = describe_query(conn, &format!("SELECT * FROM {source}"))?;
    let source_types: HashMap<String, String> = source_types_vec.into_iter().collect();
    let floats: HashSet<String> = source_types
        .iter()
        .filter(|(_, dt)| is_float_type(dt))
        .map(|(c, _)| c.clone())
        .collect();

    let mut term_cols: Vec<String> = Vec::new();
    let mut term_cols_set: HashSet<String> = HashSet::new();
    for name in &term_order {
        let mut cols = Vec::new();
        by_name[name].collect_columns(&mut cols);
        for c in cols {
            if term_cols_set.insert(c.to_string()) {
                term_cols.push(c.to_string());
            }
        }
    }

    let mut where_cols: HashSet<String> = HashSet::new();
    if let Some(ref w) = spec.sample.where_expr {
        let mut cols = Vec::new();
        w.collect_columns(&mut cols);
        for c in cols {
            where_cols.insert(c.to_string());
        }
    }

    let has_sql = spec
        .sample
        .where_expr
        .as_ref()
        .is_some_and(Expr::has_sql)
        || by_name.values().any(Expr::has_sql);

    let mut nullif_floats: Vec<String> = if has_sql {
        floats.iter().cloned().collect()
    } else {
        floats
            .iter()
            .filter(|c| where_cols.contains(*c) && !term_cols_set.contains(*c))
            .cloned()
            .collect()
    };
    nullif_floats.sort();
    if !nullif_floats.is_empty() {
        let clean = nullif_floats
            .iter()
            .map(|c| format!("NULLIF({}, {NAN_SQL}) AS {}", quote_ident(c), quote_ident(c)))
            .collect::<Vec<_>>()
            .join(", ");
        source = format!("(SELECT * REPLACE ({clean}) FROM {source})");
    }

    let mut where_parts: Vec<String> = term_cols
        .iter()
        .map(|c| {
            if floats.contains(c) {
                format!("isfinite({})", quote_ident(c))
            } else {
                format!("{} IS NOT NULL", quote_ident(c))
            }
        })
        .collect();
    if let Some(ref w) = spec.sample.where_expr {
        where_parts.push(w.to_sql());
    }
    let base_where = if where_parts.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", where_parts.join(" AND "))
    };

    let position: HashMap<String, usize> = term_order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    let all_plain = !term_order.is_empty()
        && term_order.iter().all(|name| {
            matches!(&by_name[name], Expr::Col(c) if source_types.contains_key(c))
        });

    let mut k_col = HashMap::new();
    let mut v_col = HashMap::new();
    let mut numeric = HashSet::new();
    let nonfinite: usize;
    let query: String;

    if all_plain {
        let mut proj_parts = Vec::with_capacity(term_order.len());
        for (i, name) in term_order.iter().enumerate() {
            let cname = match &by_name[name] {
                Expr::Col(c) => c,
                _ => unreachable!(),
            };
            let dtype = &source_types[cname];
            if is_numeric_type(dtype) {
                numeric.insert(name.clone());
            }
            let qcol = quote_ident(cname);
            if numeric.contains(name) && !group_keys.contains(name) {
                let vn = format!("v{i}");
                v_col.insert(name.clone(), vn.clone());
                if dtype.trim().eq_ignore_ascii_case("DOUBLE") {
                    proj_parts.push(format!("{qcol} AS {vn}"));
                } else {
                    proj_parts.push(format!("CAST({qcol} AS DOUBLE) AS {vn}"));
                }
            } else {
                let kn = format!("k{i}");
                k_col.insert(name.clone(), kn.clone());
                proj_parts.push(format!("{qcol} AS {kn}"));
            }
        }
        nonfinite = 0;
        query = format!("SELECT {} FROM {source}{base_where}", proj_parts.join(", "));
    } else {
        let selected = term_order
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{} AS c{i}", by_name[name].to_sql()))
            .collect::<Vec<_>>()
            .join(", ");
        let evaluated = if selected.is_empty() {
            format!("SELECT 1 AS _empty FROM {source}{base_where}")
        } else {
            format!("SELECT {selected} FROM {source}{base_where}")
        };
        let eval_types = if selected.is_empty() {
            Vec::new()
        } else {
            describe_query(conn, &evaluated)?
        };
        for (i, name) in term_order.iter().enumerate() {
            if i < eval_types.len() && is_numeric_type(&eval_types[i].1) {
                numeric.insert(name.clone());
            }
        }

        let mut proj_parts = Vec::with_capacity(term_order.len());
        let mut keep_parts = Vec::with_capacity(term_order.len());
        for (i, name) in term_order.iter().enumerate() {
            if numeric.contains(name) && !group_keys.contains(name) {
                let vn = format!("v{i}");
                v_col.insert(name.clone(), vn.clone());
                proj_parts.push(format!("CAST(c{i} AS DOUBLE) AS {vn}"));
            } else {
                let kn = format!("k{i}");
                k_col.insert(name.clone(), kn.clone());
                proj_parts.push(format!("c{i} AS {kn}"));
            }
            if numeric.contains(name) {
                keep_parts.push(format!("(c{i} IS NOT NULL AND isfinite(CAST(c{i} AS DOUBLE)))"));
            } else {
                keep_parts.push(format!("c{i} IS NOT NULL"));
            }
        }

        let expr_terms: Vec<&String> = term_order
            .iter()
            .filter(|name| {
                (numeric.contains(*name) || matches!(by_name[*name], Expr::Cell(_)))
                    && by_name[*name].has_expr()
            })
            .collect();

        if expr_terms.is_empty() {
            nonfinite = 0;
        } else {
            let nf_cond = expr_terms
                .iter()
                .map(|name| {
                    let pos = position[*name];
                    if numeric.contains(*name) {
                        format!("(c{pos} IS NOT NULL AND isfinite(CAST(c{pos} AS DOUBLE)))")
                    } else {
                        format!("c{pos} IS NOT NULL")
                    }
                })
                .collect::<Vec<_>>()
                .join(" AND ");
            let q_nf = format!(
                "SELECT CAST(COUNT(*) AS DOUBLE) FROM ({evaluated}) _e WHERE NOT ({nf_cond})"
            );
            nonfinite = query_scalar_usize(conn, &q_nf)?;
        }

        let proj = if proj_parts.is_empty() {
            "1 AS _empty".to_string()
        } else {
            proj_parts.join(", ")
        };
        let keep_sql = if keep_parts.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", keep_parts.join(" AND "))
        };
        query = format!("SELECT {proj} FROM ({evaluated}) _e{keep_sql}");
    }

    // Validate outcome and exogenous terms are numeric.
    for t in spec.outcomes.iter().chain(spec.exogenous.iter()) {
        if !numeric.contains(&t.name) {
            return Err(Error::Message(format!(
                "column '{}' must be numeric",
                t.name
            )));
        }
    }

    if nonfinite > 0 {
        warnings.push(format!(
            "Dropped {nonfinite} row(s) with non-finite transformed values (e.g. log of zero or of a negative number)."
        ));
    }

    let obj_name = cleanup.name("prep");
    let has_singletons = !effects.is_empty() && spec.sample.singletons != "keep";
    let mut singletons_dropped = 0usize;

    if !has_singletons {
        cleanup.track(TempKind::View, obj_name.clone());
        conn.execute(&format!(
            "CREATE TEMP VIEW {} AS {query}",
            quote_ident(&obj_name)
        ))?;
        return Ok(SqlFrame {
            table: obj_name,
            is_view: true,
            cols: term_order,
            position,
            k_col,
            v_col,
            numeric,
            group_keys,
            keys: None,
            off: HashMap::new(),
            n_obs: None,
            dropped_nonfinite: nonfinite,
            dropped_singletons: 0,
        });
    }

    cleanup.track(TempKind::Table, obj_name.clone());
    let qobj = quote_ident(&obj_name);
    conn.execute(&format!("CREATE TEMP TABLE {qobj} AS {query}"))?;

    let cond = effects
        .iter()
        .map(|e| {
            let kc = &k_col[e];
            format!("{kc} IN (SELECT {kc} FROM {qobj} GROUP BY {kc} HAVING COUNT(*) < 2)")
        })
        .collect::<Vec<_>>()
        .join(" OR ");

    let mut current_n = query_scalar_usize(
        conn,
        &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {qobj}"),
    )?;
    while current_n > 0 {
        conn.execute(&format!("DELETE FROM {qobj} WHERE {cond}"))?;
        let next_n = query_scalar_usize(
            conn,
            &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {qobj}"),
        )?;
        let removed = current_n.saturating_sub(next_n);
        singletons_dropped += removed;
        current_n = next_n;
        if spec.sample.singletons == "one_pass" || removed == 0 {
            break;
        }
    }

    Ok(SqlFrame {
        table: obj_name,
        is_view: false,
        cols: term_order,
        position,
        k_col,
        v_col,
        numeric,
        group_keys,
        keys: None,
        off: HashMap::new(),
        n_obs: Some(current_n),
        dropped_nonfinite: nonfinite,
        dropped_singletons: singletons_dropped,
    })
}

pub fn sample_distinct_ratio(
    conn: &mut dyn Connection,
    sample_source: &str,
    keys: &[String],
    where_clause: &str,
    seed: i64,
    n_rows: Option<usize>,
) -> Result<f64> {
    if keys.is_empty() {
        return Ok(0.0);
    }
    if let Some(0) = n_rows {
        return Ok(0.0);
    }

    let aliases: Vec<String> = (0..keys.len()).map(|i| format!("__k{i}")).collect();
    let projection = keys
        .iter()
        .zip(aliases.iter())
        .map(|(k, a)| format!("{k} AS {a}"))
        .collect::<Vec<_>>()
        .join(", ");
    let distinct = aliases.join(", ");

    let run_sample = |conn: &mut dyn Connection,
                      proj_sql: &str,
                      from_sql: &str,
                      sample_clause: &str|
     -> Result<(f64, f64)> {
        let query = format!(
            "SELECT CAST(COUNT(*) AS DOUBLE) AS distinct_n, \
             CAST(COALESCE(SUM(c), 0) AS DOUBLE) AS sample_n \
             FROM (SELECT COUNT(*) AS c FROM (SELECT {proj_sql} FROM {from_sql} {sample_clause}) _s GROUP BY {distinct}) _g"
        );
        let cols = conn.query(&query)?;
        let d = as_numbers(&cols[0])?[0];
        let s = as_numbers(&cols[1])?[0];
        Ok((d, s))
    };

    let from_sql = if where_clause.is_empty() {
        sample_source.to_string()
    } else {
        format!("{sample_source} {where_clause}")
    };

    let res = match n_rows {
        Some(n) if n > 200_000 => {
            let pct = (100.0 * 60_000.0 / (n as f64)).clamp(0.001, 100.0);
            let sample_clause = format!(
                "USING SAMPLE system({pct:.6} PERCENT) REPEATABLE ({seed}) LIMIT 50000"
            );
            let first = run_sample(conn, &projection, &from_sql, &sample_clause);
            match first {
                Ok((d, s)) if s >= 1000.0 => Ok((d, s)),
                Ok(_) => {
                    let (proj_f, from_f) = if where_clause.is_empty() {
                        (projection.clone(), sample_source.to_string())
                    } else {
                        (
                            aliases.join(", "),
                            format!("(SELECT {projection} FROM {from_sql}) _f"),
                        )
                    };
                    let clause2 = format!("USING SAMPLE reservoir(20000 ROWS) REPEATABLE ({seed})");
                    run_sample(conn, &proj_f, &from_f, &clause2)
                }
                Err(e) => Err(e),
            }
        }
        _ => {
            let clause = format!("USING SAMPLE reservoir(100000 ROWS) REPEATABLE ({seed})");
            run_sample(conn, &projection, &from_sql, &clause)
        }
    };

    match res {
        Ok((distinct_n, sample_n)) => {
            if sample_n > 0.0 {
                Ok(distinct_n / sample_n)
            } else {
                Ok(0.0)
            }
        }
        Err(err) => {
            conn.check_interrupt()?;
            if matches!(err, Error::Host(_)) {
                return Err(err);
            }
            Ok(1.0)
        }
    }
}

pub fn sample_filter_for_source(
    spec: &ModelSpec,
    source_types: &HashMap<String, String>,
) -> String {
    let floats: HashSet<&str> = source_types
        .iter()
        .filter(|(_, dt)| is_float_type(dt))
        .map(|(c, _)| c.as_str())
        .collect();

    let mut seen_cols: HashSet<String> = HashSet::new();
    let mut cols: Vec<String> = Vec::new();
    for t in spec
        .outcomes
        .iter()
        .chain(spec.exogenous.iter())
        .chain(spec.clusters.iter())
    {
        let mut cvec = Vec::new();
        t.expr.collect_columns(&mut cvec);
        for c in cvec {
            if seen_cols.insert(c.to_string()) {
                cols.push(c.to_string());
            }
        }
    }

    let mut parts: Vec<String> = cols
        .iter()
        .map(|c| {
            if floats.contains(c.as_str()) {
                format!("isfinite({})", quote_ident(c))
            } else {
                format!("{} IS NOT NULL", quote_ident(c))
            }
        })
        .collect();

    for t in spec.outcomes.iter().chain(spec.exogenous.iter()) {
        if !matches!(t.expr, Expr::Col(_)) {
            parts.push(format!("isfinite(CAST({} AS DOUBLE))", t.expr.to_sql()));
        }
    }
    if let Some(ref w) = spec.sample.where_expr {
        parts.push(w.to_sql());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", parts.join(" AND "))
    }
}

pub fn compress_frame(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    frame: SqlFrame,
    keys: &[String],
    cols: &[String],
    by: &[String],
) -> Result<SqlFrame> {
    let qsrc = quote_ident(&frame.table);

    let mut uniq_keys = Vec::new();
    let mut seen = HashSet::new();
    for k in keys {
        if seen.insert(k.clone()) {
            uniq_keys.push(k.clone());
        }
    }

    let mut uniq_by = Vec::new();
    let mut seen_by = HashSet::new();
    for b in by {
        if seen_by.insert(b.clone()) {
            uniq_by.push(b.clone());
        }
    }

    let mut uniq_cols = Vec::new();
    let mut seen_cols = HashSet::new();
    for c in cols {
        if !seen.contains(c) && seen_cols.insert(c.clone()) {
            uniq_cols.push(c.clone());
        }
    }
    uniq_cols.sort_by_key(|c| frame.position.get(c).copied().unwrap_or(usize::MAX));

    let mut off: HashMap<String, f64> = HashMap::new();
    if !uniq_cols.is_empty() {
        let avgs = (0..uniq_cols.len())
            .map(|i| format!("CAST(AVG(_s{i}) AS DOUBLE)"))
            .collect::<Vec<_>>()
            .join(", ");
        let inner = uniq_cols
            .iter()
            .enumerate()
            .map(|(i, c)| Ok(format!("{} AS _s{i}", frame.v(c)?)))
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let q = format!("SELECT {avgs} FROM (SELECT {inner} FROM {qsrc} LIMIT 2048)");
        let res = conn.query(&q)?;
        for (i, c) in uniq_cols.iter().enumerate() {
            let m = as_numbers(&res[i])?[0];
            off.insert(c.clone(), if m.is_finite() { m } else { 0.0 });
        }
    }

    let mut new_k_col = HashMap::new();
    let mut new_v_col = HashMap::new();
    let mut group_exprs = Vec::new();
    let mut select = Vec::new();

    for b in &uniq_by {
        let pos = frame.position[b];
        let kn = format!("k{pos}");
        let kc = frame.k(b)?;
        new_k_col.insert(b.clone(), kn.clone());
        group_exprs.push(kc.to_string());
        select.push(format!("{kc} AS {kn}"));
    }

    for k in &uniq_keys {
        let pos = frame.position[k];
        let vn = format!("v{pos}");
        let kv = frame.v(k)?;
        new_v_col.insert(k.clone(), vn.clone());
        group_exprs.push(kv.clone());
        select.push(format!("{kv} AS {vn}"));
    }

    select.push("CAST(COUNT(*) AS DOUBLE) AS n".to_string());

    for c in &uniq_cols {
        let pos = frame.position[c];
        let vn = format!("v{pos}");
        new_v_col.insert(c.clone(), vn.clone());
        let z = format!("({} - {})", frame.v(c)?, literal_f64(off[c]));
        select.push(format!("AVG({z}) AS {vn}"));
    }

    for (a, ca) in uniq_cols.iter().enumerate() {
        let za = format!("({} - {})", frame.v(ca)?, literal_f64(off[ca]));
        let i = frame.position[ca];
        for cb in &uniq_cols[a..] {
            let j = frame.position[cb];
            let zb = format!("({} - {})", frame.v(cb)?, literal_f64(off[cb]));
            let cov = if i == j {
                format!("VAR_POP({za})")
            } else {
                format!("COVAR_POP({za}, {zb})")
            };
            select.push(format!("CAST(COUNT(*) * {cov} AS DOUBLE) AS w{i}_{j}"));
        }
    }

    let group_sql = if group_exprs.is_empty() {
        String::new()
    } else {
        format!("GROUP BY {}", group_exprs.join(", "))
    };
    let table_name = cleanup.name("comp");
    cleanup.track(TempKind::Table, table_name.clone());
    conn.execute(&format!(
        "CREATE TEMP TABLE {} AS SELECT {} FROM {qsrc} {group_sql} HAVING COUNT(*) > 0",
        quote_ident(&table_name),
        select.join(", ")
    ))?;

    let n_obs = match frame.n_obs {
        Some(n) => n,
        None => query_scalar_usize(
            conn,
            &format!(
                "SELECT CAST(COALESCE(SUM(n), 0) AS DOUBLE) FROM {}",
                quote_ident(&table_name)
            ),
        )?,
    };

    let old_kind = frame.temp_kind();
    let old_table = frame.table;
    cleanup.drop_now(conn, old_kind, &old_table);

    let mut out_cols = Vec::new();
    let mut out_seen = HashSet::new();
    for c in uniq_keys.iter().chain(uniq_by.iter()).chain(uniq_cols.iter()) {
        if out_seen.insert(c.clone()) {
            out_cols.push(c.clone());
        }
    }

    let mut total_off = HashMap::new();
    for c in &uniq_cols {
        total_off.insert(c.clone(), off[c] + frame.off.get(c).copied().unwrap_or(0.0));
    }

    let mut new_numeric = HashSet::new();
    for c in uniq_keys.iter().chain(uniq_cols.iter()) {
        if frame.numeric.contains(c) {
            new_numeric.insert(c.clone());
        }
    }

    Ok(SqlFrame {
        table: table_name,
        is_view: false,
        cols: out_cols,
        position: frame.position,
        k_col: new_k_col,
        v_col: new_v_col,
        numeric: new_numeric,
        group_keys: seen_by,
        keys: Some(uniq_keys),
        off: total_off,
        n_obs: Some(n_obs),
        dropped_nonfinite: frame.dropped_nonfinite,
        dropped_singletons: frame.dropped_singletons,
    })
}

pub fn gram(conn: &mut dyn Connection, frame: &mut SqlFrame, cols: &[String]) -> Result<Gram> {
    let k = cols.len();
    if k == 0 {
        let n = frame.query_n_obs(conn)?;
        return Ok(Gram {
            n,
            means: Vec::new(),
            cross: Vec::new(),
        });
    }

    let w = frame.weight().to_string();
    let v: Vec<String> = cols
        .iter()
        .map(|c| frame.v(c))
        .collect::<Result<Vec<_>>>()?;
    let n_expr = if frame.keys.is_none() {
        "CAST(COUNT(*) AS DOUBLE)"
    } else {
        "CAST(COALESCE(SUM(n), 0) AS DOUBLE)"
    };
    let mut pairs = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in i..k {
            pairs.push((i, j));
        }
    }
    let within_cols: Vec<usize> = (0..k)
        .filter(|&i| frame.within(&cols[i], &cols[i]).is_some())
        .collect();

    let mut select = Vec::new();
    select.push(n_expr.to_string());
    for x in &v {
        select.push(format!("CAST(SUM({w} * {x}) AS DOUBLE)"));
    }
    for x in &v {
        select.push(format!("CAST(MIN({x}) AS DOUBLE)"));
    }
    for x in &v {
        select.push(format!("CAST(MAX({x}) AS DOUBLE)"));
    }
    for &(i, j) in &pairs {
        let within = frame.within(&cols[i], &cols[j]);
        let extra = match within {
            Some(ref wt) => format!(" + {wt}"),
            None => String::new(),
        };
        select.push(format!("CAST(SUM({w} * {} * {}{extra}) AS DOUBLE)", v[i], v[j]));
    }
    for &i in &within_cols {
        if let Some(wt) = frame.within(&cols[i], &cols[i]) {
            select.push(format!("CAST(SUM({wt}) AS DOUBLE)"));
        }
    }

    let q = format!(
        "SELECT {} FROM {}",
        select.join(", "),
        quote_ident(&frame.table)
    );
    let row = conn.query(&q)?;
    let n_f = as_numbers(&row[0])?[0];
    let n = if n_f.is_finite() && n_f > 0.0 {
        n_f.round() as usize
    } else {
        0
    };
    frame.n_obs = Some(n);
    if n == 0 {
        return Ok(Gram {
            n: 0,
            means: vec![f64::NAN; k],
            cross: vec![0.0; k * k],
        });
    }
    let n_dbl = n as f64;

    let mut sums = Vec::with_capacity(k);
    let mut mins = Vec::with_capacity(k);
    let mut maxs = Vec::with_capacity(k);
    for i in 0..k {
        sums.push(as_numbers(&row[1 + i])?[0]);
        mins.push(as_numbers(&row[1 + k + i])?[0]);
        maxs.push(as_numbers(&row[1 + 2 * k + i])?[0]);
    }

    let mut raw_cross = vec![0.0f64; k * k];
    let pair_base = 1 + 3 * k;
    for (idx, &(i, j)) in pairs.iter().enumerate() {
        let val = as_numbers(&row[pair_base + idx])?[0];
        raw_cross[i * k + j] = val;
        raw_cross[j * k + i] = val;
    }

    let mut within_diags = HashMap::new();
    let w_base = pair_base + pairs.len();
    for (idx, &col_i) in within_cols.iter().enumerate() {
        within_diags.insert(col_i, as_numbers(&row[w_base + idx])?[0]);
    }

    let mean: Vec<f64> = sums.iter().map(|&s| s / n_dbl).collect();
    let is_const: Vec<bool> = (0..k)
        .map(|i| {
            mins[i] == maxs[i] && within_diags.get(&i).copied().unwrap_or(0.0) == 0.0
        })
        .collect();

    let need_centered = (0..k).any(|i| {
        let diag_raw = raw_cross[i * k + i];
        !is_const[i] && diag_raw > 0.0 && n_dbl * (mean[i] * mean[i]) > 0.99 * diag_raw
    });

    let mut means = Vec::with_capacity(k);
    let mut cross = vec![0.0f64; k * k];

    if !need_centered {
        for i in 0..k {
            means.push(mean[i] + frame.off.get(&cols[i]).copied().unwrap_or(0.0));
            for j in i..k {
                let c = raw_cross[i * k + j] - n_dbl * mean[i] * mean[j];
                cross[i * k + j] = c;
                cross[j * k + i] = c;
            }
        }
    } else {
        let d: Vec<String> = v
            .iter()
            .zip(mean.iter())
            .map(|(x, &m)| format!("({x} - {})", literal_f64(m)))
            .collect();
        let mut sel2 = Vec::with_capacity(k + pairs.len());
        for dx in &d {
            sel2.push(format!("CAST(SUM({w} * {dx}) AS DOUBLE)"));
        }
        for &(i, j) in &pairs {
            let within = frame.within(&cols[i], &cols[j]);
            let extra = match within {
                Some(ref wt) => format!(" + {wt}"),
                None => String::new(),
            };
            sel2.push(format!(
                "CAST(SUM({w} * {} * {}{extra}) AS DOUBLE)",
                d[i], d[j]
            ));
        }
        let q2 = format!(
            "SELECT {} FROM {}",
            sel2.join(", "),
            quote_ident(&frame.table)
        );
        let row2 = conn.query(&q2)?;
        let rest: Vec<f64> = (0..k)
            .map(|i| Ok(as_numbers(&row2[i])?[0]))
            .collect::<Result<Vec<f64>>>()?;
        for i in 0..k {
            means.push(mean[i] + rest[i] / n_dbl + frame.off.get(&cols[i]).copied().unwrap_or(0.0));
        }
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let val = as_numbers(&row2[k + idx])?[0];
            let c = val - rest[i] * rest[j] / n_dbl;
            cross[i * k + j] = c;
            cross[j * k + i] = c;
        }
    }

    for i in 0..k {
        if is_const[i] {
            for j in 0..k {
                cross[i * k + j] = 0.0;
                cross[j * k + i] = 0.0;
            }
        }
    }

    Ok(Gram { n, means, cross })
}

pub fn count_groups(conn: &mut dyn Connection, frame: &mut SqlFrame, keys: &[String]) -> Result<usize> {
    if keys.is_empty() {
        return Ok(if frame.query_n_obs(conn)? > 0 { 1 } else { 0 });
    }
    let cols = keys
        .iter()
        .map(|k| frame.k(k).map(str::to_string))
        .collect::<Result<Vec<_>>>()?
        .join(", ");
    let q = format!(
        "SELECT CAST(COUNT(*) AS DOUBLE) FROM (SELECT 1 FROM {} GROUP BY {cols}) _g",
        quote_ident(&frame.table)
    );
    query_scalar_usize(conn, &q)
}

pub fn meat(
    conn: &mut dyn Connection,
    frame: &mut SqlFrame,
    score_cols: &[String],
    resid: &[(String, f64)],
    centers: &HashMap<String, f64>,
    by: Option<&str>,
) -> Result<Meat> {
    let k = score_cols.len();
    let s: Vec<String> = score_cols
        .iter()
        .map(|c| frame.centred(c, centers.get(c).copied().unwrap_or(0.0)))
        .collect::<Result<Vec<_>>>()?;

    let e_parts: Vec<String> = resid
        .iter()
        .map(|(c, b)| {
            let centred = frame.centred(c, centers.get(c).copied().unwrap_or(0.0))?;
            Ok(format!("{} * {centred}", literal_f64(*b)))
        })
        .collect::<Result<Vec<_>>>()?;
    let e_expr = if e_parts.is_empty() {
        "0".to_string()
    } else {
        format!("({})", e_parts.join(" + "))
    };
    let w = frame.weight();
    let qtable = quote_ident(&frame.table);

    let mut pairs = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in i..k {
            pairs.push((i, j));
        }
    }

    if let Some(cluster_name) = by {
        let k_col = frame.k(cluster_name)?;
        let s_names: Vec<String> = (0..k).map(|i| format!("_s1_{i}")).collect();
        let a_names: Vec<String> = (0..k).map(|i| format!("a{i}")).collect();

        let mut sub_proj = vec![format!("{k_col} AS _k0")];
        for (sc, sn) in s.iter().zip(s_names.iter()) {
            sub_proj.push(format!("{sc} AS {sn}"));
        }
        let we1 = if w == "1" {
            e_expr.clone()
        } else {
            format!("{w} * {e_expr}")
        };
        sub_proj.push(format!("{we1} AS _we1"));

        let inner = s_names
            .iter()
            .zip(a_names.iter())
            .map(|(sn, an)| format!("SUM({sn} * _we1) AS {an}"))
            .collect::<Vec<_>>()
            .join(", ");

        let outer = pairs
            .iter()
            .map(|&(i, j)| format!("CAST(SUM({} * {}) AS DOUBLE)", a_names[i], a_names[j]))
            .collect::<Vec<_>>()
            .join(", ");

        let query = format!(
            "SELECT CAST(COUNT(*) AS DOUBLE), {outer} FROM (SELECT {inner} FROM (SELECT {} FROM {qtable}) GROUP BY _k0)",
            sub_proj.join(", ")
        );
        let row = conn.query(&query)?;
        let n_groups = as_numbers(&row[0])?[0].round() as usize;
        let mut mat = vec![0.0f64; k * k];
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let val = as_numbers(&row[1 + idx])?[0];
            let v = if val.is_finite() { val } else { 0.0 };
            mat[i * k + j] = v;
            mat[j * k + i] = v;
        }
        return Ok(Meat {
            matrix: mat,
            n_groups,
        });
    }

    // Ungrouped meat
    let a_names: Vec<String> = (0..k).map(|i| format!("a{i}")).collect();
    let mut within_terms: Vec<String> = Vec::new();
    for (c, x) in resid {
        if c == INTERCEPT_MARKER {
            continue;
        }
        for (d, y) in resid {
            if d == INTERCEPT_MARKER {
                continue;
            }
            if let Some(wt) = frame.within(c, d) {
                within_terms.push(format!("{} * {wt}", literal_f64(x * y)));
            }
        }
    }

    let base_direct = if w == "1" {
        format!("{e_expr} * {e_expr}")
    } else {
        format!("{w} * {e_expr} * {e_expr}")
    };
    let q_direct = if within_terms.is_empty() {
        base_direct
    } else {
        let mut all_t = vec![base_direct];
        all_t.extend(within_terms);
        format!("({})", all_t.join(" + "))
    };

    let mut inner: Vec<String> = s
        .iter()
        .zip(a_names.iter())
        .map(|(sc, an)| format!("{sc} AS {an}"))
        .collect();
    inner.push(format!("{q_direct} AS q"));

    let outer = pairs
        .iter()
        .map(|&(i, j)| format!("CAST(SUM({} * {} * q) AS DOUBLE)", a_names[i], a_names[j]))
        .collect::<Vec<_>>()
        .join(", ");

    let n_obs = frame.query_n_obs(conn)?;
    let query = format!(
        "SELECT {outer} FROM (SELECT {} FROM {qtable})",
        inner.join(", ")
    );
    let row = conn.query(&query)?;
    let mut mat = vec![0.0f64; k * k];
    for (idx, &(i, j)) in pairs.iter().enumerate() {
        let val = as_numbers(&row[idx])?[0];
        let v = if val.is_finite() { val } else { 0.0 };
        mat[i * k + j] = v;
        mat[j * k + i] = v;
    }

    Ok(Meat {
        matrix: mat,
        n_groups: n_obs,
    })
}
