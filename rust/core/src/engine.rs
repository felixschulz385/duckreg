use std::collections::{HashMap, HashSet};
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::host::{Column, Connection, Error, Result};
use crate::spatial;
use crate::spec::{
    literal_f64, quote_ident, source_relation_sql, Expr, ModelSpec, Term, Weights, INTERCEPT_MARKER,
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

    /// Leave an object to the caller.
    pub fn release(&mut self, name: &str) {
        self.objects.retain(|(_, n)| n != name);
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

/// Holds the weight of each row as the user gave it.
pub const WEIGHT_COLUMN: &str = "wt";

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
    /// Column with the observations in each row; `None` if every row is one.
    pub count: Option<&'static str>,
    /// Analytic weight of the observations in a row, scaled to a mean of 1, so that the weights sum
    /// to the number of observations and nothing depends on their unit.
    pub analytic: Option<String>,
    /// Sum of the logs of the scaled analytic weights.
    pub log_weights: f64,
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

    /// Weight of a row in sums and cross-products; `1` if all rows are equal.
    pub fn weight(&self) -> String {
        match (self.count, &self.analytic) {
            (None, None) => "1".into(),
            (Some(n), None) => n.into(),
            (None, Some(w)) => w.clone(),
            (Some(n), Some(w)) => format!("({n} * {w})"),
        }
    }

    fn count_sql(&self) -> String {
        match self.count {
            Some(n) => format!("CAST(COALESCE(SUM({n}), 0) AS DOUBLE)"),
            None => "CAST(COUNT(*) AS DOUBLE)".into(),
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
        let n = query_scalar_usize(conn, &format!("SELECT {} FROM {}", self.count_sql(), quote_ident(&self.table)))?;
        self.n_obs = Some(n);
        Ok(n)
    }

    /// Rows of the frame; fewer than `query_n_obs` once it is compressed or with frequency weights.
    pub fn query_n_rows(&mut self, conn: &mut dyn Connection) -> Result<usize> {
        if self.count.is_none() {
            return self.query_n_obs(conn);
        }
        query_scalar_usize(
            conn,
            &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {}", quote_ident(&self.table)),
        )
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

/// Score j = (col_j - center_j) * e, with e the sum over `resid` of coef * (col - center).
/// Centres default to 0. With `leverage = (B, power)`, e is multiplied by (1 - h)^(-power),
/// h = s' B s, and 1 - h is floored at 1e-10: power 0.5 is HC2, 1 is HC3.
pub struct Scores<'a> {
    pub cols: &'a [String],
    pub resid: &'a [(String, f64)],
    pub centers: &'a HashMap<String, f64>,
    pub leverage: Option<(&'a [f64], f64)>,
    /// Without groups: whether the products are those of a robust variance, with squared analytic
    /// weights, or those of a sum of squares.
    pub robust: bool,
}

/// Which scores belong together: those with equal `cols`, and with `near` also those whose times
/// differ by at most `lag`, with the weight `1 - d / (lag + 1)`. With `dist`, they may lie at most `km`
/// apart. Without all three, each observation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Group {
    pub cols: Vec<String>,
    pub near: Option<Near>,
    pub dist: Option<Dist>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dist {
    pub lat: String,
    pub lon: String,
    pub km: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Near {
    pub time: String,
    pub lag: u32,
}

/// What estimation needs from a prepared (absorbed, compressed) frame, whatever holds the rows.
/// The specification is `omnireg/core/engines/contract.py`.
pub trait Engine {
    /// The weighted sum of each column.
    fn sums(&mut self, cols: &[String]) -> Result<Vec<f64>>;
    fn gram(&mut self, cols: &[String]) -> Result<Gram>;
    fn count_groups(&mut self, keys: &[String]) -> Result<usize>;
    /// One meat per grouping, in the order of `by`; an empty grouping sums over observations.
    /// Leverage is only defined for the empty grouping.
    fn meat(&mut self, scores: &Scores, by: &[Group]) -> Result<Vec<Meat>>;
    /// The distinct values of the time column, sorted.
    fn periods(&mut self, time: &str) -> Result<Vec<i64>>;
    /// For each grouping the sum over groups of (sum of left scores)(sum of right scores)', with
    /// one row per left score. No leverage and no empty grouping.
    fn cross_meat(&mut self, left: &Scores, right: &Scores, by: &[Vec<String>]) -> Result<Vec<Vec<f64>>>;
}

pub struct SqlEngine<'a> {
    pub conn: &'a mut dyn Connection,
    pub frame: SqlFrame,
}

impl Engine for SqlEngine<'_> {
    fn sums(&mut self, cols: &[String]) -> Result<Vec<f64>> {
        let weight = self.frame.weight();
        let sums = cols.iter().map(|c| Ok(format!("CAST(SUM({weight} * {}) AS DOUBLE)", self.frame.v(c)?)));
        let sums = sums.collect::<Result<Vec<_>>>()?.join(", ");
        let found = self.conn.query(&format!("SELECT {sums} FROM {}", quote_ident(&self.frame.table)))?;
        found.iter().map(|column| Ok(as_numbers(column)?[0])).collect()
    }

    fn gram(&mut self, cols: &[String]) -> Result<Gram> {
        gram(self.conn, &mut self.frame, cols)
    }

    fn count_groups(&mut self, keys: &[String]) -> Result<usize> {
        count_groups(self.conn, &mut self.frame, keys)
    }

    fn periods(&mut self, time: &str) -> Result<Vec<i64>> {
        let time = self.frame.k(time)?.to_string();
        let found = self.conn.query(&format!(
            "SELECT CAST(CAST({time} AS BIGINT) AS DOUBLE) AS t FROM {} GROUP BY t ORDER BY t",
            quote_ident(&self.frame.table)
        ))?;
        Ok(as_numbers(&found[0])?.iter().map(|&t| t as i64).collect())
    }

    fn meat(&mut self, scores: &Scores, by: &[Group]) -> Result<Vec<Meat>> {
        meat(self.conn, &mut self.frame, scores, by)
    }

    fn cross_meat(&mut self, left: &Scores, right: &Scores, by: &[Vec<String>]) -> Result<Vec<Vec<f64>>> {
        let (left, right) = (score_sql(&self.frame, left)?, score_sql(&self.frame, right)?);
        let groupings: Vec<&[String]> = by.iter().map(Vec::as_slice).collect();
        let found = grouped_meats(self.conn, &self.frame, &left, Some(&right), &groupings)?;
        Ok(found.into_iter().map(|m| m.matrix).collect())
    }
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

/// DuckDB reads columns `x` and `X` as `x` and `X_1`, and then takes `X` for `x`.
pub fn reject_case_twin(name: &str, types: &HashMap<String, String>) -> Result<()> {
    let renamed = |c: &String| {
        c.strip_prefix(name).and_then(|r| r.strip_prefix('_')).is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
    };
    match types.keys().find(|c| c.eq_ignore_ascii_case(name)) {
        Some(other) if !types.contains_key(name) && types.keys().any(renamed) => Err(Error::Message(format!(
            "the columns '{other}' and '{name}' differ only in upper and lower case; rename one of them"
        ))),
        _ => Ok(()),
    }
}

pub fn is_numeric_type(dtype: &str) -> bool {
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

pub fn is_float_type(dtype: &str) -> bool {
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

/// The source as SQL, the condition for the rows of the model, and the types of its columns.
pub struct FilteredSource {
    pub sql: String,
    /// Empty, or starts with ` WHERE `.
    pub filter: String,
    pub types: HashMap<String, String>,
}

/// Rows in the sample of `spec` without a missing value in the columns of `terms`.
pub fn filtered_source<'e>(
    conn: &mut dyn Connection,
    relation: &str,
    terms: impl Iterator<Item = &'e Expr>,
    spec: &ModelSpec,
) -> Result<FilteredSource> {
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
    let mut terms_have_sql = false;
    for expr in terms {
        terms_have_sql |= expr.has_sql();
        let mut cols = Vec::new();
        expr.collect_columns(&mut cols);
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
    for c in term_cols_set.iter().chain(&where_cols) {
        reject_case_twin(c, &source_types)?;
    }

    let has_sql = spec
        .sample
        .where_expr
        .as_ref()
        .is_some_and(Expr::has_sql)
        || terms_have_sql;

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
    Ok(FilteredSource { sql: source, filter: base_where, types: source_types })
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

    let exprs = term_order.iter().map(|name| &by_name[name]);
    let FilteredSource { sql: source, filter: base_where, types: source_types } =
        filtered_source(conn, relation, exprs, spec)?;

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
    let mut query: String;
    let weight = spec.weights.as_ref();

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
        if let Some(Expr::Col(c)) = weight.map(|w| &by_name[&w.term.name]) {
            proj_parts.push(format!("CAST({} AS DOUBLE) AS {WEIGHT_COLUMN}", quote_ident(c)));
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

        if let Some(w) = weight {
            proj_parts.push(format!("CAST(c{} AS DOUBLE) AS {WEIGHT_COLUMN}", position[&w.term.name]));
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

    for t in spec.numeric_terms() {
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

    if let Some(w) = weight {
        let found = conn.query(&format!(
            "SELECT CAST(COUNT(*) FILTER (WHERE wt = 0) AS DOUBLE), CAST(COUNT(*) FILTER (WHERE wt < 0) AS DOUBLE), \
             CAST(COUNT(*) FILTER (WHERE wt <> trunc(wt)) AS DOUBLE) FROM ({query}) _w"
        ))?;
        let [zero, negative, fractional] = [0, 1, 2].map(|i| as_numbers(&found[i]).map_or(0.0, |v| v[0]) as usize);
        check_weights(w, zero, negative, fractional, warnings)?;
        if zero > 0 {
            query = format!("SELECT * FROM ({query}) _w WHERE wt > 0");
        }
    }
    let count = weight.filter(|w| !w.analytic).map(|_| WEIGHT_COLUMN);

    let obj_name = cleanup.name("prep");
    let has_singletons = !effects.is_empty() && spec.sample.singletons != "keep";
    let mut singletons_dropped = 0usize;

    if !has_singletons {
        cleanup.track(TempKind::View, obj_name.clone());
        conn.execute(&format!(
            "CREATE TEMP VIEW {} AS {query}",
            quote_ident(&obj_name)
        ))?;
        let mut frame = SqlFrame {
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
            count,
            analytic: None,
            log_weights: 0.0,
            n_obs: None,
            dropped_nonfinite: nonfinite,
            dropped_singletons: 0,
        };
        scale_weights(conn, &mut frame, spec)?;
        return Ok(frame);
    }

    cleanup.track(TempKind::Table, obj_name.clone());
    let qobj = quote_ident(&obj_name);
    conn.execute(&format!("CREATE TEMP TABLE {qobj} AS {query}"))?;

    // rows with frequency weights are several observations
    let size = if count.is_some() { "SUM(wt)" } else { "COUNT(*)" };
    let cond = effects
        .iter()
        .map(|e| {
            let kc = &k_col[e];
            format!("{kc} IN (SELECT {kc} FROM {qobj} GROUP BY {kc} HAVING {size} < 2)")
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

    let mut frame = SqlFrame {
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
        count,
        analytic: None,
        log_weights: 0.0,
        n_obs: count.is_none().then_some(current_n),
        dropped_nonfinite: nonfinite,
        dropped_singletons: singletons_dropped,
    };
    scale_weights(conn, &mut frame, spec)?;
    Ok(frame)
}

/// Errors and the warning for the weights in the sample, from the number of rows with such weights.
pub fn check_weights(
    weights: &Weights,
    zero: usize,
    negative: usize,
    fractional: usize,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let name = &weights.term.name;
    if negative > 0 {
        return Err(Error::Message(format!("the weights '{name}' are negative in {negative} row(s)")));
    }
    if !weights.analytic && fractional > 0 {
        return Err(Error::Message(format!(
            "frequency weights must be whole numbers, but '{name}' has decimals in {fractional} row(s); \
             use weights_type='aweights' for analytic weights"
        )));
    }
    if zero > 0 {
        warnings.push(format!("Dropped {zero} row(s) with a weight of zero."));
    }
    Ok(())
}

/// The factor that gives analytic weights a mean of 1, and the sum of the logs of the scaled weights.
pub fn weight_scale(rows: f64, sum: f64, log_sum: f64) -> (f64, f64) {
    let scale = rows / sum;
    (scale, log_sum + rows * scale.ln())
}

fn scale_weights(conn: &mut dyn Connection, frame: &mut SqlFrame, spec: &ModelSpec) -> Result<()> {
    if !spec.weights.as_ref().is_some_and(|w| w.analytic) {
        return Ok(());
    }
    let found = conn.query(&format!(
        "SELECT CAST(COUNT(*) AS DOUBLE), CAST(COALESCE(SUM(wt), 0) AS DOUBLE), \
         CAST(COALESCE(SUM(LN(wt)), 0) AS DOUBLE) FROM {}",
        quote_ident(&frame.table)
    ))?;
    let rows = as_numbers(&found[0])?[0];
    frame.n_obs = Some(rows as usize);
    let mut scale = 1.0;
    if rows > 0.0 {
        (scale, frame.log_weights) = weight_scale(rows, as_numbers(&found[1])?[0], as_numbers(&found[2])?[0]);
    }
    frame.analytic = Some(format!("({WEIGHT_COLUMN} * {})", literal_f64(scale)));
    Ok(())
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
        .chain(spec.right_hand_side())
        .chain(spec.clusters.iter())
        .chain(spec.weights.iter().map(|w| &w.term))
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

    for t in spec.numeric_terms() {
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
    digits: Option<u32>,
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
        let kv = match digits {
            Some(d) => format!("(ROUND({}, {d}) + 0.0)", frame.v(k)?), // + 0.0: no negative zero
            None => frame.v(k)?,
        };
        new_v_col.insert(k.clone(), vn.clone());
        group_exprs.push(kv.clone());
        select.push(format!("{kv} AS {vn}"));
    }

    // The rows of a pattern have the same weight, so everything below only scales with it.
    let mut size = "COUNT(*)".to_string();
    if frame.count.is_some() || frame.analytic.is_some() {
        group_exprs.push(WEIGHT_COLUMN.to_string());
        size = format!("COUNT(*) * {}", frame.weight());
    }
    if frame.analytic.is_some() {
        select.push(WEIGHT_COLUMN.to_string());
    }
    let count = frame.count.map_or(String::new(), |n| format!(" * {n}"));
    select.push(format!("CAST(COUNT(*){count} AS DOUBLE) AS n"));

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
            select.push(format!("CAST({size} * {cov} AS DOUBLE) AS w{i}_{j}"));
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
        count: Some("n"),
        analytic: frame.analytic,
        log_weights: frame.log_weights,
        n_obs: Some(n_obs),
        dropped_nonfinite: frame.dropped_nonfinite,
        dropped_singletons: frame.dropped_singletons,
    })
}

/// Copy the rows of the regression to `table`: columns `x0`, `x1`, ... (regressors), `g0`, ...
/// (clusters), `n` (rows of the data in each row), `mean` and `wss` (mean and sum of squares around
/// it of the outcome), and `weight` with analytic weights.
pub fn retain_rows(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    frame: &SqlFrame,
    table: &str,
    regressors: &[String],
    outcome: &str,
    clusters: &[String],
) -> Result<()> {
    let mut select = Vec::new();
    for (i, x) in regressors.iter().enumerate() {
        select.push(format!("{} AS x{i}", frame.centred(x, 0.0)?));
    }
    for (i, g) in clusters.iter().enumerate() {
        select.push(format!("{} AS g{i}", frame.k(g)?));
    }
    select.push(format!("CAST({} AS BIGINT) AS n", frame.count.unwrap_or("1")));
    select.push(format!("CAST({} AS DOUBLE) AS mean", frame.centred(outcome, 0.0)?));
    let within = frame.within(outcome, outcome).unwrap_or_else(|| "0".into());
    let unweighted = frame.analytic.as_ref().map_or(String::new(), |w| format!(" / {w}"));
    select.push(format!("CAST({within}{unweighted} AS DOUBLE) AS wss"));
    if frame.analytic.is_some() {
        select.push(format!("{WEIGHT_COLUMN} AS weight"));
    }
    cleanup.track(TempKind::Table, table.to_string());
    conn.execute(&format!(
        "CREATE TEMP TABLE {} AS SELECT {} FROM {}",
        quote_ident(table),
        select.join(", "),
        quote_ident(&frame.table)
    ))
}

fn gram(conn: &mut dyn Connection, frame: &mut SqlFrame, cols: &[String]) -> Result<Gram> {
    let k = cols.len();
    if k == 0 {
        let n = frame.query_n_obs(conn)?;
        return Ok(Gram {
            n,
            means: Vec::new(),
            cross: Vec::new(),
        });
    }

    let w = frame.weight();
    let v: Vec<String> = cols
        .iter()
        .map(|c| frame.v(c))
        .collect::<Result<Vec<_>>>()?;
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
    select.push(frame.count_sql());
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

fn count_groups(conn: &mut dyn Connection, frame: &mut SqlFrame, keys: &[String]) -> Result<usize> {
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

/// Symmetric k x k matrix from its upper triangle, one single-row column per entry.
fn unpack_symmetric(cols: &[Column], k: usize, row: usize) -> Result<Vec<f64>> {
    let mut mat = vec![0.0f64; k * k];
    let mut idx = 0;
    for i in 0..k {
        for j in i..k {
            let val = as_numbers(&cols[idx])?[row];
            let v = if val.is_finite() { val } else { 0.0 };
            mat[i * k + j] = v;
            mat[j * k + i] = v;
            idx += 1;
        }
    }
    Ok(mat)
}

/// SQL of the centred score columns and of the residual.
fn score_sql(frame: &SqlFrame, scores: &Scores) -> Result<(Vec<String>, String)> {
    let center = |c: &String| scores.centers.get(c).copied().unwrap_or(0.0);
    let s: Vec<String> = scores
        .cols
        .iter()
        .map(|c| frame.centred(c, center(c)))
        .collect::<Result<Vec<_>>>()?;
    let e_parts: Vec<String> = scores
        .resid
        .iter()
        .map(|(c, b)| Ok(format!("{} * {}", literal_f64(*b), frame.centred(c, center(c))?)))
        .collect::<Result<Vec<_>>>()?;
    let e_expr = if e_parts.is_empty() {
        "0".to_string()
    } else {
        format!("({})", e_parts.join(" + "))
    };
    Ok((s, e_expr))
}

fn meat(
    conn: &mut dyn Connection,
    frame: &mut SqlFrame,
    scores: &Scores,
    by: &[Group],
) -> Result<Vec<Meat>> {
    let sql = score_sql(frame, scores)?;
    let plain = |g: &&Group| g.near.is_none() && g.dist.is_none() && !g.cols.is_empty();
    let groupings: Vec<&[String]> = by.iter().filter(plain).map(|g| g.cols.as_slice()).collect();
    if scores.leverage.is_some() && by.iter().any(|g| *g != Group::default()) {
        return Err(Error::Message("leverage is not defined for grouped scores".into()));
    }
    let mut grouped = if groupings.is_empty() {
        Vec::new()
    } else {
        grouped_meats(conn, frame, &sql, None, &groupings)?
    }
    .into_iter();
    by.iter()
        .map(|g| {
            if let Some(dist) = &g.dist {
                dist_meat(conn, frame, &sql, &g.cols, g.near.as_ref(), dist)
            } else if let Some(near) = &g.near {
                near_meat(conn, frame, &sql, &g.cols, near)
            } else if g.cols.is_empty() {
                ungrouped_meat(conn, frame, scores, &sql.0, &sql.1)
            } else {
                grouped
                    .next()
                    .ok_or_else(|| Error::Message("missing grouped meat".into()))
            }
        })
        .collect()
}

/// Scores summed per group first; several groupings share one scan. Without `right` the meat of
/// `left` with itself.
fn grouped_meats(
    conn: &mut dyn Connection,
    frame: &SqlFrame,
    left: &(Vec<String>, String),
    right: Option<&(Vec<String>, String)>,
    groupings: &[&[String]],
) -> Result<Vec<Meat>> {
    let mut keys: Vec<&String> = Vec::new();
    for key in groupings.iter().copied().flatten() {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let mut sub_proj = keys
        .iter()
        .enumerate()
        .map(|(i, key)| Ok(format!("{} AS _k{i}", frame.k(key)?)))
        .collect::<Result<Vec<_>>>()?;
    let w = frame.weight();
    let mut inner = Vec::new();
    for (side, (s, e_expr)) in std::iter::once(left).chain(right).enumerate() {
        for (i, sc) in s.iter().enumerate() {
            sub_proj.push(format!("{sc} AS _s{side}_{i}"));
            inner.push(format!("SUM(_s{side}_{i} * _we{side}) AS a{side}_{i}"));
        }
        sub_proj.push(if w == "1" {
            format!("{e_expr} AS _we{side}")
        } else {
            format!("{w} * {e_expr} AS _we{side}")
        });
    }
    let inner = inner.join(", ");

    // Bit i of a grouping id is set when key i is not part of the grouping.
    let id = |g: &[String]| -> usize {
        keys.iter()
            .enumerate()
            .filter(|(_, key)| !g.contains(key))
            .map(|(i, _)| 1 << (keys.len() - 1 - i))
            .sum()
    };
    let mut sets: Vec<(usize, String)> = Vec::new();
    for g in groupings {
        if !sets.iter().any(|(gid, _)| *gid == id(g)) {
            let cols: Vec<String> = keys
                .iter()
                .enumerate()
                .filter(|(_, key)| g.contains(key))
                .map(|(i, _)| format!("_k{i}"))
                .collect();
            sets.push((id(g), format!("({})", cols.join(", "))));
        }
    }
    let gid_sql = if sets.len() == 1 {
        "0".to_string()
    } else {
        let refs: Vec<String> = (0..keys.len()).map(|i| format!("_k{i}")).collect();
        format!("GROUPING({})", refs.join(", "))
    };
    let group_sql = if sets.len() == 1 {
        sets[0].1.trim_matches(['(', ')']).to_string()
    } else {
        let list: Vec<&str> = sets.iter().map(|(_, cols)| cols.as_str()).collect();
        format!("GROUPING SETS ({})", list.join(", "))
    };

    let k = left.0.len();
    let pair = |i: usize, side: usize, j: usize| format!("CAST(SUM(a0_{i} * a{side}_{j}) AS DOUBLE)");
    let outer: Vec<String> = match right {
        None => (0..k).flat_map(|i| (i..k).map(move |j| pair(i, 0, j))).collect(),
        Some(r) => (0..k).flat_map(|i| (0..r.0.len()).map(move |j| pair(i, 1, j))).collect(),
    };
    let outer = outer.join(", ");
    let rows = conn.query(&format!(
        "SELECT CAST(_gid AS DOUBLE), CAST(COUNT(*) AS DOUBLE), {outer} FROM (SELECT {gid_sql} AS _gid, {inner} FROM (SELECT {} FROM {}) GROUP BY {group_sql}) GROUP BY _gid",
        sub_proj.join(", "),
        quote_ident(&frame.table)
    ))?;
    let gids = as_numbers(&rows[0])?;
    groupings
        .iter()
        .map(|g| {
            let gid = if sets.len() == 1 { 0 } else { id(g) };
            match gids.iter().position(|&v| v == gid as f64) {
                Some(row) => Ok(Meat {
                    matrix: match right {
                        None => unpack_symmetric(&rows[2..], k, row)?,
                        Some(_) => rows[2..].iter().map(|c| Ok(as_numbers(c)?[row])).collect::<Result<_>>()?,
                    },
                    n_groups: as_numbers(&rows[1])?[row].round() as usize,
                }),
                None => Ok(Meat { matrix: vec![0.0; k * right.map_or(k, |r| r.0.len())], n_groups: 0 }),
            }
        })
        .collect()
}

/// The meat of a group with near(). With `S` the scores summed by (`cols`, time) and `T_t` the sum of
/// `(1 - (t - s) / (L + 1)) S_s` over the `L` times before `t`, it is `sum S S' + S T' + T S'`. Two
/// window sums give `T`, so that the cost does not grow with `L`. `n_groups` is left at 0.
fn near_meat(
    conn: &mut dyn Connection,
    frame: &SqlFrame,
    (s, e_expr): &(Vec<String>, String),
    cols: &[String],
    near: &Near,
) -> Result<Meat> {
    let k = s.len();
    let time = frame.k(&near.time)?;
    let table = quote_ident(&frame.table);
    let range = conn.query(&format!(
        "SELECT CAST(MIN({time}) AS DOUBLE), CAST(MAX({time}) AS DOUBLE) FROM {table}"
    ))?;
    let (first, last) = (as_numbers(&range[0])?[0] as i64, as_numbers(&range[1])?[0] as i64);

    let keys: Vec<String> = (0..cols.len()).map(|i| format!("_k{i}")).collect();
    let mut select = cols
        .iter()
        .zip(&keys)
        .map(|(c, key)| Ok(format!("{} AS {key}", frame.k(c)?)))
        .collect::<Result<Vec<_>>>()?;
    select.push(format!("CAST({time} AS BIGINT) - ({first}) AS _t"));
    select.extend(s.iter().enumerate().map(|(i, sc)| format!("{sc} AS _s{i}")));
    let w = frame.weight();
    select.push(if w == "1" { format!("{e_expr} AS _we") } else { format!("{w} * {e_expr} AS _we") });

    let group = keys.iter().map(String::as_str).chain(["_t"]).collect::<Vec<_>>().join(", ");
    let sums: Vec<String> = (0..k).map(|i| format!("SUM(_s{i} * _we) AS a{i}")).collect();
    let earlier: Vec<String> = (0..k)
        .map(|i| {
            format!(
                "a{i}, coalesce(SUM(a{i}) OVER _w, 0) - coalesce(_t * SUM(a{i}) OVER _w - SUM(_t * a{i}) OVER _w, 0) \
                 / {} AS b{i}",
                literal_f64(f64::from(near.lag) + 1.0)
            )
        })
        .collect();
    let partition = if keys.is_empty() { String::new() } else { format!("PARTITION BY {} ", keys.join(", ")) };
    // a lag beyond the first period adds nothing
    let lag = i64::from(near.lag).min((last - first).max(1));
    let outer: Vec<String> = (0..k)
        .flat_map(|i| (i..k).map(move |j| format!("CAST(SUM(a{i} * (a{j} + b{j}) + b{i} * a{j}) AS DOUBLE)")))
        .collect();
    let row = conn.query(&format!(
        "SELECT {} FROM (SELECT {} FROM (SELECT {group}, {} FROM (SELECT {} FROM {table}) GROUP BY {group}) \
         WINDOW _w AS ({partition}ORDER BY _t RANGE BETWEEN {lag} PRECEDING AND 1 PRECEDING))",
        outer.join(", "),
        earlier.join(", "),
        sums.join(", "),
        select.join(", ")
    ))?;
    Ok(Meat { matrix: unpack_symmetric(&row, k, 0)?, n_groups: 0 })
}

/// The meat of a group with dist(). DuckDB sums the scores by group, time and place, and the pairs of
/// places are added up here, as in memory. `n_groups` is left at 0.
fn dist_meat(
    conn: &mut dyn Connection,
    frame: &SqlFrame,
    (s, e_expr): &(Vec<String>, String),
    cols: &[String],
    near: Option<&Near>,
    dist: &Dist,
) -> Result<Meat> {
    const BATCH_BYTES: usize = 256 << 20;
    let k = s.len();
    let w = frame.weight();
    let keys: Vec<String> = (0..cols.len()).map(|i| format!("_k{i}")).collect();
    let mut select = cols
        .iter()
        .zip(&keys)
        .map(|(c, key)| Ok(format!("{} AS {key}", frame.k(c)?)))
        .collect::<Result<Vec<_>>>()?;
    select.push(match near {
        Some(near) => format!("CAST({} AS BIGINT) AS _t", frame.k(&near.time)?),
        None => "0 AS _t".into(),
    });
    for (column, name) in [(&dist.lat, "_lat"), (&dist.lon, "_lon")] {
        select.push(format!("CAST({} AS DOUBLE) AS {name}", frame.k(column)?));
    }
    select.extend(s.iter().enumerate().map(|(i, sc)| format!("{sc} AS _s{i}")));
    select.push(if w == "1" { format!("{e_expr} AS _we") } else { format!("{w} * {e_expr} AS _we") });
    let rows = format!("(SELECT {} FROM {})", select.join(", "), quote_ident(&frame.table));
    let group = keys.iter().map(String::as_str).chain(["_t", "_lat", "_lon"]).collect::<Vec<_>>().join(", ");

    // shortcut: each batch scans the table again, a temporary table if many batches become common.
    // Without columns there is one batch, because every place can be near every other one.
    let mut batches = 1;
    if !keys.is_empty() {
        let counts = conn.query(&format!(
            "SELECT CAST(COUNT(*) AS DOUBLE), CAST(COUNT(DISTINCT hash({0})) AS DOUBLE) FROM (SELECT {0} FROM {rows} GROUP BY {group})",
            keys.join(", ")
        ))?;
        let (cells, groups) = (as_numbers(&counts[0])?[0] as usize, as_numbers(&counts[1])?[0] as usize);
        batches = (cells * (k + 4) * size_of::<f64>()).div_ceil(BATCH_BYTES).min(groups).max(1);
    }
    let id = if keys.is_empty() { "0".into() } else { format!("dense_rank() OVER (ORDER BY {})", keys.join(", ")) };
    let sums: Vec<String> = (0..k).map(|i| format!("CAST(SUM(_s{i} * _we) AS DOUBLE) AS a{i}")).collect();
    let mut matrix = vec![0.0f64; k * k];
    for batch in 0..batches {
        let only = if batches == 1 {
            String::new()
        } else {
            format!(" WHERE hash({}) % {batches} = {batch}", keys.join(", "))
        };
        let found = conn.query(&format!(
            "SELECT CAST({id} AS DOUBLE) AS g, CAST(_t AS DOUBLE) AS t, _lat, _lon, {} FROM {rows}{only} GROUP BY {group}",
            sums.join(", ")
        ))?;
        let column = found.iter().map(as_numbers).collect::<Result<Vec<_>>>()?;
        let n = column[0].len();
        let mut cells = spatial::Cells {
            key: (0..n).map(|i| (column[0][i] as u32, column[1][i] as i64)).collect(),
            place: (0..n).map(|i| spatial::point(column[2][i], column[3][i])).collect(),
            sums: Vec::with_capacity(n * k),
        };
        for i in 0..n {
            cells.sums.extend(column[4..].iter().map(|c| c[i]));
        }
        drop(found);
        let part = spatial::meat(conn, &cells, k, dist.km, near.map_or(0, |near| near.lag))?;
        matrix.iter_mut().zip(part).for_each(|(m, p)| *m += p);
    }
    Ok(Meat { matrix, n_groups: 0 })
}

/// The columns of dist() must hold degrees; checked before DuckDB hands the values on. Without `values`,
/// only their types are checked.
pub fn check_places(conn: &mut dyn Connection, frame: &SqlFrame, lat: &str, lon: &str, values: bool) -> Result<()> {
    let table = quote_ident(&frame.table);
    for (name, limit) in [(lat, 90), (lon, 360)] {
        let bad = |found: String| Err(spatial::bad_place(name, limit == 90, &found));
        let column = frame.k(name)?;
        let dtype = describe_query(conn, &format!("SELECT {column} FROM {table}"))?[0].1.to_ascii_uppercase();
        if !is_numeric_type(&dtype) || dtype == "BOOLEAN" {
            return bad(format!("has the type {dtype}"));
        }
        if !values {
            continue;
        }
        let found = conn.query(&format!(
            "SELECT CAST({column} AS VARCHAR) FROM {table} WHERE NOT (abs(CAST({column} AS DOUBLE)) <= {limit}) LIMIT 1"
        ))?;
        if let Some(Some(value)) = as_texts(&found[0])?.first() {
            return bad(format!("has the value {value}"));
        }
    }
    Ok(())
}

fn ungrouped_meat(
    conn: &mut dyn Connection,
    frame: &mut SqlFrame,
    scores: &Scores,
    s: &[String],
    e_expr: &str,
) -> Result<Meat> {
    let k = s.len();
    let w = frame.weight();
    let mut q_parts = vec![if w == "1" {
        format!("{e_expr} * {e_expr}")
    } else {
        format!("{w} * {e_expr} * {e_expr}")
    }];
    for (c, x) in scores.resid {
        for (d, y) in scores.resid {
            if c == INTERCEPT_MARKER || d == INTERCEPT_MARKER {
                continue;
            }
            if let Some(wt) = frame.within(c, d) {
                q_parts.push(format!("{} * {wt}", literal_f64(x * y)));
            }
        }
    }
    let inner = s
        .iter()
        .enumerate()
        .map(|(i, sc)| format!("{sc} AS a{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    // the observations of a row have the same analytic weight: once in `q`, once more here
    let aw = frame.analytic.as_deref();
    let squared = aw.filter(|_| scores.robust).map_or(String::new(), |aw| format!(" * {aw}"));
    let mut source = format!(
        "SELECT {inner}, ({}){squared} AS q{} FROM {}",
        q_parts.join(" + "),
        aw.map_or(String::new(), |aw| format!(", {aw} AS aw")),
        quote_ident(&frame.table)
    );
    if let Some((bread, power)) = scores.leverage {
        // nested sums: one flat sum of k^2 terms exceeds DuckDB's expression depth limit
        let h = (0..k)
            .map(|i| {
                let row = (0..k)
                    .map(|j| format!("{} * a{j}", literal_f64(bread[i * k + j])))
                    .collect::<Vec<_>>()
                    .join(" + ");
                format!("a{i} * ({row})")
            })
            .collect::<Vec<_>>()
            .join(" + ");
        let h = if aw.is_some() { format!("aw * ({h})") } else { h };
        // both scores of a pair carry the factor (1 - h)^(-power)
        source = format!(
            "SELECT * REPLACE (q * pow(greatest(1 - ({h}), {}), {}) AS q) FROM ({source})",
            literal_f64(1e-10),
            literal_f64(-2.0 * power)
        );
    }
    let outer = (0..k)
        .flat_map(|i| (i..k).map(move |j| format!("CAST(SUM(a{i} * a{j} * q) AS DOUBLE)")))
        .collect::<Vec<_>>()
        .join(", ");
    let n_groups = frame.query_n_obs(conn)?;
    let row = conn.query(&format!("SELECT {outer} FROM ({source})"))?;
    Ok(Meat { matrix: unpack_symmetric(&row, k, 0)?, n_groups })
}
