//! Fits in memory of data that DuckDB reads, and the choice between the two engines.

use std::collections::{HashMap, HashSet};

use crate::arrays::{ArrayColumn, OwnedColumn};
use crate::engine::{as_numbers, as_texts, describe_query, query_scalar_usize, SqlFrame, TempCleanup, TempKind};
use crate::factor::has_factors;
use crate::host::{Column, Connection, Result};
use crate::spec::{quote_ident, source_relation_sql, Expr, ModelSpec, Options};
use crate::SpecLayout;

const GIB: f64 = 1_073_741_824.0;
/// Pooled fits with more rows stay in DuckDB. Up to 10M rows, memory was faster with 4 and 16 threads.
const MAX_POOLED_ROWS: usize = 10_000_000;
const TEXT_KEY_BYTES: usize = 64;

/// Bytes in a setting of DuckDB such as `8GB` or `2.5 GiB`.
pub fn parse_bytes(text: &str) -> Option<f64> {
    let text = text.trim().to_ascii_uppercase().replace(' ', "");
    let split = text.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(text.len());
    let unit = match &text[split..] {
        "" | "B" => 1.0,
        "K" | "KB" => 1e3,
        "M" | "MB" => 1e6,
        "G" | "GB" => 1e9,
        "T" | "TB" => 1e12,
        "KI" | "KIB" => 1024.0,
        "MI" | "MIB" => 1024.0 * 1024.0,
        "GI" | "GIB" => GIB,
        "TI" | "TIB" => 1024.0 * GIB,
        _ => return None,
    };
    Some(text[..split].parse::<f64>().ok()? * unit)
}

/// Memory for a fit in memory: 40% of DuckDB's limit, and at most 2 GiB.
fn budget(limit: &str) -> f64 {
    parse_bytes(limit).map_or(2.0 * GIB, |bytes| (0.4 * bytes).min(2.0 * GIB))
}

fn pooled_estimate(spec: &ModelSpec, layout: &SpecLayout, n_rows: usize) -> f64 {
    let columns = distinct(&layout.cov_names) + usize::from(spec.intercept) + 2 + layout.clusters.len() + usize::from(layout.weighted) + lag_columns(layout);
    3.0 * n_rows as f64 * 8.0 * columns as f64
}

/// `key_bytes`: bytes per row of all effects together.
pub fn effects_estimate(layout: &SpecLayout, n_rows: usize, key_bytes: usize) -> f64 {
    let columns = distinct(&layout.cov_names) + 1 + usize::from(layout.weighted) + lag_columns(layout);
    3.0 * n_rows as f64 * (8 * columns + key_bytes) as f64
}

/// The lagged columns, and the unit and time to sort by.
fn lag_columns(layout: &SpecLayout) -> usize {
    if layout.lag_columns == 0 { 0 } else { layout.lag_columns + 2 }
}

fn distinct(names: &[String]) -> usize {
    names.iter().collect::<HashSet<_>>().len()
}

/// Whether `n_rows` unfiltered rows surely fit in memory, and the estimate in bytes. Every effect
/// counts as text, because its type is not known yet.
pub fn fits(spec: &ModelSpec, layout: &SpecLayout, n_rows: usize, limit: &str) -> (bool, f64) {
    let (small, estimate) = if layout.is_fe {
        (n_rows > 0, effects_estimate(layout, n_rows, TEXT_KEY_BYTES * layout.fe_names.len()))
    } else {
        (n_rows < MAX_POOLED_ROWS, pooled_estimate(spec, layout, n_rows))
    };
    // the number of levels of a factor is not known yet
    (small && !has_factors(spec) && estimate < budget(limit), estimate)
}

fn memory_limit(conn: &mut dyn Connection) -> Result<String> {
    let found = conn.query("SELECT CAST(current_setting('memory_limit') AS VARCHAR)")?;
    Ok(as_texts(&found[0])?.first().cloned().flatten().unwrap_or_default())
}

pub fn choose_pooled(
    conn: &mut dyn Connection,
    relation: &str,
    spec: &ModelSpec,
    layout: &SpecLayout,
    options: &Options,
) -> Result<(bool, f64)> {
    let n_rows = match options.n_rows {
        Some(n) => n,
        None => {
            let source = source_relation_sql(relation);
            query_scalar_usize(conn, &format!("SELECT CAST(COUNT(*) AS DOUBLE) FROM {source}"))?
        }
    };
    Ok(fits(spec, layout, n_rows, &memory_limit(conn)?))
}

/// The same for fixed effects, with the filtered rows and the types of the effects.
pub fn choose_effects(conn: &mut dyn Connection, frame: &mut SqlFrame, layout: &SpecLayout) -> Result<(bool, f64)> {
    let types = types(conn, frame)?;
    let mut key_bytes = 0;
    for name in &layout.fe_names {
        let dtype = &types[frame.k(name)?];
        let long = ["VARCHAR", "ENUM", "JSON", "BLOB", "STRUCT"].iter().any(|t| dtype.contains(t));
        key_bytes += if long { TEXT_KEY_BYTES } else { 8 };
    }
    let estimate = effects_estimate(layout, frame.query_n_rows(conn)?, key_bytes);
    Ok((estimate < budget(&memory_limit(conn)?), estimate))
}

fn types(conn: &mut dyn Connection, frame: &SqlFrame) -> Result<HashMap<String, String>> {
    let found = describe_query(conn, &format!("SELECT * FROM {}", quote_ident(&frame.table)))?;
    Ok(found.into_iter().map(|(name, dtype)| (name, dtype.to_ascii_uppercase())).collect())
}

/// The terms of a model as columns in memory.
pub struct Fetched {
    columns: Vec<(String, OwnedColumn)>,
    /// How to turn the number that stands for a key back into the key.
    keys: HashMap<String, Key>,
}

enum Key {
    /// The number is the value, of this type in SQL.
    Plain(String),
    /// The number is a code in this table, with the columns `k` and `code`.
    Coded(String),
}

/// Fetch every term of `frame`. A key that a DOUBLE cannot hold exactly, such as text, becomes a
/// code; DuckDB numbers the values.
pub fn fetch(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    frame: &SqlFrame,
    spec: &ModelSpec,
    retain: bool,
) -> Result<Fetched> {
    let types = types(conn, frame)?;
    // the columns of near() and dist() are keys whose values count, not only which rows share them
    let time = spec.near.iter().map(|near| near.time.as_str());
    let place = spec.dist.iter().flat_map(|dist| [dist.lat.as_str(), dist.lon.as_str()]);
    let values: HashSet<&str> = spec.numeric_terms().map(|t| t.name.as_str()).chain(time).chain(place).collect();
    let table = quote_ident(&frame.table);
    let (mut select, mut joins, mut keys) = (Vec::new(), String::new(), HashMap::new());
    let mut wide = HashSet::new();
    for (i, name) in frame.cols.iter().enumerate() {
        let Some(k) = frame.k_col.get(name) else {
            select.push(format!("f.{}", frame.v_col[name]));
            continue;
        };
        let dtype = &types[k];
        let short = matches!(
            dtype.as_str(),
            "BOOLEAN" | "TINYINT" | "SMALLINT" | "INTEGER" | "UTINYINT" | "USMALLINT" | "UINTEGER" | "FLOAT" | "DOUBLE"
        );
        if short || values.contains(name.as_str()) {
            select.push(format!("CAST(f.{k} AS DOUBLE)"));
        } else if dtype == "BIGINT" && !retain {
            wide.insert(name.clone());
            select.push(format!("CAST(f.{k} >> 32 AS DOUBLE)"));
            select.push(format!("CAST(f.{k} & 4294967295 AS DOUBLE)"));
        } else {
            let levels = cleanup.name(&format!("levels{i}"));
            let quoted = quote_ident(&levels);
            cleanup.track(TempKind::Table, levels);
            conn.execute(&format!(
                "CREATE TEMP TABLE {quoted} AS SELECT k, CAST(row_number() OVER () AS DOUBLE) AS code \
                 FROM (SELECT DISTINCT {k} AS k FROM {table})"
            ))?;
            select.push(format!("l{i}.code"));
            joins.push_str(&format!(" JOIN {quoted} l{i} ON f.{k} IS NOT DISTINCT FROM l{i}.k"));
            keys.insert(name.clone(), Key::Coded(quoted));
            continue;
        }
        keys.insert(name.clone(), Key::Plain(dtype.clone()));
    }
    // R and Python lose columns with equal names
    let select: Vec<String> = select.iter().enumerate().map(|(i, s)| format!("{s} AS c{i}")).collect();
    let mut found = conn.query(&format!("SELECT {} FROM {table} f{joins}", select.join(", ")))?.into_iter();

    let mut columns = Vec::with_capacity(frame.cols.len());
    let mut next = || -> Result<Vec<f64>> {
        match found.next() {
            Some(Column::Number(v)) => Ok(v),
            other => as_numbers(&other.unwrap_or(Column::Text(Vec::new()))).map(<[f64]>::to_vec),
        }
    };
    for name in &frame.cols {
        let numbers = next()?;
        let whole = match keys.get(name) {
            None => false,
            Some(Key::Plain(dtype)) => !matches!(dtype.as_str(), "FLOAT" | "DOUBLE") && !values.contains(name.as_str()),
            Some(Key::Coded(_)) => true,
        };
        columns.push((name.clone(), if wide.contains(name) {
            let low = next()?;
            OwnedColumn::Integer(numbers.iter().zip(low).map(|(h, l)| ((*h as i64) << 32) | l as i64).collect())
        } else if whole {
            OwnedColumn::Integer(numbers.iter().map(|&v| v as i64).collect())
        } else {
            OwnedColumn::Float(numbers)
        }));
    }
    Ok(Fetched { columns, keys })
}

impl Fetched {
    pub fn columns(&self) -> HashMap<String, ArrayColumn<'_>> {
        let mut out = HashMap::with_capacity(self.columns.len());
        for (name, column) in &self.columns {
            out.insert(name.clone(), match column {
                OwnedColumn::Float(v) => ArrayColumn::Float(v),
                OwnedColumn::Integer(v) => ArrayColumn::Integer(v),
            });
        }
        out
    }

    /// Write the rows from `ArrayFrame::retain_rows` to a table like that of `engine::retain_rows`.
    pub fn retain(
        &self,
        conn: &mut dyn Connection,
        cleanup: &mut TempCleanup,
        table: &str,
        rows: Vec<OwnedColumn>,
        clusters: &[String],
        analytic: bool,
    ) -> Result<()> {
        let n_regressors = rows.len() - clusters.len() - 3 - usize::from(analytic);
        let (mut select, mut joins) = (Vec::new(), String::new());
        for i in 0..n_regressors {
            select.push(format!("r.c{i} AS x{i}"));
        }
        for (i, name) in clusters.iter().enumerate() {
            let c = n_regressors + i;
            match &self.keys[name] {
                Key::Plain(dtype) => {
                    let dtype = match dtype.as_str() {
                        "BOOLEAN" => "BOOLEAN",
                        "FLOAT" | "DOUBLE" => "DOUBLE",
                        _ => "BIGINT",
                    };
                    select.push(format!("CAST(r.c{c} AS {dtype}) AS g{i}"));
                }
                Key::Coded(levels) => {
                    select.push(format!("l{i}.k AS g{i}"));
                    joins.push_str(&format!(" JOIN {levels} l{i} ON r.c{c} = l{i}.code"));
                }
            }
        }
        let c = n_regressors + clusters.len();
        select.push(format!("CAST(r.c{c} AS BIGINT) AS n, r.c{} AS mean, r.c{} AS wss", c + 1, c + 2));
        if analytic {
            select.push(format!("r.c{} AS weight", c + 3));
        }

        let mut columns: Vec<(String, Vec<f64>)> = Vec::with_capacity(rows.len());
        for (i, column) in rows.into_iter().enumerate() {
            columns.push((format!("c{i}"), match column {
                OwnedColumn::Float(v) => v,
                OwnedColumn::Integer(v) => v.into_iter().map(|v| v as f64).collect(),
            }));
        }
        let name = cleanup.name("rows");
        cleanup.track(TempKind::Registered, name.clone());
        conn.register(&name, &columns)?;
        cleanup.track(TempKind::Table, table.to_string());
        conn.execute(&format!(
            "CREATE TEMP TABLE {} AS SELECT {} FROM {} r{joins}",
            quote_ident(table),
            select.join(", "),
            quote_ident(&name)
        ))
    }
}

/// The model on the fetched columns: every term is a column with its own name.
pub fn plain_spec(spec: &ModelSpec) -> ModelSpec {
    let mut out = spec.clone();
    let terms = [
        &mut out.outcomes, &mut out.exogenous, &mut out.endogenous, &mut out.instruments, &mut out.mediators,
        &mut out.effects, &mut out.clusters, &mut out.controls,
    ];
    for term in terms.into_iter().flatten().chain(out.nested.iter_mut().map(|(_, parent)| parent))
        .chain(out.weights.iter_mut().map(|w| &mut w.term))
    {
        term.expr = Expr::Col(term.name.clone());
    }
    out.sample.where_expr = None;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_reads_the_limits_of_duckdb() {
        assert_eq!(budget("1MB"), 4e5);
        assert_eq!(budget("2.5 GiB"), GIB);
        assert_eq!(budget("100GB"), 2.0 * GIB);
        assert_eq!(budget("much"), 2.0 * GIB);
    }
}
