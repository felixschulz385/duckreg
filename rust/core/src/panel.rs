//! Lags and leads: every distinct shift of a column becomes an ordinary column before anything else
//! looks at the data. A lag is the value at time `t - k`, not the value `k` rows earlier.

use std::collections::{BTreeSet, HashMap};

use crate::arrays::{canonical_factors, ArrayColumn};
use crate::engine::{as_texts, describe_query, is_float_type, is_numeric_type, reject_case_twin, TempCleanup, TempKind};
use crate::formula::contains_shift_call;
use crate::host::{Connection, Error, Interrupt, Result};
use crate::spec::{quote_ident, source_relation_sql, BinaryOp, Expr, ModelSpec, Panel, Term, NAN_SQL};

pub fn missing_panel(term: &str) -> Error {
    Error::Message(format!(
        "'{term}' needs the panel: name the unit and the time, for example panel='~ firm + year'"
    ))
}

fn walk(expr: &Expr, found: &mut impl FnMut(&str, i64)) {
    match expr {
        Expr::Shift(column, k) => found(column, *k),
        Expr::Cell(args) => args.iter().for_each(|a| walk(a, found)),
        Expr::Factor { by: Some(by), .. } => walk(&by.expr, found),
        Expr::Unary { arg, .. } => walk(arg, found),
        Expr::Binary { left, right, .. } => {
            walk(left, found);
            walk(right, found);
        }
        _ => {}
    }
}

fn numeric(spec: &ModelSpec) -> impl Iterator<Item = &Term> {
    spec.outcomes.iter().chain(spec.right_hand_side())
}

/// The column of `lp(..., clean=column)`, and the rows it leaves in the sample: a unit is treated for
/// the first time, or it is still untreated at the horizon.
fn clean_controls(spec: &ModelSpec) -> Option<(&str, Expr)> {
    let lp = spec.lp.as_ref()?;
    let (column, h) = (lp.clean.as_deref()?, *lp.horizons.first()?);
    let is = |k: i64, value: f64| Expr::Binary {
        op: BinaryOp::Eq,
        left: Box::new(Expr::Shift(column.to_string(), k)),
        right: Box::new(Expr::Num(value)),
    };
    let join = |op, left, right| Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
    let first_treated = join(BinaryOp::And, is(0, 1.0), is(1, 0.0));
    Some((column, join(BinaryOp::Or, first_treated, is(-h.max(0), 0.0))))
}

/// The distinct shifts of the model, without those by zero, which are the column itself.
pub fn shifts(spec: &ModelSpec) -> BTreeSet<(String, i64)> {
    let mut out = BTreeSet::new();
    let clean = clean_controls(spec).map(|(_, rows)| rows);
    for expr in numeric(spec).map(|t| &t.expr).chain(&clean) {
        walk(expr, &mut |column, k| {
            if k != 0 {
                out.insert((column.to_string(), k));
            }
        });
    }
    out
}

/// A spec written by hand can have shifts where the formula parser refuses them.
pub fn check(spec: &ModelSpec) -> Result<()> {
    let others = spec.effects.iter().chain(&spec.clusters).chain(spec.nested.iter().map(|(_, p)| p));
    let others = others.chain(spec.weights.iter().map(|w| &w.term)).map(|t| &t.expr);
    for expr in others.chain(&spec.sample.where_expr) {
        let mut found = false;
        walk(expr, &mut |_, _| found = true);
        if found {
            return Err(Error::Message(
                "lags are not supported in fixed effects, clusters, weights or subset".into(),
            ));
        }
    }
    if let Some(Expr::Sql(text, _)) = &spec.sample.where_expr {
        if contains_shift_call(text) {
            return Err(Error::Message(format!("lags, leads and differences are not supported in subset, got '{text}'")));
        }
    }
    for term in numeric(spec) {
        if matches!(&term.expr, Expr::Sql(text, _) if contains_shift_call(text)) {
            return Err(Error::Message(format!(
                "l(), f() and d() cannot be inside another expression or an SQL function ({}). Put the \
                 transformation inside, as in l(log(x)).",
                term.name
            )));
        }
    }
    if spec.panel.is_none() {
        for term in numeric(spec) {
            let mut found = false;
            walk(&term.expr, &mut |_, _| found = true);
            if found {
                return Err(missing_panel(&term.name));
            }
        }
    }
    Ok(())
}

struct Lag {
    column: String,
    k: i64,
    name: String,
    /// The terms that use it, for error messages.
    terms: Vec<String>,
}

impl Lag {
    /// Not needed in every row: `clean=` asks for one of its two lags only.
    fn is_optional(&self) -> bool {
        self.terms.iter().all(|t| t.starts_with("clean="))
    }
}

/// Replace every shift by a column named by `fresh`, and list the columns to make.
fn rewrite(spec: &mut ModelSpec, fresh: impl Fn(usize) -> String) -> Vec<Lag> {
    fn replace(expr: &mut Expr, term: &str, lags: &mut Vec<Lag>, fresh: &impl Fn(usize) -> String) {
        match expr {
            Expr::Shift(column, 0) => *expr = Expr::Col(column.clone()),
            Expr::Shift(column, k) => {
                let at = lags.iter().position(|l| l.column == *column && l.k == *k).unwrap_or_else(|| {
                    let name = fresh(lags.len());
                    lags.push(Lag { column: column.clone(), k: *k, name, terms: Vec::new() });
                    lags.len() - 1
                });
                lags[at].terms.push(term.to_string());
                *expr = Expr::Col(lags[at].name.clone());
            }
            Expr::Factor { by: Some(by), .. } => replace(&mut by.expr, term, lags, fresh),
            Expr::Unary { arg, .. } => replace(arg, term, lags, fresh),
            Expr::Binary { left, right, .. } => {
                replace(left, term, lags, fresh);
                replace(right, term, lags, fresh);
            }
            _ => {}
        }
    }
    let mut lags = Vec::new();
    let groups = [&mut spec.outcomes, &mut spec.exogenous, &mut spec.endogenous, &mut spec.instruments, &mut spec.mediators];
    for term in groups.into_iter().flatten() {
        replace(&mut term.expr, &term.name, &mut lags, &fresh);
    }
    if let Some((column, mut rows)) = clean_controls(spec).map(|(c, rows)| (c.to_string(), rows)) {
        replace(&mut rows, &format!("clean={column}"), &mut lags, &fresh);
        spec.sample.where_expr = Some(match spec.sample.where_expr.take() {
            Some(w) => Expr::Binary { op: BinaryOp::And, left: Box::new(w), right: Box::new(rows) },
            None => rows,
        });
    }
    lags
}

fn not_numeric(column: &str) -> Error {
    Error::Message(format!("l(), f() and d() need a numeric column, but '{column}' is not"))
}

/// Times must be smaller than this, so that a DOUBLE holds them and their differences exactly.
pub const MAX_TIME: u64 = 1_000_000_000_000_000;

fn bad_time(time: &str, found: &str) -> Error {
    Error::Message(format!(
        "the time of the panel must be whole numbers below 1e15, but '{time}' {found}; turn it into a whole number"
    ))
}

pub fn bad_near_time(time: &str, found: &str) -> Error {
    Error::Message(format!(
        "the time in near() must be whole numbers below 1e15, but '{time}' {found}; turn it into a whole number"
    ))
}

/// A condition for the values of a number column that are not whole numbers.
fn not_whole(value: &str) -> String {
    format!("{value} IS NOT NULL AND NOT (abs(CAST({value} AS DOUBLE)) < 1e15 AND {value} = trunc({value}))")
}

/// `column` of `table` holds the time of near(), which the user calls `name`. Without `values`, only its
/// type is checked.
pub fn check_near_time(conn: &mut dyn Connection, table: &str, column: &str, name: &str, values: bool) -> Result<()> {
    let table = quote_ident(table);
    let found = describe_query(conn, &format!("SELECT {column} FROM {table}"))?;
    let dtype = found[0].1.to_ascii_uppercase();
    if !is_numeric_type(&dtype) || dtype == "BOOLEAN" {
        return Err(bad_near_time(name, &format!("has the type {dtype}")));
    }
    if !values {
        return Ok(());
    }
    let found = conn.query(&format!(
        "SELECT CAST({column} AS VARCHAR) FROM {table} WHERE {} LIMIT 1",
        not_whole(column)
    ))?;
    match as_texts(&found[0])?.first() {
        Some(Some(value)) => Err(bad_near_time(name, &format!("has the value {value}"))),
        _ => Ok(()),
    }
}

fn duplicate(panel: &Panel, unit: &str, time: i64) -> Error {
    Error::Message(format!(
        "lags need one row per unit and time, but {}={unit}, {}={time} is in several rows",
        panel.unit, panel.time
    ))
}

fn not_clean(column: &str, found: &str) -> Error {
    Error::Message(format!(
        "clean={column} needs a column that is 0 before the treatment of a unit and 1 from then on, but it {found}"
    ))
}

fn treatment_ends(column: &str, panel: &Panel, unit: &str, time: i64) -> Error {
    not_clean(column, &format!("is 0 again for {}={unit} at {}={time}", panel.unit, panel.time))
}

fn no_row_left(lags: &[&Lag]) -> Error {
    let names: BTreeSet<&str> = lags.iter().flat_map(|l| l.terms.iter().map(String::as_str)).collect();
    let names: Vec<&str> = names.into_iter().collect();
    Error::Message(format!(
        "no row is left, because no row has all the values for {}. Time counts in steps of 1: a lag of 1 is the \
         value at time t - 1, so for data every two years write l(x, 2)",
        names.join(", ")
    ))
}

/// A temporary table with the columns the model needs and the lags, which takes the place of
/// `relation`. `None` if the model has no lags.
pub fn shift_in_duckdb(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    relation: &str,
    spec: &mut ModelSpec,
) -> Result<Option<String>> {
    let table = cleanup.name("lags");
    let lags = rewrite(spec, |i| format!("{table}{i}"));
    if lags.is_empty() {
        return Ok(None);
    }
    let panel = spec.panel.clone().ok_or_else(|| missing_panel(&lags[0].terms[0]))?;
    let source = source_relation_sql(relation);
    let types: HashMap<String, String> =
        describe_query(conn, &format!("SELECT * FROM {source}"))?.into_iter().collect();

    let keys = spec.effects.iter().chain(&spec.clusters).chain(spec.nested.iter().map(|(_, p)| p));
    let exprs = spec.numeric_terms().chain(keys).map(|t| &t.expr).chain(&spec.sample.where_expr);
    let (mut needed, mut has_sql) = (Vec::new(), false);
    for expr in exprs {
        has_sql |= expr.has_sql();
        expr.collect_columns(&mut needed);
    }
    needed.retain(|c| !lags.iter().any(|l| l.name == *c));
    needed.extend(lags.iter().map(|l| l.column.as_str()));
    needed.extend([panel.unit.as_str(), panel.time.as_str()]);
    let mut seen = BTreeSet::new();
    needed.retain(|c| seen.insert(c.to_string()));
    for column in &needed {
        reject_case_twin(column, &types)?;
    }
    let dtype = |column: &str| {
        let found = types.get(column).or_else(|| types.iter().find(|(c, _)| c.eq_ignore_ascii_case(column)).map(|(_, t)| t));
        found.map(|t| t.to_ascii_uppercase()).ok_or_else(|| Error::Message(format!("no column '{column}' in the data")))
    };
    for lag in &lags {
        if !is_numeric_type(&dtype(&lag.column)?) {
            return Err(not_numeric(&lag.column));
        }
    }
    let time_type = dtype(&panel.time)?;
    if !is_numeric_type(&time_type) || time_type == "BOOLEAN" {
        return Err(bad_time(&panel.time, &format!("has the type {time_type}")));
    }

    let present = |column: &str| -> Result<String> {
        let quoted = quote_ident(column);
        Ok(if is_float_type(&dtype(column)?) { format!("NULLIF({quoted}, {NAN_SQL})") } else { quoted })
    };
    let time = present(&panel.time)?;
    let found = conn.query(&format!(
        "SELECT CAST({time} AS VARCHAR) FROM {source} WHERE {} LIMIT 1",
        not_whole(&time)
    ))?;
    if let Some(Some(value)) = as_texts(&found[0])?.first() {
        return Err(bad_time(&panel.time, &format!("has the value {value}")));
    }

    let (u, t) = (quote_ident(&format!("{table}u")), quote_ident(&format!("{table}t")));
    // raw SQL does not say reliably which columns it reads
    let columns = if has_sql {
        "*".to_string()
    } else {
        needed.iter().map(|c| quote_ident(c)).collect::<Vec<_>>().join(", ")
    };
    let keyed = format!(
        "SELECT {columns}, {} AS {u}, CAST({time} AS BIGINT) AS {t} FROM {source}",
        present(&panel.unit)?
    );
    let found = conn.query(&format!(
        "SELECT CAST({u} AS VARCHAR), CAST({t} AS VARCHAR) FROM ({keyed}) _k \
         WHERE {u} IS NOT NULL AND {t} IS NOT NULL GROUP BY {u}, {t} HAVING count(*) > 1 LIMIT 1"
    ))?;
    if let (Some(Some(unit)), Some(Some(time))) = (as_texts(&found[0])?.first(), as_texts(&found[1])?.first()) {
        return Err(duplicate(&panel, unit, time.parse().unwrap_or_default()));
    }

    if let Some(column) = spec.lp.as_ref().and_then(|lp| lp.clean.as_deref()) {
        let d = format!("CAST({} AS DOUBLE)", present(column)?);
        let found = conn.query(&format!("SELECT CAST({d} AS VARCHAR) FROM {source} WHERE {d} NOT IN (0, 1) LIMIT 1"))?;
        if let Some(Some(value)) = as_texts(&found[0])?.first() {
            return Err(not_clean(column, &format!("has the value {value}")));
        }
        let found = conn.query(&format!(
            "SELECT CAST({u} AS VARCHAR), CAST(max({t}) FILTER ({d} = 0) AS VARCHAR) FROM ({keyed}) _k \
             WHERE {u} IS NOT NULL AND {t} IS NOT NULL \
             GROUP BY {u} HAVING max({t}) FILTER ({d} = 0) > min({t}) FILTER ({d} = 1) LIMIT 1"
        ))?;
        if let (Some(Some(unit)), Some(Some(time))) = (as_texts(&found[0])?.first(), as_texts(&found[1])?.first()) {
            return Err(treatment_ends(column, &panel, unit, time.parse().unwrap_or_default()));
        }
    }

    let shifted: Vec<String> = lags
        .iter()
        .map(|lag| {
            let side = if lag.k > 0 { "PRECEDING" } else { "FOLLOWING" };
            let k = lag.k.unsigned_abs();
            format!(
                "CASE WHEN {u} IS NOT NULL AND {t} IS NOT NULL THEN any_value({}) OVER (PARTITION BY {u} \
                 ORDER BY {t} RANGE BETWEEN {k} {side} AND {k} {side}) END AS {}",
                quote_ident(&lag.column),
                quote_ident(&lag.name)
            )
        })
        .collect();
    let quoted = quote_ident(&table);
    cleanup.track(TempKind::Table, table);
    conn.execute(&format!(
        "CREATE TEMP TABLE {quoted} AS SELECT * EXCLUDE ({u}, {t}), {} FROM ({keyed}) _k",
        shifted.join(", ")
    ))?;

    let lags: Vec<&Lag> = lags.iter().filter(|l| !l.is_optional()).collect();
    if lags.is_empty() {
        return Ok(Some(quoted));
    }
    let all: Vec<String> = lags.iter().map(|l| format!("isfinite(CAST({} AS DOUBLE))", quote_ident(&l.name))).collect();
    let found = conn.query(&format!(
        "SELECT CAST((count(*) > 0 AND count(*) FILTER (WHERE {}) = 0) AS VARCHAR) FROM {quoted}",
        all.join(" AND ")
    ))?;
    if as_texts(&found[0])?.first().and_then(Option::as_deref) == Some("true") {
        return Err(no_row_left(&lags));
    }
    Ok(Some(quoted))
}

/// A number that is equal for equal units; `None` if the unit is missing.
fn unit_keys(columns: &HashMap<String, ArrayColumn<'_>>, name: &str, canonical: Option<&Vec<i32>>) -> Result<Vec<Option<u64>>> {
    let column = columns.get(name).ok_or_else(|| Error::Message(format!("no column '{name}' in input")))?;
    Ok(match column {
        ArrayColumn::Float(s) => s.iter().map(|&v| (!v.is_nan()).then(|| (v + 0.0).to_bits())).collect(),
        ArrayColumn::Integer(s) => s.iter().map(|&v| Some(v as u64)).collect(),
        ArrayColumn::Bool(s) => s.iter().map(|&v| Some(u64::from(v))).collect(),
        ArrayColumn::Factor { codes, .. } => {
            let codes = canonical.map_or(codes.as_ref(), Vec::as_slice);
            codes.iter().map(|&c| u64::try_from(c).ok()).collect()
        }
        ArrayColumn::Time(s) => s.iter().map(|&v| (v != i64::MIN).then_some(v as u64)).collect(),
    })
}

fn times(columns: &HashMap<String, ArrayColumn<'_>>, name: &str) -> Result<Vec<Option<i64>>> {
    let column = columns.get(name).ok_or_else(|| Error::Message(format!("no column '{name}' in input")))?;
    match column {
        ArrayColumn::Integer(s) => match s.iter().find(|v| v.unsigned_abs() >= MAX_TIME) {
            Some(v) => Err(bad_time(name, &format!("has the value {v}"))),
            None => Ok(s.iter().map(|&v| Some(v)).collect()),
        },
        ArrayColumn::Float(s) => s
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    Ok(None)
                } else if v.abs() < 1e15 && v.fract() == 0.0 {
                    Ok(Some(v as i64))
                } else {
                    Err(bad_time(name, &format!("has the value {v}")))
                }
            })
            .collect(),
        ArrayColumn::Bool(_) => Err(bad_time(name, "is true or false")),
        ArrayColumn::Factor { .. } => Err(bad_time(name, "is text")),
        ArrayColumn::Time(_) => Err(bad_time(name, "holds dates")),
    }
}

/// The values of a column to shift.
fn numbers(columns: &HashMap<String, ArrayColumn<'_>>, name: &str) -> Result<Vec<f64>> {
    Ok(match columns.get(name) {
        Some(ArrayColumn::Float(s)) => s.to_vec(),
        Some(ArrayColumn::Integer(s)) => {
            if s.iter().any(|v| v.unsigned_abs() > 1 << 53) {
                return Err(Error::Unsupported(format!("DuckDB must lag the large integers in '{name}'")));
            }
            s.iter().map(|&v| v as f64).collect()
        }
        Some(ArrayColumn::Bool(s)) => s.iter().map(|&v| f64::from(u8::from(v))).collect(),
        Some(_) => return Err(not_numeric(name)),
        None => return Err(Error::Message(format!("no column '{name}' in input"))),
    })
}

/// The lagged columns, with NaN where there is no value.
pub fn shift_in_memory(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
    spec: &mut ModelSpec,
) -> Result<Vec<(String, Vec<f64>)>> {
    let mut prefix = "_omnireg_lag".to_string();
    while columns.keys().any(|c| c.starts_with(&prefix)) {
        prefix.push('_');
    }
    let lags = rewrite(spec, |i| format!("{prefix}{i}"));
    if lags.is_empty() {
        return Ok(Vec::new());
    }
    let panel = spec.panel.clone().ok_or_else(|| missing_panel(&lags[0].terms[0]))?;
    let n = columns.values().next().map_or(0, ArrayColumn::len);
    if let Some((name, _)) = columns.iter().find(|(_, c)| c.len() != n) {
        return Err(Error::Message(format!("column '{name}' does not have the length {n}")));
    }
    let canonical = canonical_factors(host, columns)?;
    let units = unit_keys(columns, &panel.unit, canonical.get(&panel.unit))?;
    let times = times(columns, &panel.time)?;
    let mut rows: Vec<(u64, i64, usize)> = (0..n)
        .filter_map(|i| Some((units[i]?, times[i]?, i)))
        .collect();
    host.check_interrupt()?;
    rows.sort_unstable();
    host.check_interrupt()?;
    let unit_label = |row: usize| match &columns[&panel.unit] {
        ArrayColumn::Float(s) => s[row].to_string(),
        ArrayColumn::Integer(s) | ArrayColumn::Time(s) => s[row].to_string(),
        ArrayColumn::Bool(s) => s[row].to_string(),
        ArrayColumn::Factor { codes, levels } => levels[codes[row] as usize].clone(),
    };
    if let Some(pair) = rows.windows(2).find(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1)) {
        let (_, time, row) = pair[0];
        return Err(duplicate(&panel, &unit_label(row), time));
    }
    if let Some(column) = spec.lp.as_ref().and_then(|lp| lp.clean.as_deref()) {
        let d = numbers(columns, column)?;
        if let Some(value) = d.iter().find(|v| !v.is_nan() && **v != 0.0 && **v != 1.0) {
            return Err(not_clean(column, &format!("has the value {value}")));
        }
        let mut treated = None;
        for &(unit, time, row) in &rows {
            if d[row] == 1.0 {
                treated = Some(unit);
            } else if d[row] == 0.0 && treated == Some(unit) {
                return Err(treatment_ends(column, &panel, &unit_label(row), time));
            }
        }
    }

    let mut out = Vec::with_capacity(lags.len());
    let mut complete = vec![true; n];
    for lag in &lags {
        host.check_interrupt()?;
        let source = numbers(columns, &lag.column)?;
        let mut values = vec![f64::NAN; n];
        // both the rows and their targets are sorted, so one pointer is enough
        let mut at = 0;
        for &(unit, time, row) in &rows {
            let target = (unit, time.saturating_sub(lag.k));
            while at < rows.len() && (rows[at].0, rows[at].1) < target {
                at += 1;
            }
            if at < rows.len() && (rows[at].0, rows[at].1) == target {
                values[row] = source[rows[at].2];
            }
        }
        if !lag.is_optional() {
            complete.iter_mut().zip(&values).for_each(|(c, v)| *c &= v.is_finite());
        }
        out.push((lag.name.clone(), values));
    }
    if n > 0 && !complete.contains(&true) {
        return Err(no_row_left(&lags.iter().filter(|l| !l.is_optional()).collect::<Vec<_>>()));
    }
    Ok(out)
}
