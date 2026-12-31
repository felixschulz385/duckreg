//! Factor variables: `i(f)`, `i(f, x)` and text columns become one regressor per level.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::arrays;
use crate::engine::{as_numbers, as_texts, filtered_source, is_numeric_type};
use crate::host::{Column, Connection, Error, Interrupt, Result};
use crate::spec::{quote_ident, BinaryOp, Expr, ModelSpec, Term};

/// Most coefficients from factors in one model. With 400, DuckDB ran out of 13 GB at 1M rows.
pub const MAX_TERMS: usize = 200;

/// The values of a factor, each once, in any order.
pub enum FactorLevels {
    Number(Vec<f64>),
    Bool(Vec<bool>),
    /// Text, and dates as text.
    Text(Vec<String>),
}

impl FactorLevels {
    /// Label and value of each level, ascending.
    fn sorted(self, column: &str) -> Result<Vec<(String, Expr)>> {
        match self {
            Self::Number(mut values) => {
                values.sort_by(f64::total_cmp);
                values
                    .into_iter()
                    .map(|v| {
                        let label = whole_label(v).ok_or_else(|| {
                            Error::Message(format!(
                                "the factor '{column}' has the value {v}, but its values must be whole numbers up to \
                                 2^53; round it or turn it into text"
                            ))
                        })?;
                        Ok((label, Expr::Num(v)))
                    })
                    .collect()
            }
            Self::Bool(mut values) => {
                values.sort_unstable();
                Ok(values.into_iter().map(|v| (v.to_string(), Expr::Num(f64::from(u8::from(v))))).collect())
            }
            Self::Text(mut values) => {
                values.sort_unstable();
                // midnight in every row: a date
                let dates = values.iter().all(|v| is_midnight(v));
                Ok(values
                    .into_iter()
                    .map(|v| (if dates { v[..10].to_string() } else { v.clone() }, Expr::Str(v)))
                    .collect())
            }
        }
    }
}

fn is_midnight(text: &str) -> bool {
    text.len() == 19
        && text.ends_with(" 00:00:00")
        && text.bytes().take(10).enumerate().all(|(i, b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() })
}

/// A whole number that a DOUBLE holds exactly, without decimals.
pub fn whole_label(v: f64) -> Option<String> {
    (v.fract() == 0.0 && v.abs() <= 9_007_199_254_740_992.0).then(|| (v as i64).to_string())
}

fn too_many() -> Error {
    Error::Message(format!(
        "the factors of this model have more than {MAX_TERMS} coefficients; use a fixed effect instead: 'y ~ x | f'"
    ))
}

pub fn has_factors(spec: &ModelSpec) -> bool {
    spec.right_hand_side().any(|t| matches!(t.expr, Expr::Factor { .. }))
}

/// Replace every factor by its levels. `is_text` tells whether a source column is text, and
/// `find_levels` returns the levels of a column in the rows of the model. Returns the generated
/// coefficient names of each factor term (`i(f)` or `i(f, x)`).
fn expand(
    spec: &mut ModelSpec,
    is_text: impl Fn(&str) -> bool,
    find_levels: impl FnOnce(&ModelSpec, &[String]) -> Result<Vec<FactorLevels>>,
) -> Result<BTreeMap<String, Vec<String>>> {
    if !spec.is_mediation() {
        for term in spec.exogenous.iter_mut().chain(&mut spec.instruments) {
            if let Expr::Col(column) = &term.expr {
                if is_text(column) {
                    term.expr = Expr::Factor { column: column.clone(), reference: None, by: None };
                }
            }
        }
    }
    let mut columns: Vec<String> = Vec::new();
    for term in spec.right_hand_side() {
        if let Expr::Factor { column, by, .. } = &term.expr {
            if let Some(Expr::Col(x)) = by.as_ref().map(|by| &by.expr) {
                if is_text(x) {
                    return Err(Error::Unsupported(format!(
                        "'{x}' in '{}' is text, but the second variable of i() must be numeric",
                        term.name
                    )));
                }
            }
            if !columns.contains(column) {
                columns.push(column.clone());
            }
        }
    }
    if columns.is_empty() {
        return Ok(BTreeMap::new());
    }
    if spec.is_mediation() {
        return Err(Error::Unsupported("Factor variables are not supported together with mediators".into()));
    }

    let mut levels = HashMap::new();
    let found = find_levels(spec, &columns)?;
    for (column, found) in columns.into_iter().zip(found) {
        let sorted = found.sorted(&column)?;
        levels.insert(column, sorted);
    }

    // without a constant, one factor keeps all levels
    let mut has_constant = spec.intercept || !spec.effects.is_empty();
    let mut n_terms = 0;
    let mut factor_terms: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for terms in [&mut spec.exogenous, &mut spec.instruments] {
        let mut out: Vec<Term> = Vec::with_capacity(terms.len());
        for term in terms.drain(..) {
            let Expr::Factor { column, reference, by } = &term.expr else {
                out.push(term);
                continue;
            };
            let levels = &levels[column];
            let omitted = match reference {
                Some(label) => Some(levels.iter().position(|(l, _)| l == label).ok_or_else(|| {
                    let known: Vec<&str> = levels.iter().take(5).map(|(l, _)| l.as_str()).collect();
                    let more = if levels.len() > 5 { ", ..." } else { "" };
                    Error::Message(format!(
                        "the reference level '{label}' is not in '{column}', which has the levels {}{more}",
                        known.join(", ")
                    ))
                })?),
                None => (by.is_none() && has_constant).then_some(0),
            };
            if levels.len() <= usize::from(omitted.is_some()) {
                return Err(Error::Message(format!(
                    "the factor '{column}' has no level besides the reference in the rows of the model"
                )));
            }
            has_constant |= by.is_none();
            let key = match by {
                None => format!("i({column})"),
                Some(by) => format!("i({column}, {})", by.name),
            };
            let members = factor_terms.entry(key).or_default();
            for (i, (label, value)) in levels.iter().enumerate() {
                if Some(i) == omitted {
                    continue;
                }
                let mut name = format!("{column}::{label}");
                let mut expr = Expr::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expr::Col(column.clone())),
                    right: Box::new(value.clone()),
                };
                if let Some(by) = by {
                    name = format!("{name}:{}", by.name);
                    expr = Expr::Binary { op: BinaryOp::Mul, left: Box::new(expr), right: Box::new(by.expr.clone()) };
                }
                if !members.contains(&name) {
                    members.push(name.clone());
                }
                // i(f) and i(f, ref = 2) share levels
                if !out.iter().any(|t| t.name == name) {
                    out.push(Term { name, expr });
                    n_terms += 1;
                }
            }
            if n_terms > MAX_TERMS {
                return Err(too_many());
            }
        }
        *terms = out;
    }
    if spec.is_iv() && spec.instruments.len() < spec.endogenous.len() {
        return Err(Error::Message(format!(
            "Number of instruments ({}) must be at least equal to number of endogenous variables ({})",
            spec.instruments.len(),
            spec.endogenous.len()
        )));
    }
    Ok(factor_terms)
}

fn all_terms(spec: &ModelSpec) -> impl Iterator<Item = &Term> {
    let keys = spec.effects.iter().chain(&spec.clusters).chain(spec.nested.iter().map(|(_, parent)| parent));
    spec.numeric_terms().chain(keys)
}

/// The model on the rows that count: those with a weight of zero are left out.
fn weighted_rows(spec: &ModelSpec) -> ModelSpec {
    let mut out = spec.clone();
    if let Some(w) = &spec.weights {
        let binary = |op, left, right| Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        let positive = binary(BinaryOp::Gt, w.term.expr.clone(), Expr::Num(0.0));
        out.sample.where_expr = Some(match out.sample.where_expr.take() {
            Some(condition) => binary(BinaryOp::And, condition, positive),
            None => positive,
        });
    }
    out
}

fn is_text_type(dtype: &str) -> bool {
    let upper = dtype.trim().to_ascii_uppercase();
    upper == "VARCHAR" || upper.starts_with("ENUM(")
}

pub fn expand_in_duckdb(
    conn: &mut dyn Connection,
    relation: &str,
    spec: &mut ModelSpec,
) -> Result<BTreeMap<String, Vec<String>>> {
    let plain = |t: &Term| matches!(t.expr, Expr::Col(_));
    if !has_factors(spec) && !spec.exogenous.iter().chain(&spec.instruments).any(plain) {
        return Ok(BTreeMap::new());
    }
    let source = filtered_source(conn, relation, all_terms(spec).map(|t| &t.expr), &weighted_rows(spec))?;
    let types = &source.types;
    expand(spec, |c| types.get(c).is_some_and(|t| is_text_type(t)), |_, columns| {
        let mut out = Vec::with_capacity(columns.len());
        for column in columns {
            let quoted = quote_ident(column);
            let dtype = types
                .get(column)
                .ok_or_else(|| Error::Message(format!("no column '{column}' in the data")))?
                .trim()
                .to_ascii_uppercase();
            let numeric = is_numeric_type(&dtype);
            if !numeric && !is_text_type(&dtype) && dtype != "DATE" && !is_timestamp(&dtype) {
                return Err(Error::Message(format!("a factor cannot have the type {dtype}, as '{column}' has")));
            }
            let target = if numeric { "DOUBLE" } else { "VARCHAR" };
            let mut found = conn.query(&format!(
                "SELECT DISTINCT CAST({quoted} AS {target}) AS level FROM {}{} LIMIT {}",
                source.sql,
                source.filter,
                MAX_TERMS + 2
            ))?;
            let found = found.pop().unwrap_or(Column::Text(Vec::new()));
            let levels = if dtype == "BOOLEAN" {
                FactorLevels::Bool(as_numbers(&found)?.iter().map(|&v| v != 0.0).collect())
            } else if numeric {
                FactorLevels::Number(as_numbers(&found)?.to_vec())
            } else {
                FactorLevels::Text(as_texts(&found)?.iter().flatten().cloned().collect())
            };
            out.push(checked(levels, column)?);
        }
        Ok(out)
    })
}

fn is_timestamp(dtype: &str) -> bool {
    matches!(dtype, "TIMESTAMP" | "TIMESTAMP_S" | "TIMESTAMP_MS" | "TIMESTAMP_NS")
}

/// A float with decimals gets its own error before the one about the number of levels.
fn checked(levels: FactorLevels, column: &str) -> Result<FactorLevels> {
    let n = match &levels {
        FactorLevels::Number(v) => v.len(),
        FactorLevels::Bool(v) => v.len(),
        FactorLevels::Text(v) => v.len(),
    };
    if n > MAX_TERMS + 1 {
        levels.sorted(column)?;
        return Err(too_many());
    }
    Ok(levels)
}

pub fn expand_in_memory(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, arrays::ArrayColumn<'_>>,
    spec: &mut ModelSpec,
) -> Result<BTreeMap<String, Vec<String>>> {
    let is_text = |c: &str| matches!(columns.get(c), Some(arrays::ArrayColumn::Factor { .. }));
    expand(spec, is_text, |spec, names| {
        let mut seen = HashSet::new();
        let mut used = Vec::new();
        for term in all_terms(spec) {
            let mut found = Vec::new();
            term.expr.collect_columns(&mut found);
            used.extend(found.into_iter().filter(|c| seen.insert(c.to_string())).map(str::to_string));
        }
        let keep = arrays::sample_rows(host, columns, &used, weighted_rows(spec).sample.where_expr.as_ref())?;
        names.iter().map(|name| checked(arrays::distinct_levels(&columns[name], &keep, name)?, name)).collect()
    })
}
