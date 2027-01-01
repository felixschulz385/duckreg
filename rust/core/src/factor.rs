//! Factor variables: `i(f)`, `i(f, x)` and text columns become one regressor per level.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::arrays;
use crate::engine::{as_numbers, as_texts, filtered_source, is_float_type, is_numeric_type};
use crate::host::{Column, Connection, Error, Interrupt, Result};
use crate::spec::{quote_ident, BinaryOp, Expr, ModelSpec, Term};
use crate::vcov::{Averages, FitResultJson};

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
    spec.right_hand_side().any(|t| matches!(t.expr, Expr::Factor { .. } | Expr::Sunab { .. }))
}

/// Most combinations of cohort and time; more mean that a column such as the unit was given.
pub const MAX_PAIRS: usize = 1_000_000;

pub fn too_many_pairs(cohort: &str, time: &str) -> Error {
    Error::Message(format!(
        "'{cohort}' and '{time}' have more than {MAX_PAIRS} combinations; the cohort is the time of the first treatment"
    ))
}

fn infinite(column: &str) -> Error {
    Error::Message(format!(
        "the cohort '{column}' has infinite values; give units that are never treated a time after the last one, such as 9999"
    ))
}

pub fn not_whole(column: &str) -> Error {
    Error::Message(format!("the cohort and the time must be whole numbers, but '{column}' has other values"))
}

fn eq(column: &str, value: i64) -> Expr {
    Expr::Binary { op: BinaryOp::Eq, left: Box::new(Expr::Col(column.into())), right: Box::new(Expr::Num(value as f64)) }
}

fn not_eq(column: &str, value: i64) -> Expr {
    Expr::Binary { op: BinaryOp::Ne, left: Box::new(Expr::Col(column.into())), right: Box::new(Expr::Num(value as f64)) }
}

/// Replace `sunab(cohort, time)` by one 0/1 variable per cohort and relative period, and leave out the
/// cohorts without an untreated row. `etwfe(cohort, time)` has only the periods from the treatment on.
/// `find_pairs` returns the distinct values of both columns, as the bits of numbers, in the rows of the
/// model.
fn expand_sunab(
    spec: &mut ModelSpec,
    find_pairs: impl FnOnce(&ModelSpec, &str, &str) -> Result<HashSet<(u64, u64)>>,
) -> Result<Option<Sunab>> {
    let Some(at) = spec.exogenous.iter().position(|t| matches!(t.expr, Expr::Sunab { .. })) else {
        return Ok(None);
    };
    let Expr::Sunab { cohort, time, ref_p, ref_c } = spec.exogenous[at].expr.clone() else { unreachable!() };
    let function = if ref_p.is_some() { "sunab" } else { "etwfe" };
    let whole = |bits: u64, column: &str| {
        let v = f64::from_bits(bits);
        whole_label(v).map(|_| v as i64).ok_or_else(|| not_whole(column))
    };
    let mut cohorts: BTreeMap<i64, BTreeSet<i64>> = BTreeMap::new();
    for (c, t) in find_pairs(spec, &cohort, &time)? {
        let (c, t) = (whole(c, &cohort)?, whole(t, &time)?);
        cohorts.entry(c).or_default().insert(t - c);
    }
    if cohorts.is_empty() {
        return Err(Error::Message("No observations remain for estimation after filtering/compression.".into()));
    }
    if let Some(c) = ref_c.filter(|c| !cohorts.contains_key(c)) {
        return Err(Error::Message(format!("ref.c={c} is not a value of '{cohort}' in the rows of the model")));
    }

    let mut always = Vec::new();
    let mut treated = BTreeMap::new();
    let mut has_control = false;
    for (c, periods) in cohorts {
        let is_control = Some(c) == ref_c || periods.iter().all(|&e| e < 0);
        if is_control {
            has_control = true;
        } else if periods.iter().all(|&e| e >= 0) {
            always.push(c);
        } else {
            treated.insert(c, periods);
        }
    }
    let mut warnings = Vec::new();
    let mut hint = String::new();
    if !always.is_empty() {
        if always.len() > MAX_TERMS {
            return Err(Error::Message(format!(
                "{} values of '{cohort}' are treated in every row; it must hold the time of the first treatment",
                always.len()
            )));
        }
        let shown: Vec<String> = always.iter().take(5).map(i64::to_string).collect();
        let more = if always.len() > 5 { ", ..." } else { "" };
        warnings.push(format!(
            "{function}() left out the rows of the cohorts {}{more}: they are treated in every period, so there is nothing \
             to compare them with. If a value stands for units that are never treated, name it with ref.c=",
            shown.join(", ")
        ));
        hint = format!(
            ". The rows of {} do not count, because they are treated in every period; if this value stands for units that \
             are never treated, name it instead, as in ref.c={}",
            shown.join(", ") + more,
            always[0]
        );
        for &c in &always {
            let other = not_eq(&cohort, c);
            spec.sample.where_expr = Some(match spec.sample.where_expr.take() {
                Some(w) => Expr::Binary { op: BinaryOp::And, left: Box::new(w), right: Box::new(other) },
                None => other,
            });
        }
    }
    let Some(&last) = treated.keys().last() else {
        return Err(Error::Message(format!(
            "no cohort in '{cohort}' has rows before and after its treatment; '{time}' must be calendar time, such as the \
             year, and not the time relative to the treatment"
        )));
    };
    if !has_control {
        return Err(Error::Message(format!(
            "every cohort in '{cohort}' is treated at some time, so there is no comparison group. Use the last cohort as \
             one and end the sample before its treatment, for example with subset=\"~ {time} < {last}\"{hint}"
        )));
    }
    if let Some(p) = ref_p.filter(|p| !treated.values().any(|periods| periods.contains(p))) {
        return Err(Error::Message(format!(
            "the reference period {p} is not among the relative periods of the treated cohorts; choose another one with \
             ref.p="
        )));
    }

    let mut cells = Vec::new();
    for (&c, periods) in &treated {
        cells.extend(periods.iter().filter(|&&e| ref_p.map_or(e >= 0, |p| e != p)).map(|&e| (e, c)));
    }
    cells.sort_unstable();
    if cells.len() > MAX_TERMS {
        return Err(Error::Message(format!(
            "{function}() would need {} coefficients, one per cohort and relative period, but {MAX_TERMS} are the limit; \
             use fewer periods with subset, or combine cohorts",
            cells.len()
        )));
    }
    let terms = cells.iter().map(|&(e, c)| Term {
        name: format!("{time}::{e}:cohort::{c}"),
        expr: Expr::Binary { op: BinaryOp::Mul, left: Box::new(eq(&cohort, c)), right: Box::new(eq(&time, c + e)) },
    });
    let terms: Vec<Term> = terms.collect();
    // the rows to compare with, by time: counted in the final sample, without singletons
    let mut treated_at: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for (&c, periods) in &treated {
        for e in periods.iter().filter(|&&e| ref_p.is_some() || e >= 0) {
            treated_at.entry(c + e).or_default().push(c);
        }
    }
    spec.controls = treated_at
        .iter()
        .map(|(t, cohorts)| {
            // joined with `and`: nested products would make DuckDB's query grow exponentially
            let others = cohorts.iter().map(|&c| not_eq(&cohort, c)).reduce(|left, right| Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(left),
                right: Box::new(right),
            });
            let others = others.unwrap_or(Expr::Num(1.0));
            Term {
                name: format!("_omnireg_controls:{time}::{t}"),
                expr: Expr::Binary { op: BinaryOp::Mul, left: Box::new(eq(&time, *t)), right: Box::new(others) },
            }
        })
        .collect();
    let names = terms.iter().map(|t| t.name.clone());
    let key = format!("{function}({cohort}, {time})");
    let found = Sunab { key, time, cells: names.zip(cells).collect(), times: treated_at.into_keys().collect(), warnings };
    spec.cells = terms.iter().chain(&spec.controls).map(|t| t.name.clone()).collect();
    spec.exogenous.splice(at..=at, terms);
    Ok(Some(found))
}

/// `sunab()` or `etwfe()` after its expansion.
pub struct Sunab {
    key: String,
    time: String,
    /// The name of each variable with its relative period and cohort.
    cells: Vec<(String, (i64, i64))>,
    /// The times that need a row to compare with.
    times: Vec<i64>,
    warnings: Vec<String>,
}

impl Sunab {
    /// The names of the averages by period.
    fn periods(&self) -> BTreeMap<i64, String> {
        self.cells.iter().map(|(_, (e, _))| (*e, format!("{}::{e}", self.time))).collect()
    }

    fn check_names(&self, spec: &ModelSpec) -> Result<()> {
        match self.periods().into_values().find(|name| spec.exogenous.iter().any(|t| t.name == *name)) {
            Some(name) => Err(Error::Message(format!("two terms of the model have a coefficient '{name}'"))),
            None => Ok(()),
        }
    }

    /// Without an untreated row in a period, a treated cohort would serve as the comparison.
    fn check_controls(&self, rows: &[f64]) -> Result<()> {
        let Some(at) = rows.iter().position(|&n| n <= 0.0) else { return Ok(()) };
        let left_out = "Rows with missing values and units that have one row next to their fixed effect are not in the final sample";
        if rows.iter().all(|&n| n <= 0.0) {
            return Err(Error::Message(format!("no untreated row is left to compare with. {left_out}")));
        }
        let (time, t) = (&self.time, self.times[at]);
        let op = if rows[at..].iter().any(|&n| n > 0.0) { "!=" } else { "<" };
        Err(Error::Message(format!(
            "every row with '{time}' equal to {t} is treated in the final sample, so there is nothing to compare it with; \
             leave such periods out, for example with subset=\"~ {time} {op} {t}\". {left_out}"
        )))
    }

    /// Replace the coefficients of the cohorts and periods by their averages over the rows of each period.
    pub fn average(&self, fit: &mut FitResultJson) -> Result<()> {
        self.check_controls(&fit.cell_rows[self.cells.len()..])?;
        let cells: HashMap<&String, (i64, i64, f64)> =
            self.cells.iter().zip(&fit.cell_rows).map(|((name, (e, c)), n)| (name, (*e, *c, *n))).collect();
        // position in the fit, rows, period and cohort of each cell that was estimated
        let mut kept = Vec::new();
        let mut plain = Vec::new();
        for (i, name) in fit.coef_names.iter().enumerate() {
            match cells.get(name) {
                Some(&(e, c, rows)) => kept.push((i, rows, e, c)),
                None => plain.push((name.clone(), vec![(i, 1.0)])),
            }
        }
        let first = kept.first().map_or(fit.coef_names.len(), |k| k.0);
        let mean = |keep: &dyn Fn(i64, i64) -> bool| -> Vec<(usize, f64)> {
            let found: Vec<(usize, f64)> = kept.iter().filter(|k| keep(k.2, k.3)).map(|k| (k.0, k.1)).collect();
            let total: f64 = found.iter().map(|f| f.1).sum();
            found.into_iter().map(|(i, n)| (i, n / total)).collect()
        };

        let estimated: BTreeSet<i64> = kept.iter().map(|k| k.2).collect();
        let (by_period, lost): (Vec<_>, Vec<_>) = self.periods().into_iter().partition(|(e, _)| estimated.contains(e));
        let by_period = by_period.into_iter().map(|(e, name)| (name, mean(&|p, _| p == e)));
        plain.splice(first..first, by_period);
        let cohorts: BTreeSet<i64> = kept.iter().filter(|k| k.2 >= 0).map(|k| k.3).collect();
        let by_cohort: Vec<_> =
            cohorts.iter().map(|&c| (format!("cohort::{c}"), mean(&|e, k| e >= 0 && k == c))).collect();
        let att = if cohorts.is_empty() { Vec::new() } else { vec![("ATT".to_string(), mean(&|e, _| e >= 0))] };

        let coefficient = |row: &[(usize, f64)]| -> Option<f64> {
            row.iter().map(|&(i, a)| fit.coefficients[i].map(|b| a * b)).sum()
        };
        let covariance = |v: &[Vec<Option<f64>>], left: &[(usize, f64)], right: &[(usize, f64)]| -> Option<f64> {
            left.iter().flat_map(|&(i, a)| right.iter().map(move |&(j, b)| v[i][j].map(|v| a * b * v))).sum()
        };
        let averages = |rows: &[(String, Vec<(usize, f64)>)]| Averages {
            names: rows.iter().map(|r| r.0.clone()).collect(),
            coefficients: rows.iter().map(|r| coefficient(&r.1)).collect(),
            std_errors: fit.vcov.as_ref().map(|v| {
                rows.iter().map(|r| covariance(v, &r.1, &r.1).map(|v| v.max(0.0).sqrt())).collect()
            }),
        };
        let aggregates = BTreeMap::from([("att", averages(&att)), ("cohort", averages(&by_cohort))]);
        let coefficients = plain.iter().map(|r| coefficient(&r.1)).collect();
        let vcov = fit.vcov.as_ref().map(|v| {
            plain.iter().map(|a| plain.iter().map(|b| covariance(v, &a.1, &b.1)).collect()).collect()
        });

        fit.warnings.extend(self.warnings.iter().cloned());
        let dropped: Vec<&str> =
            fit.dropped_collinear.iter().filter(|name| cells.contains_key(name)).map(String::as_str).collect();
        if !dropped.is_empty() {
            fit.warnings.push(format!("the averages of {} leave out the dropped {}", self.key, dropped.join(", ")));
        }
        fit.dropped_collinear.extend(lost.into_iter().map(|(_, name)| name));
        if let Some((exogenous, _)) = &mut fit.expanded {
            let at = exogenous.iter().position(|name| cells.contains_key(name)).unwrap_or(0);
            exogenous.retain(|name| !cells.contains_key(name));
            exogenous.insert(at, self.key.clone());
        }
        fit.coef_names = plain.into_iter().map(|r| r.0).collect();
        fit.coefficients = coefficients;
        fit.vcov = vcov;
        fit.aggregates = aggregates;
        Ok(())
    }
}

/// What the terms of a model were expanded to.
pub struct Expanded {
    /// Each factor term, such as `i(f)`, `i(f, x)` or `sunab(c, t)`, with the names of its coefficients.
    pub terms: BTreeMap<String, Vec<String>>,
    pub sunab: Option<Sunab>,
}

impl Expanded {
    fn new(spec: &ModelSpec, mut terms: BTreeMap<String, Vec<String>>, sunab: Option<Sunab>) -> Result<Self> {
        if let Some(sunab) = &sunab {
            sunab.check_names(spec)?;
            let periods = sunab.periods();
            let before: Vec<String> = periods.range(..0).map(|(_, name)| name.clone()).collect();
            if !before.is_empty() {
                terms.insert("pretrends".into(), before);
            }
            terms.insert(sunab.key.clone(), periods.into_values().collect());
        }
        Ok(Self { terms, sunab })
    }
}

/// Replace every factor by its levels. `is_text` tells whether a source column is text, and
/// `find_levels` returns the levels of a column in the rows of the model. Returns the generated
/// coefficient names of each factor term (`i(f)` or `i(f, x)`).
fn expand(
    spec: &mut ModelSpec,
    sunab: Option<&Sunab>,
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
    let mut n_terms = sunab.map_or(0, |s| s.cells.len());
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
) -> Result<Expanded> {
    let plain = |t: &Term| matches!(t.expr, Expr::Col(_));
    if !has_factors(spec) && !spec.exogenous.iter().chain(&spec.instruments).any(plain) {
        return Expanded::new(spec, BTreeMap::new(), None);
    }
    let sunab = expand_sunab(spec, |spec, cohort, time| {
        let source = filtered_source(conn, relation, all_terms(spec).map(|t| &t.expr), &weighted_rows(spec))?;
        for column in [cohort, time] {
            let dtype = source.types.get(column).ok_or_else(|| Error::Message(format!("no column '{column}' in the data")))?;
            if !is_numeric_type(dtype) || dtype.trim().eq_ignore_ascii_case("BOOLEAN") {
                return Err(not_whole(column));
            }
        }
        let [c, t] = [cohort, time].map(|column| format!("CAST({} AS DOUBLE)", quote_ident(column)));
        if is_float_type(&source.types[cohort]) {
            let found = conn.query(&format!("SELECT CAST(1 AS DOUBLE) FROM {} WHERE isinf({c}) LIMIT 1", source.sql))?;
            if !as_numbers(&found[0])?.is_empty() {
                return Err(infinite(cohort));
            }
        }
        let found = conn.query(&format!(
            "SELECT DISTINCT {c} AS c, {t} AS t FROM {}{} LIMIT {}",
            source.sql,
            source.filter,
            MAX_PAIRS + 1
        ))?;
        let [c, t] = found.as_slice() else { return Ok(HashSet::new()) };
        if as_numbers(c)?.len() > MAX_PAIRS {
            return Err(too_many_pairs(cohort, time));
        }
        let bits = |v: &f64| (v + 0.0).to_bits();
        Ok(as_numbers(c)?.iter().map(bits).zip(as_numbers(t)?.iter().map(bits)).collect())
    })?;
    let source = filtered_source(conn, relation, all_terms(spec).map(|t| &t.expr), &weighted_rows(spec))?;
    let types = &source.types;
    let terms = expand(spec, sunab.as_ref(), |c| types.get(c).is_some_and(|t| is_text_type(t)), |_, columns| {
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
    })?;
    Expanded::new(spec, terms, sunab)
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
) -> Result<Expanded> {
    let sunab = expand_sunab(spec, |spec, cohort, time| {
        let keep = model_rows(host, columns, spec)?;
        if matches!(&columns[cohort], arrays::ArrayColumn::Float(s) if s.iter().any(|v| v.is_infinite())) {
            return Err(infinite(cohort));
        }
        arrays::distinct_pairs(&columns[cohort], &columns[time], &keep, [cohort, time])
    })?;
    let is_text = |c: &str| matches!(columns.get(c), Some(arrays::ArrayColumn::Factor { .. }));
    let terms = expand(spec, sunab.as_ref(), is_text, |spec, names| {
        let keep = model_rows(host, columns, spec)?;
        names.iter().map(|name| checked(arrays::distinct_levels(&columns[name], &keep, name)?, name)).collect()
    })?;
    Expanded::new(spec, terms, sunab)
}

/// Which rows the model can use, before singletons.
fn model_rows(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, arrays::ArrayColumn<'_>>,
    spec: &ModelSpec,
) -> Result<Vec<bool>> {
    let mut seen = HashSet::new();
    let mut used = Vec::new();
    for term in all_terms(spec) {
        let mut found = Vec::new();
        term.expr.collect_columns(&mut found);
        used.extend(found.into_iter().filter(|c| seen.insert(c.to_string())).map(str::to_string));
    }
    arrays::sample_rows(host, columns, &used, weighted_rows(spec).sample.where_expr.as_ref())
}
