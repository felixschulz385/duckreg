use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dependence::{DistSpec, NearSpec};
use crate::host::{Error, Result};

pub const INTERCEPT_MARKER: &str = "_intercept";
pub const NAN_SQL: &str = "CAST('nan' AS DOUBLE)";

#[derive(Debug, Clone, PartialEq)]
pub enum UnaryOp {
    Neg,
    Not,
    Log,
    Log1p,
    Exp,
    Sqrt,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Col(String),
    Str(String),
    Num(f64),
    Sql(String, Vec<String>),
    Cell(Vec<Expr>),
    /// The column `k` periods earlier. `panel` replaces it before anything is evaluated.
    Shift(String, i64),
    /// `i(column, by, ref = reference)`. `factor` replaces it before anything is evaluated.
    Factor { column: String, reference: Option<String>, by: Option<Box<Term>> },
    /// `sunab(cohort, time)`, one variable per cohort and relative period, or `etwfe(cohort, time)`, with
    /// those from the treatment on and without `ref_p`. `factor` replaces it as well.
    Sunab { cohort: String, time: String, ref_p: Option<i64>, ref_c: Option<i64> },
    Unary { op: UnaryOp, arg: Box<Expr> },
    Binary { op: BinaryOp, left: Box<Expr>, right: Box<Expr> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    pub name: String,
    pub expr: Expr,
}

#[derive(Debug, Clone)]
pub struct SampleSpec {
    pub where_expr: Option<Expr>,
    pub singletons: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KFixef {
    Nonnested,
    Full,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GDf {
    Min,
    Conventional,
}

/// The small-sample correction, with the names of `pyfixest` and the definitions of `fixest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ssc {
    pub k_adj: bool,
    pub k_fixef: KFixef,
    #[serde(rename = "G_adj")]
    pub g_adj: bool,
    #[serde(rename = "G_df")]
    pub g_df: GDf,
}

impl Default for Ssc {
    fn default() -> Self {
        Self { k_adj: true, k_fixef: KFixef::Nonnested, g_adj: true, g_df: GDf::Min }
    }
}

impl Ssc {
    pub fn parse(value: Option<Value>) -> Result<Self> {
        value.map_or(Ok(Self::default()), |v| {
            serde_json::from_value(v).map_err(|e| Error::Message(format!("invalid ssc: {e}")))
        })
    }
}

/// Observation weights: `analytic` ones say how precise a row is, the others how many rows it stands for.
#[derive(Debug, Clone)]
pub struct Weights {
    pub term: Term,
    pub analytic: bool,
}

/// Whether the type of weights is the analytic one.
pub fn analytic_weights(kind: &str) -> Result<bool> {
    match kind {
        "aweights" => Ok(true),
        "fweights" => Ok(false),
        _ => Err(Error::Message(format!("weights_type must be 'aweights' or 'fweights', got '{kind}'"))),
    }
}

/// The columns that say which unit and which time a row belongs to.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub unit: String,
    pub time: String,
}

/// Local projections, the outcome `lp(y, horizons, clean=column)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lp {
    /// One per outcome; a fit has one.
    pub horizons: Vec<i64>,
    /// A 0/1 column that stays 1 after the treatment. The sample is then the rows in which a unit is
    /// first treated, and those of units that are still untreated at the horizon.
    pub clean: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub outcomes: Vec<Term>,
    pub exogenous: Vec<Term>,
    /// With these the fit is two-stage least squares.
    pub endogenous: Vec<Term>,
    pub instruments: Vec<Term>,
    /// Parallel mediators, which are regressors of the outcome.
    pub mediators: Vec<Term>,
    /// Set for a mediation model: the last terms of `exogenous` that are controls, the others are
    /// exposures.
    pub n_controls: Option<usize>,
    pub effects: Vec<Term>,
    pub clusters: Vec<Term>,
    /// Cluster terms as lists of names in `clusters`; one single-column term per cluster when omitted in JSON.
    pub dependence: Vec<Vec<String>>,
    /// `near()` in some of these terms; its time is one of `clusters`.
    pub near: Option<NearSpec>,
    /// `dist()` in some of these terms; its columns are among `clusters`.
    pub dist: Option<DistSpec>,
    /// Effects that the user declares to be nested in another variable, which is only checked.
    pub nested: Vec<(String, Term)>,
    pub intercept: bool,
    pub vcov: String,
    pub ssc: Ssc,
    pub weights: Option<Weights>,
    pub sample: SampleSpec,
    pub panel: Option<Panel>,
    pub lp: Option<Lp>,
    /// Names of the 0/1 variables of sunab() or etwfe(), and of `controls`, whose rows the fit counts.
    pub cells: Vec<String>,
    /// One 0/1 variable per time: the rows that sunab() or etwfe() compares with. No regressors.
    pub controls: Vec<Term>,
}

impl ModelSpec {
    pub fn is_iv(&self) -> bool {
        !self.endogenous.is_empty()
    }

    pub fn is_mediation(&self) -> bool {
        self.n_controls.is_some()
    }

    /// The terms that must be numbers.
    pub fn numeric_terms(&self) -> impl Iterator<Item = &Term> {
        self.outcomes.iter().chain(self.right_hand_side()).chain(&self.controls).chain(self.weights.iter().map(|w| &w.term))
    }

    /// Every numeric term but the outcome and the weights.
    pub fn right_hand_side(&self) -> impl Iterator<Item = &Term> {
        self.exogenous.iter().chain(&self.endogenous).chain(&self.instruments).chain(&self.mediators)
    }
}

/// How to compute the fit; the model itself is a `ModelSpec`. Defaults are those of `ols()`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// For data that DuckDB reads.
    pub engine: EngineChoice,
    pub compression: Compression,
    pub seed: i64,
    pub collin_tol: f64,
    pub tolerance: f64,
    /// `None`: as many as the size of the problem suggests.
    pub max_iterations: Option<usize>,
    /// Fixed effects through the group means of the regressors, on balanced panels, instead of
    /// demeaning.
    pub mundlak: bool,
    /// Fit a mediation model in which the last `controls` exogenous terms are controls. Models with
    /// mediators have none by default.
    pub controls: Option<usize>,
    /// On DuckDB: a temporary table with this name keeps the rows of the regression, see
    /// `engine::retain_rows`.
    pub retain: Option<String>,
    /// Rows of the source, if the caller has counted them.
    pub n_rows: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            engine: EngineChoice::Duckdb,
            compression: Compression::Auto,
            seed: 42,
            collin_tol: 1e-12,
            tolerance: 1e-8,
            max_iterations: None,
            mundlak: false,
            controls: None,
            retain: None,
            n_rows: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineChoice {
    /// In memory if the data are small enough.
    Auto,
    Memory,
    Duckdb,
}

/// Whether rows with the same regressors become one row.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    /// Decide on a sample of the rows.
    Auto,
    Never,
    Exact,
    /// Round the regressors to this many digits first.
    Digits(u32),
}

impl Options {
    pub fn from_json(text: &str) -> Result<Self> {
        let out: Self = serde_json::from_str(text)
            .map_err(|e| Error::Message(format!("invalid options: {e}")))?;
        if !(out.collin_tol >= 0.0 && out.tolerance > 0.0) {
            return Err(Error::Message(
                "collin_tol must not be negative and tolerance must be positive".into(),
            ));
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
struct RawTerm {
    name: String,
    expr: Value,
}

#[derive(Deserialize)]
struct RawWeights {
    term: RawTerm,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct RawSampleSpec {
    #[serde(rename = "where")]
    where_expr: Option<Value>,
    #[serde(default = "default_singletons")]
    singletons: String,
}

fn default_singletons() -> String {
    "iterative".to_string()
}

#[derive(Deserialize)]
struct RawModelSpec {
    outcomes: Vec<RawTerm>,
    #[serde(default)]
    exogenous: Vec<RawTerm>,
    #[serde(default)]
    endogenous: Vec<RawTerm>,
    #[serde(default)]
    instruments: Vec<RawTerm>,
    #[serde(default)]
    mediators: Vec<RawTerm>,
    #[serde(default)]
    effects: Vec<RawTerm>,
    #[serde(default)]
    clusters: Vec<RawTerm>,
    #[serde(default)]
    dependence: Option<Vec<Vec<String>>>,
    #[serde(default)]
    near: Option<NearSpec>,
    #[serde(default)]
    dist: Option<DistSpec>,
    #[serde(default)]
    nested: Vec<(String, RawTerm)>,
    #[serde(default = "default_true")]
    intercept: bool,
    #[serde(default = "default_vcov")]
    vcov: String,
    #[serde(default)]
    ssc: Option<Value>,
    #[serde(default)]
    weights: Option<RawWeights>,
    #[serde(default = "default_sample")]
    sample: RawSampleSpec,
    #[serde(default)]
    panel: Option<Panel>,
    #[serde(default)]
    lp: Option<Lp>,
}

fn default_true() -> bool {
    true
}

fn default_vcov() -> String {
    "HC1".to_string()
}

fn default_sample() -> RawSampleSpec {
    RawSampleSpec {
        where_expr: None,
        singletons: default_singletons(),
    }
}

fn parse_expr(val: &Value) -> Result<Expr> {
    let arr = val
        .as_array()
        .ok_or_else(|| Error::Message(format!("expression node must be a JSON array: {val}")))?;
    if arr.is_empty() {
        return Err(Error::Message("expression node array cannot be empty".into()));
    }
    let op = arr[0]
        .as_str()
        .ok_or_else(|| Error::Message(format!("expression op must be a string: {}", arr[0])))?;
    let args = &arr[1..];

    match op {
        "col" => {
            if args.len() != 1 {
                return Err(Error::Message("bad 'col' node".into()));
            }
            let s = args[0]
                .as_str()
                .ok_or_else(|| Error::Message("bad 'col' node: expected string".into()))?;
            Ok(Expr::Col(s.to_string()))
        }
        "str" => {
            if args.len() != 1 {
                return Err(Error::Message("bad 'str' node".into()));
            }
            let s = args[0]
                .as_str()
                .ok_or_else(|| Error::Message("bad 'str' node: expected string".into()))?;
            Ok(Expr::Str(s.to_string()))
        }
        "num" => {
            if args.len() != 1 || args[0].is_boolean() {
                return Err(Error::Message("bad 'num' node".into()));
            }
            let v = args[0]
                .as_f64()
                .ok_or_else(|| Error::Message("bad 'num' node: expected finite number".into()))?;
            if !v.is_finite() {
                return Err(Error::Message("bad 'num' node: non-finite number".into()));
            }
            Ok(Expr::Num(v))
        }
        "sql" => {
            if args.is_empty() {
                return Err(Error::Message("bad 'sql' node: missing SQL text".into()));
            }
            let mut texts = Vec::with_capacity(args.len());
            for a in args {
                let s = a
                    .as_str()
                    .ok_or_else(|| Error::Message("bad 'sql' node: arguments must be strings".into()))?;
                texts.push(s.to_string());
            }
            let sql_text = texts.remove(0);
            Ok(Expr::Sql(sql_text, texts))
        }
        "cell" => {
            if args.is_empty() {
                return Err(Error::Message("bad 'cell' node: needs at least one argument".into()));
            }
            let mut parsed = Vec::with_capacity(args.len());
            for a in args {
                parsed.push(parse_expr(a)?);
            }
            Ok(Expr::Cell(parsed))
        }
        "shift" => {
            let shift = match args {
                [Value::String(column), k] => k.as_i64().map(|k| Expr::Shift(column.clone(), k)),
                _ => None,
            };
            shift.ok_or_else(|| Error::Message("bad 'shift' node".into()))
        }
        "factor" => {
            let [Value::String(column), reference, name, by] = args else {
                return Err(Error::Message("bad 'factor' node".into()));
            };
            let by = match name {
                Value::String(name) => Some(Box::new(Term { name: name.clone(), expr: parse_expr(by)? })),
                _ => None,
            };
            Ok(Expr::Factor { column: column.clone(), reference: reference.as_str().map(str::to_string), by })
        }
        "sunab" => {
            let [Value::String(cohort), Value::String(time), ref_p, ref_c] = args else {
                return Err(Error::Message("bad 'sunab' node".into()));
            };
            Ok(Expr::Sunab { cohort: cohort.clone(), time: time.clone(), ref_p: ref_p.as_i64(), ref_c: ref_c.as_i64() })
        }
        "neg" | "not" | "log" | "log1p" | "exp" | "sqrt" => {
            if args.len() != 1 {
                return Err(Error::Message(format!("wrong arity for unary op '{op}'")));
            }
            let uop = match op {
                "neg" => UnaryOp::Neg,
                "not" => UnaryOp::Not,
                "log" => UnaryOp::Log,
                "log1p" => UnaryOp::Log1p,
                "exp" => UnaryOp::Exp,
                "sqrt" => UnaryOp::Sqrt,
                _ => unreachable!(),
            };
            Ok(Expr::Unary {
                op: uop,
                arg: Box::new(parse_expr(&args[0])?),
            })
        }
        "+" | "-" | "*" | "/" | "^" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "and" | "or" => {
            if args.len() != 2 {
                return Err(Error::Message(format!("wrong arity for binary op '{op}'")));
            }
            let bop = match op {
                "+" => BinaryOp::Add,
                "-" => BinaryOp::Sub,
                "*" => BinaryOp::Mul,
                "/" => BinaryOp::Div,
                "^" => BinaryOp::Pow,
                "==" => BinaryOp::Eq,
                "!=" => BinaryOp::Ne,
                "<" => BinaryOp::Lt,
                "<=" => BinaryOp::Le,
                ">" => BinaryOp::Gt,
                ">=" => BinaryOp::Ge,
                "and" => BinaryOp::And,
                "or" => BinaryOp::Or,
                _ => unreachable!(),
            };
            Ok(Expr::Binary {
                op: bop,
                left: Box::new(parse_expr(&args[0])?),
                right: Box::new(parse_expr(&args[1])?),
            })
        }
        other => Err(Error::Message(format!("unknown expression node '{other}'"))),
    }
}

fn parse_terms(raw: Vec<RawTerm>) -> Result<Vec<Term>> {
    raw.into_iter()
        .map(|t| {
            Ok(Term {
                name: t.name,
                expr: parse_expr(&t.expr)?,
            })
        })
        .collect()
}

pub fn parse_and_validate_spec(spec_json: &str) -> Result<ModelSpec> {
    let raw: RawModelSpec = serde_json::from_str(spec_json)
        .map_err(|e| Error::Message(format!("invalid ModelSpec JSON: {e}")))?;

    if raw.endogenous.is_empty() != raw.instruments.is_empty() {
        return Err(Error::Message(
            "endogenous variables and instruments need each other".into(),
        ));
    }
    if !raw.mediators.is_empty() && !raw.endogenous.is_empty() {
        return Err(Error::Message(
            "mediators cannot be combined with instrumental variables".into(),
        ));
    }
    if raw.outcomes.len() != 1 {
        return Err(Error::Message(format!(
            "expected exactly one outcome, got {}",
            raw.outcomes.len()
        )));
    }

    let vcov = raw.vcov.trim().to_string();
    match vcov.as_str() {
        "iid" | "HC1" | "HC2" | "HC3" | "hetero" => {
            if !raw.clusters.is_empty() {
                return Err(Error::Message(format!(
                    "cluster variable(s) provided with non-clustering vcov '{vcov}'"
                )));
            }
            if raw.dependence.as_ref().is_some_and(|d| !d.is_empty()) {
                return Err(Error::Message(format!(
                    "dependence terms provided with non-clustering vcov '{vcov}'"
                )));
            }
        }
        "CRV1" => {
            if raw.clusters.is_empty() {
                return Err(Error::Message(
                    "CRV1 requires a cluster variable".into(),
                ));
            }
        }
        "none" => {}
        other => {
            return Err(Error::Message(format!(
                "unsupported vcov type '{other}' in omnireg-core"
            )));
        }
    }

    if matches!(vcov.as_str(), "HC2" | "HC3") && !raw.effects.is_empty() {
        return Err(Error::Message(format!(
            "{vcov} standard errors are not supported for regressions with fixed effects."
        )));
    }

    if matches!(vcov.as_str(), "HC2" | "HC3") && !raw.endogenous.is_empty() {
        return Err(Error::Message(format!(
            "{vcov} standard errors are not supported for regressions with instrumental variables."
        )));
    }

    let singletons = raw.sample.singletons;
    if !matches!(singletons.as_str(), "iterative" | "one_pass" | "keep") {
        return Err(Error::Message(format!(
            "singletons must be iterative, one_pass or keep, got '{singletons}'"
        )));
    }

    let outcomes = parse_terms(raw.outcomes)?;
    let exogenous = parse_terms(raw.exogenous)?;
    let endogenous = parse_terms(raw.endogenous)?;
    let instruments = parse_terms(raw.instruments)?;
    let mediators = parse_terms(raw.mediators)?;
    let effects = parse_terms(raw.effects)?;
    // Deduplicate identical effects by name (matching linear.py's dict.fromkeys)
    let mut dedup_effects: Vec<Term> = Vec::with_capacity(effects.len());
    for eff in effects {
        if let Some(prev) = dedup_effects.iter().find(|e| e.name == eff.name) {
            if prev.expr != eff.expr {
                return Err(Error::Message(format!(
                    "effect name '{}' is used for two different expressions",
                    eff.name
                )));
            }
            continue;
        }
        dedup_effects.push(eff);
    }
    let effects = dedup_effects;
    let clusters = parse_terms(raw.clusters)?;
    let dependence = match raw.dependence {
        Some(dep) => {
            if dep.len() > 4 {
                return Err(Error::Message(format!(
                    "Clustering on {} terms is not supported (at most 4 terms).",
                    dep.len()
                )));
            }
            for (i, term) in dep.iter().enumerate() {
                let near = raw.near.as_ref().is_some_and(|n| n.terms.contains(&i));
                if term.is_empty() && !near && !raw.dist.as_ref().is_some_and(|d| d.terms.contains(&i)) {
                    return Err(Error::Message("dependence term cannot be empty".into()));
                }
                for name in term {
                    if !clusters.iter().any(|c| c.name == *name) {
                        return Err(Error::Message(format!(
                            "dependence references unknown cluster '{name}'"
                        )));
                    }
                }
            }
            if vcov == "CRV1" && dep.is_empty() {
                return Err(Error::Message("CRV1 requires a cluster variable".into()));
            }
            dep
        }
        None => clusters.iter().map(|t| vec![t.name.clone()]).collect(),
    };
    if let Some(near) = &raw.near {
        if !clusters.iter().any(|c| c.name == near.time) || near.terms.iter().any(|&i| i >= dependence.len()) {
            return Err(Error::Message("near references an unknown cluster or term".into()));
        }
        if !mediators.is_empty() && vcov != "none" {
            return Err(Error::Unsupported(
                "near(), NW and DK standard errors are not supported yet for mediation models.".into(),
            ));
        }
    }
    if let Some(dist) = &raw.dist {
        let known = |name: &String| clusters.iter().any(|c| c.name == *name);
        if !known(&dist.lat) || !known(&dist.lon) || dist.terms.iter().any(|&i| i >= dependence.len()) {
            return Err(Error::Message("dist references an unknown cluster or term".into()));
        }
        if !mediators.is_empty() && vcov != "none" {
            return Err(Error::Unsupported(
                "dist() and conley standard errors are not supported yet for mediation models.".into(),
            ));
        }
    }
    let (children, parents): (Vec<String>, Vec<RawTerm>) = raw.nested.into_iter().unzip();
    let nested = children.into_iter().zip(parse_terms(parents)?).collect();
    let where_expr = raw.sample.where_expr.as_ref().map(parse_expr).transpose()?;
    let weights = match raw.weights {
        Some(w) => Some(Weights {
            term: Term { name: w.term.name, expr: parse_expr(&w.term.expr)? },
            analytic: analytic_weights(&w.kind)?,
        }),
        None => None,
    };

    let no_regressor = exogenous.is_empty() && endogenous.is_empty() && mediators.is_empty();
    if no_regressor && !effects.is_empty() {
        return Err(Error::Message(
            "fixed effects without a regressor are not supported".into(),
        ));
    }
    if no_regressor && !raw.intercept {
        return Err(Error::Message(
            "model has neither an intercept nor any regressors".into(),
        ));
    }

    let spec = ModelSpec {
        outcomes,
        exogenous,
        endogenous,
        instruments,
        n_controls: (!mediators.is_empty()).then_some(0),
        mediators,
        effects,
        clusters,
        dependence,
        near: raw.near,
        dist: raw.dist,
        nested,
        intercept: raw.intercept,
        vcov,
        ssc: Ssc::parse(raw.ssc)?,
        weights,
        sample: SampleSpec {
            where_expr,
            singletons,
        },
        panel: raw.panel,
        lp: raw.lp,
        cells: Vec::new(),
        controls: Vec::new(),
    };
    crate::panel::check(&spec)?;
    Ok(spec)
}

pub fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

pub fn source_relation_sql(relation: &str) -> String {
    let stripped = relation.trim();
    if stripped.contains('(') || stripped.starts_with('"') {
        relation.to_string()
    } else if stripped.chars().any(|c| c.is_whitespace()) {
        quote_ident(stripped)
    } else {
        relation.to_string()
    }
}

pub fn literal_str(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

pub fn literal_f64(v: f64) -> String {
    if v.is_nan() {
        return NAN_SQL.to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "CAST('inf' AS DOUBLE)".to_string()
        } else {
            "CAST('-inf' AS DOUBLE)".to_string()
        };
    }
    let s = serde_json::to_string(&v).unwrap_or_else(|_| format!("{v:?}"));
    format!("CAST('{s}' AS DOUBLE)")
}

impl Expr {
    pub fn collect_columns<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Col(c) | Expr::Shift(c, _) => out.push(c.as_str()),
            Expr::Sql(_, cols) => {
                for c in cols {
                    out.push(c.as_str());
                }
            }
            Expr::Num(_) | Expr::Str(_) => {}
            Expr::Cell(args) => {
                for a in args {
                    a.collect_columns(out);
                }
            }
            Expr::Factor { column, by, .. } => {
                out.push(column.as_str());
                if let Some(by) = by {
                    by.expr.collect_columns(out);
                }
            }
            Expr::Sunab { cohort, time, .. } => out.extend([cohort.as_str(), time.as_str()]),
            Expr::Unary { arg, .. } => arg.collect_columns(out),
            Expr::Binary { left, right, .. } => {
                left.collect_columns(out);
                right.collect_columns(out);
            }
        }
    }

    pub fn has_sql(&self) -> bool {
        match self {
            Expr::Sql(_, _) => true,
            Expr::Col(_) | Expr::Num(_) | Expr::Str(_) | Expr::Shift(..) | Expr::Sunab { .. } => false,
            Expr::Cell(args) => args.iter().any(Expr::has_sql),
            Expr::Factor { by, .. } => by.as_ref().is_some_and(|by| by.expr.has_sql()),
            Expr::Unary { arg, .. } => arg.has_sql(),
            Expr::Binary { left, right, .. } => left.has_sql() || right.has_sql(),
        }
    }

    pub fn has_expr(&self) -> bool {
        match self {
            Expr::Col(_) | Expr::Num(_) | Expr::Str(_) => false,
            Expr::Cell(args) => args.iter().any(Expr::has_expr),
            _ => true,
        }
    }

    pub fn to_sql(&self) -> String {
        match self {
            Expr::Col(name) => quote_ident(name),
            Expr::Str(s) => literal_str(s),
            Expr::Num(v) => literal_f64(*v),
            Expr::Sql(text, _) => format!("({text})"),
            Expr::Cell(args) => {
                let parts: Vec<String> = args.iter().map(Expr::to_sql).collect();
                let any_null = parts
                    .iter()
                    .map(|p| format!("{p} IS NULL"))
                    .collect::<Vec<_>>()
                    .join(" OR ");
                let fields = parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| format!("f{i} := {p}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("CASE WHEN {any_null} THEN NULL ELSE struct_pack({fields}) END")
            }
            Expr::Factor { .. } | Expr::Sunab { .. } => unreachable!("factors are expanded first"),
            Expr::Shift(..) => unreachable!("shifts are replaced first"),
            Expr::Unary { op, arg } => {
                let p = arg.to_sql();
                if *op == UnaryOp::Not {
                    return format!("(NOT {p})");
                }
                let a = format!("CAST({p} AS DOUBLE)");
                let out = match op {
                    UnaryOp::Neg => format!("(-{a})"),
                    UnaryOp::Log => format!("CASE WHEN {a} > 0 THEN ln({a}) END"),
                    UnaryOp::Log1p => format!("CASE WHEN {a} > -1 THEN ln(1 + {a}) END"),
                    UnaryOp::Exp => format!("exp({a})"),
                    UnaryOp::Sqrt => format!("CASE WHEN {a} >= 0 THEN sqrt({a}) END"),
                    UnaryOp::Not => unreachable!(),
                };
                format!("NULLIF({out}, {NAN_SQL})")
            }
            Expr::Binary { op, left, right } => {
                let l = left.to_sql();
                let r = right.to_sql();
                match op {
                    BinaryOp::Eq => format!("({l} = {r})"),
                    BinaryOp::Ne => format!("({l} <> {r})"),
                    BinaryOp::Lt => format!("({l} < {r})"),
                    BinaryOp::Le => format!("({l} <= {r})"),
                    BinaryOp::Gt => format!("({l} > {r})"),
                    BinaryOp::Ge => format!("({l} >= {r})"),
                    BinaryOp::And => format!("({l} and {r})"),
                    BinaryOp::Or => format!("({l} or {r})"),
                    _ => {
                        let a = format!("CAST({l} AS DOUBLE)");
                        let b = format!("CAST({r} AS DOUBLE)");
                        let out = match op {
                            BinaryOp::Add => format!("({a} + {b})"),
                            BinaryOp::Sub => format!("({a} - {b})"),
                            BinaryOp::Mul => format!("({a} * {b})"),
                            BinaryOp::Div => format!("CASE WHEN {b} <> 0 THEN {a} / {b} END"),
                            BinaryOp::Pow => format!("pow({a}, {b})"),
                            _ => unreachable!(),
                        };
                        format!("NULLIF({out}, {NAN_SQL})")
                    }
                }
            }
        }
    }
}
