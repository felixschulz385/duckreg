use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize, Serializer};

use crate::factor::whole_label;
use crate::host::{Error, Result};

const MAX_EXPR_DEPTH: usize = 256;

const SQL_RESERVED_WORDS: &[&str] = &[
    "SELECT", "FROM", "WHERE", "GROUP", "ORDER", "BY", "AS", "AND", "OR", "NOT", "NULL", "TRUE",
    "FALSE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "ON", "IN", "IS", "LIKE", "BETWEEN",
    "CASE", "WHEN", "THEN", "ELSE", "END", "HAVING", "LIMIT", "OFFSET", "UNION", "ALL",
    "DISTINCT", "CREATE", "TABLE", "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "INDEX", "VIEW",
    "WITH", "COUNT", "SUM", "AVG", "MIN", "MAX", "CAST",
];

const SPEC_EXTRA_KEYWORDS: &[&str] = &[
    "CURRENT_DATE",
    "CURRENT_TIME",
    "CURRENT_TIMESTAMP",
    "LOCALTIME",
    "LOCALTIMESTAMP",
    "CURRENT_USER",
    "USER",
];

const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if",
    "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
];

fn is_sql_reserved(ident: &str) -> bool {
    let upper = ident.to_ascii_uppercase();
    SQL_RESERVED_WORDS.contains(&upper.as_str())
}

fn is_spec_keyword(ident: &str) -> bool {
    let upper = ident.to_ascii_uppercase();
    SQL_RESERVED_WORDS.contains(&upper.as_str()) || SPEC_EXTRA_KEYWORDS.contains(&upper.as_str())
}

fn is_formula_function(ident: &str) -> bool {
    matches!(
        ident.to_ascii_lowercase().as_str(),
        "log" | "log1p" | "exp" | "sqrt" | "i"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Transform {
    None,
    Log,
    Log1p,
    Exp,
    Sqrt,
}

impl Transform {
    fn as_str(self) -> &'static str {
        match self {
            Transform::None => "none",
            Transform::Log => "log",
            Transform::Log1p => "log1p",
            Transform::Exp => "exp",
            Transform::Sqrt => "sqrt",
        }
    }

    fn from_upper(s: &str) -> Option<Self> {
        match s {
            "LOG" => Some(Transform::Log),
            "LOG1P" => Some(Transform::Log1p),
            "EXP" => Some(Transform::Exp),
            "SQRT" => Some(Transform::Sqrt),
            _ => None,
        }
    }

    fn to_sql(self, expr: &str) -> String {
        match self {
            Transform::None => expr.to_string(),
            Transform::Log => format!("LN({expr})"),
            Transform::Log1p => format!("LN({expr} + 1)"),
            Transform::Exp => format!("EXP({expr})"),
            Transform::Sqrt => format!("SQRT({expr})"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VariableRecord {
    pub name: String,
    pub display_name: String,
    pub sql_name: String,
    pub transform: Transform,
    pub transform_shift: f64,
    pub is_expression: bool,
    /// Set for `i()`, `C()` and interactions in the IV part, which are not read again from `name`.
    #[serde(skip)]
    expr: Option<SpecExpr>,
}

impl VariableRecord {
    fn is_intercept(&self) -> bool {
        self.name == "_intercept"
    }

    fn is_factor(&self) -> bool {
        matches!(self.expr, Some(SpecExpr::Factor { .. } | SpecExpr::Sunab { .. }))
    }

    fn is_sunab(&self) -> bool {
        matches!(self.expr, Some(SpecExpr::Sunab { .. }))
    }

    fn is_expr(&self) -> bool {
        self.is_expression || self.name.starts_with('(')
    }

    fn term_key(&self) -> (&str, Transform, u64, bool) {
        let shift = if self.transform_shift == 0.0 {
            0.0_f64.to_bits()
        } else {
            self.transform_shift.to_bits()
        };
        (&self.name, self.transform, shift, self.is_expr())
    }

    fn sql_expression(&self) -> Result<String> {
        if self.is_intercept() {
            return Ok("1".to_string());
        }
        if self.is_expr() {
            return translate_formula_expression_to_sql(&self.name, 0);
        }
        let base_expr = quote_identifier(&self.name);
        if self.transform == Transform::None {
            return Ok(base_expr);
        }
        let inner = if self.transform_shift != 0.0 {
            format!("({base_expr} + {})", py_float_str(self.transform_shift))
        } else {
            base_expr
        };
        Ok(self.transform.to_sql(&inner))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractionRecord {
    pub name: String,
    pub sql_name: String,
    pub components: Vec<VariableRecord>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MergedFeRecord {
    pub name: String,
    pub sql_name: String,
    pub components: Vec<VariableRecord>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NestedFeRecord {
    pub child_name: String,
    pub child_sql_name: String,
    pub parent_name: String,
    pub parent_sql_name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FormulaRecord {
    pub outcomes: Vec<VariableRecord>,
    pub covariates: Vec<VariableRecord>,
    pub interactions: Vec<InteractionRecord>,
    pub fixed_effects: Vec<VariableRecord>,
    pub merged_fes: Vec<MergedFeRecord>,
    pub endogenous: Vec<VariableRecord>,
    pub instruments: Vec<VariableRecord>,
    pub mediators: Vec<VariableRecord>,
    pub nested_fes: Vec<NestedFeRecord>,
    pub has_intercept: bool,
    /// Set if the outcome is `lp(y, 0:5)`, with one outcome per horizon.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lp: Option<crate::spec::Lp>,
}

// ---------------------------------------------------------------------------
// Python formatting & quoting helpers
// ---------------------------------------------------------------------------

/// Format a string with Python's `repr()` rules so error messages match byte-for-byte.
fn py_repr(s: &str) -> String {
    let has_single = s.contains('\'');
    let has_double = s.contains('"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Format an `f64` following Python's `str(float)` rules.
fn py_float_str(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let sign = if v.is_sign_negative() { "-" } else { "" };
    let abs_str = v.abs().to_string();
    let (int_part, frac_part) = match abs_str.split_once('.') {
        Some((i, f)) => (i, f),
        None => (abs_str.as_str(), ""),
    };

    let (exp, digits_owned): (isize, String) = if int_part != "0" {
        let exp = (int_part.len() as isize) - 1;
        let combined = format!("{int_part}{frac_part}");
        (exp, combined.trim_end_matches('0').to_string())
    } else {
        let zeros = frac_part.bytes().take_while(|&b| b == b'0').count();
        let exp = -((zeros as isize) + 1);
        (exp, frac_part[zeros..].trim_end_matches('0').to_string())
    };

    if !(-4..16).contains(&exp) {
        let mantissa = if digits_owned.len() <= 1 {
            digits_owned
        } else {
            format!("{}.{}", &digits_owned[..1], &digits_owned[1..])
        };
        let exp_sign = if exp >= 0 { '+' } else { '-' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exp.unsigned_abs())
    } else if abs_str.contains('.') {
        format!("{sign}{abs_str}")
    } else {
        format!("{sign}{abs_str}.0")
    }
}

fn needs_quoting(name: &str) -> bool {
    if name.is_empty() {
        return true;
    }
    if name.chars().all(|c| c.is_numeric()) || name.chars().next().is_some_and(|c| c.is_numeric()) {
        return true;
    }
    for ch in name.chars() {
        if !(ch.is_alphanumeric() || ch == '_') {
            return true;
        }
    }
    is_sql_reserved(name)
}

fn quote_identifier(name: &str) -> String {
    if name.starts_with('"') && name.ends_with('"') && name.len() >= 2 {
        return name.to_string();
    }
    if needs_quoting(name) {
        format!("\"{}\"", name.replace('"', "\"\""))
    } else {
        name.to_string()
    }
}

fn make_sql_safe_name(name: &str) -> String {
    if name == "_intercept" {
        return "_intercept".to_string();
    }
    let mut safe = name.to_string();
    for (pat, rep) in [
        ("!=", "_ne_"),
        (">=", "_gte_"),
        ("<=", "_lte_"),
        ("==", "_eq_"),
        (">", "_gt_"),
        ("<", "_lt_"),
        ("=", "_eq_"),
        ("!", "_not_"),
        ("(", "_"),
        (")", "_"),
        ("+", "_"),
        ("-", "_"),
        ("*", "_"),
        (":", "_"),
        (".", "_"),
        (" ", "_"),
        ("^", "_pow_"),
        ("/", "_"),
        (",", "_"),
        (";", "_"),
        ("&", "_and_"),
        ("|", "_or_"),
    ] {
        safe = safe.replace(pat, rep);
    }
    let mut collapsed = String::with_capacity(safe.len());
    let mut prev_underscore = false;
    for ch in safe.chars() {
        if ch == '_' {
            if !prev_underscore && !collapsed.is_empty() {
                collapsed.push('_');
            }
            prev_underscore = true;
        } else {
            collapsed.push(ch);
            prev_underscore = false;
        }
    }
    let trimmed = collapsed.trim_matches('_');
    if trimmed.chars().next().is_some_and(|c| c.is_numeric()) {
        format!("x_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

// ---------------------------------------------------------------------------
// Formula string scanners
// ---------------------------------------------------------------------------

fn contains_bare_i_call(formula: &str) -> bool {
    let mut prev: Option<char> = None;
    for (idx, ch) in formula.char_indices() {
        if ch == 'i' {
            let word_before = prev.is_some_and(|p| p.is_alphanumeric() || p == '_');
            if !word_before {
                let rest = formula[idx + 1..].trim_start();
                if rest.starts_with('(') {
                    return true;
                }
            }
        }
        prev = Some(ch);
    }
    false
}

fn split_terms(expr: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut current = String::new();
    let mut depth: isize = 0;
    for ch in expr.chars() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
        }
        if ch == '+' && depth == 0 {
            if !current.is_empty() {
                terms.push(current.trim().to_string());
                current.clear();
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        terms.push(current.trim().to_string());
    }
    terms
}

fn find_matching_paren(expr: &str, open_byte_idx: usize) -> Option<usize> {
    let mut depth: isize = 0;
    for (offset, ch) in expr[open_byte_idx..].char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 {
                return Some(open_byte_idx + offset);
            }
        }
    }
    None
}

fn strip_trailing_minus_one(term: &str) -> (String, bool) {
    let mut cleaned = term.trim().to_string();
    let mut stripped_any = false;
    while !cleaned.is_empty() {
        let bytes = cleaned.as_bytes();
        // Pattern: `(?<![0-9.][eE])-\s*1(?![A-Za-z0-9_.])\s*$`
        if !bytes.ends_with(b"1") {
            break;
        }
        let mut idx = bytes.len() - 1; // points to '1'
        while idx > 0 && (bytes[idx - 1] as char).is_whitespace() {
            // Note: multi-byte Unicode whitespace is checked via char iteration below if needed
            idx -= 1;
        }
        // Handle potential multi-byte whitespace before '1'
        let before_one = cleaned[..bytes.len() - 1].trim_end();
        let minus_pos = match before_one.strip_suffix('-') {
            Some(prefix) => prefix.len(),
            None => break,
        };
        let prefix = &cleaned[..minus_pos];
        let pb = prefix.as_bytes();
        if pb.len() >= 2 && matches!(pb[pb.len() - 1], b'e' | b'E') && (pb[pb.len() - 2].is_ascii_digit() || pb[pb.len() - 2] == b'.') {
            break;
        }
        let mut depth: isize = 0;
        for ch in prefix.chars() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
            }
        }
        if depth != 0 {
            break;
        }
        cleaned = prefix.trim().to_string();
        stripped_any = true;
    }
    (cleaned, stripped_any)
}

fn strip_no_intercept(cov_string: &str) -> (String, bool) {
    let mut has_intercept = true;
    let mut kept_terms: Vec<String> = Vec::new();
    for raw_term in split_terms(cov_string) {
        let term = raw_term.trim();
        if term.is_empty() {
            continue;
        }
        let (stripped, stripped_minus_one) = strip_trailing_minus_one(term);
        if stripped_minus_one {
            has_intercept = false;
            if !matches!(stripped.as_str(), "" | "0" | "1") {
                kept_terms.push(stripped);
            }
        } else if term == "0" {
            has_intercept = false;
        } else if term == "1" {
            has_intercept = true;
            kept_terms.push("1".to_string());
        } else {
            kept_terms.push(term.to_string());
        }
    }
    if !has_intercept {
        kept_terms.retain(|t| t != "1");
    }
    (kept_terms.join(" + "), has_intercept)
}

fn is_lag_lead(term: &str) -> bool {
    let mut chars = term.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first != 'L' && first != 'F' {
        return false;
    }
    let mut saw_dot = false;
    let mut after_dot = String::new();
    for ch in chars {
        if !saw_dot {
            if ch == '.' {
                saw_dot = true;
            } else if !ch.is_numeric() {
                return false;
            }
        } else {
            if ch == '\n' {
                return false;
            }
            after_dot.push(ch);
        }
    }
    saw_dot && !after_dot.is_empty()
}

fn is_simple_identifier(term: &str) -> bool {
    let mut chars = term.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// Match `^(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)$` (with Python's `\d`).
fn is_shift_number(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    if bytes[i] == b'.' {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    } else if bytes[i].is_ascii_digit() {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    } else {
        return false;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    i == bytes.len()
}

fn parse_inner_expression(expr: &str) -> (String, f64) {
    // Replicates `^(.+?)\s*([+\-])\s*(\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?|\.\d+(?:[eE][+\-]?\d+)?)$`
    let mut prev_non_empty = false;
    for (idx, ch) in expr.char_indices() {
        if !prev_non_empty {
            if ch == '\n' {
                break;
            }
            prev_non_empty = true;
            continue;
        }
        if ch == '\n' {
            break;
        }
        if ch == '+' || ch == '-' {
            let rest = expr[idx + 1..].trim_start();
            if is_shift_number(rest) {
                if let Ok(val) = rest.parse::<f64>() {
                    let var = expr[..idx].trim().to_string();
                    let shift = if ch == '+' { val } else { -val };
                    return (var, shift);
                }
            }
        }
    }
    (expr.to_string(), 0.0)
}

fn make_variable(
    name: String,
    transform: Transform,
    transform_shift: f64,
    display_name: Option<String>,
    is_expression: bool,
) -> VariableRecord {
    let display = display_name.unwrap_or_else(|| {
        if name.starts_with('(') {
            make_sql_safe_name(&name)
        } else if transform != Transform::None {
            if transform_shift != 0.0 {
                let sign = if transform_shift > 0.0 { "+" } else { "" };
                format!("{}({name}{sign}{})", transform.as_str(), py_float_str(transform_shift))
            } else {
                format!("{}({name})", transform.as_str())
            }
        } else {
            name.clone()
        }
    });
    let sql_name = make_sql_safe_name(&display);
    VariableRecord {
        name,
        display_name: display,
        sql_name,
        transform,
        transform_shift,
        is_expression,
        expr: None,
    }
}

fn make_expression_variable(expr: &str) -> VariableRecord {
    let normalized = expr.trim().to_string();
    make_variable(
        normalized.clone(),
        Transform::None,
        0.0,
        Some(normalized),
        true,
    )
}

fn match_transform_call(term: &str) -> Option<(&str, &str)> {
    if !term.ends_with(')') || term.contains('\n') {
        return None;
    }
    let mut func_end = 0;
    for (idx, ch) in term.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            func_end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if func_end == 0 {
        return None;
    }
    if !term[func_end..].starts_with('(') {
        return None;
    }
    if find_matching_paren(term, func_end) == Some(term.len() - 1) {
        Some((&term[..func_end], &term[func_end + 1..term.len() - 1]))
    } else {
        None
    }
}

/// The arguments of a term that is one call of `i()` or `C()`.
fn match_factor_call(term: &str) -> Option<&str> {
    let rest = term.strip_prefix(['i', 'C'])?;
    let open = term.len() - rest.trim_start().len();
    if !term[open..].starts_with('(') || find_matching_paren(term, open) != Some(term.len() - 1) {
        return None;
    }
    Some(&term[open + 1..term.len() - 1])
}

/// Split at commas outside of brackets and quotes.
fn split_arguments(text: &str) -> Vec<&str> {
    let (mut parts, mut start, mut depth, mut quote) = (Vec::new(), 0, 0, None);
    for (i, ch) in text.char_indices() {
        match (quote, ch) {
            (Some(q), _) if q == ch => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(ch),
            (None, '(') => depth += 1,
            (None, ')') => depth -= 1,
            (None, ',') if depth == 0 => {
                parts.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(text[start..].trim());
    parts
}

/// The value of `ref`, as the label of a level.
fn reference_label(text: &str, term: &str) -> Result<String> {
    for quote in ['\'', '"'] {
        if let Some(inner) = text.strip_prefix(quote).and_then(|t| t.strip_suffix(quote)) {
            return Ok(inner.replace(&format!("{quote}{quote}"), &quote.to_string()));
        }
    }
    if text.eq_ignore_ascii_case("true") || text.eq_ignore_ascii_case("false") {
        return Ok(text.to_ascii_lowercase());
    }
    let number: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if let Ok(v) = number.parse::<f64>() {
        return Ok(whole_label(v).unwrap_or(number));
    }
    Err(Error::Unsupported(format!(
        "the reference level in {} must be one number, a text in quotes, or true or false",
        py_repr(term)
    )))
}

/// `i(f)`, `i(f, x)`, both also with `ref = level`.
fn parse_factor(term: &str, inner: &str) -> Result<VariableRecord> {
    let mut positional = Vec::new();
    let mut reference = None;
    for arg in split_arguments(inner) {
        let named = arg.split_once('=').filter(|(name, value)| {
            is_simple_identifier(name.trim()) && !value.starts_with('=')
        });
        match named {
            Some((name, value)) if name.trim() == "ref" && reference.is_none() => {
                reference = Some(reference_label(value.trim(), term)?);
            }
            Some((name, _)) => {
                return Err(Error::Unsupported(format!(
                    "the argument {} in {} is not supported; i() takes a factor, a numeric variable and one 'ref'",
                    py_repr(name.trim()),
                    py_repr(term)
                )))
            }
            None => positional.push(arg),
        }
    }
    if positional.len() > 2 || positional.iter().any(|arg| arg.is_empty()) {
        return Err(Error::Message(format!(
            "Factor variables are written i(f), i(f, x) or i(f, x, ref=level). Got: {}",
            py_repr(term)
        )));
    }
    let SpecExpr::Col(column) = parse_expr_text(positional[0], positional[0], false) else {
        return Err(Error::Message(format!("the factor in {} must be the name of a column", py_repr(term))));
    };
    let by = match positional.get(1) {
        None => None,
        Some(x) if x.starts_with("i.") => {
            return Err(Error::Unsupported(format!(
                "two factors in one term ({}) are not supported; combine them in one column first",
                py_repr(term)
            )))
        }
        Some(x) => {
            let by = parse_one_variable(x)?;
            reject_factors(std::slice::from_ref(&by), "inside another factor")?;
            Some(Box::new(variable_to_term(&by)?))
        }
    };
    let mut out = make_expression_variable(term);
    out.expr = Some(SpecExpr::Factor { column, reference, by });
    Ok(out)
}

/// `sunab(cohort, time)` or `etwfe(cohort, time)`, also with `ref.c = cohort`, and `sunab()` with
/// `ref.p = period`.
fn parse_sunab(term: &str, function: &str, inner: &str) -> Result<VariableRecord> {
    let wrong = || {
        Error::Message(format!(
            "{function}() is written {function}(cohort, time), with the names of two columns. Got: {}",
            py_repr(term)
        ))
    };
    let is_etwfe = function == "etwfe";
    let mut columns = Vec::new();
    let (mut ref_p, mut ref_c) = (None, None);
    for arg in split_arguments(inner) {
        let Some((name, value)) = arg.split_once('=').filter(|(name, _)| is_simple_identifier(name.trim())) else {
            match parse_expr_text(arg, arg, false) {
                SpecExpr::Col(column) if !arg.is_empty() => columns.push(column),
                _ => return Err(wrong()),
            }
            continue;
        };
        let name = name.trim();
        let slot = match name {
            "ref.p" if !is_etwfe => &mut ref_p,
            "ref.c" => &mut ref_c,
            _ => {
                let hint = match name {
                    "att" | "no_agg" => "; the other averages come from aggregate() after the fit",
                    _ if name.starts_with("bin") => "; combine the values in the data first",
                    "ref.p" => "; it compares with all untreated periods",
                    _ => "",
                };
                let takes = if is_etwfe { "the time and 'ref.c'" } else { "the time, 'ref.p' and 'ref.c'" };
                return Err(Error::Unsupported(format!(
                    "the argument {} in {} is not supported; {function}() takes the cohort, {takes}{hint}",
                    py_repr(name),
                    py_repr(term)
                )));
            }
        };
        let number: String = value.chars().filter(|c| !c.is_whitespace()).collect();
        let number = number.parse::<f64>().ok().and_then(whole_label).and_then(|label| label.parse::<i64>().ok());
        let (Some(number), None) = (number, &slot) else {
            return Err(Error::Message(format!("{name} in {} must be one whole number", py_repr(term))));
        };
        *slot = Some(number);
    }
    let Ok([cohort, time]) = <[String; 2]>::try_from(columns) else {
        return Err(wrong());
    };
    let mut out = make_expression_variable(term);
    out.expr = Some(SpecExpr::Sunab { cohort, time, ref_p: (!is_etwfe).then(|| ref_p.unwrap_or(-1)), ref_c });
    Ok(out)
}

fn reject_sunab(variables: &[VariableRecord], place: &str) -> Result<()> {
    match variables.iter().find(|v| v.is_sunab()) {
        Some(v) => Err(Error::Unsupported(format!("{} is not supported {place}", v.name))),
        None => Ok(()),
    }
}

fn reject_factors(variables: &[VariableRecord], place: &str) -> Result<()> {
    reject_sunab(variables, place.split(';').next().unwrap_or(place))?;
    match variables.iter().find(|v| v.is_factor()) {
        Some(v) => Err(Error::Unsupported(format!(
            "Factor variables ({}) are not supported {place}. They can be covariates and instruments.",
            v.name
        ))),
        None => Ok(()),
    }
}

fn parse_single_variable(term: &str) -> Result<VariableRecord> {
    if let Some(inner) = match_factor_call(term) {
        return parse_factor(term, inner);
    }
    if let Some((function @ ("sunab" | "etwfe"), inner)) = match_transform_call(term) {
        return parse_sunab(term, function, inner);
    }
    if let Some(("lp", _)) = match_transform_call(term) {
        return Err(Error::Unsupported(format!("lp() must be the only outcome of the model, got {}", py_repr(term))));
    }
    if contains_bare_i_call(term) {
        return Err(Error::Unsupported(format!(
            "Factor variables with i() cannot be part of an expression ({}). \
             For arithmetic expressions use a capital I(), e.g. I(t > 2).",
            py_repr(term)
        )));
    }
    if is_lag_lead(term) {
        return Err(Error::Unsupported(format!(
            "Lag/lead syntax ({}) is not supported. Write l(x) for a lag and f(x) for a lead, with panel='~ firm + year'.",
            py_repr(term)
        )));
    }

    if let Some((raw_func, raw_inner)) = match_transform_call(term) {
        let func_upper = raw_func.to_ascii_uppercase();
        let inner_expr = raw_inner.trim();
        if func_upper == "I" {
            return Ok(make_expression_variable(inner_expr));
        }
        let Some(transform) = Transform::from_upper(&func_upper) else {
            return Err(Error::Message(format!(
                "Unsupported transform function {} in formula term {}. Supported functions: log, log1p, exp, sqrt, I.",
                py_repr(raw_func),
                py_repr(term)
            )));
        };
        let (raw_var, shift) = parse_inner_expression(inner_expr);
        let var_name = if raw_var == "1" {
            "_intercept".to_string()
        } else {
            raw_var
        };
        if var_name != "_intercept" && !is_simple_identifier(&var_name) {
            return Ok(make_expression_variable(term));
        }
        return Ok(make_variable(var_name, transform, shift, None, false));
    }

    let normalized = if term == "1" { "_intercept" } else { term };
    if normalized != "_intercept" && !is_simple_identifier(normalized) {
        return Ok(make_expression_variable(normalized));
    }
    Ok(make_variable(normalized.to_string(), Transform::None, 0.0, None, false))
}

/// Largest number of shifts in one call, and the largest shift.
const MAX_SHIFTS: i64 = 1000;
const MAX_SHIFT: i64 = 1_000_000_000;

/// Whether the text calls `l()`, `f()` or `d()`, outside of quotes.
pub(crate) fn contains_shift_call(text: &str) -> bool {
    let (mut quote, mut prev) = (None, ' ');
    for (at, ch) in text.char_indices() {
        match quote {
            Some(q) if q == ch => quote = None,
            Some(_) => {}
            None if matches!(ch, '\'' | '"' | '`') => quote = Some(ch),
            None if matches!(ch, 'l' | 'f' | 'd')
                && !(prev.is_alphanumeric() || prev == '_' || prev == '.')
                && text[at + 1..].trim_start().starts_with('(') => return true,
            None => {}
        }
        prev = ch;
    }
    false
}

/// The function and the arguments of a term that is one call of `l()`, `f()` or `d()`.
fn match_shift_call(term: &str) -> Option<(char, &str)> {
    let kind = term.chars().next().filter(|c| matches!(c, 'l' | 'f' | 'd'))?;
    let open = term.len() - term[1..].trim_start().len();
    if !term[open..].starts_with('(') || find_matching_paren(term, open) != Some(term.len() - 1) {
        return None;
    }
    Some((kind, &term[open + 1..term.len() - 1]))
}

/// `2`, `-1`, `1:3`, `-2:2` or `c(1, 3)`.
fn parse_shifts(text: &str, term: &str) -> Result<Vec<i64>> {
    let wrong = || {
        Error::Message(format!(
            "the shift in {} must be whole numbers, such as 2, -1, 1:3 or c(1, 3)",
            py_repr(term)
        ))
    };
    let number = |s: &str| s.trim().parse::<i64>().ok().filter(|k| (-MAX_SHIFT..=MAX_SHIFT).contains(k)).ok_or_else(wrong);
    let list = text.strip_prefix('c').map(str::trim_start).and_then(|t| t.strip_prefix('(')?.strip_suffix(')'));
    let shifts = if let Some(list) = list {
        list.split(',').map(number).collect::<Result<Vec<_>>>()?
    } else if let Some((from, to)) = text.split_once(':') {
        let (from, to) = (number(from)?, number(to)?);
        if (to - from).abs() >= MAX_SHIFTS {
            return Err(wrong());
        }
        if from <= to { (from..=to).collect() } else { (to..=from).rev().collect() }
    } else {
        vec![number(text)?]
    };
    Ok(shifts)
}

/// Shift every column of `expr` by `k` periods; `None` if the expression cannot be shifted.
fn shift_columns(expr: &SpecExpr, k: i64, columns: &mut usize) -> Option<SpecExpr> {
    Some(match expr {
        SpecExpr::Col(c) => {
            *columns += 1;
            SpecExpr::Shift(c.clone(), k)
        }
        SpecExpr::Num(_) | SpecExpr::Str(_) => expr.clone(),
        SpecExpr::Unary(op, arg) => SpecExpr::Unary(op, Box::new(shift_columns(arg, k, columns)?)),
        SpecExpr::Binary(op, left, right) => SpecExpr::Binary(
            op,
            Box::new(shift_columns(left, k, columns)?),
            Box::new(shift_columns(right, k, columns)?),
        ),
        _ => return None,
    })
}

/// The variables of a term: one, or one per shift of `l(x, 1:3)`.
fn parse_variables(term: &str) -> Result<Vec<VariableRecord>> {
    let term = term.trim();
    let Some((kind, arguments)) = match_shift_call(term) else {
        return Ok(vec![parse_single_variable(term)?]);
    };
    let arguments = split_arguments(arguments);
    if arguments.len() > 2 || arguments.iter().any(|a| a.is_empty()) {
        return Err(Error::Message(format!("write {kind}(x) or {kind}(x, k), got {}", py_repr(term))));
    }
    let inner = arguments[0];
    let wrong = || {
        Error::Unsupported(format!(
            "{kind}() takes a numeric column or an expression such as log(x) or I(x*z), got {}",
            py_repr(term)
        ))
    };
    if contains_shift_call(inner) {
        return Err(wrong());
    }
    let variable = parse_single_variable(inner)?;
    if variable.is_intercept() {
        return Err(wrong());
    }
    let expr = variable_to_term(&variable)?.expr;
    // `d` is `x - l(x, k)`, `f` a lag backwards
    let sign = if kind == 'f' { -1 } else { 1 };
    let shifts = match arguments.get(1) {
        Some(text) => parse_shifts(text, term)?,
        None => vec![1],
    };
    let mut out = Vec::with_capacity(shifts.len());
    for k in shifts {
        let mut columns = 0;
        let mut shifted = shift_columns(&expr, sign * k, &mut columns).filter(|_| columns > 0).ok_or_else(wrong)?;
        if kind == 'd' {
            shifted = SpecExpr::Binary("-", Box::new(expr.clone()), Box::new(shifted));
        }
        let name = match arguments.get(1) {
            Some(_) => format!("{kind}({inner}, {k})"),
            None => format!("{kind}({inner})"),
        };
        let mut variable = make_expression_variable(&name);
        variable.expr = Some(shifted);
        out.push(variable);
    }
    Ok(out)
}

/// The same where only one shift is allowed.
fn parse_one_variable(term: &str) -> Result<VariableRecord> {
    let mut variables = parse_variables(term)?;
    if variables.len() != 1 {
        return Err(Error::Unsupported(format!("only one shift is allowed here, got {}", py_repr(term.trim()))));
    }
    Ok(variables.remove(0))
}

/// `lp(y, horizons)` or `lp(y, horizons, clean=treated)`: one outcome `f(y, h) - l(y, 1)` per horizon.
fn parse_lp(term: &str, inner: &str) -> Result<(Vec<VariableRecord>, crate::spec::Lp)> {
    let wrong = || {
        Error::Message(format!(
            "a local projection is written lp(y, 0:5) or lp(y, -3:5, clean=treated), got {}",
            py_repr(term)
        ))
    };
    let arguments = split_arguments(inner);
    let (y, horizons, clean) = match arguments[..] {
        [y, horizons] => (y, horizons, None),
        [y, horizons, clean] => {
            let (_, column) = clean.split_once('=').filter(|(name, _)| name.trim() == "clean").ok_or_else(wrong)?;
            (y, horizons, Some(column.trim()))
        }
        _ => return Err(wrong()),
    };
    let clean_column = match clean.map(|text| parse_expr_text(text, text, false)) {
        None => None,
        Some(SpecExpr::Col(column)) => Some(column),
        Some(_) => return Err(wrong()),
    };
    if y.is_empty() {
        return Err(wrong());
    }
    let mut horizons = parse_shifts(horizons, term)?;
    let mut seen = HashSet::new();
    horizons.retain(|h| *h != -1 && seen.insert(*h));
    if horizons.is_empty() {
        return Err(Error::Message(format!(
            "{} has only the horizon -1, which is the reference and always zero",
            py_repr(term)
        )));
    }
    let base = parse_one_variable(&format!("l({y}, 1)"))?.expr.ok_or_else(wrong)?;
    let mut outcomes = Vec::with_capacity(horizons.len());
    for h in &horizons {
        let lead = parse_one_variable(&format!("f({y}, {h})"))?.expr.ok_or_else(wrong)?;
        let clean = clean.map(|c| format!(", clean={c}")).unwrap_or_default();
        let mut outcome = make_expression_variable(&format!("lp({y}, {h}{clean})"));
        outcome.expr = Some(SpecExpr::Binary("-", Box::new(lead), Box::new(base.clone())));
        outcomes.push(outcome);
    }
    Ok((outcomes, crate::spec::Lp { horizons, clean: clean_column }))
}

fn reject_shifts(text: &str, place: &str) -> Result<()> {
    if contains_shift_call(text) {
        return Err(Error::Unsupported(format!(
            "lags, leads and differences are not supported {place}, got {}",
            py_repr(text)
        )));
    }
    Ok(())
}

fn parse_variable_list(var_string: &str) -> Result<Vec<VariableRecord>> {
    let mut out = Vec::new();
    for term in split_terms(var_string) {
        let t = term.trim();
        if !t.is_empty() {
            out.push(parse_one_variable(t)?);
        }
    }
    Ok(out)
}

fn match_via_call(term: &str) -> Option<&str> {
    if !term.ends_with(')') || term.contains('\n') || !term.is_char_boundary(3) {
        return None;
    }
    if !term[..3].eq_ignore_ascii_case("via") {
        return None;
    }
    let rest = term[3..].trim_start();
    if !rest.starts_with('(') {
        return None;
    }
    let inner = &rest[1..rest.len() - 1];
    if inner.is_empty() {
        return None;
    }
    Some(inner)
}

fn split_top_level(s: &str, sep: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut depth: isize = 0;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = s[i..].chars().next().expect("valid char boundary");
        let ch_len = ch.len_utf8();
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
        }
        let is_double_colon = sep == ':'
            && ch == ':'
            && ((i + 1 < bytes.len() && bytes[i + 1] == b':') || (i > 0 && bytes[i - 1] == b':'));
        if depth == 0 && ch == sep && !is_double_colon {
            parts.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(ch);
        }
        i += ch_len;
    }
    parts.push(current.trim().to_string());
    parts
}

type TermKey = (String, Transform, u64, bool);

fn owned_key(v: &VariableRecord) -> TermKey {
    let (n, t, s, e) = v.term_key();
    (n.to_string(), t, s, e)
}

/// The columns that one term stands for, each as the variables to multiply: `x*z` gives x, z and
/// x:z. Leaves out what is in `seen`, where the order of the variables does not count.
fn expand_term(term: &str, seen: &mut HashSet<BTreeSet<TermKey>>) -> Result<Vec<Vec<VariableRecord>>> {
    let mut groups = Vec::new();
    for group in split_top_level(term, '*') {
        groups.push(split_top_level(&group, ':'));
    }
    let interacted = groups.len() > 1 || groups[0].len() > 1;
    if interacted && groups.iter().flatten().any(|name| name.is_empty()) {
        return Err(Error::Message(format!(
            "An interaction needs a variable on both sides of ':' and '*'; got {}",
            py_repr(term)
        )));
    }
    if groups.len() > 10 {
        return Err(Error::Message(format!(
            "'*' can join at most 10 variables, because it adds all their interactions; got {}",
            py_repr(term)
        )));
    }
    if !interacted {
        // `l(x, 1:3)` is several terms
        let found = parse_variables(&groups[0][0])?;
        return Ok(found.into_iter().filter(|v| seen.insert(BTreeSet::from([owned_key(v)]))).map(|v| vec![v]).collect());
    }
    let mut variables: Vec<Vec<VariableRecord>> = Vec::new();
    for group in &groups {
        let mut parsed = Vec::with_capacity(group.len());
        for name in group {
            let mut found = parse_variables(name)?;
            if found.len() != 1 {
                return Err(Error::Unsupported(format!(
                    "a variable in ':' and '*' can have one shift only; write the interactions of {} out",
                    py_repr(name)
                )));
            }
            parsed.append(&mut found);
        }
        variables.push(parsed);
    }
    let mut keys = HashSet::new();
    for var in variables.iter().flatten() {
        reject_factors(std::slice::from_ref(var), "in an interaction; write i(f, x) instead of i(f):x")?;
        if !keys.insert(owned_key(var)) {
            return Err(Error::Message(format!(
                "{} appears twice in the interaction {}; write I(x^2) for the square of x",
                py_repr(&var.display_name),
                py_repr(term)
            )));
        }
    }
    // each subset of the parts joined by '*', lower orders first, as in R
    let mut subsets: Vec<usize> = (1..1 << variables.len()).collect();
    subsets.sort_by_key(|subset| subset.count_ones());
    let mut out = Vec::new();
    for subset in subsets {
        let parts = variables.iter().enumerate().filter(|(i, _)| subset >> i & 1 == 1);
        let product: Vec<VariableRecord> = parts.flat_map(|(_, group)| group.clone()).collect();
        if seen.insert(product.iter().map(owned_key).collect()) {
            out.push(product);
        }
    }
    Ok(out)
}

fn interaction_name(components: &[VariableRecord]) -> String {
    components.iter().map(|v| v.display_name.as_str()).collect::<Vec<_>>().join(":")
}

fn interaction_sql_name(components: &[VariableRecord]) -> String {
    components.iter().map(|v| v.sql_name.as_str()).collect::<Vec<_>>().join("_x_")
}

fn interaction_expr(components: &[VariableRecord]) -> Result<SpecExpr> {
    let mut factors = components.iter().map(|v| Ok(variable_to_term(v)?.expr));
    let first = factors.next().expect("an interaction has variables")?;
    factors.try_fold(first, |product, expr| Ok(SpecExpr::Binary("*", Box::new(product), Box::new(expr?))))
}

#[allow(clippy::type_complexity)]
fn parse_covariates_with_interactions(
    cov_string: &str,
) -> Result<(Vec<VariableRecord>, Vec<InteractionRecord>, Vec<VariableRecord>)> {
    let mut covariates = Vec::new();
    let mut interactions = Vec::new();
    let mut mediators = Vec::new();
    let mut seen = HashSet::new();

    for raw_term in split_terms(cov_string) {
        let term = raw_term.trim();
        if term.is_empty() {
            continue;
        }
        if let Some(inner) = match_via_call(term) {
            for med_name in split_top_level(inner, ',') {
                if !med_name.is_empty() {
                    let var = parse_one_variable(&med_name)?;
                    if seen.insert(BTreeSet::from([owned_key(&var)])) {
                        mediators.push(var);
                    }
                }
            }
            continue;
        }
        for mut components in expand_term(term, &mut seen)? {
            if components.len() == 1 {
                covariates.append(&mut components);
            } else {
                interactions.push(InteractionRecord {
                    name: interaction_name(&components),
                    sql_name: interaction_sql_name(&components),
                    components,
                });
            }
        }
    }

    // Deduplicate interaction display names
    let mut used: HashSet<String> = HashSet::new();
    for inter in &mut interactions {
        let base = inter.name.clone();
        let mut candidate = base.clone();
        let mut suffix = 2usize;
        while used.contains(&candidate) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        used.insert(candidate.clone());
        inter.name = candidate;
    }

    Ok((covariates, interactions, mediators))
}

fn parse_fixed_effects(
    fe_string: &str,
) -> Result<(Vec<VariableRecord>, Vec<MergedFeRecord>, Vec<NestedFeRecord>)> {
    let mut fixed_effects = Vec::new();
    let mut merged_fes = Vec::new();
    let mut nested_fes = Vec::new();

    for raw_term in split_terms(fe_string) {
        let term = raw_term.trim();
        if term.is_empty() {
            continue;
        }
        reject_shifts(term, "in fixed effects")?;
        if term.contains("%in%") {
            let parts: Vec<&str> = term.split("%in%").map(str::trim).collect();
            if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
                return Err(Error::Message(format!(
                    "Nested FE syntax must be exactly 'child %in% parent'. Got: {}",
                    py_repr(term)
                )));
            }
            let child = parse_single_variable(parts[0])?;
            let parent = parse_single_variable(parts[1])?;
            nested_fes.push(NestedFeRecord {
                child_name: child.name.clone(),
                child_sql_name: child.sql_name.clone(),
                parent_name: parent.name.clone(),
                parent_sql_name: parent.sql_name.clone(),
            });
            fixed_effects.push(child);
            continue;
        }
        if term.contains('*') {
            return Err(Error::Message(format!(
                "Merged FE syntax in the FE segment now uses '^' instead of '*'. Replace {} with {}.",
                py_repr(term),
                py_repr(&term.replace('*', "^"))
            )));
        }
        if term.contains('^') {
            let parts: Vec<&str> = term.split('^').map(str::trim).collect();
            let mut components = Vec::with_capacity(parts.len());
            for p in parts {
                components.push(parse_single_variable(p)?);
            }
            let merged_name = components
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>()
                .join("_");
            let merged_sql_name = components
                .iter()
                .map(|c| c.sql_name.as_str())
                .collect::<Vec<_>>()
                .join("_");
            merged_fes.push(MergedFeRecord {
                name: merged_name,
                sql_name: merged_sql_name,
                components,
            });
        } else {
            fixed_effects.push(parse_single_variable(term)?);
        }
    }

    Ok((fixed_effects, merged_fes, nested_fes))
}

/// One side of the IV part. An interaction becomes one variable with the product as expression.
fn parse_iv_side(text: &str) -> Result<Vec<VariableRecord>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for term in split_terms(text) {
        if term.is_empty() {
            continue;
        }
        for mut components in expand_term(&term, &mut seen)? {
            if components.len() == 1 {
                out.append(&mut components);
            } else {
                let mut var = make_expression_variable(&interaction_name(&components));
                var.expr = Some(interaction_expr(&components)?);
                out.push(var);
            }
        }
    }
    Ok(out)
}

/// `d ~ z1 + z2`, with or without parentheses around it.
fn parse_instruments(iv_string: &str) -> Result<(Vec<VariableRecord>, Vec<VariableRecord>)> {
    let s = iv_string.trim();
    let wrapped = s.starts_with('(') && find_matching_paren(s, 0) == Some(s.len() - 1);
    let inner = if wrapped { &s[1..s.len() - 1] } else { s };
    let (endog_part, inst_part) = match inner.split_once('~') {
        Some((endog, inst)) if !inst.contains('~') => (endog.trim(), inst.trim()),
        _ => {
            return Err(Error::Message(format!(
                "The IV part is written 'endog ~ inst1 + inst2', as in 'y ~ x | fe | endog ~ inst'. Got: {}",
                py_repr(s)
            )))
        }
    };
    if endog_part.is_empty() || inst_part.is_empty() {
        return Err(Error::Message(format!(
            "IV specification requires both endogenous variables and instruments.  Got: {}",
            py_repr(s)
        )));
    }
    let endogenous = parse_iv_side(endog_part)?;
    let instruments = parse_iv_side(inst_part)?;
    reject_factors(&endogenous, "as endogenous variables")?;
    // the number of levels is not known yet
    let has_factor = instruments.iter().any(|v| v.is_factor());
    if instruments.len() < endogenous.len() && !has_factor {
        return Err(Error::Message(format!(
            "Number of instruments ({}) must be at least equal to number of endogenous variables ({})",
            instruments.len(),
            endogenous.len()
        )));
    }
    Ok((endogenous, instruments))
}

#[derive(Eq, PartialEq, Hash)]
enum AllocKey {
    Var(String, Transform, u64, bool),
    Inter(String),
    Mfe(String),
}

fn deduplicate_sql_names(formula: &mut FormulaRecord) {
    let mut assigned_sql: HashMap<AllocKey, String> = HashMap::new();
    let mut used_sql_names: HashSet<String> = HashSet::new();

    let mut alloc = |key: AllocKey, base_sql_name: &str| -> String {
        if let Some(existing) = assigned_sql.get(&key) {
            return existing.clone();
        }
        let mut candidate = base_sql_name.to_string();
        let mut suffix = 2usize;
        while used_sql_names.contains(&candidate) {
            candidate = format!("{base_sql_name}_{suffix}");
            suffix += 1;
        }
        used_sql_names.insert(candidate.clone());
        assigned_sql.insert(key, candidate.clone());
        candidate
    };

    let dedup_var = |v: &mut VariableRecord, alloc: &mut dyn FnMut(AllocKey, &str) -> String| {
        let (n, t, s, e) = v.term_key();
        let new_sql = alloc(AllocKey::Var(n.to_string(), t, s, e), &v.sql_name);
        v.sql_name = new_sql;
    };

    for v in &mut formula.outcomes {
        dedup_var(v, &mut alloc);
    }
    for v in &mut formula.covariates {
        dedup_var(v, &mut alloc);
    }
    for inter in &mut formula.interactions {
        for v in &mut inter.components {
            dedup_var(v, &mut alloc);
        }
        let base_sql = interaction_sql_name(&inter.components);
        inter.sql_name = alloc(AllocKey::Inter(inter.name.clone()), &base_sql);
    }
    for v in &mut formula.fixed_effects {
        dedup_var(v, &mut alloc);
    }
    for mfe in &mut formula.merged_fes {
        for c in &mut mfe.components {
            dedup_var(c, &mut alloc);
        }
        let base_sql = mfe
            .components
            .iter()
            .map(|c| c.sql_name.as_str())
            .collect::<Vec<_>>()
            .join("_");
        mfe.sql_name = alloc(AllocKey::Mfe(mfe.name.clone()), &base_sql);
    }
    for v in &mut formula.endogenous {
        dedup_var(v, &mut alloc);
    }
    for v in &mut formula.instruments {
        dedup_var(v, &mut alloc);
    }
    for v in &mut formula.mediators {
        dedup_var(v, &mut alloc);
    }
    for n in &mut formula.nested_fes {
        let zero_bits = 0.0_f64.to_bits();
        n.child_sql_name = alloc(
            AllocKey::Var(
                n.child_name.clone(),
                Transform::None,
                zero_bits,
                n.child_name.starts_with('('),
            ),
            &n.child_sql_name,
        );
        n.parent_sql_name = alloc(
            AllocKey::Var(
                n.parent_name.clone(),
                Transform::None,
                zero_bits,
                n.parent_name.starts_with('('),
            ),
            &n.parent_sql_name,
        );
    }
}

pub fn parse_formula_record(formula: &str) -> Result<FormulaRecord> {
    if !formula.contains('~') {
        return Err(Error::Message(
            "Formula must contain '~' separator".to_string(),
        ));
    }

    let (lhs, rhs) = formula.split_once('~').expect("checked '~'");
    let (outcomes, lp) = match match_transform_call(lhs.trim()) {
        Some(("lp", inner)) => parse_lp(lhs.trim(), inner).map(|(outcomes, lp)| (outcomes, Some(lp)))?,
        _ => (parse_variable_list(lhs.trim())?, None),
    };
    reject_factors(&outcomes, "as the outcome")?;

    let mut parts: Vec<&str> = rhs.split('|').map(str::trim).collect();
    if parts.len() == 2 && parts[1].contains('~') {
        parts.insert(1, "0"); // y ~ x | d ~ z has no fixed effects
    }
    if parts.len() > 4 {
        return Err(Error::Message(
            "Formula can have at most 4 parts separated by |".to_string(),
        ));
    }

    let mut has_intercept = true;
    let mut cov_string = parts[0].to_string();
    if !cov_string.is_empty() {
        (cov_string, has_intercept) = strip_no_intercept(&cov_string);
    }

    let (covariates, mut interactions, mediators) = if !cov_string.is_empty() {
        parse_covariates_with_interactions(&cov_string)?
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    if !mediators.is_empty() {
        reject_factors(&mediators, "as mediators")?;
        reject_factors(&covariates, "together with mediators")?;
    }

    let (fixed_effects, merged_fes, nested_fes) = if parts.len() > 1 && parts[1] != "0" {
        parse_fixed_effects(parts[1])?
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    for effects in merged_fes.iter().map(|m| &m.components).chain([&fixed_effects]) {
        reject_factors(effects, "as fixed effects; write the name alone, as in 'y ~ x | f'")?;
    }

    let (endogenous, instruments) = if parts.len() > 2 && !matches!(parts[2], "" | "0") {
        parse_instruments(parts[2])?
    } else {
        (Vec::new(), Vec::new())
    };
    reject_sunab(&instruments, "as an instrument")?;
    if !endogenous.is_empty() {
        reject_sunab(&covariates, "in a model with instruments")?;
    }
    if covariates.iter().filter(|v| v.is_sunab()).count() > 1 {
        return Err(Error::Unsupported("a model can have one sunab() or etwfe() only".into()));
    }
    if lp.is_some() {
        if !mediators.is_empty() {
            return Err(Error::Unsupported("lp() is not supported together with via()".into()));
        }
        reject_sunab(&covariates, "together with lp(); both are event studies")?;
    }
    // an endogenous interaction is no control, as for single variables in model_spec
    fn variables(name: &str) -> BTreeSet<&str> {
        name.split(':').collect()
    }
    interactions.retain(|i| endogenous.iter().all(|v| variables(&v.display_name) != variables(&i.name)));

    if !has_intercept
        && covariates.is_empty()
        && interactions.is_empty()
        && endogenous.is_empty()
        && fixed_effects.is_empty()
        && merged_fes.is_empty()
    {
        return Err(Error::Message(
            "Formula has no regressors and no intercept.".to_string(),
        ));
    }

    if parts.len() > 3 && !matches!(parts[3], "" | "0") {
        return Err(Error::Message(
            "Cluster variables are no longer supported in the 4th pipe segment. \
             Use vcov='~ cluster_var' instead."
                .to_string(),
        ));
    }

    let mut record = FormulaRecord {
        outcomes,
        covariates,
        interactions,
        fixed_effects,
        merged_fes,
        endogenous,
        instruments,
        mediators,
        nested_fes,
        has_intercept,
        lp,
    };
    deduplicate_sql_names(&mut record);
    Ok(record)
}

pub fn parse_formula(formula: &str) -> Result<String> {
    let record = parse_formula_record(formula)?;
    serde_json::to_string(&record)
        .map_err(|e| Error::Message(format!("failed to serialize formula: {e}")))
}

// ---------------------------------------------------------------------------
// SQL translation & source column collection for raw SQL fallback
// ---------------------------------------------------------------------------

fn rfind_power(expr: &str) -> Option<usize> {
    let bytes = expr.as_bytes();
    let mut last = None;
    let mut i = 0;
    let mut in_quote = false;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if in_quote && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                i += 2;
                continue;
            }
            in_quote = !in_quote;
        } else if bytes[i] == b'^' && !in_quote {
            last = Some(i);
        }
        i += 1;
    }
    last
}

fn find_power_operand_start(expr: &str, mut pos: isize) -> usize {
    let bytes = expr.as_bytes();
    while pos >= 0 {
        let idx = pos as usize;
        // Walk back to start of UTF-8 char
        let ch_start = floor_char_boundary(expr, idx);
        let ch = expr[ch_start..].chars().next().expect("char");
        if ch.is_whitespace() {
            pos = ch_start as isize - 1;
        } else {
            break;
        }
    }
    if pos < 0 {
        return 0;
    }
    let pos_u = floor_char_boundary(expr, pos as usize);
    if bytes[pos_u] == b')' {
        let mut depth = 1isize;
        let mut p = pos_u as isize - 1;
        while p >= 0 && depth > 0 {
            if bytes[p as usize] == b')' {
                depth += 1;
            } else if bytes[p as usize] == b'(' {
                depth -= 1;
            }
            p -= 1;
        }
        let mut start = (p + 1) as usize;
        while start > 0 {
            let prev_start = floor_char_boundary(expr, start - 1);
            let ch = expr[prev_start..start].chars().next().expect("char");
            if ch.is_alphanumeric() || ch == '.' || ch == '_' {
                start = prev_start;
            } else {
                break;
            }
        }
        return start;
    }

    let mut start = pos_u + expr[pos_u..].chars().next().expect("char").len_utf8();
    while start > 0 {
        let prev_start = floor_char_boundary(expr, start - 1);
        let ch = expr[prev_start..start].chars().next().expect("char");
        if ch.is_alphanumeric() || ch == '.' || ch == '_' {
            start = prev_start;
        } else {
            break;
        }
    }
    start
}

fn find_power_operand_end(expr: &str, mut pos: usize) -> usize {
    let bytes = expr.as_bytes();
    let n = bytes.len();
    while pos < n {
        let ch = expr[pos..].chars().next().expect("char");
        if ch.is_whitespace() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    if pos >= n {
        return n;
    }
    if bytes[pos] == b'-' {
        pos += 1;
        while pos < n {
            let ch = expr[pos..].chars().next().expect("char");
            if ch.is_whitespace() {
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if pos >= n {
            return n;
        }
    }
    if bytes[pos] == b'(' {
        return find_matching_paren(expr, pos).map_or(n, |c| c + 1);
    }
    while pos < n {
        let ch = expr[pos..].chars().next().expect("char");
        if ch.is_alphanumeric() || ch == '.' || ch == '_' {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut j = pos;
    while j < n {
        let ch = expr[j..].chars().next().expect("char");
        if ch.is_whitespace() {
            j += ch.len_utf8();
        } else {
            break;
        }
    }
    if j < n && bytes[j] == b'(' {
        return find_matching_paren(expr, j).map_or(n, |c| c + 1);
    }
    pos
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn translate_supported_functions(expr: &str, depth: usize) -> Result<String> {
    if depth > MAX_EXPR_DEPTH {
        return Err(Error::Message(
            "Formula expression nesting exceeds maximum depth".to_string(),
        ));
    }
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    let bytes = expr.as_bytes();
    while i < bytes.len() {
        let ch = expr[i..].chars().next().expect("char");
        if ch.is_alphabetic() || ch == '_' {
            let start = i;
            i += ch.len_utf8();
            while i < bytes.len() {
                let c = expr[i..].chars().next().expect("char");
                if c.is_alphanumeric() || c == '_' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            let func_name = &expr[start..i];
            let mut j = i;
            while j < bytes.len() {
                let c = expr[j..].chars().next().expect("char");
                if c.is_whitespace() {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            if j < bytes.len() && bytes[j] == b'(' {
                if let Some(close_idx) = find_matching_paren(expr, j) {
                    let lower = func_name.to_ascii_lowercase();
                    if is_formula_function(&lower) {
                        let inner = translate_formula_expression_to_sql(
                            &expr[j + 1..close_idx],
                            depth + 1,
                        )?;
                        let translated = if lower == "i" {
                            format!("({inner})")
                        } else {
                            let tf = Transform::from_upper(&func_name.to_ascii_uppercase())
                                .expect("formula func");
                            tf.to_sql(&format!("({inner})"))
                        };
                        out.push_str(&translated);
                        i = close_idx + 1;
                        continue;
                    }
                }
            }
            out.push_str(func_name);
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn replace_eq_eq(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'=' && bytes[i + 1] == b'=' {
            let prev_ok = i == 0 || !matches!(bytes[i - 1], b'!' | b'<' | b'>' | b'=');
            let next_ok = i + 2 >= bytes.len() || bytes[i + 2] != b'=';
            if prev_ok && next_ok {
                out.push('=');
                i += 2;
                continue;
            }
        }
        let ch = s[i..].chars().next().expect("char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn translate_formula_expression_to_sql(expr: &str, depth: usize) -> Result<String> {
    let mut sql = replace_eq_eq(&translate_supported_functions(expr, depth)?);
    while let Some(idx) = rfind_power(&sql) {
        let left_start = find_power_operand_start(&sql, idx as isize - 1);
        let right_end = find_power_operand_end(&sql, idx + 1);
        let left = sql[left_start..idx].trim();
        let right = sql[idx + 1..right_end].trim();
        if left.is_empty() || right.is_empty() {
            return Err(Error::Message(format!(
                "Invalid power expression: {}",
                py_repr(&sql)
            )));
        }
        sql = format!("{}POW({left}, {right}){}", &sql[..left_start], &sql[right_end..]);
    }
    Ok(sql)
}

fn collect_source_columns(expr: &str) -> Vec<String> {
    // Strip single-quoted SQL string literals `'(?:''|[^'])*'`
    let bytes = expr.as_bytes();
    let mut stripped = String::with_capacity(expr.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            let mut j = i + 1;
            let mut closed = false;
            while j < bytes.len() {
                if bytes[j] == b'\'' {
                    if j + 1 < bytes.len() && bytes[j + 1] == b'\'' {
                        j += 2;
                        continue;
                    }
                    j += 1;
                    closed = true;
                    break;
                }
                j += 1;
            }
            if closed {
                stripped.push(' ');
                i = j;
                continue;
            }
        }
        let ch = expr[i..].chars().next().expect("char");
        stripped.push(ch);
        i += ch.len_utf8();
    }

    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut cols: HashSet<String> = HashSet::new();
    let sb = stripped.as_bytes();
    let mut pos = 0;
    while pos < sb.len() {
        let ch = stripped[pos..].chars().next().expect("char");
        let prev_is_word = if pos == 0 {
            false
        } else {
            let ps = floor_char_boundary(&stripped, pos - 1);
            stripped[ps..pos].chars().next().is_some_and(is_word)
        };
        if !prev_is_word && (ch.is_ascii_alphabetic() || ch == '_') {
            let start = pos;
            pos += 1;
            while pos < sb.len() && (sb[pos].is_ascii_alphanumeric() || sb[pos] == b'_') {
                pos += 1;
            }
            let next_is_word = if pos >= sb.len() {
                false
            } else {
                stripped[pos..].chars().next().is_some_and(is_word)
            };
            if !next_is_word {
                let ident = &stripped[start..pos];
                if !is_sql_reserved(ident) && !is_formula_function(ident) {
                    cols.insert(ident.to_string());
                }
            }
        } else {
            pos += ch.len_utf8();
        }
    }
    let mut sorted: Vec<String> = cols.into_iter().collect();
    sorted.sort();
    sorted
}

// ---------------------------------------------------------------------------
// Recursive-descent expression parser (matches Python `ast` + `spec._parse`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SpecNum {
    Int(u64),
    Float(f64),
}

impl Serialize for SpecNum {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            SpecNum::Int(v) => serializer.serialize_u64(*v),
            SpecNum::Float(v) => serializer.serialize_f64(*v),
        }
    }
}

#[derive(Debug, Clone)]
enum SpecExpr {
    Col(String),
    Str(String),
    Num(SpecNum),
    Sql(String, Vec<String>),
    Cell(Vec<SpecExpr>),
    /// The column `k` periods earlier.
    Shift(String, i64),
    Factor { column: String, reference: Option<String>, by: Option<Box<SpecTerm>> },
    /// `sunab()`, or `etwfe()` if `ref_p` is missing.
    Sunab { cohort: String, time: String, ref_p: Option<i64>, ref_c: Option<i64> },
    Unary(&'static str, Box<SpecExpr>),
    Binary(&'static str, Box<SpecExpr>, Box<SpecExpr>),
}

impl SpecExpr {
    fn is_pow(&self) -> bool {
        matches!(self, SpecExpr::Binary("^", _, _))
    }

    fn has_shift(&self) -> bool {
        match self {
            SpecExpr::Shift(..) => true,
            SpecExpr::Unary(_, arg) => arg.has_shift(),
            SpecExpr::Binary(_, left, right) => left.has_shift() || right.has_shift(),
            SpecExpr::Factor { by, .. } => by.as_ref().is_some_and(|by| by.expr.has_shift()),
            _ => false,
        }
    }
}

impl Serialize for SpecExpr {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        match self {
            SpecExpr::Col(c) => {
                let mut seq = serializer.serialize_seq(Some(2))?;
                seq.serialize_element("col")?;
                seq.serialize_element(c)?;
                seq.end()
            }
            SpecExpr::Str(s) => {
                let mut seq = serializer.serialize_seq(Some(2))?;
                seq.serialize_element("str")?;
                seq.serialize_element(s)?;
                seq.end()
            }
            SpecExpr::Num(n) => {
                let mut seq = serializer.serialize_seq(Some(2))?;
                seq.serialize_element("num")?;
                seq.serialize_element(n)?;
                seq.end()
            }
            SpecExpr::Sql(text, cols) => {
                let mut seq = serializer.serialize_seq(Some(2 + cols.len()))?;
                seq.serialize_element("sql")?;
                seq.serialize_element(text)?;
                for c in cols {
                    seq.serialize_element(c)?;
                }
                seq.end()
            }
            SpecExpr::Cell(args) => {
                let mut seq = serializer.serialize_seq(Some(1 + args.len()))?;
                seq.serialize_element("cell")?;
                for a in args {
                    seq.serialize_element(a)?;
                }
                seq.end()
            }
            SpecExpr::Shift(c, k) => ("shift", c, k).serialize(serializer),
            SpecExpr::Factor { column, reference, by } => {
                let by = by.as_ref().map(|by| (&by.name, &by.expr));
                ("factor", column, reference, by.map(|b| b.0), by.map(|b| b.1)).serialize(serializer)
            }
            SpecExpr::Sunab { cohort, time, ref_p, ref_c } => {
                ("sunab", cohort, time, ref_p, ref_c).serialize(serializer)
            }
            SpecExpr::Unary(op, arg) => {
                let mut seq = serializer.serialize_seq(Some(2))?;
                seq.serialize_element(op)?;
                seq.serialize_element(arg)?;
                seq.end()
            }
            SpecExpr::Binary(op, left, right) => {
                let mut seq = serializer.serialize_seq(Some(3))?;
                seq.serialize_element(op)?;
                seq.serialize_element(left)?;
                seq.serialize_element(right)?;
                seq.end()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Int(u64),
    Float(f64),
    Plus,
    Minus,
    Star,
    Slash,
    Pow,
    EqEq,
    NotEq,
    Lt,
    LtE,
    Gt,
    GtE,
    LParen,
    RParen,
    Comma,
    And,
    Or,
    Not,
    /// `%in%`
    In,
    Eof,
}

struct Unsupported;

/// The text after the quote at `open`, and the position behind the closing quote. `\\` escapes a quote or itself.
fn quoted(source: &str, open: usize) -> std::result::Result<(String, usize), Unsupported> {
    let quote = source.as_bytes()[open] as char;
    let mut out = String::new();
    let mut chars = source[open + 1..].char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            _ if c == quote => return Ok((out, open + 1 + at + 1)),
            '\\' => match chars.next() {
                Some((_, c @ ('\\' | '\'' | '"' | '`'))) => out.push(c),
                _ => return Err(Unsupported),
            },
            _ => out.push(c),
        }
    }
    Err(Unsupported)
}

/// `formula`: the operators, quotes and names of R in a subset formula, and any word as a column name.
fn tokenize_expr(text: &str, formula: bool) -> std::result::Result<Vec<Tok>, Unsupported> {
    let source = text.trim();
    if source.is_empty() {
        return Err(Unsupported);
    }
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut toks = Vec::new();
    let mut i = 0;
    let mut paren_depth: usize = 0;

    while i < n {
        let ch = source[i..].chars().next().expect("char");
        if ch == '\n' || ch == '\r' {
            if paren_depth == 0 && !formula {
                return Err(Unsupported);
            }
            i += ch.len_utf8();
            continue;
        }
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }

        match bytes[i] {
            b'&' if formula => {
                toks.push(Tok::And);
                i += 1;
            }
            b'|' if formula => {
                toks.push(Tok::Or);
                i += 1;
            }
            b'!' if formula && bytes.get(i + 1) != Some(&b'=') => {
                toks.push(Tok::Not);
                i += 1;
            }
            b'%' if formula && source[i..].starts_with("%in%") => {
                toks.push(Tok::In);
                i += 4;
            }
            quote @ (b'\'' | b'"' | b'`') if formula => {
                let (value, end) = quoted(source, i)?;
                toks.push(if quote == b'`' { Tok::Ident(value) } else { Tok::Str(value) });
                i = end;
            }
            b'(' => {
                paren_depth += 1;
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.checked_sub(1).ok_or(Unsupported)?;
                toks.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            b'/' => {
                if i + 1 < n && bytes[i + 1] == b'/' {
                    return Err(Unsupported);
                }
                toks.push(Tok::Slash);
                i += 1;
            }
            b'^' => {
                toks.push(Tok::Pow);
                i += 1;
            }
            b'*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    toks.push(Tok::Pow);
                    i += 2;
                } else {
                    toks.push(Tok::Star);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::EqEq);
                    i += 2;
                } else {
                    return Err(Unsupported);
                }
            }
            b'!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::NotEq);
                    i += 2;
                } else {
                    return Err(Unsupported);
                }
            }
            b'<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::LtE);
                    i += 2;
                } else if i + 1 < n && bytes[i + 1] == b'<' {
                    return Err(Unsupported);
                } else {
                    toks.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::GtE);
                    i += 2;
                } else if i + 1 < n && bytes[i + 1] == b'>' {
                    return Err(Unsupported);
                } else {
                    toks.push(Tok::Gt);
                    i += 1;
                }
            }
            b'\'' => {
                let start = i + 1;
                let mut j = start;
                let mut closed = false;
                while j < n {
                    match bytes[j] {
                        b'\'' => {
                            closed = true;
                            break;
                        }
                        b'\\' | b'\n' | b'\r' => return Err(Unsupported),
                        _ => j += 1,
                    }
                }
                if !closed {
                    return Err(Unsupported);
                }
                let val = source[start..j].to_string();
                i = j + 1;
                // Adjacent string literals (`'a' 'b'`, `'it''s'`) are rejected
                let rest = source[i..].trim_start();
                if rest.starts_with('\'') || rest.starts_with('"') {
                    return Err(Unsupported);
                }
                toks.push(Tok::Str(val));
            }
            b'"' => return Err(Unsupported),
            b'0'..=b'9' | b'.' => {
                let start = i;
                let mut has_dot = false;
                let mut has_exp = false;
                if bytes[i] == b'.' {
                    has_dot = true;
                    i += 1;
                    let digit_start = i;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digit_start {
                        return Err(Unsupported);
                    }
                } else {
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i < n && bytes[i] == b'.' {
                        has_dot = true;
                        i += 1;
                        while i < n && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
                if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                    has_exp = true;
                    i += 1;
                    if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_digits = i;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_digits {
                        return Err(Unsupported);
                    }
                }
                // Reject suffixes like `1_000`, `0x10`, `1j`, `2x`, while matching Python 3.12 allowing `1and x` / `1or x`
                if i < n {
                    let next = source[i..].chars().next().expect("char");
                    let followed_by_kw = ["and", "or"].iter().any(|kw| {
                        source[i..].starts_with(kw)
                            && source[i + kw.len()..]
                                .chars()
                                .next()
                                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
                    });
                    if !followed_by_kw && (next.is_alphanumeric() || next == '_' || next == '.') {
                        return Err(Unsupported);
                    }
                }
                let seg = &source[start..i];
                if has_dot || has_exp {
                    let val = seg.parse::<f64>().map_err(|_| Unsupported)?;
                    if !val.is_finite() {
                        return Err(Unsupported);
                    }
                    toks.push(Tok::Float(val));
                } else {
                    // Python 3 forbids leading zeros on non-zero decimal ints (`01`, not `00`)
                    if seg.len() > 1 && seg.starts_with('0') && seg.bytes().any(|b| b != b'0') {
                        return Err(Unsupported);
                    }
                    let val = seg.parse::<u64>().map_err(|_| Unsupported)?;
                    toks.push(Tok::Int(val));
                }
            }
            _ => {
                if !(ch.is_alphabetic() || ch == '_') {
                    return Err(Unsupported);
                }
                let start = i;
                i += ch.len_utf8();
                while i < n {
                    let c = source[i..].chars().next().expect("char");
                    if c.is_alphanumeric() || c == '_' || (formula && c == '.') {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                let ident = &source[start..i];
                // Reject string prefixes like `r'a'`, `f'a'`, `b'a'`
                if i < n && (bytes[i] == b'\'' || bytes[i] == b'"') {
                    return Err(Unsupported);
                }
                match ident {
                    "and" => toks.push(Tok::And),
                    "or" => toks.push(Tok::Or),
                    "not" => toks.push(Tok::Not),
                    "TRUE" | "True" if formula => toks.push(Tok::Int(1)),
                    "FALSE" | "False" if formula => toks.push(Tok::Int(0)),
                    _ if formula => toks.push(Tok::Ident(ident.to_string())),
                    _ => {
                        if PYTHON_KEYWORDS.contains(&ident) || is_spec_keyword(ident) {
                            return Err(Unsupported);
                        }
                        toks.push(Tok::Ident(ident.to_string()));
                    }
                }
            }
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct ExprParser<'a> {
    toks: &'a [Tok],
    pos: usize,
    is_subset: bool,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn parse_or(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        if depth > MAX_EXPR_DEPTH {
            return Err(Unsupported);
        }
        let mut left = self.parse_and(depth)?;
        while matches!(self.peek(), Tok::Or) {
            self.bump();
            let right = self.parse_and(depth)?;
            left = SpecExpr::Binary("or", Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        let mut left = self.parse_not(depth)?;
        while matches!(self.peek(), Tok::And) {
            self.bump();
            let right = self.parse_not(depth)?;
            left = SpecExpr::Binary("and", Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_not(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        if depth > MAX_EXPR_DEPTH {
            return Err(Unsupported);
        }
        if matches!(self.peek(), Tok::Not) {
            self.bump();
            let arg = self.parse_not(depth + 1)?;
            Ok(SpecExpr::Unary("not", Box::new(arg)))
        } else {
            self.parse_cmp(depth)
        }
    }

    fn cmp_op(tok: &Tok) -> Option<&'static str> {
        match tok {
            Tok::EqEq => Some("=="),
            Tok::NotEq => Some("!="),
            Tok::Lt => Some("<"),
            Tok::LtE => Some("<="),
            Tok::Gt => Some(">"),
            Tok::GtE => Some(">="),
            _ => None,
        }
    }

    fn parse_cmp(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        let left = self.parse_add(depth)?;
        if let Some(op) = Self::cmp_op(self.peek()) {
            self.bump();
            let right = self.parse_add(depth)?;
            // Reject chained comparisons (`1 < x < 2`)
            if Self::cmp_op(self.peek()).is_some() {
                return Err(Unsupported);
            }
            return Ok(SpecExpr::Binary(op, Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_add(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        let mut left = self.parse_mul(depth)?;
        loop {
            let op = match self.peek() {
                Tok::Plus => "+",
                Tok::Minus => "-",
                _ => break,
            };
            self.bump();
            let right = self.parse_mul(depth)?;
            left = SpecExpr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_mul(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        let mut left = self.parse_in(depth)?;
        loop {
            let op = match self.peek() {
                Tok::Star => "*",
                Tok::Slash => "/",
                _ => break,
            };
            self.bump();
            let right = self.parse_in(depth)?;
            left = SpecExpr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// `x %in% c(1, 2)` as `x == 1 or x == 2`
    fn parse_in(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        let left = self.parse_unary(depth)?;
        if !matches!(self.peek(), Tok::In) {
            return Ok(left);
        }
        self.bump();
        let mut tests = Vec::new();
        let list = matches!(self.peek(), Tok::Ident(name) if name == "c");
        if list {
            self.bump();
            if !matches!(self.bump(), Tok::LParen) {
                return Err(Unsupported);
            }
        }
        loop {
            let value = self.parse_unary(depth + 1)?;
            let literal = match &value {
                SpecExpr::Unary("neg", arg) => matches!(**arg, SpecExpr::Num(_)),
                other => matches!(other, SpecExpr::Num(_) | SpecExpr::Str(_)),
            };
            if !literal {
                return Err(Unsupported);
            }
            tests.push(SpecExpr::Binary("==", Box::new(left.clone()), Box::new(value)));
            if !list {
                break;
            }
            match self.bump() {
                Tok::Comma => {}
                Tok::RParen => break,
                _ => return Err(Unsupported),
            }
        }
        // in pairs, so that a long list does not become a deeply nested expression
        while tests.len() > 1 {
            let mut rest = tests.into_iter();
            tests = Vec::new();
            while let Some(a) = rest.next() {
                tests.push(match rest.next() {
                    Some(b) => SpecExpr::Binary("or", Box::new(a), Box::new(b)),
                    None => a,
                });
            }
        }
        tests.pop().ok_or(Unsupported)
    }

    fn parse_unary(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        if depth > MAX_EXPR_DEPTH {
            return Err(Unsupported);
        }
        if matches!(self.peek(), Tok::Minus) {
            self.bump();
            let arg = self.parse_unary(depth + 1)?;
            if self.is_subset && arg.is_pow() {
                return Err(Unsupported);
            }
            return Ok(SpecExpr::Unary("neg", Box::new(arg)));
        }
        self.parse_pow(depth)
    }

    fn parse_pow(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        if depth > MAX_EXPR_DEPTH {
            return Err(Unsupported);
        }
        let left = self.parse_primary(depth)?;
        if matches!(self.peek(), Tok::Pow) {
            self.bump();
            let right = self.parse_unary(depth + 1)?;
            if self.is_subset && (left.is_pow() || right.is_pow()) {
                return Err(Unsupported);
            }
            return Ok(SpecExpr::Binary("^", Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_primary(&mut self, depth: usize) -> std::result::Result<SpecExpr, Unsupported> {
        if depth > MAX_EXPR_DEPTH {
            return Err(Unsupported);
        }
        match self.bump() {
            Tok::Ident(name) => {
                if matches!(self.peek(), Tok::LParen) {
                    let lower = name.to_ascii_lowercase();
                    let func_op: &'static str = match lower.as_str() {
                        "log" => {
                            if self.is_subset {
                                return Err(Unsupported);
                            }
                            "log"
                        }
                        "log1p" => "log1p",
                        "exp" => "exp",
                        "sqrt" => "sqrt",
                        _ => return Err(Unsupported),
                    };
                    self.bump(); // '('
                    let arg = self.parse_or(depth + 1)?;
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                    }
                    if !matches!(self.bump(), Tok::RParen) {
                        return Err(Unsupported);
                    }
                    return Ok(SpecExpr::Unary(func_op, Box::new(arg)));
                }
                Ok(SpecExpr::Col(name))
            }
            Tok::Str(s) => Ok(SpecExpr::Str(s)),
            Tok::Int(v) => Ok(SpecExpr::Num(SpecNum::Int(v))),
            Tok::Float(v) => Ok(SpecExpr::Num(SpecNum::Float(v))),
            Tok::LParen => {
                let inner = self.parse_or(depth + 1)?;
                if !matches!(self.bump(), Tok::RParen) {
                    return Err(Unsupported);
                }
                Ok(inner)
            }
            _ => Err(Unsupported),
        }
    }
}

fn parse_expr_text(text: &str, sql: &str, is_subset: bool) -> SpecExpr {
    if text.contains('#') || text.contains("--") {
        return SpecExpr::Sql(sql.to_string(), Vec::new());
    }
    let Ok(toks) = tokenize_expr(text, false) else {
        return SpecExpr::Sql(sql.to_string(), Vec::new());
    };
    let mut parser = ExprParser {
        toks: &toks,
        pos: 0,
        is_subset,
    };
    match parser.parse_or(0) {
        Ok(expr) if matches!(parser.peek(), Tok::Eof) => expr,
        _ => SpecExpr::Sql(sql.to_string(), Vec::new()),
    }
}

/// The condition in `subset`: a formula such as `~ year >= 2000 & state != "CA"`, or SQL text.
fn parse_subset(text: &str) -> Result<SpecExpr> {
    // SQL text is looked at when the model is fitted, see `panel::check`
    let Some(formula) = text.trim_start().strip_prefix('~') else {
        return Ok(parse_expr_text(text, text, true));
    };
    reject_shifts(text, "in subset")?;
    let parsed = tokenize_expr(formula, true).and_then(|toks| {
        let mut parser = ExprParser { toks: &toks, pos: 0, is_subset: false };
        let expr = parser.parse_or(0)?;
        if matches!(parser.peek(), Tok::Eof) { Ok(expr) } else { Err(Unsupported) }
    });
    parsed.map_err(|Unsupported| {
        Error::Message(format!(
            "cannot read the subset formula {}. It can contain columns, numbers, text in quotes, == != < <= > >=, \
             & | !, %in% c(1, 2), + - * / ^, log(), log1p(), exp() and sqrt(). \
             Write any other condition as SQL text, without '~'",
            py_repr(text)
        ))
    })
}

// ---------------------------------------------------------------------------
// model_spec: FormulaRecord -> ModelSpec JSON
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ModelSpecOptions {
    vcov: String,
    ssc: Option<serde_json::Value>,
    weights: Option<String>,
    weights_type: String,
    subset: Option<String>,
    singletons: String,
    panel: Option<String>,
}

impl Default for ModelSpecOptions {
    fn default() -> Self {
        Self {
            vcov: "HC1".to_string(),
            ssc: None,
            weights: None,
            weights_type: "aweights".to_string(),
            subset: None,
            singletons: "iterative".to_string(),
            panel: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct SpecTerm {
    name: String,
    expr: SpecExpr,
}

#[derive(Serialize)]
struct SpecWeights {
    term: SpecTerm,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Serialize)]
struct SpecSample {
    #[serde(rename = "where")]
    where_expr: Option<SpecExpr>,
    singletons: String,
}

#[derive(Serialize)]
struct ModelSpecJson {
    outcomes: Vec<SpecTerm>,
    exogenous: Vec<SpecTerm>,
    endogenous: Vec<SpecTerm>,
    instruments: Vec<SpecTerm>,
    mediators: Vec<SpecTerm>,
    effects: Vec<SpecTerm>,
    clusters: Vec<SpecTerm>,
    dependence: Vec<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    near: Option<crate::dependence::NearSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dist: Option<crate::dependence::DistSpec>,
    nested: Vec<(String, SpecTerm)>,
    intercept: bool,
    vcov: String,
    ssc: crate::spec::Ssc,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights: Option<SpecWeights>,
    sample: SpecSample,
    #[serde(skip_serializing_if = "Option::is_none")]
    panel: Option<crate::spec::Panel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lp: Option<crate::spec::Lp>,
}

fn variable_to_term(var: &VariableRecord) -> Result<SpecTerm> {
    let expr = if let Some(expr) = &var.expr {
        expr.clone()
    } else if var.is_expr() {
        let sql = var.sql_expression()?;
        let parsed = parse_expr_text(&var.name, &sql, false);
        match parsed {
            SpecExpr::Sql(sql_text, _) => SpecExpr::Sql(sql_text, collect_source_columns(&var.name)),
            other => other,
        }
    } else {
        let mut expr = SpecExpr::Col(var.name.clone());
        if var.transform != Transform::None {
            if var.transform_shift != 0.0 {
                expr = SpecExpr::Binary(
                    "+",
                    Box::new(expr),
                    Box::new(SpecExpr::Num(SpecNum::Float(var.transform_shift))),
                );
            }
            expr = SpecExpr::Unary(var.transform.as_str(), Box::new(expr));
        }
        expr
    };
    Ok(SpecTerm {
        name: var.display_name.clone(),
        expr,
    })
}

/// The term in `weights`, such as `~ pop`, `~ log(pop)` or `pop`.
fn parse_weights(text: &str) -> Result<SpecTerm> {
    let wrong = || {
        Error::Message(format!(
            "weights must be one numeric column or a transformation of one, such as '~ pop' or '~ log(pop)', got {}",
            py_repr(text)
        ))
    };
    reject_shifts(text, "in weights")?;
    let term = text.trim();
    let term = term.strip_prefix('~').unwrap_or(term);
    if term.contains('~') {
        return Err(wrong());
    }
    let parsed = parse_formula_record(&format!("_weights_ ~ {term}")).map_err(|_| wrong())?;
    let mut terms = parsed.covariates.iter().filter(|v| !v.is_intercept());
    let (Some(var), None) = (terms.next(), terms.next()) else {
        return Err(wrong());
    };
    let others = parsed.interactions.len()
        + parsed.fixed_effects.len()
        + parsed.merged_fes.len()
        + parsed.endogenous.len()
        + parsed.instruments.len()
        + parsed.mediators.len();
    let term = variable_to_term(var)?;
    if others > 0 || !parsed.has_intercept || var.is_factor() {
        return Err(wrong());
    }
    Ok(term)
}

/// `~ firm + year`: the unit, then the time.
pub(crate) fn parse_panel(text: &str) -> Result<crate::spec::Panel> {
    let column = |part: &str| {
        let part = part.trim();
        match part.strip_prefix('`').and_then(|p| p.strip_suffix('`')) {
            Some(name) => (!name.is_empty() && !name.contains('`')).then(|| name.to_string()),
            None => is_simple_identifier(part).then(|| part.to_string()),
        }
    };
    let found = text.trim().strip_prefix('~').and_then(|rest| {
        let (unit, time) = rest.split_once('+')?;
        Some((column(unit)?, column(time)?))
    });
    match found {
        Some((unit, time)) if unit != time => Ok(crate::spec::Panel { unit, time }),
        _ => Err(Error::Message(format!(
            "panel names two columns, the unit and then the time, as in '~ firm + year', got {}",
            py_repr(text)
        ))),
    }
}

pub fn model_spec(formula: &str, options_json: &str) -> Result<String> {
    let options: ModelSpecOptions = if options_json.trim().is_empty() {
        ModelSpecOptions::default()
    } else {
        serde_json::from_str(options_json)
            .map_err(|e| Error::Message(format!("invalid model_spec options: {e}")))?
    };

    let panel = options.panel.as_deref().map(parse_panel).transpose()?;
    let dep = crate::dependence::parse_dependence(&options.vcov, panel.as_ref())
        .map_err(crate::dependence::DependenceError::into_core_error)?;
    let parsed = parse_formula_record(formula)?;

    let mut merged_terms: Vec<SpecTerm> = Vec::with_capacity(parsed.merged_fes.len());
    for mfe in &parsed.merged_fes {
        let mut comps = Vec::with_capacity(mfe.components.len());
        for c in &mfe.components {
            comps.push(variable_to_term(c)?.expr);
        }
        merged_terms.push(SpecTerm {
            name: mfe.name.clone(),
            expr: SpecExpr::Cell(comps),
        });
    }

    let clusters: Vec<SpecTerm> = crate::dependence::cluster_columns(&dep)
        .into_iter()
        .map(|name| SpecTerm {
            expr: SpecExpr::Col(name.clone()),
            name,
        })
        .collect();

    let endog_names: HashSet<&str> = parsed
        .endogenous
        .iter()
        .map(|v| v.display_name.as_str())
        .collect();
    let mut exogenous = Vec::new();
    for v in &parsed.covariates {
        if !v.is_intercept() && !endog_names.contains(v.display_name.as_str()) {
            exogenous.push(variable_to_term(v)?);
        }
    }
    for inter in &parsed.interactions {
        exogenous.push(SpecTerm {
            name: inter.name.clone(),
            expr: interaction_expr(&inter.components)?,
        });
    }

    let mut effects = Vec::with_capacity(parsed.fixed_effects.len() + merged_terms.len());
    for v in &parsed.fixed_effects {
        effects.push(variable_to_term(v)?);
    }
    effects.extend(merged_terms);

    let fe_by_sql: HashMap<&str, &str> = parsed
        .fixed_effects
        .iter()
        .map(|v| (v.sql_name.as_str(), v.display_name.as_str()))
        .collect();
    let nested = parsed
        .nested_fes
        .iter()
        .map(|n| {
            let child = fe_by_sql
                .get(n.child_sql_name.as_str())
                .copied()
                .unwrap_or(n.child_name.as_str())
                .to_string();
            (
                child,
                SpecTerm {
                    name: n.parent_name.clone(),
                    expr: SpecExpr::Col(n.parent_name.clone()),
                },
            )
        })
        .collect();

    let outcomes = parsed
        .outcomes
        .iter()
        .map(variable_to_term)
        .collect::<Result<Vec<_>>>()?;
    let endogenous = parsed
        .endogenous
        .iter()
        .map(variable_to_term)
        .collect::<Result<Vec<_>>>()?;
    let instruments = parsed
        .instruments
        .iter()
        .map(variable_to_term)
        .collect::<Result<Vec<_>>>()?;
    let mediators = parsed
        .mediators
        .iter()
        .map(variable_to_term)
        .collect::<Result<Vec<_>>>()?;

    if !matches!(options.singletons.as_str(), "iterative" | "one_pass" | "keep") {
        return Err(Error::Message(format!(
            "singletons must be iterative, one_pass or keep, got {}",
            py_repr(&options.singletons)
        )));
    }

    let where_expr = options
        .subset
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(parse_subset)
        .transpose()?;

    crate::spec::analytic_weights(&options.weights_type)?;
    let weights = match &options.weights {
        Some(text) => Some(SpecWeights { term: parse_weights(text)?, kind: options.weights_type }),
        None => None,
    };

    let mut numeric = outcomes.iter().chain(&exogenous).chain(&endogenous).chain(&instruments).chain(&mediators);
    if panel.is_none() {
        if let Some(term) = numeric.find(|t| t.expr.has_shift()) {
            return Err(crate::panel::missing_panel(&term.name));
        }
    }

    let spec = ModelSpecJson {
        outcomes,
        exogenous,
        endogenous,
        instruments,
        mediators,
        effects,
        clusters,
        dependence: dep.terms,
        near: dep.near,
        dist: dep.dist,
        nested,
        intercept: parsed.has_intercept,
        vcov: dep.method,
        ssc: crate::spec::Ssc::parse(options.ssc)?,
        weights,
        sample: SpecSample {
            where_expr,
            singletons: options.singletons,
        },
        panel,
        lp: parsed.lp,
    };

    serde_json::to_string(&spec)
        .map_err(|e| Error::Message(format!("failed to serialize ModelSpec: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_nesting_does_not_overflow_stack() {
        let deep = format!("y ~ I({}x{})", "(".repeat(400), ")".repeat(400));
        let json = model_spec(&deep, "{}").expect("parses without stack overflow");
        assert!(json.contains("\"sql\""));
    }

    #[test]
    fn basic_formula_and_spec_roundtrip() {
        let f = parse_formula("y ~ x + log(x + 1) + x:z + 0 | f + a^b | (d ~ z1 + z2)").unwrap();
        assert!(f.contains("\"has_intercept\":false"));
        let s = model_spec(
            "y ~ x + log(x + 1) + x:z + 0 | f + a^b | (d ~ z1 + z2)",
            r#"{"vcov":"CRV1 ~ g + a^b"}"#,
        )
        .unwrap();
        assert!(s.contains("\"log(x+1.0)\""));
        assert!(s.contains("\"dependence\":[[\"g\"],[\"a\",\"b\"]]"));
    }
}
