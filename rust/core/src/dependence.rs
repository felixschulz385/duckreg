//! Parser for `vcov` dependence formulas (`[method] ~ term (+ term)*`).

use std::collections::BTreeSet;

use serde::Serialize;

use crate::host::{Error, Result};

const USUAL_METHODS: &str = "iid, hetero, HC1, HC2, HC3, none";
const MAX_TERMS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Dependence {
    pub method: String,
    pub terms: Vec<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependenceError {
    Unsupported(String),
    Invalid(String),
}

impl DependenceError {
    pub fn into_core_error(self) -> Error {
        match self {
            Self::Unsupported(msg) | Self::Invalid(msg) => Error::Message(msg),
        }
    }

    pub fn into_parse_error(self) -> Error {
        match self {
            Self::Unsupported(msg) => Error::Unsupported(msg),
            Self::Invalid(msg) => Error::Message(msg),
        }
    }
}

fn is_usual_method(s: &str) -> bool {
    matches!(s, "iid" | "HC1" | "hetero" | "HC2" | "HC3" | "none")
}

fn unsupported_method_name(raw: &str) -> Option<&str> {
    let base = match raw.find('(') {
        None => raw,
        Some(open) => {
            if !raw.ends_with(')') || raw[open + 1..raw.len() - 1].contains('(') {
                return None;
            }
            raw[..open].trim()
        }
    };
    matches!(
        base.to_ascii_lowercase().as_str(),
        "nw" | "dk" | "conley" | "crv3" | "jackknife" | "wild" | "nid"
    )
    .then_some(base)
}

fn split_outside_backticks(text: &str, sep: char) -> std::result::Result<Vec<&str>, DependenceError> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_backticks = false;
    for (idx, ch) in text.char_indices() {
        if ch == '`' {
            in_backticks = !in_backticks;
        } else if !in_backticks && ch == sep {
            parts.push(&text[start..idx]);
            start = idx + ch.len_utf8();
        }
    }
    if in_backticks {
        return Err(DependenceError::Invalid("unclosed backtick in vcov formula.".into()));
    }
    parts.push(&text[start..]);
    Ok(parts)
}

fn parse_name(raw: &str) -> std::result::Result<String, DependenceError> {
    let name = raw.trim();
    if name.is_empty() {
        return Err(DependenceError::Invalid("vcov formula contains an empty column name.".into()));
    }
    if let Some(rest) = name.strip_prefix('`') {
        let Some(close) = rest.find('`') else {
            return Err(DependenceError::Invalid("unclosed backtick in vcov formula.".into()));
        };
        if close + 1 != rest.len() {
            return Err(DependenceError::Invalid(format!(
                "unexpected text after closing backtick in '{name}'."
            )));
        }
        let inner = &rest[..close];
        if inner.is_empty() {
            return Err(DependenceError::Invalid("empty column name in backticks.".into()));
        }
        return Ok(inner.to_string());
    }
    if name.contains('`') {
        return Err(DependenceError::Invalid(format!("unexpected backtick in '{name}'.")));
    }
    if name.contains('(') || name.contains(')') {
        if let Some(open) = name.find('(') {
            let func = name[..open].trim();
            if matches!(func, "near" | "dist") {
                return Err(DependenceError::Unsupported(format!(
                    "'{name}' in vcov formula is not supported yet."
                )));
            }
        }
        return Err(DependenceError::Invalid(format!(
            "only column names are allowed in vcov terms; got '{name}'."
        )));
    }
    Ok(name.to_string())
}

fn simplify_terms(raw_terms: Vec<Vec<String>>) -> std::result::Result<Vec<Vec<String>>, DependenceError> {
    let mut deduped: Vec<(Vec<String>, BTreeSet<String>)> = Vec::new();
    for term in raw_terms {
        let mut vars = Vec::new();
        let mut set = BTreeSet::new();
        for name in term {
            if set.insert(name.clone()) {
                vars.push(name);
            }
        }
        if !deduped.iter().any(|(_, existing)| existing == &set) {
            deduped.push((vars, set));
        }
    }
    let sets: Vec<&BTreeSet<String>> = deduped.iter().map(|(_, s)| s).collect();
    let simplified: Vec<Vec<String>> = deduped
        .iter()
        .enumerate()
        .filter(|(i, (_, si))| {
            !sets
                .iter()
                .enumerate()
                .any(|(j, sj)| j != *i && sj.is_subset(si))
        })
        .map(|(_, (vars, _))| vars.clone())
        .collect();
    if simplified.len() > MAX_TERMS {
        return Err(DependenceError::Unsupported(format!(
            "Clustering on {} terms is not supported (at most {MAX_TERMS} terms).",
            simplified.len()
        )));
    }
    Ok(simplified)
}

pub fn parse_dependence(text: &str) -> std::result::Result<Dependence, DependenceError> {
    if crate::formula::contains_shift_call(text) {
        return Err(DependenceError::Invalid(format!(
            "lags, leads and differences are not supported in vcov, got '{text}'"
        )));
    }
    let tilde_parts = split_outside_backticks(text, '~')?;
    if tilde_parts.len() == 1 {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(DependenceError::Invalid(format!(
                "vcov cannot be empty. Supported types: {USUAL_METHODS}, or a cluster formula such as '~ firm'."
            )));
        }
        if is_usual_method(trimmed) {
            return Ok(Dependence { method: trimmed.to_string(), terms: Vec::new() });
        }
        if matches!(trimmed, "CRV1" | "cluster") {
            return Err(DependenceError::Invalid(
                "CRV1 needs a cluster variable, e.g. '~ cluster_col'.".into(),
            ));
        }
        if unsupported_method_name(trimmed).is_some() {
            return Err(DependenceError::Unsupported(format!(
                "vcov method '{trimmed}' is not supported yet. Supported types: {USUAL_METHODS}, or a cluster formula such as '~ firm'."
            )));
        }
        return Err(DependenceError::Invalid(format!(
            "Unknown vcov '{trimmed}'. Supported types: {USUAL_METHODS}; for clustering, write '~ {trimmed}'."
        )));
    }
    if tilde_parts.len() > 2 {
        return Err(DependenceError::Invalid(
            "vcov formula may contain only one '~'.".into(),
        ));
    }

    let lhs = tilde_parts[0].trim();
    let rhs = tilde_parts[1];
    let method = match lhs {
        "" | "cluster" | "CRV1" => "CRV1".to_string(),
        m if is_usual_method(m) => {
            return Err(DependenceError::Unsupported(format!(
                "vcov method '{m}' cannot be combined with a formula; use '~ ...' or 'CRV1 ~ ...' for cluster-robust standard errors."
            )));
        }
        m if unsupported_method_name(m).is_some() => {
            return Err(DependenceError::Unsupported(format!(
                "vcov formula '{m} ~ ...' is not supported yet. Supported cluster methods: '~ ...', 'cluster ~ ...', 'CRV1 ~ ...'."
            )));
        }
        other => {
            return Err(DependenceError::Invalid(format!(
                "Unknown vcov method '{other}' before '~'. Supported methods: cluster, CRV1 (or omit the method)."
            )));
        }
    };

    if rhs.trim().is_empty() {
        return Err(DependenceError::Invalid(
            "CRV1 needs a cluster variable, e.g. '~ cluster_col'.".into(),
        ));
    }

    let mut raw_terms = Vec::new();
    for seg in split_outside_backticks(rhs, '+')? {
        if seg.trim().is_empty() {
            return Err(DependenceError::Invalid("vcov formula contains an empty term.".into()));
        }
        let mut factors = Vec::new();
        for factor in split_outside_backticks(seg, '^')? {
            if factor.trim().is_empty() {
                return Err(DependenceError::Invalid(format!(
                    "vcov formula contains an empty name in term '{}'.",
                    seg.trim()
                )));
            }
            factors.push(parse_name(factor)?);
        }
        raw_terms.push(factors);
    }

    let terms = simplify_terms(raw_terms)?;
    Ok(Dependence { method, terms })
}

pub fn parse_vcov(text: &str) -> Result<String> {
    let dep = parse_dependence(text).map_err(DependenceError::into_parse_error)?;
    serde_json::to_string(&dep).map_err(|e| Error::Message(format!("failed to serialize vcov: {e}")))
}

pub fn cluster_columns(terms: &[Vec<String>]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut cols = Vec::new();
    for term in terms {
        for name in term {
            if seen.insert(name.as_str()) {
                cols.push(name.clone());
            }
        }
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(text: &str) -> Dependence {
        parse_dependence(text).unwrap_or_else(|e| panic!("unexpected error for {text:?}: {e:?}"))
    }

    fn terms(items: &[&[&str]]) -> Vec<Vec<String>> {
        items.iter().map(|t| t.iter().map(|s| s.to_string()).collect()).collect()
    }

    #[test]
    fn shorthands_and_formulas() {
        for m in ["iid", "HC1", "hetero", "HC2", "HC3", "none"] {
            assert_eq!(dep(m), Dependence { method: m.into(), terms: vec![] });
            assert_eq!(dep(&format!("  {m}  ")), Dependence { method: m.into(), terms: vec![] });
        }
        for s in ["~ firm", "cluster ~ firm", "CRV1 ~ firm", " ~  firm "] {
            assert_eq!(dep(s), Dependence { method: "CRV1".into(), terms: terms(&[&["firm"]]) });
        }
        assert_eq!(
            dep("~ firm^year + state"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["firm", "year"], &["state"]]) }
        );
        assert_eq!(
            dep("~ a + b + c + d"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["a"], &["b"], &["c"], &["d"]]) }
        );
        assert_eq!(
            dep("~ near + dist"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["near"], &["dist"]]) }
        );
        assert_eq!(
            dep("~ firm id + year code"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["firm id"], &["year code"]]) }
        );
    }

    #[test]
    fn backticks_preserve_names_literally() {
        assert_eq!(
            dep("~ `a+b`^`c^d` + ` near(t, 1) ` + `x~y`"),
            Dependence {
                method: "CRV1".into(),
                terms: terms(&[&["a+b", "c^d"], &[" near(t, 1) "], &["x~y"]]),
            }
        );
        assert_eq!(
            dep("~ `a+b` + `a+b`^c"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["a+b"]]) }
        );
    }

    #[test]
    fn simplification() {
        assert_eq!(dep("~ a^a^b").terms, terms(&[&["a", "b"]]));
        assert_eq!(dep("~ a^b + b^a").terms, terms(&[&["a", "b"]]));
        assert_eq!(dep("~ firm + firm^year").terms, terms(&[&["firm"]]));
        assert_eq!(dep("~ firm^year + firm").terms, terms(&[&["firm"]]));
        assert_eq!(dep("~ a + b + c + d + a^b").terms, terms(&[&["a"], &["b"], &["c"], &["d"]]));
        assert_eq!(cluster_columns(&dep("~ a^b + b^c + a^c").terms), vec!["a", "b", "c"]);
    }

    #[test]
    fn unsupported_and_invalid_errors() {
        for (input, needle) in [
            ("NW", "NW"),
            ("NW(3) ~ year", "NW(3)"),
            ("DK", "DK"),
            ("DK(3) ~ year", "DK(3)"),
            ("conley", "conley"),
            ("conley(50) ~ lat + lon", "conley(50)"),
            ("CRV3", "CRV3"),
            ("CRV3 ~ firm", "CRV3"),
            ("jackknife ~ firm", "jackknife"),
            ("wild ~ firm", "wild"),
            ("nid", "nid"),
            ("~ near(year, 3)", "near(year, 3)"),
            ("~ firm^dist(lat, lon, 50)", "dist(lat, lon, 50)"),
            ("HC1 ~ firm", "HC1"),
            ("HC2 ~ firm", "HC2"),
            ("HC3 ~ firm", "HC3"),
            ("iid ~ firm", "iid"),
            ("hetero ~ firm", "hetero"),
            ("none ~ firm", "none"),
            ("~ a + b + c + d + e", "5 terms"),
        ] {
            match parse_dependence(input) {
                Err(DependenceError::Unsupported(msg)) => {
                    assert!(msg.contains(needle), "expected {needle:?} in {msg:?} for {input:?}");
                }
                other => panic!("expected Unsupported for {input:?}, got {other:?}"),
            }
        }
        for (input, needle) in [
            ("firm", "~ firm"),
            ("BOGUS", "iid"),
            ("", "empty"),
            ("CRV1", "~ cluster_col"),
            ("cluster", "~ cluster_col"),
            ("~", "cluster variable"),
            ("CRV1 ~   ", "cluster variable"),
            ("~ a + ", "empty term"),
            ("~ + a", "empty term"),
            ("~ a + + b", "empty term"),
            ("~ a^", "empty name"),
            ("~ ^a", "empty name"),
            ("~ a^^b", "empty name"),
            ("~ foo(x)", "only column names"),
            ("~ a)", "only column names"),
            ("~ `unclosed", "unclosed backtick"),
            ("~ ``", "empty column name"),
            ("~ `a`b", "closing backtick"),
            ("~ a ~ b", "only one '~'"),
            ("foo ~ a", "Unknown vcov method"),
        ] {
            match parse_dependence(input) {
                Err(DependenceError::Invalid(msg)) => {
                    assert!(msg.contains(needle), "expected {needle:?} in {msg:?} for {input:?}");
                }
                other => panic!("expected Invalid for {input:?}, got {other:?}"),
            }
        }
    }
}
