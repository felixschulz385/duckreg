//! Parser for `vcov` dependence formulas (`[method] ~ term (+ term)*`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::host::{Error, Result};
use crate::spec::Panel;

const USUAL_METHODS: &str = "iid, hetero, HC1, HC2, HC3, none";
const MAX_TERMS: usize = 4;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Dependence {
    pub method: String,
    pub terms: Vec<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub near: Option<NearSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dist: Option<DistSpec>,
}

/// `near(time, lag)`, and the terms that have it as a factor besides their columns. A formula has at
/// most one time variable and one lag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NearSpec {
    pub time: String,
    /// `None` for the default, which depends on the number of periods.
    pub lag: Option<u32>,
    pub terms: Vec<usize>,
}

/// `dist(lat, lon, km)`, and the terms that have it as a factor. A formula has at most one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistSpec {
    pub lat: String,
    pub lon: String,
    pub km: f64,
    pub terms: Vec<usize>,
}

/// A column, `near(time, lag)` or `dist(lat, lon, km)`.
enum Factor {
    Col(String),
    Near(String, u32),
    Dist(String, String, f64),
}

/// A factor for comparing terms; a formula has only one near() and one dist().
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Col(String),
    Near,
    Dist,
}

struct TermParts {
    cols: Vec<String>,
    near: bool,
    dist: bool,
    keys: BTreeSet<Key>,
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
        "crv3" | "jackknife" | "wild" | "nid"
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
        return Err(DependenceError::Invalid(format!(
            "only column names are allowed in vcov terms; got '{name}'."
        )));
    }
    Ok(name.to_string())
}

fn parse_lag(raw: &str, text: &str) -> std::result::Result<u32, DependenceError> {
    let raw = raw.trim();
    let digits = !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit());
    digits.then(|| raw.parse().ok()).flatten().ok_or_else(|| {
        DependenceError::Invalid(format!("the lag in '{text}' must be a whole number of at least 0."))
    })
}

fn parse_km(raw: &str, text: &str) -> std::result::Result<f64, DependenceError> {
    raw.trim().parse().ok().filter(|km: &f64| km.is_finite() && *km > 0.0).ok_or_else(|| {
        DependenceError::Invalid(format!("the distance in '{text}' must be one positive number, in km."))
    })
}

fn parse_factor(raw: &str) -> std::result::Result<Factor, DependenceError> {
    let text = raw.trim();
    let call = text.split_once('(').and_then(|(func, rest)| Some((func.trim(), rest.strip_suffix(')')?)));
    let Some((func @ ("near" | "dist"), args)) = call else {
        return parse_name(raw).map(Factor::Col);
    };
    match (func, split_outside_backticks(args, ',')?.as_slice()) {
        ("near", [time, lag]) => {
            let (time, lag) = (parse_name(time)?, parse_lag(lag, text)?);
            Ok(if lag == 0 { Factor::Col(time) } else { Factor::Near(time, lag) })
        }
        ("near", _) => Err(DependenceError::Invalid(format!(
            "near() takes the time and a lag, as in near(year, 3); got '{text}'."
        ))),
        (_, [lat, lon, km]) => {
            let (lat, lon, km) = (parse_name(lat)?, parse_name(lon)?, parse_km(km, text)?);
            if lat == lon {
                return Err(DependenceError::Invalid(format!("'{text}' needs two different columns.")));
            }
            Ok(Factor::Dist(lat, lon, km))
        }
        _ => Err(DependenceError::Invalid(format!(
            "dist() takes the latitude, the longitude and a distance in km, as in dist(lat, lon, 50); got '{text}'."
        ))),
    }
}

/// Drop repeated variables, and terms that another term contains. `near(t, L)` is true for all pairs
/// with equal `t`, so it drops out next to `t`, and a term with `t` contains one with `near`. The same
/// holds for `dist` and both of its columns.
fn simplify_terms(raw_terms: Vec<Vec<Factor>>) -> std::result::Result<Dependence, DependenceError> {
    let mut near: Option<(String, u32)> = None;
    let mut dist: Option<(String, String, f64)> = None;
    for factor in raw_terms.iter().flatten() {
        let differs = match factor {
            Factor::Col(_) => None,
            Factor::Near(time, lag) => {
                let found = (time.clone(), *lag);
                (*near.get_or_insert_with(|| found.clone()) != found)
                    .then_some("near() with different time variables or lags")
            }
            Factor::Dist(lat, lon, km) => {
                let found = (lat.clone(), lon.clone(), *km);
                (*dist.get_or_insert_with(|| found.clone()) != found)
                    .then_some("dist() with different columns or distances")
            }
        };
        if let Some(what) = differs {
            return Err(DependenceError::Unsupported(format!("{what} in one vcov formula is not supported yet.")));
        }
    }
    let mut deduped: Vec<TermParts> = Vec::new();
    for term in raw_terms {
        let mut parts = TermParts { cols: Vec::new(), near: false, dist: false, keys: BTreeSet::new() };
        for factor in term {
            match factor {
                Factor::Col(name) => {
                    if parts.keys.insert(Key::Col(name.clone())) {
                        parts.cols.push(name);
                    }
                }
                Factor::Near(..) => parts.near = true,
                Factor::Dist(..) => parts.dist = true,
            }
        }
        let has = |name: &String| parts.cols.contains(name);
        let has_time = near.as_ref().is_some_and(|(time, _)| has(time));
        let has_place = dist.as_ref().is_some_and(|(lat, lon, _)| has(lat) && has(lon));
        if parts.near || has_time {
            parts.keys.insert(Key::Near);
        }
        if parts.dist || has_place {
            parts.keys.insert(Key::Dist);
        }
        parts.near &= !has_time;
        parts.dist &= !has_place;
        if !deduped.iter().any(|other| other.keys == parts.keys) {
            deduped.push(parts);
        }
    }
    let contained = |i: usize| {
        deduped.iter().enumerate().any(|(j, other)| j != i && other.keys.is_subset(&deduped[i].keys))
    };
    let kept: Vec<&TermParts> = (0..deduped.len()).filter(|&i| !contained(i)).map(|i| &deduped[i]).collect();
    if kept.len() > MAX_TERMS {
        return Err(DependenceError::Unsupported(format!(
            "Clustering on {} terms is not supported (at most {MAX_TERMS} terms).",
            kept.len()
        )));
    }
    let with = |has: fn(&TermParts) -> bool| -> Option<Vec<usize>> {
        let found: Vec<usize> = (0..kept.len()).filter(|&i| has(kept[i])).collect();
        (!found.is_empty()).then_some(found)
    };
    let near = near.zip(with(|t| t.near)).map(|((time, lag), terms)| NearSpec { time, lag: Some(lag), terms });
    let dist = dist.zip(with(|t| t.dist)).map(|((lat, lon, km), terms)| DistSpec { lat, lon, km, terms });
    let terms = kept.into_iter().map(|t| t.cols.clone()).collect();
    Ok(Dependence { method: "CRV1".into(), terms, near, dist })
}

/// `conley(50) ~ lat + lon` is `~ dist(lat, lon, 50)`. `None` if the method is another one.
fn parse_conley(
    method: &str,
    rhs: Option<&str>,
) -> std::result::Result<Option<Dependence>, DependenceError> {
    const EXAMPLE: &str = "'conley(50) ~ lat + lon'";
    let method = method.trim();
    let (name, km) = match method.split_once('(') {
        None => (method, None),
        Some((name, rest)) => (name.trim(), rest.strip_suffix(')')),
    };
    if !name.eq_ignore_ascii_case("conley") {
        return Ok(None);
    }
    let Some(km) = km else {
        return Err(DependenceError::Invalid(format!("conley needs a distance in km, as in {EXAMPLE}.")));
    };
    let km = parse_km(km, method)?;
    let places = rhs.map(|rhs| split_outside_backticks(rhs, '+')).transpose()?.unwrap_or_default();
    let wrong = || {
        DependenceError::Invalid(format!(
            "conley takes the latitude and the longitude, as in {EXAMPLE}. To combine terms, write them with \
             dist(), as in '~ dist(lat, lon, 50)^year + firm'."
        ))
    };
    let [lat, lon] = places.as_slice() else { return Err(wrong()) };
    if split_outside_backticks(rhs.unwrap_or_default(), '^')?.len() > 1 {
        return Err(wrong());
    }
    let (lat, lon) = (parse_name(lat)?, parse_name(lon)?);
    if lat == lon {
        return Err(DependenceError::Invalid(format!("conley needs two different columns, as in {EXAMPLE}.")));
    }
    simplify_terms(vec![vec![Factor::Dist(lat, lon, km)]]).map(Some)
}

/// `NW`, `DK`, `NW(3)` or `DK(3)`, in any case: whether it is `NW`, and the text of the lag.
fn hac_method(text: &str) -> Option<(bool, Option<&str>)> {
    let text = text.trim();
    let (name, lag) = match text.split_once('(') {
        None => (text, None),
        Some((name, rest)) => (name.trim(), Some(rest.strip_suffix(')')?)),
    };
    match name.to_ascii_lowercase().as_str() {
        "nw" => Some((true, lag)),
        "dk" => Some((false, lag)),
        _ => None,
    }
}

/// `NW(L) ~ unit + time` is `~ unit^near(time, L)`, and `DK(L) ~ time` is `~ near(time, L)`. Without
/// a right side the columns are those of `panel`.
fn parse_hac(
    text: &str,
    newey: bool,
    lag: Option<&str>,
    rhs: Option<&str>,
    panel: Option<&Panel>,
) -> std::result::Result<Dependence, DependenceError> {
    let lag = lag.map(|lag| parse_lag(lag, text.trim())).transpose()?;
    let (name, example) =
        if newey { ("NW", "NW(3) ~ firm + year") } else { ("DK", "DK(3) ~ year") };
    let (unit, time) = match rhs {
        None => {
            let panel = panel.ok_or_else(|| {
                DependenceError::Invalid(format!(
                    "'{}' needs the columns: write '{example}', or give panel='~ firm + year'.",
                    text.trim()
                ))
            })?;
            (newey.then(|| panel.unit.clone()), panel.time.clone())
        }
        Some(rhs) => {
            let parts = split_outside_backticks(rhs, '+')?;
            if newey && parts.len() == 1 {
                return Err(DependenceError::Invalid(format!(
                    "NW needs the unit and the time, as in '{example}'. For a single time series, \
                     'DK(L) ~ time' is the same."
                )));
            }
            if parts.len() != 1 + usize::from(newey) || split_outside_backticks(rhs, '^')?.len() > 1 {
                return Err(DependenceError::Invalid(format!(
                    "{name} takes only {}, as in '{example}'. To combine terms, write them with near(), \
                     as in '~ firm^near(year, 3) + state'.",
                    if newey { "the unit and the time" } else { "the time" }
                )));
            }
            let mut names = parts.into_iter().map(parse_name).collect::<std::result::Result<Vec<_>, _>>()?;
            let time = names.pop().unwrap_or_default();
            (names.pop(), time)
        }
    };
    if unit.as_ref() == Some(&time) {
        return Err(DependenceError::Invalid(format!("{name} needs two different columns, as in '{example}'.")));
    }
    let mut term: Vec<String> = unit.into_iter().collect();
    let near = if lag == Some(0) {
        term.push(time);
        None
    } else {
        Some(NearSpec { time, lag, terms: vec![0] })
    };
    Ok(Dependence { method: "CRV1".into(), terms: vec![term], near, dist: None })
}

pub fn parse_dependence(text: &str, panel: Option<&Panel>) -> std::result::Result<Dependence, DependenceError> {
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
            return Ok(Dependence { method: trimmed.to_string(), terms: Vec::new(), near: None, dist: None });
        }
        if let Some(found) = parse_conley(trimmed, None)? {
            return Ok(found);
        }
        if let Some((newey, lag)) = hac_method(trimmed) {
            return parse_hac(trimmed, newey, lag, None, panel);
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
    if let Some((newey, lag)) = hac_method(lhs) {
        return parse_hac(text, newey, lag, Some(rhs), panel);
    }
    if let Some(found) = parse_conley(lhs, Some(rhs))? {
        return Ok(found);
    }
    match lhs {
        "" | "cluster" | "CRV1" => {}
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
    }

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
            factors.push(parse_factor(factor)?);
        }
        raw_terms.push(factors);
    }

    simplify_terms(raw_terms)
}

/// `panel` as in `model_spec`; `NW` and `DK` without a right side take their columns from it.
pub fn parse_vcov(text: &str, panel: Option<&str>) -> Result<String> {
    let panel = panel.map(crate::formula::parse_panel).transpose()?;
    let dep = parse_dependence(text, panel.as_ref()).map_err(DependenceError::into_parse_error)?;
    serde_json::to_string(&dep).map_err(|e| Error::Message(format!("failed to serialize vcov: {e}")))
}

/// The columns the terms need, with those of near() and dist().
pub fn cluster_columns(dep: &Dependence) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut cols = Vec::new();
    for term in &dep.terms {
        for name in term {
            if seen.insert(name.as_str()) {
                cols.push(name.clone());
            }
        }
    }
    let near = dep.near.iter().map(|near| &near.time);
    for name in near.chain(dep.dist.iter().flat_map(|dist| [&dist.lat, &dist.lon])) {
        if seen.insert(name.as_str()) {
            cols.push(name.clone());
        }
    }
    cols
}

/// The terms as a formula, such as `~ firm^near(year, 3)`.
pub fn format_terms(terms: &[crate::engine::Group]) -> String {
    let quote = |name: &str| {
        if name.contains(['+', '^', '~', '(', ')']) || name != name.trim() {
            format!("`{name}`")
        } else {
            name.to_string()
        }
    };
    let terms: Vec<String> = terms
        .iter()
        .map(|term| {
            let mut factors: Vec<String> = term.cols.iter().map(|c| quote(c)).collect();
            factors.extend(term.near.iter().map(|n| format!("near({}, {})", quote(&n.time), n.lag)));
            factors.extend(
                term.dist.iter().map(|d| format!("dist({}, {}, {})", quote(&d.lat), quote(&d.lon), d.km)),
            );
            factors.join("^")
        })
        .collect();
    format!("~ {}", terms.join(" + "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(text: &str) -> Dependence {
        parse_dependence(text, None).unwrap_or_else(|e| panic!("unexpected error for {text:?}: {e:?}"))
    }

    fn terms(items: &[&[&str]]) -> Vec<Vec<String>> {
        items.iter().map(|t| t.iter().map(|s| s.to_string()).collect()).collect()
    }

    #[test]
    fn shorthands_and_formulas() {
        for m in ["iid", "HC1", "hetero", "HC2", "HC3", "none"] {
            assert_eq!(dep(m), Dependence { method: m.into(), terms: vec![], near: None, dist: None });
            assert_eq!(dep(&format!("  {m}  ")), Dependence { method: m.into(), terms: vec![], near: None, dist: None });
        }
        for s in ["~ firm", "cluster ~ firm", "CRV1 ~ firm", " ~  firm "] {
            assert_eq!(dep(s), Dependence { method: "CRV1".into(), terms: terms(&[&["firm"]]), near: None, dist: None });
        }
        assert_eq!(
            dep("~ firm^year + state"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["firm", "year"], &["state"]]), near: None, dist: None }
        );
        assert_eq!(
            dep("~ a + b + c + d"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["a"], &["b"], &["c"], &["d"]]), near: None, dist: None }
        );
        assert_eq!(
            dep("~ near + dist"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["near"], &["dist"]]), near: None, dist: None }
        );
        assert_eq!(
            dep("~ firm id + year code"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["firm id"], &["year code"]]), near: None, dist: None }
        );
    }

    #[test]
    fn backticks_preserve_names_literally() {
        assert_eq!(
            dep("~ `a+b`^`c^d` + ` near(t, 1) ` + `x~y`"),
            Dependence {
                method: "CRV1".into(),
                terms: terms(&[&["a+b", "c^d"], &[" near(t, 1) "], &["x~y"]]),
                near: None,
                dist: None,
            }
        );
        assert_eq!(
            dep("~ `a+b` + `a+b`^c"),
            Dependence { method: "CRV1".into(), terms: terms(&[&["a+b"]]), near: None, dist: None }
        );
    }

    #[test]
    fn simplification() {
        assert_eq!(dep("~ a^a^b").terms, terms(&[&["a", "b"]]));
        assert_eq!(dep("~ a^b + b^a").terms, terms(&[&["a", "b"]]));
        assert_eq!(dep("~ firm + firm^year").terms, terms(&[&["firm"]]));
        assert_eq!(dep("~ firm^year + firm").terms, terms(&[&["firm"]]));
        assert_eq!(dep("~ a + b + c + d + a^b").terms, terms(&[&["a"], &["b"], &["c"], &["d"]]));
        assert_eq!(cluster_columns(&dep("~ a^b + b^c + a^c")), vec!["a", "b", "c"]);
    }

    #[test]
    fn near_terms() {
        let near = |t: &[&[&str]], lag: Option<u32>, at: &[usize]| Dependence {
            method: "CRV1".into(),
            terms: terms(t),
            near: Some(NearSpec { time: "t".into(), lag, terms: at.to_vec() }),
            dist: None,
        };
        let plain = |t: &[&[&str]]| Dependence { method: "CRV1".into(), terms: terms(t), near: None, dist: None };
        assert_eq!(dep("~ firm^near(t, 3)"), near(&[&["firm"]], Some(3), &[0]));
        assert_eq!(dep("NW(3) ~ firm + t"), near(&[&["firm"]], Some(3), &[0]));
        assert_eq!(dep("nw ~ firm + t"), near(&[&["firm"]], None, &[0]));
        assert_eq!(dep("DK(3) ~ t"), near(&[&[]], Some(3), &[0]));
        assert_eq!(dep("~ t + near(t, 3)"), near(&[&[]], Some(3), &[0]));
        assert_eq!(dep("~ firm^t + firm^near(t, 3)"), near(&[&["firm"]], Some(3), &[0]));
        assert_eq!(dep("~ state + firm^near(t, 3)"), near(&[&["state"], &["firm"]], Some(3), &[1]));
        assert_eq!(dep("~ near(t, 0)"), plain(&[&["t"]]));
        assert_eq!(dep("~ a^near(t, 0)"), plain(&[&["a", "t"]]));
        assert_eq!(dep("NW(0) ~ a + t"), plain(&[&["a", "t"]]));
        assert_eq!(dep("~ t^near(t, 3)"), plain(&[&["t"]]));
        assert_eq!(dep("~ firm + firm^near(t, 3)"), plain(&[&["firm"]]));
        assert_eq!(cluster_columns(&dep("~ a^near(t, 3) + b")), vec!["a", "b", "t"]);
        let panel = Panel { unit: "id".into(), time: "t".into() };
        for (short, long) in [("NW", "NW ~ id + t"), ("DK(2)", "DK(2) ~ t")] {
            assert_eq!(parse_dependence(short, Some(&panel)), parse_dependence(long, None));
        }
    }

    #[test]
    fn dist_terms() {
        let dist = |t: &[&[&str]], at: &[usize]| Dependence {
            method: "CRV1".into(),
            terms: terms(t),
            near: None,
            dist: Some(DistSpec { lat: "a".into(), lon: "b".into(), km: 50.0, terms: at.to_vec() }),
        };
        assert_eq!(dep("~ dist(a, b, 50)"), dist(&[&[]], &[0]));
        assert_eq!(dep("Conley(50) ~ a + b"), dist(&[&[]], &[0]));
        assert_eq!(dep("~ c + dist(a, b, 5e1)^t"), dist(&[&["c"], &["t"]], &[1]));
        assert_eq!(dep("~ t^dist(a, b, 50) + dist(a, b, 50)"), dist(&[&[]], &[0]));
        // next to both columns dist() drops out, and such a term contains one with dist()
        assert_eq!(dep("~ a^b^dist(a, b, 50)"), dep("~ a^b"));
        assert_eq!(dep("~ a^b + dist(a, b, 50)"), dist(&[&[]], &[0]));
        assert_eq!(dep("~ a + dist(a, b, 50)"), dist(&[&["a"], &[]], &[1]));
        let both = dep("~ near(t, 2)^dist(a, b, 50) + c^near(t, 2)");
        assert_eq!(both.terms, terms(&[&[], &["c"]]));
        assert_eq!((both.near.unwrap().terms, both.dist.unwrap().terms), (vec![0, 1], vec![0]));
        assert_eq!(cluster_columns(&dep("~ dist(a, b, 50)^t")), vec!["t", "a", "b"]);
    }

    #[test]
    fn unsupported_and_invalid_errors() {
        for (input, needle) in [
            ("CRV3", "CRV3"),
            ("CRV3 ~ firm", "CRV3"),
            ("jackknife ~ firm", "jackknife"),
            ("wild ~ firm", "wild"),
            ("nid", "nid"),
            ("~ dist(a, b, 50) + c^dist(a, b, 60)", "not supported yet"),
            ("HC1 ~ firm", "HC1"),
            ("HC2 ~ firm", "HC2"),
            ("HC3 ~ firm", "HC3"),
            ("iid ~ firm", "iid"),
            ("hetero ~ firm", "hetero"),
            ("none ~ firm", "none"),
            ("~ a + b + c + d + e", "5 terms"),
            ("~ near(t, 1) + near(t, 2)", "not supported yet"),
            ("~ near(t, 1) + a^near(u, 1)", "not supported yet"),
        ] {
            match parse_dependence(input, None) {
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
            ("NW", "panel="),
            ("dk(3)", "panel="),
            ("NW ~ year", "DK(L) ~ time"),
            ("NW ~ a + b + c", "near()"),
            ("DK ~ a + b", "near()"),
            ("DK ~ a^b", "near()"),
            ("NW ~ a + a", "two different columns"),
            ("NW(-1) ~ a + b", "whole number"),
            ("DK(x) ~ a", "whole number"),
            ("~ near(year)", "a lag"),
            ("~ near(year, 1.5)", "whole number"),
            ("conley", "a distance in km"),
            ("conley ~ lat + lon", "a distance in km"),
            ("conley(50)", "the latitude and the longitude"),
            ("conley(50) ~ lat", "the latitude and the longitude"),
            ("conley(50) ~ lat + lon + year", "dist(lat, lon, 50)^year"),
            ("conley(50) ~ lat + lat", "two different columns"),
            ("conley(50, 2) ~ lat + lon", "one positive number"),
            ("conley(-5) ~ lat + lon", "one positive number"),
            ("~ dist(lat, lon)", "a distance in km"),
            ("~ dist(lat, lon, 0)", "one positive number"),
            ("~ dist(lat, lon, inf)", "one positive number"),
            ("~ dist(lat, lat, 5)", "two different columns"),
        ] {
            match parse_dependence(input, None) {
                Err(DependenceError::Invalid(msg)) => {
                    assert!(msg.contains(needle), "expected {needle:?} in {msg:?} for {input:?}");
                }
                other => panic!("expected Invalid for {input:?}, got {other:?}"),
            }
        }
    }
}
