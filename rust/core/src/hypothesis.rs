//! Hypothesis tests (`fit.test("...")`, `test_coef(fit, "...")`) parsed and evaluated via
//! forward-mode automatic differentiation on the coefficients and covariance matrix.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::host::{Error, Result};
use crate::linalg::eigh;
use crate::vcov::wald_stat;

const MAX_DEPTH: usize = 128;
const RANK_TOL: f64 = 1e-12;
const MAX_KNOWN_SHOWN: usize = 8;

#[derive(Deserialize)]
struct TestRequest {
    #[serde(default)]
    hypothesis: Option<String>,
    coef_names: Vec<String>,
    coefficients: Vec<Option<f64>>,
    vcov: Option<Vec<Vec<Option<f64>>>>,
    #[serde(default)]
    factor_terms: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    dropped_collinear: Vec<String>,
}

#[derive(Serialize, Debug, PartialEq)]
struct TestResult {
    estimate: Option<f64>,
    std_error: Option<f64>,
    statistic: Option<f64>,
    df1: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Target {
    Coef(usize),
    Dropped(String),
    Factor { key: String, members: Vec<String> },
}

struct NameEntry {
    pattern: String,
    target: Target,
    is_alias: bool,
}

struct NameTable {
    entries: Vec<NameEntry>,
    known: Vec<String>,
    factor_by_norm: BTreeMap<String, Vec<(String, Vec<String>)>>,
}

impl NameTable {
    fn new(
        coef_names: &[String],
        dropped: &[String],
        factor_terms: &BTreeMap<String, Vec<String>>,
    ) -> Self {
        let mut entries = Vec::new();
        let mut known = Vec::new();
        for (idx, name) in coef_names.iter().enumerate() {
            entries.push(NameEntry { pattern: name.clone(), target: Target::Coef(idx), is_alias: false });
            known.push(name.clone());
            if let Some(alias) = intercept_alias(name) {
                entries.push(NameEntry { pattern: alias.to_string(), target: Target::Coef(idx), is_alias: true });
            }
        }
        for name in dropped {
            entries.push(NameEntry { pattern: name.clone(), target: Target::Dropped(name.clone()), is_alias: false });
            if let Some(alias) = intercept_alias(name) {
                entries.push(NameEntry {
                    pattern: alias.to_string(),
                    target: Target::Dropped(name.clone()),
                    is_alias: true,
                });
            }
        }
        let mut factor_by_norm: BTreeMap<String, Vec<(String, Vec<String>)>> = BTreeMap::new();
        for (key, members) in factor_terms {
            let target = Target::Factor { key: key.clone(), members: members.clone() };
            entries.push(NameEntry { pattern: key.clone(), target: target.clone(), is_alias: false });
            known.push(key.clone());
            factor_by_norm
                .entry(strip_ws_outside_backticks(key))
                .or_default()
                .push((key.clone(), members.clone()));
            if let Some(plain) = plain_factor_column(key) {
                entries.push(NameEntry { pattern: plain.to_string(), target, is_alias: true });
            }
        }
        Self { entries, known, factor_by_norm }
    }

    fn known_preview(&self) -> String {
        if self.known.is_empty() {
            return "(none)".to_string();
        }
        let shown: Vec<&str> = self.known.iter().take(MAX_KNOWN_SHOWN).map(String::as_str).collect();
        if self.known.len() > MAX_KNOWN_SHOWN {
            format!("{}, ...", shown.join(", "))
        } else {
            shown.join(", ")
        }
    }

    fn unknown_error(&self, name: &str, restriction: &str) -> Error {
        Error::Message(format!(
            "unknown coefficient or term '{name}' in restriction '{restriction}'; known names: {}",
            self.known_preview()
        ))
    }

    fn match_at(&self, text: &str, start: usize, restriction: &str) -> Result<Option<(usize, Target)>> {
        if text.as_bytes().get(start) == Some(&b'`') {
            let rest = &text[start + 1..];
            let Some(close_rel) = rest.find('`') else {
                return Err(Error::Message(format!(
                    "unclosed backtick at position {} in hypothesis",
                    start + 1
                )));
            };
            let raw = &rest[..close_rel];
            let end = start + 1 + close_rel + 1;
            let matches: Vec<&NameEntry> = self.entries.iter().filter(|e| e.pattern == raw).collect();
            let chosen = pick_best(&matches, raw, restriction)?;
            return match chosen {
                Some(target) => Ok(Some((end, target))),
                None => Err(self.unknown_error(raw, restriction)),
            };
        }

        let mut best_end = 0usize;
        let mut best: Vec<(&NameEntry, bool)> = Vec::new();
        for entry in &self.entries {
            if let Some((end, exact)) = match_ignoring_ws(text, start, &entry.pattern) {
                if name_goes_on(text, end) {
                    continue;
                }
                if end > best_end {
                    best_end = end;
                    best.clear();
                    best.push((entry, exact));
                } else if end == best_end {
                    best.push((entry, exact));
                }
            }
        }

        let factor_call = self.match_factor_call_at(text, start, restriction)?;
        if let Some((f_end, f_target)) = &factor_call {
            if *f_end > best_end && !name_goes_on(text, *f_end) {
                return Ok(Some((*f_end, f_target.clone())));
            }
        }

        if best.is_empty() {
            return Ok(None);
        }
        let any_exact = best.iter().any(|(_, exact)| *exact);
        let filtered: Vec<&NameEntry> = best
            .into_iter()
            .filter(|(_, exact)| !any_exact || *exact)
            .map(|(entry, _)| entry)
            .collect();
        let matched = text[start..best_end].trim();
        Ok(pick_best(&filtered, matched, restriction)?.map(|t| (best_end, t)))
    }

    /// `text` with the commas, equal signs, brackets and quotes inside names replaced, so that it can
    /// be split. Positions stay the same.
    fn mask(&self, text: &str) -> String {
        const SPECIAL: [char; 6] = [',', '=', '(', ')', '\'', '"'];
        let mut out = text.to_string();
        let mut at = 0;
        let mut before = '=';
        while let Some(c) = text[at..].chars().next() {
            let mut end = at + c.len_utf8();
            if c == '`' {
                end = text[end..].find('`').map_or(text.len(), |close| end + close + 1);
            } else if "+-*/^(,=".contains(before) && !c.is_whitespace() {
                let names = self.entries.iter().filter(|e| e.pattern.contains(SPECIAL));
                let ends = names.filter_map(|e| match_ignoring_ws(text, at, &e.pattern).map(|(end, _)| end));
                if let Some(name_end) = ends.filter(|&end| !name_goes_on(text, end)).max() {
                    end = name_end;
                    out.replace_range(at..end, &text[at..end].replace(SPECIAL, "_"));
                }
            }
            if !c.is_whitespace() {
                before = if end > at + c.len_utf8() { '_' } else { c };
            }
            at = end;
        }
        out
    }

    fn match_factor_call_at(&self, text: &str, start: usize, restriction: &str) -> Result<Option<(usize, Target)>> {
        let rest = &text[start..];
        let Some((function, after_fn)) = ["i", "C", "sunab", "etwfe"].iter().find_map(|f| Some((*f, rest.strip_prefix(f)?)))
        else {
            return Ok(None);
        };
        let ws = after_fn.len() - after_fn.trim_start().len();
        if !after_fn[ws..].starts_with('(') {
            return Ok(None);
        }
        let open = start + function.len() + ws;
        let Some(close) = find_matching_paren(text, open) else {
            return Ok(None);
        };
        let inner = &text[open + 1..close];
        let Some(parts) = split_top_level(inner, ',', false) else {
            return Ok(None);
        };
        let is_event_study = matches!(function, "sunab" | "etwfe");
        let mut positional = Vec::new();
        let mut saw_ref = false;
        for part in parts {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            if is_ref_arg(trimmed) {
                // sunab() has two of them
                if saw_ref && !is_event_study {
                    return Ok(None);
                }
                saw_ref = true;
            } else {
                positional.push(trimmed);
            }
        }
        let canonical = match positional.as_slice() {
            [col] => format!("i({col})"),
            [cohort, time] if is_event_study => format!("{function}({cohort}, {time})"),
            [col, by] => format!("i({col}, {by})"),
            _ => return Ok(None),
        };
        let norm = strip_ws_outside_backticks(&canonical);
        let Some(found) = self.factor_by_norm.get(&norm) else {
            return Ok(None);
        };
        if found.len() > 1 {
            let names: Vec<&str> = found.iter().map(|(k, _)| k.as_str()).collect();
            return Err(Error::Message(format!(
                "ambiguous factor term '{}' in restriction '{restriction}': matches {}",
                &text[start..=close],
                names.join(", ")
            )));
        }
        let (key, members) = &found[0];
        Ok(Some((close + 1, Target::Factor { key: key.clone(), members: members.clone() })))
    }
}

/// Whether the text at `end` continues a longer name, such as `year::2000` after `year`.
fn name_goes_on(text: &str, end: usize) -> bool {
    let next = text[end..].chars().next();
    text[end..].trim_start().starts_with(':')
        || (next.is_some_and(is_word_char) && text[..end].chars().last().is_some_and(is_word_char))
}

fn pick_best(entries: &[&NameEntry], shown: &str, restriction: &str) -> Result<Option<Target>> {
    if entries.is_empty() {
        return Ok(None);
    }
    let has_non_alias = entries.iter().any(|e| !e.is_alias);
    let mut cands: Vec<&NameEntry> = entries.iter().copied().filter(|e| !has_non_alias || !e.is_alias).collect();
    let has_coef = cands.iter().any(|e| !matches!(e.target, Target::Factor { .. }));
    if has_coef {
        cands.retain(|e| !matches!(e.target, Target::Factor { .. }));
    }
    let mut distinct: Vec<&NameEntry> = Vec::new();
    for entry in cands {
        if !distinct.iter().any(|d| d.target == entry.target) {
            distinct.push(entry);
        }
    }
    if distinct.len() > 1 {
        let names: Vec<&str> = distinct.iter().map(|e| e.pattern.as_str()).collect();
        return Err(Error::Message(format!(
            "ambiguous name '{shown}' in restriction '{restriction}': matches {}",
            names.join(", ")
        )));
    }
    Ok(Some(distinct[0].target.clone()))
}

fn intercept_alias(name: &str) -> Option<&'static str> {
    match name {
        "Intercept" => Some("(Intercept)"),
        "(Intercept)" => Some("Intercept"),
        _ => None,
    }
}

fn plain_factor_column(key: &str) -> Option<&str> {
    let inner = key.strip_prefix("i(")?.strip_suffix(')')?;
    let parts = split_top_level(inner, ',', false)?;
    (parts.len() == 1).then(|| parts[0].trim())
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '.'
}

fn is_ref_arg(arg: &str) -> bool {
    let Some((left, right)) = arg.split_once('=') else {
        return false;
    };
    matches!(left.trim(), "ref" | "ref.p" | "ref.c") && !right.starts_with('=')
}

fn strip_ws_outside_backticks(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_bt = false;
    for ch in s.chars() {
        if ch == '`' {
            in_bt = !in_bt;
            out.push(ch);
        } else if in_bt || !ch.is_whitespace() {
            out.push(ch);
        }
    }
    out
}

/// Match `pattern` against `text[start..]` ignoring whitespace; returns `(end_byte, exact)`.
fn match_ignoring_ws(text: &str, start: usize, pattern: &str) -> Option<(usize, bool)> {
    let mut t_iter = text[start..].char_indices().filter(|(_, c)| !c.is_whitespace());
    let mut p_iter = pattern.chars().filter(|c| !c.is_whitespace());
    let mut end = start;
    let mut saw_any = false;
    for pc in p_iter.by_ref() {
        let (off, tc) = t_iter.next()?;
        if tc != pc {
            return None;
        }
        end = start + off + tc.len_utf8();
        saw_any = true;
    }
    saw_any.then(|| (end, &text[start..end] == pattern))
}

fn find_matching_paren(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_bt = false;
    let mut quote: Option<char> = None;
    for (off, ch) in text[open..].char_indices() {
        if in_bt {
            if ch == '`' {
                in_bt = false;
            }
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '`' => in_bt = true,
            '\'' | '"' if depth > 0 => quote = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + off);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split `text` on `sep` outside parentheses, backticks, and quotes inside parentheses.
/// Returns `None` if delimiters are unclosed.
fn split_top_level(text: &str, sep: char, report_eq_ops: bool) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_bt = false;
    let mut quote: Option<char> = None;
    let mut start = 0usize;
    let bytes = text.as_bytes();
    for (i, ch) in text.char_indices() {
        if in_bt {
            if ch == '`' {
                in_bt = false;
            }
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '`' => in_bt = true,
            '\'' | '"' if depth > 0 => quote = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth = depth.checked_sub(1)?;
            }
            c if c == sep && depth == 0 => {
                if report_eq_ops && sep == '=' {
                    let prev = if i > 0 { bytes[i - 1] } else { 0 };
                    let next = bytes.get(i + 1).copied().unwrap_or(0);
                    if next == b'=' || matches!(prev, b'!' | b'<' | b'>') {
                        return None;
                    }
                }
                parts.push(&text[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    if depth != 0 || in_bt || quote.is_some() {
        return None;
    }
    parts.push(&text[start..]);
    Some(parts)
}

/// Find the byte position of the first delimiter problem for clear syntax errors.
fn delimiter_error(text: &str, base: usize, sep: char) -> Error {
    let mut depth = 0usize;
    let mut open_pos = 0usize;
    let mut in_bt = false;
    let mut bt_pos = 0usize;
    let mut quote: Option<char> = None;
    let mut q_pos = 0usize;
    let bytes = text.as_bytes();
    for (i, ch) in text.char_indices() {
        if in_bt {
            if ch == '`' {
                in_bt = false;
            }
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '`' => {
                in_bt = true;
                bt_pos = i;
            }
            '\'' | '"' if depth > 0 => {
                quote = Some(ch);
                q_pos = i;
            }
            '(' => {
                if depth == 0 {
                    open_pos = i;
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return Error::Message(format!("unexpected ')' at position {}", base + i + 1));
                }
                depth -= 1;
            }
            c if c == sep && depth == 0 && sep == '=' => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                if next == b'=' {
                    return Error::Message(format!(
                        "use '=' instead of '==' at position {}",
                        base + i + 1
                    ));
                }
                if matches!(prev, b'!' | b'<' | b'>') {
                    return Error::Message(format!(
                        "unexpected '=' at position {}",
                        base + i + 1
                    ));
                }
            }
            _ => {}
        }
    }
    if in_bt {
        Error::Message(format!("unclosed backtick at position {}", base + bt_pos + 1))
    } else if quote.is_some() {
        Error::Message(format!("unclosed quote at position {}", base + q_pos + 1))
    } else if depth > 0 {
        Error::Message(format!("unclosed '(' at position {}", base + open_pos + 1))
    } else {
        Error::Message(format!("invalid syntax at position {}", base + 1))
    }
}

#[derive(Clone, Copy, Debug)]
enum Func {
    Log,
    Exp,
    Sqrt,
}

#[derive(Clone, Debug)]
enum Op {
    Num(f64),
    Coef(usize),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Call(Func),
}

struct CompiledExpr {
    ops: Vec<Op>,
    has_coef: bool,
}

struct Parser<'a> {
    text: &'a str,
    pos: usize,
    base: usize,
    restriction: &'a str,
    names: &'a NameTable,
    ops: Vec<Op>,
    has_coef: bool,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, base: usize, restriction: &'a str, names: &'a NameTable) -> Self {
        Self { text, pos: 0, base, restriction, names, ops: Vec::new(), has_coef: false, depth: 0 }
    }

    fn skip_ws(&mut self) {
        let rest = &self.text[self.pos..];
        self.pos += rest.len() - rest.trim_start().len();
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Error::Message(format!(
                "hypothesis is nested too deeply at position {}",
                self.base + self.pos + 1
            )));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn parse(mut self) -> Result<CompiledExpr> {
        self.skip_ws();
        if self.pos >= self.text.len() {
            return Err(Error::Message(format!(
                "expected expression at position {}",
                self.base + self.pos + 1
            )));
        }
        self.parse_expr()?;
        self.skip_ws();
        if self.pos < self.text.len() {
            return Err(Error::Message(format!(
                "unexpected '{}' at position {}",
                self.text[self.pos..].chars().next().unwrap(),
                self.base + self.pos + 1
            )));
        }
        Ok(CompiledExpr { ops: self.ops, has_coef: self.has_coef })
    }

    fn parse_expr(&mut self) -> Result<()> {
        self.enter()?;
        self.parse_term()?;
        loop {
            self.skip_ws();
            let op = match self.text.as_bytes().get(self.pos) {
                Some(b'+') => Op::Add,
                Some(b'-') => Op::Sub,
                _ => break,
            };
            self.pos += 1;
            self.parse_term()?;
            self.ops.push(op);
        }
        self.leave();
        Ok(())
    }

    fn parse_term(&mut self) -> Result<()> {
        self.enter()?;
        self.parse_unary()?;
        loop {
            self.skip_ws();
            let op = match self.text.as_bytes().get(self.pos) {
                Some(b'*') if self.text.as_bytes().get(self.pos + 1) != Some(&b'*') => Op::Mul,
                Some(b'/') => Op::Div,
                _ => break,
            };
            self.pos += 1;
            self.parse_unary()?;
            self.ops.push(op);
        }
        self.leave();
        Ok(())
    }

    fn parse_unary(&mut self) -> Result<()> {
        self.enter()?;
        self.skip_ws();
        match self.text.as_bytes().get(self.pos) {
            Some(b'-') => {
                self.pos += 1;
                self.parse_unary()?;
                self.ops.push(Op::Neg);
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()?;
            }
            _ => self.parse_power()?,
        }
        self.leave();
        Ok(())
    }

    fn parse_power(&mut self) -> Result<()> {
        self.enter()?;
        self.parse_primary()?;
        self.skip_ws();
        let rest = &self.text[self.pos..];
        let step = if rest.starts_with('^') {
            1
        } else if rest.starts_with("**") {
            2
        } else {
            0
        };
        if step > 0 {
            self.pos += step;
            self.parse_unary()?;
            self.ops.push(Op::Pow);
        }
        self.leave();
        Ok(())
    }

    fn parse_primary(&mut self) -> Result<()> {
        self.enter()?;
        self.skip_ws();
        if self.pos >= self.text.len() {
            return Err(Error::Message(format!(
                "expected expression at position {}",
                self.base + self.pos + 1
            )));
        }

        if let Some((end, target)) = self.names.match_at(self.text, self.pos, self.restriction)? {
            match target {
                Target::Coef(idx) => {
                    self.pos = end;
                    self.ops.push(Op::Coef(idx));
                    self.has_coef = true;
                    self.leave();
                    return Ok(());
                }
                Target::Dropped(name) => {
                    return Err(Error::Message(format!(
                        "coefficient '{name}' in restriction '{}' was dropped as collinear",
                        self.restriction
                    )));
                }
                Target::Factor { key, .. } => {
                    return Err(Error::Message(format!(
                        "factor term '{key}' in restriction '{}' can only stand alone or be set equal to an expression without coefficients",
                        self.restriction
                    )));
                }
            }
        }

        let rest = &self.text[self.pos..];
        if rest.starts_with('(') {
            let open = self.pos;
            self.pos += 1;
            self.parse_expr()?;
            self.skip_ws();
            if !self.text[self.pos..].starts_with(')') {
                return Err(Error::Message(format!(
                    "expected ')' at position {} to close '(' at position {}",
                    self.base + self.pos + 1,
                    self.base + open + 1
                )));
            }
            self.pos += 1;
            self.leave();
            return Ok(());
        }

        if let Some((end, val)) = parse_number(self.text, self.pos) {
            self.pos = end;
            self.ops.push(Op::Num(val));
            self.leave();
            return Ok(());
        }

        if let Some((func, open)) = parse_func_call(self.text, self.pos) {
            self.pos = open + 1;
            self.parse_expr()?;
            self.skip_ws();
            if !self.text[self.pos..].starts_with(')') {
                return Err(Error::Message(format!(
                    "expected ')' at position {} to close '(' at position {}",
                    self.base + self.pos + 1,
                    self.base + open + 1
                )));
            }
            self.pos += 1;
            self.ops.push(Op::Call(func));
            self.leave();
            return Ok(());
        }

        if let Some(ident) = read_unknown_token(rest) {
            return Err(self.names.unknown_error(ident, self.restriction));
        }

        Err(Error::Message(format!(
            "unexpected '{}' at position {}",
            rest.chars().next().unwrap(),
            self.base + self.pos + 1
        )))
    }
}

fn parse_number(text: &str, start: usize) -> Option<(usize, f64)> {
    let bytes = text.as_bytes();
    let mut i = start;
    if i >= bytes.len() || !(bytes[i].is_ascii_digit() || bytes[i] == b'.') {
        return None;
    }
    let mut digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    let before_exp = i;
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            i = j;
        } else {
            i = before_exp;
        }
    }
    let val: f64 = text[start..i].parse().ok()?;
    Some((i, val))
}

fn parse_func_call(text: &str, start: usize) -> Option<(Func, usize)> {
    let rest = &text[start..];
    let (name, func) = [
        ("sqrt", Func::Sqrt),
        ("log", Func::Log),
        ("exp", Func::Exp),
    ]
    .into_iter()
    .find(|(n, _)| rest.starts_with(n))?;
    let after = &rest[name.len()..];
    if after.chars().next().is_some_and(is_word_char) {
        return None;
    }
    let ws = after.len() - after.trim_start().len();
    after[ws..].starts_with('(').then_some((func, start + name.len() + ws))
}

fn read_unknown_token(rest: &str) -> Option<&str> {
    let first = rest.chars().next()?;
    if !(first.is_alphabetic() || first == '_') {
        return None;
    }
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if is_word_char(ch) || ch == ':' {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    Some(&rest[..end])
}

struct Dual {
    val: f64,
    grad: Vec<f64>,
}

fn eval_ops(
    ops: &[Op],
    coef_vals: &[f64],
    local_idx: &HashMap<usize, usize>,
    m: usize,
    restriction: &str,
) -> Result<(f64, Vec<f64>)> {
    let mut stack: Vec<Dual> = Vec::with_capacity(8);
    for op in ops {
        let next = match op {
            Op::Num(v) => Dual { val: *v, grad: vec![0.0; m] },
            Op::Coef(idx) => {
                let mut grad = vec![0.0; m];
                grad[local_idx[idx]] = 1.0;
                Dual { val: coef_vals[*idx], grad }
            }
            Op::Neg => {
                let mut a = stack.pop().expect("valid stack");
                a.val = -a.val;
                for g in &mut a.grad {
                    *g = -*g;
                }
                a
            }
            Op::Add => {
                let b = stack.pop().expect("valid stack");
                let mut a = stack.pop().expect("valid stack");
                a.val += b.val;
                for (ag, bg) in a.grad.iter_mut().zip(&b.grad) {
                    *ag += bg;
                }
                a
            }
            Op::Sub => {
                let b = stack.pop().expect("valid stack");
                let mut a = stack.pop().expect("valid stack");
                a.val -= b.val;
                for (ag, bg) in a.grad.iter_mut().zip(&b.grad) {
                    *ag -= bg;
                }
                a
            }
            Op::Mul => {
                let b = stack.pop().expect("valid stack");
                let mut a = stack.pop().expect("valid stack");
                let av = a.val;
                a.val *= b.val;
                for (ag, bg) in a.grad.iter_mut().zip(&b.grad) {
                    *ag = *ag * b.val + av * bg;
                }
                a
            }
            Op::Div => {
                let b = stack.pop().expect("valid stack");
                let mut a = stack.pop().expect("valid stack");
                let val = a.val / b.val;
                a.val = val;
                for (ag, bg) in a.grad.iter_mut().zip(&b.grad) {
                    *ag = *ag / b.val - val * (bg / b.val);
                }
                a
            }
            Op::Pow => {
                let b = stack.pop().expect("valid stack");
                let mut a = stack.pop().expect("valid stack");
                let val = a.val.powf(b.val);
                let b_const = b.grad.iter().all(|&g| g == 0.0);
                let d_a = if b_const && b.val == 0.0 { 0.0 } else { b.val * a.val.powf(b.val - 1.0) };
                let d_b = if b_const { 0.0 } else { val * a.val.ln() };
                a.val = val;
                for (ag, &bg) in a.grad.iter_mut().zip(&b.grad) {
                    let ta = if *ag == 0.0 { 0.0 } else { d_a * *ag };
                    let tb = if bg == 0.0 { 0.0 } else { d_b * bg };
                    *ag = ta + tb;
                }
                a
            }
            Op::Call(func) => {
                let mut a = stack.pop().expect("valid stack");
                match func {
                    Func::Log => {
                        let av = a.val;
                        a.val = av.ln();
                        for g in &mut a.grad {
                            *g /= av;
                        }
                    }
                    Func::Exp => {
                        let ev = a.val.exp();
                        a.val = ev;
                        for g in &mut a.grad {
                            *g *= ev;
                        }
                    }
                    Func::Sqrt => {
                        let sv = a.val.sqrt();
                        a.val = sv;
                        for g in &mut a.grad {
                            *g = if *g == 0.0 { 0.0 } else { *g / (2.0 * sv) };
                        }
                    }
                }
                a
            }
        };
        stack.push(next);
    }
    let out = stack.pop().expect("valid result");
    if !out.val.is_finite() || out.grad.iter().any(|g| !g.is_finite()) {
        return Err(Error::Message(format!(
            "non-finite value or derivative in restriction '{restriction}'"
        )));
    }
    Ok((out.val, out.grad))
}

enum Side {
    Factor { key: String, members: Vec<String> },
    Expr(CompiledExpr),
}

fn parse_side(text: &str, base: usize, restriction: &str, names: &NameTable) -> Result<Side> {
    let lead = text.len() - text.trim_start().len();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::Message(format!(
            "expected expression at position {}",
            base + lead + 1
        )));
    }
    if let Some((end, Target::Factor { key, members })) = names.match_at(text, lead, restriction)? {
        if text[end..].trim().is_empty() {
            return Ok(Side::Factor { key, members });
        }
    }
    Ok(Side::Expr(Parser::new(text, base, restriction, names).parse()?))
}

fn expand_factor_members(
    key: &str,
    members: &[String],
    coef_names: &[String],
    dropped: &[String],
) -> Result<Vec<usize>> {
    let mut kept = Vec::new();
    let mut saw_dropped = false;
    for member in members {
        if let Some(idx) = coef_names.iter().position(|n| n == member) {
            kept.push(idx);
        } else if dropped.contains(member) {
            saw_dropped = true;
        }
    }
    if kept.is_empty() {
        return Err(Error::Message(if saw_dropped {
            format!("all coefficients of factor term '{key}' were dropped as collinear")
        } else {
            format!("factor term '{key}' has no coefficients in the model")
        }));
    }
    Ok(kept)
}

fn compile_restrictions(
    hypothesis: &str,
    names: &NameTable,
    coef_names: &[String],
    dropped: &[String],
) -> Result<Vec<(String, Vec<Op>)>> {
    let masked = names.mask(hypothesis);
    let parts = split_top_level(&masked, ',', false).ok_or_else(|| delimiter_error(&masked, 0, ','))?;
    let mut out = Vec::new();
    let mut offset = 0usize;
    for masked_part in parts {
        let part_base = offset;
        offset += masked_part.len() + 1;
        let raw = &hypothesis[part_base..part_base + masked_part.len()];
        let lead = raw.len() - raw.trim_start().len();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(Error::Message(format!(
                "empty restriction at position {}",
                part_base + lead + 1
            )));
        }
        let mut side_start = part_base;
        let sides: Vec<&str> = split_top_level(masked_part, '=', true)
            .ok_or_else(|| delimiter_error(masked_part, part_base, '='))?
            .into_iter()
            .map(|side| {
                let start = side_start;
                side_start += side.len() + 1;
                &hypothesis[start..start + side.len()]
            })
            .collect();
        if sides.len() == 1 {
            let side = parse_side(sides[0], part_base, trimmed, names)?;
            match side {
                Side::Factor { key, members } => {
                    for idx in expand_factor_members(&key, &members, coef_names, dropped)? {
                        out.push((format!("{} = 0", coef_names[idx]), vec![Op::Coef(idx)]));
                    }
                }
                Side::Expr(expr) => {
                    if !expr.has_coef {
                        return Err(Error::Message(format!(
                            "restriction '{trimmed}' contains no coefficient"
                        )));
                    }
                    out.push((trimmed.to_string(), expr.ops));
                }
            }
            continue;
        }
        let mut parsed = Vec::with_capacity(sides.len());
        let mut side_base = part_base;
        for s in &sides {
            parsed.push((s.trim(), parse_side(s, side_base, trimmed, names)?));
            side_base += s.len() + 1;
        }
        for pair in parsed.windows(2) {
            let ((l_text, left), (r_text, right)) = (&pair[0], &pair[1]);
            let label = format!("{l_text} = {r_text}");
            match (left, right) {
                (Side::Factor { key, members }, Side::Expr(rhs)) if !rhs.has_coef => {
                    for idx in expand_factor_members(key, members, coef_names, dropped)? {
                        let mut ops = vec![Op::Coef(idx)];
                        ops.extend(rhs.ops.iter().cloned());
                        ops.push(Op::Sub);
                        out.push((format!("{} = {r_text}", coef_names[idx]), ops));
                    }
                }
                (Side::Expr(lhs), Side::Factor { key, members }) if !lhs.has_coef => {
                    for idx in expand_factor_members(key, members, coef_names, dropped)? {
                        let mut ops = lhs.ops.clone();
                        ops.push(Op::Coef(idx));
                        ops.push(Op::Sub);
                        out.push((format!("{l_text} = {}", coef_names[idx]), ops));
                    }
                }
                (Side::Factor { key, .. }, _) | (_, Side::Factor { key, .. }) => {
                    return Err(Error::Message(format!(
                        "factor term '{key}' in restriction '{label}' can only stand alone or be set equal to an expression without coefficients"
                    )));
                }
                (Side::Expr(lhs), Side::Expr(rhs)) => {
                    if !lhs.has_coef && !rhs.has_coef {
                        return Err(Error::Message(format!(
                            "restriction '{label}' contains no coefficient"
                        )));
                    }
                    let mut ops = lhs.ops.clone();
                    ops.extend(rhs.ops.iter().cloned());
                    ops.push(Op::Sub);
                    out.push((label, ops));
                }
            }
        }
    }
    Ok(out)
}

fn check_jacobian_rank(r: &[f64], q: usize, m: usize) -> bool {
    let mut scaled = vec![0.0f64; q * m];
    for i in 0..q {
        let row = &r[i * m..(i + 1) * m];
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return false;
        }
        for (j, &x) in row.iter().enumerate() {
            scaled[i * m + j] = x / norm;
        }
    }
    let mut gram = vec![0.0f64; q * q];
    for i in 0..q {
        for j in i..q {
            let dot: f64 = (0..m).map(|k| scaled[i * m + k] * scaled[j * m + k]).sum();
            gram[i * q + j] = dot;
            gram[j * q + i] = dot;
        }
    }
    eigh(&gram, q).0.iter().all(|&e| e.is_finite() && e > RANK_TOL)
}

fn run_test(req: TestRequest) -> Result<TestResult> {
    let k = req.coef_names.len();
    if req.coefficients.len() != k {
        return Err(Error::Message(format!(
            "coefficients length ({}) must match coef_names length ({k})",
            req.coefficients.len()
        )));
    }
    let Some(vcov) = req.vcov else {
        return Err(Error::Message(
            "this fit has no covariance matrix; refit with standard errors (not vcov = \"none\")".into(),
        ));
    };
    if vcov.len() != k || vcov.iter().any(|row| row.len() != k) {
        return Err(Error::Message(format!("vcov must be a {k} x {k} matrix")));
    }

    let restrictions = match req.hypothesis {
        None => {
            let non_intercept: Vec<usize> = req
                .coef_names
                .iter()
                .enumerate()
                .filter(|(_, n)| *n != "Intercept" && *n != "(Intercept)")
                .map(|(i, _)| i)
                .collect();
            if non_intercept.is_empty() {
                return Err(Error::Message("there are no non-intercept coefficients to test".into()));
            }
            non_intercept
                .into_iter()
                .map(|idx| (format!("{} = 0", req.coef_names[idx]), vec![Op::Coef(idx)]))
                .collect()
        }
        Some(text) => {
            let names = NameTable::new(&req.coef_names, &req.dropped_collinear, &req.factor_terms);
            compile_restrictions(&text, &names, &req.coef_names, &req.dropped_collinear)?
        }
    };

    let mut used = Vec::new();
    let mut local_idx = HashMap::new();
    for (_, ops) in &restrictions {
        for op in ops {
            if let Op::Coef(idx) = *op {
                local_idx.entry(idx).or_insert_with(|| {
                    let pos = used.len();
                    used.push(idx);
                    pos
                });
            }
        }
    }
    let q = restrictions.len();
    let m = used.len();

    let mut coef_vals = vec![f64::NAN; k];
    for &idx in &used {
        let Some(v) = req.coefficients[idx].filter(|v| v.is_finite()) else {
            return Err(Error::Message(format!(
                "coefficient '{}' is not finite",
                req.coef_names[idx]
            )));
        };
        coef_vals[idx] = v;
    }

    let mut g = Vec::with_capacity(q);
    let mut r = Vec::with_capacity(q * m);
    for (label, ops) in &restrictions {
        let (val, grad) = eval_ops(ops, &coef_vals, &local_idx, m, label)?;
        if grad.iter().all(|&d| d == 0.0) {
            return Err(Error::Message(format!(
                "restriction '{label}' does not change with the coefficients at their estimates"
            )));
        }
        g.push(val);
        r.extend(grad);
    }

    let mut v_sub = Vec::with_capacity(m * m);
    for &i in &used {
        for &j in &used {
            let Some(val) = vcov[i][j].filter(|v| v.is_finite()) else {
                return Err(Error::Message(format!(
                    "covariance matrix entry for ('{}', '{}') is not finite",
                    req.coef_names[i], req.coef_names[j]
                )));
            };
            v_sub.push(val);
        }
    }

    if q == 1 {
        let est = g[0];
        let mut var = 0.0f64;
        for a in 0..m {
            for b in 0..m {
                var += r[a] * v_sub[a * m + b] * r[b];
            }
        }
        if !var.is_finite() {
            return Err(Error::Message(format!(
                "non-finite variance in restriction '{}'",
                restrictions[0].0
            )));
        }
        let se = var.max(0.0).sqrt();
        let statistic = (se > 0.0).then_some(est / se).filter(|t| t.is_finite());
        return Ok(TestResult { estimate: Some(est), std_error: Some(se), statistic, df1: 1 });
    }

    if !check_jacobian_rank(&r, q, m) {
        return Err(Error::Message(format!(
            "the restrictions repeat each other or are linearly dependent (rank of R is less than {q})"
        )));
    }

    // R V R'
    let mut vr = vec![0.0f64; m * q];
    for i in 0..m {
        for j in 0..q {
            let mut sum = 0.0f64;
            for p in 0..m {
                sum += v_sub[i * m + p] * r[j * m + p];
            }
            vr[i * q + j] = sum;
        }
    }
    let mut rvr = vec![0.0f64; q * q];
    for i in 0..q {
        for j in 0..q {
            let mut sum = 0.0f64;
            for p in 0..m {
                sum += r[i * m + p] * vr[p * q + j];
            }
            rvr[i * q + j] = sum;
        }
    }
    if rvr.iter().any(|x| !x.is_finite()) {
        return Err(Error::Message("non-finite covariance matrix R V R' for the restrictions".into()));
    }

    let statistic = wald_stat(&g, &rvr, q).ok_or_else(|| {
        Error::Message(
            "more restrictions than the covariance matrix allows, for example because there are too few clusters"
                .into(),
        )
    })?;
    Ok(TestResult { estimate: None, std_error: None, statistic: Some(statistic), df1: q })
}

/// Evaluate linear or nonlinear Wald / t-test hypotheses described by `request_json`.
pub fn test_coef(request_json: &str) -> Result<String> {
    let req: TestRequest = serde_json::from_str(request_json)
        .map_err(|e| Error::Message(format!("invalid test request: {e}")))?;
    let res = run_test(req)?;
    serde_json::to_string(&res).map_err(|e| Error::Message(format!("failed to serialize test result: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(
        hypothesis: Option<&str>,
        coef_names: &[&str],
        coefficients: &[f64],
        vcov: Option<Vec<Vec<f64>>>,
        factor_terms: &[(&str, &[&str])],
        dropped: &[&str],
    ) -> TestRequest {
        TestRequest {
            hypothesis: hypothesis.map(str::to_string),
            coef_names: coef_names.iter().map(|s| (*s).to_string()).collect(),
            coefficients: coefficients.iter().map(|&x| Some(x)).collect(),
            vcov: vcov.map(|m| m.into_iter().map(|r| r.into_iter().map(Some).collect()).collect()),
            factor_terms: factor_terms
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.iter().map(|s| (*s).to_string()).collect()))
                .collect(),
            dropped_collinear: dropped.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn diag(v: &[f64]) -> Vec<Vec<f64>> {
        let k = v.len();
        (0..k).map(|i| (0..k).map(|j| if i == j { v[i] } else { 0.0 }).collect()).collect()
    }

    fn approx(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "expected {a} ≈ {b} (diff {})", (a - b).abs());
    }

    #[test]
    fn linear_chain_and_implicit_zero() {
        let v = vec![vec![0.04, 0.01, 0.0], vec![0.01, 0.09, 0.02], vec![0.0, 0.02, 0.16]];
        let r1 = run_test(req(Some("x1 = x2"), &["x1", "x2", "x3"], &[1.0, 0.5, 2.0], Some(v.clone()), &[], &[])).unwrap();
        approx(r1.estimate.unwrap(), 0.5, 1e-12);
        approx(r1.std_error.unwrap(), (0.04 + 0.09 - 0.02_f64).sqrt(), 1e-12);
        approx(r1.statistic.unwrap(), 0.5 / (0.11_f64).sqrt(), 1e-12);
        assert_eq!(r1.df1, 1);

        let r2 = run_test(req(Some("x1 - x2"), &["x1", "x2", "x3"], &[1.0, 0.5, 2.0], Some(v.clone()), &[], &[])).unwrap();
        approx(r2.statistic.unwrap(), r1.statistic.unwrap(), 1e-12);

        let r3 = run_test(req(Some("x1 = x2 = x3"), &["x1", "x2", "x3"], &[1.0, 0.5, 2.0], Some(v.clone()), &[], &[])).unwrap();
        let r4 = run_test(req(Some("x1 - x2 = 0, x2 - x3 = 0"), &["x1", "x2", "x3"], &[1.0, 0.5, 2.0], Some(v), &[], &[])).unwrap();
        assert_eq!(r3.df1, 2);
        assert!(r3.estimate.is_none() && r3.std_error.is_none());
        approx(r3.statistic.unwrap(), r4.statistic.unwrap(), 1e-12);
    }

    #[test]
    fn precedence_and_derivatives() {
        // -x^2 is -(x^2), ** equals ^, right-associative power, scientific notation
        let r = run_test(req(Some("-x^2 = -4"), &["x"], &[3.0], Some(diag(&[0.25])), &[], &[])).unwrap();
        approx(r.estimate.unwrap(), -9.0 - (-4.0), 1e-12);
        // d(-x^2)/dx = -2x = -6, se = 6 * 0.5 = 3
        approx(r.std_error.unwrap(), 3.0, 1e-12);

        let r_pow = run_test(req(Some("x**2**3 = 1e-3"), &["x"], &[2.0], Some(diag(&[0.01])), &[], &[])).unwrap();
        approx(r_pow.estimate.unwrap(), 256.0 - 1e-3, 1e-12);
        approx(r_pow.std_error.unwrap(), 8.0 * 128.0 * 0.1, 1e-10);

        let r_neg_exp = run_test(req(Some("2^-x"), &["x"], &[3.0], Some(diag(&[0.04])), &[], &[])).unwrap();
        approx(r_neg_exp.estimate.unwrap(), 0.125, 1e-12);
        approx(r_neg_exp.std_error.unwrap(), (0.125 * 2.0_f64.ln()).abs() * 0.2, 1e-12);

        // exp(log(x)) + sqrt(y) / x at x=4, y=9
        let r_fn = run_test(req(Some("log(x) + exp(y) - sqrt(x) = 0"), &["x", "y"], &[4.0, 1.0], Some(diag(&[0.04, 0.09])), &[], &[])).unwrap();
        let est = 4.0_f64.ln() + 1.0_f64.exp() - 2.0;
        let dx = 1.0 / 4.0 - 1.0 / (2.0 * 2.0);
        let dy = 1.0_f64.exp();
        let se = (dx * dx * 0.04 + dy * dy * 0.09).sqrt();
        approx(r_fn.estimate.unwrap(), est, 1e-12);
        approx(r_fn.std_error.unwrap(), se, 1e-12);

        // (-x)^2 at x=3
        let r_paren = run_test(req(Some("(-x)^2 = 4"), &["x"], &[3.0], Some(diag(&[0.25])), &[], &[])).unwrap();
        approx(r_paren.estimate.unwrap(), 5.0, 1e-12);
        approx(r_paren.std_error.unwrap(), 3.0, 1e-12);
    }

    #[test]
    fn longest_name_whitespace_backticks_and_intercept() {
        // log(x) coefficient beats log() function; log( x ) matches log(x)
        let r = run_test(req(Some("log( x ) = 0"), &["x", "log(x)"], &[2.0, 5.0], Some(diag(&[1.0, 4.0])), &[], &[])).unwrap();
        approx(r.estimate.unwrap(), 5.0, 1e-12);
        approx(r.std_error.unwrap(), 2.0, 1e-12);

        // Backticks match exact name, and boundary prevents x matching inside x1
        let r2 = run_test(req(Some("`x` + x1 = 0"), &["x", "x1"], &[2.0, 3.0], Some(diag(&[1.0, 4.0])), &[], &[])).unwrap();
        approx(r2.estimate.unwrap(), 5.0, 1e-12);

        // Ambiguity error when whitespace collapses two distinct names, exact match wins
        let err = run_test(req(Some("log(  x  ) = 0"), &["log(x)", "log( x )"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap_err();
        assert!(format!("{err:?}").contains("ambiguous"), "got {err:?}");
        let exact = run_test(req(Some("log(x) = 0"), &["log(x)", "log( x )"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap();
        approx(exact.estimate.unwrap(), 1.0, 1e-12);

        // Intercept and (Intercept) are interchangeable
        let ri = run_test(req(Some("(Intercept) = 0"), &["Intercept", "x"], &[2.0, 3.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap();
        approx(ri.estimate.unwrap(), 2.0, 1e-12);
        let rp = run_test(req(Some("Intercept = 0"), &["(Intercept)", "x"], &[2.0, 3.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap();
        approx(rp.estimate.unwrap(), 2.0, 1e-12);

        // Commas, equal signs, brackets and quotes inside a name need no backticks
        let odd = ["r::A, b", "r::B (c", "r::d'E", "r::f=g", "r::A"];
        for (i, name) in odd.iter().enumerate() {
            for text in [format!("{name} = 0"), format!("({name}) - 0 = 0"), format!("0 = 1 * {name}")] {
                let got = run_test(req(Some(&text), &odd, &[1.0, 2.0, 3.0, 4.0, 5.0], Some(diag(&[1.0; 5])), &[], &[]));
                approx(got.unwrap().estimate.unwrap().abs(), i as f64 + 1.0, 1e-12);
            }
        }
        let joint = run_test(req(Some("r::A, r::A, b"), &odd, &[1.0; 5], Some(diag(&[1.0; 5])), &[], &[])).unwrap();
        assert_eq!(joint.df1, 2);

        // Comma inside backticks does not split restrictions
        let rc = run_test(req(Some("`a,b` = 0"), &["a,b"], &[7.0], Some(diag(&[1.0])), &[], &[])).unwrap();
        approx(rc.estimate.unwrap(), 7.0, 1e-12);
    }

    #[test]
    fn factor_terms_and_no_hypothesis() {
        let factors = &[("i(year)", &["year::2", "year::3"][..])];
        let r = run_test(req(Some("C(year, ref = 1) = 0"), &["Intercept", "year::2", "x"], &[1.0, 2.0, 3.0], Some(diag(&[1.0, 4.0, 1.0])), factors, &["year::3"])).unwrap();
        assert_eq!(r.df1, 1);
        approx(r.estimate.unwrap(), 2.0, 1e-12);

        // Plain name matches factor term if no coefficient has that name
        let r_plain = run_test(req(Some("year = 1 + 1"), &["year::2", "year::3"], &[2.0, 4.0], Some(diag(&[1.0, 1.0])), factors, &[])).unwrap();
        assert_eq!(r_plain.df1, 2);
        approx(r_plain.statistic.unwrap(), (0.0 + 4.0) / 2.0, 1e-12);

        // Coefficient named `year` beats factor alias `year`
        let r_coef = run_test(req(Some("year = 0"), &["year", "year::2", "year::3"], &[9.0, 2.0, 4.0], Some(diag(&[1.0, 1.0, 1.0])), factors, &[])).unwrap();
        assert_eq!(r_coef.df1, 1);
        approx(r_coef.estimate.unwrap(), 9.0, 1e-12);

        // Factor term cannot appear inside an expression or equal a coefficient
        for bad in ["i(year) + 1 = 0", "2 * i(year) = 0", "i(year) = x", "-i(year) = 0"] {
            let err = run_test(req(Some(bad), &["x", "year::2", "year::3"], &[1.0, 2.0, 3.0], Some(diag(&[1.0, 1.0, 1.0])), factors, &[])).unwrap_err();
            assert!(format!("{err:?}").contains("factor term"), "for {bad}: {err:?}");
        }

        // All dropped factor members -> error
        let err = run_test(req(Some("i(year) = 0"), &["x"], &[1.0], Some(diag(&[1.0])), factors, &["year::2", "year::3"])).unwrap_err();
        assert!(format!("{err:?}").contains("collinear"), "got {err:?}");

        // No hypothesis: 1 non-intercept coef gives t, >1 gives F, 0 gives error
        let r_one = run_test(req(None, &["Intercept", "x"], &[1.0, 3.0], Some(diag(&[1.0, 4.0])), &[], &[])).unwrap();
        assert_eq!(r_one.df1, 1);
        approx(r_one.statistic.unwrap(), 1.5, 1e-12);
        let r_two = run_test(req(None, &["Intercept", "x", "z"], &[1.0, 2.0, 4.0], Some(diag(&[1.0, 1.0, 4.0])), &[], &[])).unwrap();
        assert_eq!(r_two.df1, 2);
        approx(r_two.statistic.unwrap(), (4.0 + 4.0) / 2.0, 1e-12);
        assert!(run_test(req(None, &["Intercept"], &[1.0], Some(diag(&[1.0])), &[], &[])).is_err());
    }

    #[test]
    fn errors_and_zero_se() {
        // Zero SE on single restriction -> None statistic
        let rz = run_test(req(Some("x = 0"), &["x"], &[2.0], Some(diag(&[0.0])), &[], &[])).unwrap();
        assert!(rz.statistic.is_none());

        // Unknown name lists known names
        let e = run_test(req(Some("nope = 0"), &["x", "z"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("nope") && format!("{e:?}").contains("x, z"), "got {e:?}");

        // Dropped coefficient
        let e = run_test(req(Some("d = 0"), &["x"], &[1.0], Some(diag(&[1.0])), &[], &["d"])).unwrap_err();
        assert!(format!("{e:?}").contains("d") && format!("{e:?}").contains("collinear"), "got {e:?}");

        // No coefficient in restriction
        let e = run_test(req(Some("1 = 0"), &["x"], &[1.0], Some(diag(&[1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("no coefficient"), "got {e:?}");

        // Repeating restrictions
        let e = run_test(req(Some("x = 0, 2 * x = 0"), &["x", "z"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("repeat") || format!("{e:?}").contains("rank"), "got {e:?}");

        // Singular RVR' with full-rank R
        let sing = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let e = run_test(req(Some("x = 0, z = 0"), &["x", "z"], &[1.0, 2.0], Some(sing), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("too few clusters"), "got {e:?}");

        // No vcov
        let e = run_test(req(Some("x = 0"), &["x"], &[1.0], None, &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("no covariance matrix"), "got {e:?}");

        // Non-finite value / derivative
        let e = run_test(req(Some("log(x) = 0"), &["x"], &[-1.0], Some(diag(&[1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("non-finite") && format!("{e:?}").contains("log(x) = 0"), "got {e:?}");
        let e = run_test(req(Some("sqrt(x) = 0"), &["x"], &[0.0], Some(diag(&[1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("non-finite"), "got {e:?}");

        // Syntax errors with position
        for bad in ["x = ", "x == 0", "x + * y", "x = 0, ", "(x = 0"] {
            let e = run_test(req(Some(bad), &["x", "y"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), &[], &[])).unwrap_err();
            assert!(format!("{e:?}").contains("position"), "for {bad}: {e:?}");
        }
    }

    #[test]
    fn names_that_are_not_in_the_model() {
        let factors = &[("i(year)", &["year::2001"][..])];
        for (text, shown) in [("year::2000 = 0", "'year::2000'"), ("x:w = 0", "'x:w'"), ("x = x", "does not change")] {
            let err = run_test(req(Some(text), &["x", "year::2001"], &[1.0, 2.0], Some(diag(&[1.0, 1.0])), factors, &[]));
            let err = format!("{:?}", err.unwrap_err());
            assert!(err.contains(shown), "{text}: {err}");
        }
    }

    #[test]
    fn deep_nesting_does_not_overflow_stack() {
        let deep = format!("{}x{} = 0", "(".repeat(400), ")".repeat(400));
        let e = run_test(req(Some(&deep), &["x"], &[1.0], Some(diag(&[1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("nested too deeply"), "got {e:?}");
        let deep_neg = format!("{}x = 0", "-".repeat(400));
        let e = run_test(req(Some(&deep_neg), &["x"], &[1.0], Some(diag(&[1.0])), &[], &[])).unwrap_err();
        assert!(format!("{e:?}").contains("nested too deeply"), "got {e:?}");
    }
}
