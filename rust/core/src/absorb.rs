use std::collections::{HashMap, HashSet};

use crate::engine::{
    as_numbers, as_texts, query_scalar_usize, SqlFrame, TempCleanup, TempKind, WEIGHT_COLUMN,
};
use crate::host::{Column, Connection, Error, Result};
use crate::linalg::{build_reduced_matrix, pcg, solve_pcg, solve_reduced, CsrMatrix};
use crate::spec::{literal_f64, quote_ident, Options};

const MAX_DENSE_LEVELS: usize = 2_000;

pub struct Absorbed {
    pub frame: SqlFrame,
    pub levels: HashMap<String, usize>,
    pub redundant: HashSet<String>,
    pub ss_before: HashMap<String, f64>,
    pub method: String,
}

fn parse_memory_limit_bytes(raw: &str) -> Option<u128> {
    let s = raw.trim().to_ascii_uppercase().replace(' ', "");
    let s = s.strip_suffix('B').unwrap_or(&s);
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let num: f64 = s[..split].parse().ok()?;
    let unit = &s[split..];
    let mult: f64 = match unit {
        "" => 1.0,
        "K" => 1e3,
        "M" => 1e6,
        "G" => 1e9,
        "T" => 1e12,
        "KI" => 1024.0,
        "MI" => 1024.0 * 1024.0,
        "GI" => 1024.0 * 1024.0 * 1024.0,
        "TI" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    if !num.is_finite() || num <= 0.0 {
        return None;
    }
    Some((num * mult) as u128)
}

fn query_memory_limit_bytes(conn: &mut dyn Connection) -> Result<Option<u128>> {
    let cols = conn.query("SELECT CAST(current_setting('memory_limit') AS VARCHAR)")?;
    let raw = as_texts(&cols[0])?.first().cloned().flatten();
    Ok(raw.and_then(|text| parse_memory_limit_bytes(&text)))
}

/// A frame that is still a view (e.g. with `singletons = "keep"`) becomes a table, so that several
/// queries do not scan the source again.
pub fn materialize(conn: &mut dyn Connection, cleanup: &mut TempCleanup, frame: &mut SqlFrame) -> Result<()> {
    if !frame.is_view {
        return Ok(());
    }
    let work_name = cleanup.name("work");
    cleanup.track(TempKind::Table, work_name.clone());
    let old_view = std::mem::replace(&mut frame.table, work_name.clone());
    conn.execute(&format!(
        "CREATE TEMP TABLE {} AS SELECT * FROM {}",
        quote_ident(&work_name),
        quote_ident(&old_view)
    ))?;
    cleanup.drop_now(conn, TempKind::View, &old_view);
    frame.is_view = false;
    Ok(())
}

/// The design of Mundlak on a balanced panel: the outcome is demeaned and the group means of the
/// regressors become columns. Returns the levels per effect and the names of the group means.
pub fn add_group_means(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    frame: &mut SqlFrame,
    effects: &[String],
    outcome: &str,
    regressors: &[String],
) -> Result<(HashMap<String, usize>, Vec<String>)> {
    materialize(conn, cleanup, frame)?;
    let n_obs = frame.query_n_obs(conn)?;
    let qwork = quote_ident(&frame.table);
    let mut sizes = Vec::with_capacity(effects.len());
    for fe in effects {
        let key = frame.k(fe)?;
        let got = conn.query(&format!(
            "SELECT CAST(COUNT(*) AS DOUBLE), CAST(MIN(c) AS DOUBLE), CAST(MAX(c) AS DOUBLE) \
             FROM (SELECT COUNT(*) AS c FROM {qwork} GROUP BY {key})"
        ))?;
        sizes.push((as_numbers(&got[0])?[0], as_numbers(&got[1])?[0], as_numbers(&got[2])?[0]));
    }
    let levels: HashMap<String, usize> =
        effects.iter().zip(&sizes).map(|(fe, s)| (fe.clone(), s.0 as usize)).collect();
    let equal = n_obs > 0 && sizes.iter().all(|s| s.1 == s.2 && s.1 >= 2.0);
    let balanced =
        equal && (effects.len() == 1 || is_complete_cartesian_panel(conn, frame, effects, &levels, n_obs)?);
    check_balanced(balanced, effects.len())?;

    let y = frame.v(outcome)?;
    let mut demeaned = y.clone();
    let mut select = Vec::new();
    let mut names = Vec::new();
    for (i, fe) in effects.iter().enumerate() {
        let over = format!("OVER (PARTITION BY {})", frame.k(fe)?);
        demeaned += &format!(" - AVG({y}) {over}");
        for (j, x) in regressors.iter().enumerate() {
            let column = format!("_mean_{i}_{j}");
            select.push(format!("AVG({}) {over} AS {column}", frame.v(x)?));
            names.push((group_mean_name(&frame.position, i, j), column));
        }
    }
    if effects.len() == 2 {
        demeaned += &format!(" + AVG({y}) OVER ()");
    }
    select.push(format!("{demeaned} AS _demeaned"));
    let table = cleanup.name("mundlak");
    cleanup.track(TempKind::Table, table.clone());
    conn.execute(&format!(
        "CREATE TEMP TABLE {} AS SELECT *, {} FROM {qwork}",
        quote_ident(&table),
        select.join(", ")
    ))?;
    let old = std::mem::replace(&mut frame.table, table);
    cleanup.drop_now(conn, TempKind::Table, &old);

    frame.v_col.insert(outcome.to_string(), "_demeaned".into());
    for (name, column) in &names {
        frame.position.insert(name.clone(), frame.position.len());
        frame.numeric.insert(name.clone());
        frame.cols.push(name.clone());
        frame.v_col.insert(name.clone(), column.clone());
    }
    Ok((levels, names.into_iter().map(|n| n.0).collect()))
}

/// A name for the mean of regressor `j` within effect `i` that no column has.
pub fn group_mean_name(taken: &HashMap<String, usize>, i: usize, j: usize) -> String {
    let mut name = format!("_m_fe{i}_{j}");
    while taken.contains_key(&name) {
        name.insert(0, '_');
    }
    name
}

pub fn check_balanced(balanced: bool, n_effects: usize) -> Result<()> {
    let needs = match (balanced, n_effects) {
        (true, _) => return Ok(()),
        (_, 1) => "a balanced panel without singletons (equal group sizes >= 2)",
        _ => {
            "a complete balanced 2-way panel \
             (COUNT(*) == nFE1 * nFE2 == distinct pairs, nFE >= 2)"
        }
    };
    Err(Error::Message(format!(
        "fe_method='mundlak' requires {needs}; use fe_method='demean' for unbalanced panels."
    )))
}

pub fn absorb(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    mut frame: SqlFrame,
    effects: &[String],
    cols: &[String],
    options: &Options,
) -> Result<Absorbed> {
    let n_obs = frame.query_n_obs(conn)?;
    if n_obs == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression.".into(),
        ));
    }

    materialize(conn, cleanup, &mut frame)?;
    let qwork = quote_ident(&frame.table);
    let weight = frame.weight();
    let weighted = weight != "1";

    // 1. Pre-demean sum of squares and SDs
    let mut ss_before = HashMap::new();
    let mut sd_vec = Vec::with_capacity(cols.len());
    {
        let list = |f: &dyn Fn(usize, String) -> String| -> Result<String> {
            let parts = cols.iter().enumerate().map(|(i, c)| Ok(f(i, frame.v(c)?)));
            Ok(parts.collect::<Result<Vec<_>>>()?.join(", "))
        };
        let ss_exprs = if weighted {
            let means = conn.query(&format!(
                "SELECT {} FROM {qwork}",
                list(&|_, v| format!("CAST(SUM({weight} * {v}) / SUM({weight}) AS DOUBLE)"))?
            ))?;
            let means = means.iter().map(|m| Ok(literal_f64(as_numbers(m)?[0]))).collect::<Result<Vec<_>>>()?;
            list(&|i, v| format!("CAST(SUM({weight} * ({v} - {0}) * ({v} - {0})) AS DOUBLE)", means[i]))?
        } else {
            list(&|_, v| format!("CAST(COUNT(*) * VAR_POP({v}) AS DOUBLE)"))?
        };
        let row = conn.query(&format!("SELECT {ss_exprs} FROM {qwork}"))?;
        let n_dbl = n_obs as f64;
        for (i, c) in cols.iter().enumerate() {
            let val = as_numbers(&row[i])?[0];
            let ss = if val.is_finite() && val >= 0.0 {
                val
            } else {
                0.0
            };
            let sd = if ss > 0.0 {
                let s = (ss / n_dbl).sqrt();
                if s.is_finite() && s > 0.0 { s } else { 1.0 }
            } else {
                1.0
            };
            ss_before.insert(c.clone(), ss);
            sd_vec.push(sd);
        }
    }

    // 2. Count distinct levels per FE
    let mut levels: HashMap<String, usize> = HashMap::new();
    {
        let cnt_exprs = effects
            .iter()
            .map(|fe| {
                let kc = frame.k(fe)?;
                Ok(format!("CAST(COUNT(DISTINCT {kc}) AS DOUBLE)"))
            })
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let row = conn.query(&format!("SELECT {cnt_exprs} FROM {qwork}"))?;
        for (i, fe) in effects.iter().enumerate() {
            let cnt = as_numbers(&row[i])?[0];
            let cnt_u = if cnt.is_finite() && cnt > 0.0 {
                cnt.round() as usize
            } else {
                0
            };
            levels.insert(fe.clone(), cnt_u);
        }
    }

    // 3. An effect whose levels are unions of another one's levels (year in country-year) is
    // spanned by the finer one.
    let mut redundant = HashSet::new();
    for child in effects {
        for parent in effects {
            if child == parent
                || redundant.contains(child)
                || redundant.contains(parent)
                || levels[parent] > levels[child]
            {
                continue;
            }
            let q = format!(
                "SELECT 1.0::DOUBLE FROM {qwork} GROUP BY {} HAVING COUNT(DISTINCT {}) > 1 LIMIT 1",
                frame.k(child)?,
                frame.k(parent)?
            );
            let res = conn.query(&q)?;
            if as_numbers(&res[0])?.is_empty() {
                redundant.insert(parent.clone());
            }
        }
    }

    let active_fes: Vec<String> = effects
        .iter()
        .filter(|fe| !redundant.contains(*fe))
        .cloned()
        .collect();
    if active_fes.is_empty() {
        return Err(Error::Message(
            "no active fixed effects remain after nesting check".into(),
        ));
    }

    // Non-residual passthrough columns to preserve in the output table:
    // FE k_cols (kept), cluster k_cols (kept), and any columns in frame not in cols or effects.
    let cols_set: HashSet<&str> = cols.iter().map(String::as_str).collect();
    let mut passthrough_cols: Vec<(String, String)> = Vec::new();
    let mut seen_out = HashSet::new();
    for c in &frame.cols {
        if let Some(kc) = frame.k_col.get(c) {
            if seen_out.insert(kc.clone()) {
                passthrough_cols.push((kc.clone(), format!("src.{kc}")));
            }
        }
        if !cols_set.contains(c.as_str()) {
            if let Some(vc) = frame.v_col.get(c) {
                if seen_out.insert(vc.clone()) {
                    passthrough_cols.push((vc.clone(), format!("src.{vc}")));
                }
            }
        }
    }

    if weighted {
        passthrough_cols.push((WEIGHT_COLUMN.into(), format!("src.{WEIGHT_COLUMN}")));
    }

    let out_table = cleanup.name("dem");
    cleanup.track(TempKind::Table, out_table.clone());
    let qout = quote_ident(&out_table);

    let mut new_v_col = frame.v_col.clone();
    let resid_names: Vec<String> = (0..cols.len()).map(|j| format!("_resid_{j}")).collect();
    for (c, rn) in cols.iter().zip(resid_names.iter()) {
        new_v_col.insert(c.clone(), rn.clone());
    }

    let values: Vec<String> = cols
        .iter()
        .map(|c| match frame.v_col.get(c) {
            Some(vc) => Ok(format!("src.{vc}")),
            None => Ok(format!("CAST(src.{} AS DOUBLE)", frame.k(c)?)),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut select_parts: Vec<String> = passthrough_cols
        .iter()
        .map(|(alias, expr)| format!("{expr} AS {alias}"))
        .collect();

    let one_way = active_fes.len() == 1;
    let balanced = one_way || !weighted && is_complete_cartesian_panel(conn, &frame, &active_fes, &levels, n_obs)?;
    let method = if balanced {
        // Group means are exact here: subtract each and add back the overall mean.
        for (v, rn) in values.iter().zip(&resid_names) {
            let means = active_fes
                .iter()
                .map(|fe| Ok(group_mean(&weight, v, &format!("src.{}", frame.k(fe)?))))
                .collect::<Result<Vec<_>>>()?
                .join(" + ");
            let back = if one_way {
                String::new()
            } else {
                format!(" + {} * AVG({v}) OVER ()", active_fes.len() - 1)
            };
            select_parts.push(format!("{v} - ({means}){back} AS {rn}"));
        }
        conn.execute(&format!(
            "CREATE TEMP TABLE {qout} AS SELECT {} FROM {qwork} src",
            select_parts.join(", ")
        ))?;
        if one_way { "one-way" } else { "balanced-panel" }
    } else {
        // The effect with most levels is eliminated.
        let mut ordered = active_fes;
        ordered.sort_by_key(|fe| std::cmp::Reverse(levels[fe]));
        let problem = Reduced {
            keys: ordered.iter().map(|fe| Ok(frame.k(fe)?.to_string())).collect::<Result<_>>()?,
            levels: ordered.iter().map(|fe| levels[fe]).collect(),
            values,
            weight,
            sd: sd_vec,
            n_rows: frame.query_n_rows(conn)?,
        };
        problem.absorb(conn, cleanup, &qwork, &qout, select_parts, &resid_names, options)?
    }
    .to_string();

    // Drop pre-absorption working table immediately
    let old_kind = frame.temp_kind();
    let old_table = frame.table;
    cleanup.drop_now(conn, old_kind, &old_table);

    let out_frame = SqlFrame {
        table: out_table,
        is_view: false,
        cols: frame.cols,
        position: frame.position,
        k_col: frame.k_col,
        v_col: new_v_col,
        numeric: frame.numeric,
        group_keys: frame.group_keys,
        keys: None,
        off: HashMap::new(),
        count: frame.count,
        analytic: frame.analytic,
        log_weights: frame.log_weights,
        n_obs: Some(n_obs),
        dropped_nonfinite: frame.dropped_nonfinite,
        dropped_singletons: frame.dropped_singletons,
    };

    Ok(Absorbed {
        frame: out_frame,
        levels,
        redundant,
        ss_before,
        method,
    })
}

/// Mean of `x` in the group of each row.
fn group_mean(weight: &str, x: &str, group: &str) -> String {
    let over = format!("OVER (PARTITION BY {group})");
    if weight == "1" {
        format!("AVG({x}) {over}")
    } else {
        format!("(SUM({weight} * {x}) {over} / SUM({weight}) {over})")
    }
}

/// Two or more effects: eliminate the first and solve for the levels of the others, which are
/// numbered through (`R` in total).
struct Reduced {
    /// Key columns and numbers of levels, most levels first.
    keys: Vec<String>,
    levels: Vec<usize>,
    /// One expression per column to absorb, on the table alias `src`.
    values: Vec<String>,
    /// `SqlFrame::weight`; the sums of weights take the place of the rows per level.
    weight: String,
    sd: Vec<f64>,
    n_rows: usize,
}

impl Reduced {
    /// Bytes for the cells and the level effects in memory.
    fn bytes_needed(&self, exact: bool) -> f64 {
        let (r, k) = (self.levels[1..].iter().sum::<usize>() as f64, self.values.len() as f64);
        let mut cells = 0.0;
        for (i, &a) in self.levels.iter().enumerate() {
            for &b in &self.levels[i + 1..] {
                cells += (self.n_rows as f64).min(a as f64 * b as f64);
            }
        }
        64.0 * cells + 16.0 * if exact { r * r } else { self.levels[0] as f64 * k }
    }

    #[allow(clippy::too_many_arguments)]
    fn absorb(
        &self,
        conn: &mut dyn Connection,
        cleanup: &mut TempCleanup,
        qwork: &str,
        qout: &str,
        mut select_parts: Vec<String>,
        resid_names: &[String],
        options: &Options,
    ) -> Result<&'static str> {
        let (m, k) = (self.levels.len() - 1, self.values.len());
        let w = self.weight.as_str();
        let weighted = w != "1";
        let mut offsets = vec![0usize];
        for l in &self.levels[1..] {
            offsets.push(offsets[offsets.len() - 1] + l);
        }
        let r = offsets[m];
        let exact = r <= MAX_DENSE_LEVELS;
        let fits = match query_memory_limit_bytes(conn)? {
            Some(limit) => self.bytes_needed(exact) <= 0.45 * limit as f64,
            None => true,
        };
        let method = match (fits, exact) {
            (false, _) => "pcg-sql",
            (true, true) => "direct",
            (true, false) => "pcg-memory",
        };

        // Number the levels of each effect; `l0`, `l1`, ... are numbered through.
        let mut joins = String::new();
        for (i, key) in self.keys.iter().enumerate() {
            let dict = cleanup.name(&format!("dict{i}"));
            cleanup.track(TempKind::Table, dict.clone());
            let qdict = quote_ident(&dict);
            conn.execute(&format!(
                "CREATE TEMP TABLE {qdict} AS SELECT {key}, CAST(ROW_NUMBER() OVER (ORDER BY {key}) - 1 AS INTEGER) AS code FROM (SELECT DISTINCT {key} FROM {qwork}) t"
            ))?;
            joins += &format!(" JOIN {qdict} d{i} ON src.{key} = d{i}.{key}");
        }
        let level = |i: usize| format!("d{}.code + {}", i + 1, offsets[i]);
        let level_select = (0..m)
            .map(|i| format!("{} AS l{i}", level(i)))
            .collect::<Vec<_>>()
            .join(", ");
        let cells_tbl = cleanup.name("cells");
        cleanup.track(TempKind::Table, cells_tbl.clone());
        let qcells = quote_ident(&cells_tbl);
        let rows = if weighted { format!("SUM({w})") } else { "COUNT(*)".into() };
        // sorted, so that the many scans of the solve in SQL group by `ca` cheaply
        let order = if fits { "" } else { " ORDER BY ca" };
        conn.execute(&format!(
            "CREATE TEMP TABLE {qcells} AS SELECT d0.code AS ca, {level_select}, {rows}::DOUBLE AS c FROM {qwork} src{joins} GROUP BY ALL{order}"
        ))?;

        // Centre first: totals of values far from zero would cancel.
        let avgs = self
            .values
            .iter()
            .map(|v| format!("CAST(AVG({v}) AS DOUBLE)"))
            .collect::<Vec<_>>()
            .join(", ");
        let means = conn.query(&format!("SELECT {avgs} FROM {qwork} src"))?;
        let mut centered = Vec::with_capacity(k);
        for (v, mean) in self.values.iter().zip(&means) {
            let mean = as_numbers(mean)?[0];
            let mean = if mean.is_finite() { mean } else { 0.0 };
            centered.push(format!("({v} - {})", literal_f64(mean)));
        }

        // Right-hand side: sums per level of the values without the means of the first effect.
        let inner = centered
            .iter()
            .enumerate()
            .map(|(j, x)| format!("{x} - {} AS v{j}", group_mean(w, x, "d0.code")))
            .collect::<Vec<_>>()
            .join(", ");
        let sums = (0..k)
            .map(|j| format!("CAST(SUM({}v{j}) AS DOUBLE)", if weighted { "w * " } else { "" }))
            .collect::<Vec<_>>()
            .join(", ");
        let per_effect = (0..m)
            .map(|i| format!("SELECT CAST(l{i} AS DOUBLE), {sums} FROM t GROUP BY l{i}"))
            .collect::<Vec<_>>()
            .join(" UNION ALL ");
        let row_weight = if weighted { format!(", {w} AS w") } else { String::new() };
        let materialized = if m > 1 { "MATERIALIZED " } else { "" };
        let rows = conn.query(&format!(
            "WITH t AS {materialized}(SELECT {level_select}, {inner}{row_weight} FROM {qwork} src{joins}) {per_effect}"
        ))?;
        let b = by_level(&rows, r, k)?;

        let stop: Vec<f64> = self.sd.iter().map(|s| 0.1 * options.tolerance * s).collect();
        let max_iter = options.max_iterations.unwrap_or((2 * r).max(200));
        let effects_name = cleanup.name("eff");
        cleanup.track(TempKind::Table, effects_name.clone());
        let gamma = if fits {
            let cells = self.fetch_cells(conn, &qcells, &offsets)?;
            cleanup.drop_now(conn, TempKind::Table, &cells_tbl);
            let Cells { n_mat, g_mat, n_a, n_l } = &cells;
            if exact {
                let a = build_reduced_matrix(conn, n_mat, g_mat.as_ref(), n_a, n_l)?;
                solve_reduced(conn, &a, n_l, &b, r, k)?
            } else {
                solve_pcg(conn, n_mat, g_mat.as_ref(), n_a, n_l, &b, &stop, max_iter)?
            }
        } else {
            let g = pcg_in_sql(conn, cleanup, &qcells, &effects_name, &b, (m, r), &stop, max_iter)?;
            cleanup.drop_now(conn, TempKind::Table, &cells_tbl);
            g
        };

        store_effects(conn, cleanup, &effects_name, &gamma, r, k)?;
        let qeff = quote_ident(&effects_name);
        for i in 0..m {
            joins += &format!(" JOIN {qeff} g{i} ON {} = g{i}.lvl", level(i));
        }
        for (j, rn) in resid_names.iter().enumerate() {
            let e = format!("({} - ({}))", centered[j], effect_sum(m, j));
            select_parts.push(format!("{e} - {} AS {rn}", group_mean(w, &e, "d0.code")));
        }
        conn.execute(&format!(
            "CREATE TEMP TABLE {qout} AS SELECT {} FROM {qwork} src{joins}",
            select_parts.join(", ")
        ))?;
        cleanup.drop_now(conn, TempKind::Table, &effects_name);
        for i in 0..=m {
            let dict = cleanup.name(&format!("dict{i}"));
            cleanup.drop_now(conn, TempKind::Table, &dict);
        }

        self.check(conn, qout, resid_names, method, options.tolerance)?;
        Ok(method)
    }

    fn fetch_cells(&self, conn: &mut dyn Connection, qcells: &str, offsets: &[usize]) -> Result<Cells> {
        let (l_a, m) = (self.levels[0], offsets.len() - 1);
        let r = offsets[m];
        if m == 1 {
            let got = conn.query(&format!("SELECT CAST(ca AS DOUBLE), CAST(l0 AS DOUBLE), c FROM {qcells}"))?;
            return Cells::new(m, l_a, r, [as_numbers(&got[0])?, as_numbers(&got[1])?, as_numbers(&got[2])?], None);
        }
        let mut pairs = |a: &str, b: &str, out: &mut [Vec<f64>; 3]| -> Result<()> {
            let got = conn.query(&format!(
                "SELECT CAST({a} AS DOUBLE), CAST({b} AS DOUBLE), CAST(SUM(c) AS DOUBLE) FROM {qcells} GROUP BY {a}, {b}"
            ))?;
            for (column, values) in out.iter_mut().zip(&got) {
                column.extend_from_slice(as_numbers(values)?);
            }
            Ok(())
        };
        let (mut first, mut others): ([Vec<f64>; 3], [Vec<f64>; 3]) = Default::default();
        for f in 0..m {
            pairs("ca", &format!("l{f}"), &mut first)?;
            for h in f + 1..m {
                let (a, b) = (format!("l{f}"), format!("l{h}"));
                pairs(&a, &b, &mut others)?;
            }
        }
        // both triangles
        let [rows, cols, counts] = others;
        let g_mat = CsrMatrix::from_cells(
            r,
            r,
            &[rows.as_slice(), &cols].concat(),
            &[cols.as_slice(), &rows].concat(),
            &[counts.as_slice(), &counts].concat(),
        );
        Cells::new(m, l_a, r, [&first[0], &first[1], &first[2]], Some(g_mat))
    }

    /// The group means that are left must be small relative to the spread of the input.
    fn check(
        &self,
        conn: &mut dyn Connection,
        qout: &str,
        resid_names: &[String],
        method: &str,
        tolerance: f64,
    ) -> Result<()> {
        let k = resid_names.len();
        let list = |f: &dyn Fn(usize) -> String, sep: &str| (0..k).map(f).collect::<Vec<_>>().join(sep);
        let w = &self.weight;
        let averages = if w == "1" {
            list(&|j| format!("AVG({}) AS a{j}", resid_names[j]), ", ")
        } else {
            list(&|j| format!("SUM({w} * {}) / SUM({w}) AS a{j}", resid_names[j]), ", ")
        };
        let largest = list(&|j| format!("CAST(MAX(ABS(a{j})) AS DOUBLE)"), ", ");
        let bad = list(&|j| format!("NOT isfinite(a{j})"), " OR ");
        for key in &self.keys[1..] {
            let row = conn.query(&format!(
                "SELECT {largest}, CAST(COALESCE(BOOL_OR({bad}), false) AS DOUBLE) FROM (SELECT {averages} FROM {qout} GROUP BY {key}) _chk"
            ))?;
            let mut worst = 0.0f64;
            for (value, sd) in row.iter().zip(&self.sd) {
                let rel = as_numbers(value)?[0] / sd;
                if !rel.is_finite() || rel > worst {
                    worst = rel;
                }
            }
            if as_numbers(&row[k])?[0] != 0.0 || !worst.is_finite() || worst > tolerance {
                return Err(Error::NotConverged(format!(
                    "{method} solve left relative group means {worst:.2e} > {tolerance:.1e}"
                )));
            }
        }
        Ok(())
    }
}

/// Rows per level and pair of levels, in memory.
struct Cells {
    n_mat: CsrMatrix,
    g_mat: Option<CsrMatrix>,
    n_a: Vec<f64>,
    n_l: Vec<f64>,
}

impl Cells {
    fn new(m: usize, l_a: usize, r: usize, [rows, cols, counts]: [&[f64]; 3], g_mat: Option<CsrMatrix>) -> Result<Self> {
        // each row counts once for every effect that is not eliminated
        let (mut n_a, mut n_l) = (vec![0.0f64; l_a], vec![0.0f64; r]);
        for ((&a, &l), &count) in rows.iter().zip(cols).zip(counts) {
            n_a[a as usize] += count;
            n_l[l as usize] += count;
        }
        n_a.iter_mut().for_each(|n| *n /= m as f64);
        Ok(Self { n_mat: CsrMatrix::from_cells(l_a, r, rows, cols, counts), g_mat, n_a, n_l })
    }
}

/// Level effects of column `j`, summed over the other effects.
fn effect_sum(m: usize, j: usize) -> String {
    (0..m).map(|i| format!("g{i}.g{j}")).collect::<Vec<_>>().join(" + ")
}

/// Rows of (level, k values) as an R x k matrix.
fn by_level(rows: &[Column], r: usize, k: usize) -> Result<Vec<f64>> {
    let mut out = vec![0.0f64; r * k];
    let levels = as_numbers(&rows[0])?;
    for j in 0..k {
        for (&l, &v) in levels.iter().zip(as_numbers(&rows[1 + j])?) {
            out[l as usize * k + j] = v;
        }
    }
    Ok(out)
}

/// Write level effects to the table `name`. DuckDB scans it faster than registered data.
fn store_effects(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    name: &str,
    g: &[f64],
    r: usize,
    k: usize,
) -> Result<()> {
    let mut columns = vec![("lvl".to_string(), (0..r).map(|l| l as f64).collect::<Vec<f64>>())];
    for j in 0..k {
        columns.push((format!("g{j}"), g.iter().skip(j).step_by(k).copied().collect()));
    }
    let view = cleanup.name("eff_data");
    cleanup.track(TempKind::Registered, view.clone());
    conn.register(&view, &columns)?;
    conn.execute(&format!(
        "CREATE OR REPLACE TEMP TABLE {} AS SELECT * REPLACE (CAST(lvl AS INTEGER) AS lvl) FROM {}",
        quote_ident(name),
        quote_ident(&view)
    ))?;
    cleanup.drop_now(conn, TempKind::Registered, &view);
    Ok(())
}

/// The solve of `solve_pcg` with the cells on disk: only vectors with one entry per level are in
/// memory, and each product with the matrix scans the cells twice.
#[allow(clippy::too_many_arguments)]
fn pcg_in_sql(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    qcells: &str,
    effects_name: &str,
    b: &[f64],
    (m, r): (usize, usize),
    stop: &[f64],
    max_iter: usize,
) -> Result<Vec<f64>> {
    let k = stop.len();
    let (mut n_l, mut diag) = (vec![0.0f64; r], vec![0.0f64; r]);
    for i in 0..m {
        let got = conn.query(&format!(
            "WITH na AS (SELECT ca, SUM(c) AS n FROM {qcells} GROUP BY ca) \
             SELECT CAST(l{i} AS DOUBLE), CAST(SUM(nla) AS DOUBLE), CAST(SUM(nla * nla / n) AS DOUBLE) \
             FROM (SELECT ca, l{i}, SUM(c) AS nla FROM {qcells} GROUP BY ca, l{i}) t JOIN na USING (ca) GROUP BY l{i}"
        ))?;
        let (n, cross) = (as_numbers(&got[1])?, as_numbers(&got[2])?);
        for ((&l, &n), &cross) in as_numbers(&got[0])?.iter().zip(n).zip(cross) {
            n_l[l as usize] = n;
            diag[l as usize] = n - cross;
        }
    }

    let qeff = quote_ident(effects_name);
    let joins = (0..m)
        .map(|i| format!(" JOIN {qeff} g{i} ON c.l{i} = g{i}.lvl"))
        .collect::<String>();
    let means_tbl = cleanup.name("pcg_means");
    cleanup.track(TempKind::Table, means_tbl.clone());
    let qmeans = quote_ident(&means_tbl);
    let means = (0..k)
        .map(|j| format!("SUM(c.c * ({})) / SUM(c.c) AS s{j}", effect_sum(m, j)))
        .collect::<Vec<_>>()
        .join(", ");
    let sums = (0..k)
        .map(|j| format!("CAST(SUM(c.c * (({}) - s.s{j})) AS DOUBLE)", effect_sum(m, j)))
        .collect::<Vec<_>>()
        .join(", ");
    let (level, grouping) = if m == 1 {
        ("c.l0".to_string(), "c.l0".to_string())
    } else {
        let list = |f: &dyn Fn(usize) -> String| (0..m).map(f).collect::<Vec<_>>().join(", ");
        (
            format!("COALESCE({})", list(&|i| format!("c.l{i}"))),
            format!("GROUPING SETS ({})", list(&|i| format!("(c.l{i})"))),
        )
    };
    let gamma = pcg(&diag, &n_l, b, stop, max_iter, |p, ap| {
        store_effects(conn, cleanup, effects_name, p, r, k)?;
        conn.execute(&format!(
            "CREATE OR REPLACE TEMP TABLE {qmeans} AS SELECT c.ca, {means} FROM {qcells} c{joins} GROUP BY c.ca"
        ))?;
        let got = conn.query(&format!(
            "SELECT CAST({level} AS DOUBLE), {sums} FROM {qcells} c{joins} JOIN {qmeans} s USING (ca) GROUP BY {grouping}"
        ))?;
        ap.copy_from_slice(&by_level(&got, r, k)?);
        Ok(())
    })?;
    cleanup.drop_now(conn, TempKind::Table, &means_tbl);
    Ok(gamma)
}

/// Whether every combination of levels occurs exactly once.
fn is_complete_cartesian_panel(
    conn: &mut dyn Connection,
    frame: &SqlFrame,
    active_fes: &[String],
    levels: &HashMap<String, usize>,
    n_obs: usize,
) -> Result<bool> {
    let cells: f64 = active_fes.iter().map(|fe| levels[fe] as f64).product();
    if cells != n_obs as f64 {
        return Ok(false);
    }
    let keys = active_fes.iter().map(|fe| frame.k(fe)).collect::<Result<Vec<_>>>()?.join(", ");
    let combo_count = query_scalar_usize(
        conn,
        &format!(
            "SELECT CAST(COUNT(*) AS DOUBLE) FROM (SELECT 1 FROM {} GROUP BY {keys}) _c",
            quote_ident(&frame.table)
        ),
    )?;
    Ok(combo_count == n_obs)
}
