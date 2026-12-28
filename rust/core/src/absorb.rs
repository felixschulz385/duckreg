use std::collections::{HashMap, HashSet};

use crate::engine::{
    as_numbers, as_texts, query_scalar_usize, SqlFrame, TempCleanup, TempKind,
};
use crate::host::{Connection, Error, Result};
use crate::linalg::{build_reduced_matrix, solve_pcg, solve_reduced, CsrMatrix};
use crate::spec::{literal_f64, quote_ident};

const MAX_DENSE_LEVELS: usize = 2_000;
const ABSORB_TOLERANCE: f64 = 1e-8;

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

fn query_memory_limit_bytes(conn: &mut dyn Connection) -> Option<u128> {
    let cols = conn
        .query("SELECT CAST(current_setting('memory_limit') AS VARCHAR)")
        .ok()?;
    let texts = as_texts(cols.first()?).ok()?;
    let raw = texts.first()?.as_deref()?;
    parse_memory_limit_bytes(raw)
}

pub fn absorb(
    conn: &mut dyn Connection,
    cleanup: &mut TempCleanup,
    mut frame: SqlFrame,
    effects: &[String],
    cols: &[String],
) -> Result<Absorbed> {
    let n_obs = frame.query_n_obs(conn)?;
    if n_obs == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/singleton removal.".into(),
        ));
    }

    // If frame is still a TEMP VIEW (e.g. singletons="keep"), materialize once into a TEMP TABLE
    // so multi-query absorption does not re-scan Parquet / views, then drop the view.
    if frame.is_view {
        let work_name = cleanup.name("work");
        cleanup.track(TempKind::Table, work_name.clone());
        let old_view = frame.table.clone();
        conn.execute(&format!(
            "CREATE TEMP TABLE {} AS SELECT * FROM {}",
            quote_ident(&work_name),
            quote_ident(&old_view)
        ))?;
        cleanup.drop_now(conn, TempKind::View, &old_view);
        frame.table = work_name;
        frame.is_view = false;
    }

    let qwork = quote_ident(&frame.table);

    // 1. Pre-demean sum of squares and SDs
    let mut ss_before = HashMap::new();
    let mut sd_vec = Vec::with_capacity(cols.len());
    {
        let ss_exprs = cols
            .iter()
            .map(|c| {
                let v = frame.v(c)?;
                Ok(format!("CAST(COUNT(*) * VAR_POP({v}) AS DOUBLE)"))
            })
            .collect::<Result<Vec<_>>>()?
            .join(", ");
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

    // 3. Detect nested FEs (one FE spanned by the other)
    let mut redundant = HashSet::new();
    if effects.len() == 2 {
        for (ci, pi) in [(0usize, 1usize), (1usize, 0usize)] {
            let child = &effects[ci];
            let parent = &effects[pi];
            if child == parent || redundant.contains(child) || redundant.contains(parent) {
                continue;
            }
            if levels[parent] > levels[child] {
                continue;
            }
            let c_k = frame.k(child)?;
            let p_k = frame.k(parent)?;
            let q = format!(
                "SELECT 1.0::DOUBLE FROM {qwork} GROUP BY {c_k} HAVING COUNT(DISTINCT {p_k}) > 1 LIMIT 1"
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

    let out_table = cleanup.name("dem");
    cleanup.track(TempKind::Table, out_table.clone());
    let qout = quote_ident(&out_table);

    let mut new_v_col = frame.v_col.clone();
    let resid_names: Vec<String> = (0..cols.len()).map(|j| format!("_resid_{j}")).collect();
    for (c, rn) in cols.iter().zip(resid_names.iter()) {
        new_v_col.insert(c.clone(), rn.clone());
    }

    let method: String;

    if active_fes.len() == 1 {
        let fe_k = frame.k(&active_fes[0])?;
        let mut select_parts: Vec<String> = passthrough_cols
            .iter()
            .map(|(alias, expr)| format!("{expr} AS {alias}"))
            .collect();
        for (c, rn) in cols.iter().zip(resid_names.iter()) {
            let v = if let Some(vc) = frame.v_col.get(c) {
                format!("src.{vc}")
            } else {
                format!("CAST(src.{} AS DOUBLE)", frame.k(c)?)
            };
            select_parts.push(format!(
                "{v} - AVG({v}) OVER (PARTITION BY src.{fe_k}) AS {rn}"
            ));
        }
        conn.execute(&format!(
            "CREATE TEMP TABLE {qout} AS SELECT {} FROM {qwork} src",
            select_parts.join(", ")
        ))?;
        method = "one-way".to_string();
    } else if is_complete_cartesian_panel(conn, &frame, &active_fes, &levels, n_obs)? {
        let fe0_k = frame.k(&active_fes[0])?;
        let fe1_k = frame.k(&active_fes[1])?;
        let mut select_parts: Vec<String> = passthrough_cols
            .iter()
            .map(|(alias, expr)| format!("{expr} AS {alias}"))
            .collect();
        for (c, rn) in cols.iter().zip(resid_names.iter()) {
            let v = if let Some(vc) = frame.v_col.get(c) {
                format!("src.{vc}")
            } else {
                format!("CAST(src.{} AS DOUBLE)", frame.k(c)?)
            };
            select_parts.push(format!(
                "{v} - (AVG({v}) OVER (PARTITION BY src.{fe0_k}) + AVG({v}) OVER (PARTITION BY src.{fe1_k})) + AVG({v}) OVER () AS {rn}"
            ));
        }
        conn.execute(&format!(
            "CREATE TEMP TABLE {qout} AS SELECT {} FROM {qwork} src",
            select_parts.join(", ")
        ))?;
        method = "balanced-panel".to_string();
    } else {
        // Two active FEs, general reduced solve.
        let (fe_a, fe_b) = if levels[&active_fes[0]] >= levels[&active_fes[1]] {
            (active_fes[0].clone(), active_fes[1].clone())
        } else {
            (active_fes[1].clone(), active_fes[0].clone())
        };
        let l_a = levels[&fe_a];
        let r = levels[&fe_b];
        let k = cols.len();
        let exact = r <= MAX_DENSE_LEVELS;

        let need_bytes: u128 = 64u128
            .saturating_mul((n_obs as u128).min((l_a as u128).saturating_mul(r as u128)))
            .saturating_add(if exact {
                (r as u128).saturating_mul(r as u128).saturating_mul(16)
            } else {
                (l_a as u128).saturating_mul(k as u128).saturating_mul(16)
            });

        if let Some(limit_bytes) = query_memory_limit_bytes(conn) {
            if (need_bytes as f64) > 0.45 * (limit_bytes as f64) {
                return Err(Error::Message(
                    "fixed-effects solve does not fit in memory (out-of-core SQL PCG is not supported in omnireg-core)".into(),
                ));
            }
        }

        let dict_a = cleanup.name("dict_a");
        let dict_b = cleanup.name("dict_b");
        let cells_tbl = cleanup.name("cells");
        cleanup.track(TempKind::Table, dict_a.clone());
        cleanup.track(TempKind::Table, dict_b.clone());
        cleanup.track(TempKind::Table, cells_tbl.clone());

        let ka = frame.k(&fe_a)?.to_string();
        let kb = frame.k(&fe_b)?.to_string();
        let qda = quote_ident(&dict_a);
        let qdb = quote_ident(&dict_b);
        let qcells = quote_ident(&cells_tbl);

        conn.execute(&format!(
            "CREATE TEMP TABLE {qda} AS SELECT {ka}, CAST(ROW_NUMBER() OVER (ORDER BY {ka}) - 1 AS UINTEGER) AS code FROM (SELECT DISTINCT {ka} FROM {qwork}) t"
        ))?;
        conn.execute(&format!(
            "CREATE TEMP TABLE {qdb} AS SELECT {kb}, CAST(ROW_NUMBER() OVER (ORDER BY {kb}) - 1 AS UINTEGER) AS code FROM (SELECT DISTINCT {kb} FROM {qwork}) t"
        ))?;

        let joins = format!(
            "JOIN {qda} d0 ON src.{ka} = d0.{ka} JOIN {qdb} d1 ON src.{kb} = d1.{kb}"
        );
        conn.execute(&format!(
            "CREATE TEMP TABLE {qcells} AS SELECT CAST(d0.code AS INTEGER) AS ca, CAST(d1.code AS INTEGER) AS l0, COUNT(*)::DOUBLE AS c FROM {qwork} src {joins} GROUP BY ALL"
        ))?;

        // Column means for centering before elimination
        let mean_exprs = cols
            .iter()
            .map(|c| Ok(format!("CAST(AVG({}) AS DOUBLE)", frame.v(c)?)))
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let mean_row = conn.query(&format!("SELECT {mean_exprs} FROM {qwork}"))?;
        let means: Vec<f64> = (0..k)
            .map(|j| {
                let m = as_numbers(&mean_row[j])?[0];
                Ok(if m.is_finite() { m } else { 0.0 })
            })
            .collect::<Result<Vec<_>>>()?;

        let centered: Vec<String> = cols
            .iter()
            .zip(means.iter())
            .map(|(c, &m)| {
                let v = if let Some(vc) = frame.v_col.get(c) {
                    format!("src.{vc}")
                } else {
                    format!("CAST(src.{} AS DOUBLE)", frame.k(c)?)
                };
                Ok(format!("({v} - {})", literal_f64(m)))
            })
            .collect::<Result<Vec<_>>>()?;

        // Right-hand side b (r x k)
        let inner_b = centered
            .iter()
            .enumerate()
            .map(|(j, x)| format!("{x} - AVG({x}) OVER (PARTITION BY d0.code) AS v{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sums_b = (0..k)
            .map(|j| format!("CAST(SUM(v{j}) AS DOUBLE) AS s{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let rhs_cols = conn.query(&format!(
            "SELECT CAST(l0 AS DOUBLE) AS l, {sums_b} FROM (SELECT CAST(d1.code AS INTEGER) AS l0, {inner_b} FROM {qwork} src {joins}) t GROUP BY l0"
        ))?;
        let l_vals = as_numbers(&rhs_cols[0])?;
        let mut b_mat = vec![0.0f64; r * k];
        for (row_idx, &lv) in l_vals.iter().enumerate() {
            let li = lv.round() as usize;
            if li < r {
                for j in 0..k {
                    b_mat[li * k + j] = as_numbers(&rhs_cols[1 + j])?[row_idx];
                }
            }
        }

        // Fetch cell counts
        let cell_cols = conn.query(&format!(
            "SELECT CAST(ca AS DOUBLE), CAST(l0 AS DOUBLE), c FROM {qcells}"
        ))?;
        cleanup.drop_now(conn, TempKind::Table, &cells_tbl);

        let ca_vals = as_numbers(&cell_cols[0])?;
        let l0_vals = as_numbers(&cell_cols[1])?;
        let c_vals = as_numbers(&cell_cols[2])?;

        let mut triplets = Vec::with_capacity(ca_vals.len());
        let mut n_a = vec![0.0f64; l_a];
        let mut n_rest = vec![0.0f64; r];
        for i in 0..ca_vals.len() {
            let a_i = ca_vals[i].round() as usize;
            let b_i = l0_vals[i].round() as usize;
            let cnt = c_vals[i];
            if a_i < l_a && b_i < r {
                triplets.push((a_i, b_i, cnt));
                n_a[a_i] += cnt;
                n_rest[b_i] += cnt;
            }
        }
        let n_mat = CsrMatrix::from_triplets(l_a, r, &triplets);
        drop(triplets);

        let gamma = if exact {
            method = "direct".to_string();
            let a_mat = build_reduced_matrix(conn, &n_mat, &n_a, &n_rest)?;
            solve_reduced(conn, &a_mat, &n_rest, &b_mat, r, k)?
        } else {
            method = "pcg-memory".to_string();
            let stop: Vec<f64> = sd_vec
                .iter()
                .map(|&s| 0.1 * ABSORB_TOLERANCE * s)
                .collect();
            let max_iter = (2 * r).max(200);
            solve_pcg(conn, &n_mat, &n_a, &n_rest, &b_mat, &stop, max_iter)?
        };

        // Register gamma (lvl, g0..g_{k-1}) and construct demeaned table
        let reg_name = cleanup.name("eff");
        let mut reg_cols: Vec<(String, Vec<f64>)> = Vec::with_capacity(1 + k);
        let lvl_col: Vec<f64> = (0..r).map(|i| i as f64).collect();
        reg_cols.push(("lvl".to_string(), lvl_col));
        for j in 0..k {
            let mut col_j = Vec::with_capacity(r);
            for i in 0..r {
                col_j.push(gamma[i * k + j]);
            }
            reg_cols.push((format!("g{j}"), col_j));
        }

        cleanup.track(TempKind::Registered, reg_name.clone());
        conn.register(&reg_name, &reg_cols)?;

        let mut select_parts: Vec<String> = passthrough_cols
            .iter()
            .map(|(alias, expr)| format!("{expr} AS {alias}"))
            .collect();
        for (j, rn) in resid_names.iter().enumerate() {
            let e = format!("({} - g_tbl.g{j})", centered[j]);
            select_parts.push(format!("{e} - AVG({e}) OVER (PARTITION BY d0.code) AS {rn}"));
        }

        let qreg = quote_ident(&reg_name);
        conn.execute(&format!(
            "CREATE TEMP TABLE {qout} AS SELECT {} FROM {qwork} src {joins} JOIN {qreg} g_tbl ON CAST(d1.code AS INTEGER) = CAST(g_tbl.lvl AS INTEGER)",
            select_parts.join(", ")
        ))?;

        cleanup.drop_now(conn, TempKind::Registered, &reg_name);
        cleanup.drop_now(conn, TempKind::Table, &dict_a);
        cleanup.drop_now(conn, TempKind::Table, &dict_b);

        // Post-solve tolerance check reduced in SQL (1 row crosses boundary)
        let avg_aliases: Vec<String> = (0..k).map(|j| format!("a{j}")).collect();
        let inner_avgs = resid_names
            .iter()
            .zip(avg_aliases.iter())
            .map(|(rn, al)| format!("AVG({rn}) AS {al}"))
            .collect::<Vec<_>>()
            .join(", ");
        let max_exprs = avg_aliases
            .iter()
            .map(|al| format!("CAST(MAX(ABS({al})) AS DOUBLE)"))
            .collect::<Vec<_>>()
            .join(", ");
        let bad_expr = avg_aliases
            .iter()
            .map(|al| format!("NOT isfinite({al})"))
            .collect::<Vec<_>>()
            .join(" OR ");
        let check_row = conn.query(&format!(
            "SELECT {max_exprs}, CAST(COALESCE(BOOL_OR({bad_expr}), false) AS DOUBLE) FROM (SELECT {inner_avgs} FROM {qout} GROUP BY {kb}) _chk"
        ))?;
        let has_bad = as_numbers(&check_row[k])?[0] != 0.0;
        let mut max_rel = 0.0f64;
        for j in 0..k {
            let rel = as_numbers(&check_row[j])?[0] / sd_vec[j];
            if !rel.is_finite() || rel > max_rel {
                max_rel = rel;
            }
        }
        if has_bad || !max_rel.is_finite() || max_rel > ABSORB_TOLERANCE {
            return Err(Error::Message(format!(
                "{method} solve left relative group means {max_rel:.2e} > {ABSORB_TOLERANCE:.1e}"
            )));
        }
    }

    // Drop pre-absorption working table immediately
    let old_kind = frame.temp_kind();
    let old_table = frame.table;
    cleanup.drop_now(conn, old_kind, &old_table);

    let mut moved = HashSet::new();
    for c in cols {
        if frame.group_keys.contains(c) {
            moved.insert(c.clone());
        }
    }
    let _ = moved; // v_col already overrides k_col when calling frame.v(c), while k_col remains intact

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

fn is_complete_cartesian_panel(
    conn: &mut dyn Connection,
    frame: &SqlFrame,
    active_fes: &[String],
    levels: &HashMap<String, usize>,
    n_obs: usize,
) -> Result<bool> {
    if active_fes.len() != 2 || n_obs == 0 {
        return Ok(false);
    }
    let l0 = levels[&active_fes[0]] as u128;
    let l1 = levels[&active_fes[1]] as u128;
    if l0.saturating_mul(l1) != (n_obs as u128) {
        return Ok(false);
    }
    let k0 = frame.k(&active_fes[0])?;
    let k1 = frame.k(&active_fes[1])?;
    let combo_count = query_scalar_usize(
        conn,
        &format!(
            "SELECT CAST(COUNT(*) AS DOUBLE) FROM (SELECT {k0}, {k1} FROM {} GROUP BY {k0}, {k1}) _c",
            quote_ident(&frame.table)
        ),
    )?;
    Ok(combo_count == n_obs)
}
