use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::absorb::{check_balanced, group_mean_name};
use crate::engine::{check_weights, dedupe_terms, weight_scale, Engine, Gram, Meat, Scores, Dist, Group, Near};
use crate::panel::{bad_near_time, MAX_TIME};
use crate::spatial;
use crate::factor::FactorLevels;
use crate::host::{Error, Interrupt, Result};
use crate::linalg::{
    build_reduced_matrix, solve_pcg, solve_reduced, CsrMatrix, InterruptTimer,
};
use crate::spec::{BinaryOp, Expr, ModelSpec, Options, Term, UnaryOp, INTERCEPT_MARKER};

const BLOCK_ROWS: usize = 2048;
const MAX_DENSE_LEVELS: usize = 2_000;
const MAX_TABLE_RANGE: usize = 16_777_216;
const SAMPLE_BLOCKS: usize = 24;
const SAMPLE_BLOCK_LEN: usize = 2048;
const SAMPLE_EXACT_LIMIT: usize = 100_000;

/// Input column borrowed from the host language.
#[derive(Clone)]
pub enum ArrayColumn<'a> {
    Float(&'a [f64]),
    Integer(&'a [i64]),
    Bool(&'a [bool]),
    Factor {
        codes: Cow<'a, [i32]>,
        levels: Vec<String>,
    },
    Time(&'a [i64]),
}

/// Column handed back to the host language.
pub enum OwnedColumn {
    Float(Vec<f64>),
    /// Also the codes of a factor (into its levels), numbered groups, times and 0/1.
    Integer(Vec<i64>),
}

impl ArrayColumn<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Float(s) => s.len(),
            Self::Integer(s) => s.len(),
            Self::Bool(s) => s.len(),
            Self::Factor { codes, .. } => codes.len(),
            Self::Time(s) => s.len(),
        }
    }
}

#[derive(Clone)]
enum KeyData<'a> {
    Float(Cow<'a, [f64]>),
    Integer(Cow<'a, [i64]>),
    Bool(Cow<'a, [bool]>),
    Factor {
        codes: Cow<'a, [i32]>,
        levels: &'a [String],
    },
    Time(Cow<'a, [i64]>),
    Dense {
        codes: Vec<u32>,
        n_levels: usize,
    },
}

impl KeyData<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Float(s) => s.len(),
            Self::Integer(s) => s.len(),
            Self::Bool(s) => s.len(),
            Self::Factor { codes, .. } => codes.len(),
            Self::Time(s) => s.len(),
            Self::Dense { codes, .. } => codes.len(),
        }
    }

    fn filter(&self, keep: &[bool], n_keep: usize) -> Self {
        match self {
            Self::Float(s) => Self::Float(Cow::Owned(filter_slice(s, keep, n_keep))),
            Self::Integer(s) => Self::Integer(Cow::Owned(filter_slice(s, keep, n_keep))),
            Self::Bool(s) => Self::Bool(Cow::Owned(filter_slice(s, keep, n_keep))),
            Self::Factor { codes, levels } => Self::Factor {
                codes: Cow::Owned(filter_slice(codes, keep, n_keep)),
                levels,
            },
            Self::Time(s) => Self::Time(Cow::Owned(filter_slice(s, keep, n_keep))),
            Self::Dense { codes, n_levels } => {
                let filtered = filter_slice(codes, keep, n_keep);
                let (dense, new_levels) = compact_u32(&filtered, *n_levels);
                Self::Dense {
                    codes: dense,
                    n_levels: new_levels,
                }
            }
        }
    }

    fn gather(&self, idx: &[u32]) -> Self {
        match self {
            Self::Float(s) => Self::Float(Cow::Owned(idx.iter().map(|&i| s[i as usize]).collect())),
            Self::Integer(s) => {
                Self::Integer(Cow::Owned(idx.iter().map(|&i| s[i as usize]).collect()))
            }
            Self::Bool(s) => Self::Bool(Cow::Owned(idx.iter().map(|&i| s[i as usize]).collect())),
            Self::Factor { codes, levels } => Self::Factor {
                codes: Cow::Owned(idx.iter().map(|&i| codes[i as usize]).collect()),
                levels,
            },
            Self::Time(s) => Self::Time(Cow::Owned(idx.iter().map(|&i| s[i as usize]).collect())),
            Self::Dense { codes, n_levels } => {
                let gathered: Vec<u32> = idx.iter().map(|&i| codes[i as usize]).collect();
                let (dense, new_levels) = compact_u32(&gathered, *n_levels);
                Self::Dense {
                    codes: dense,
                    n_levels: new_levels,
                }
            }
        }
    }

    fn to_f64_vec(&self) -> Result<Vec<f64>> {
        match self {
            Self::Float(s) => Ok(s.to_vec()),
            Self::Integer(s) => Ok(s.iter().map(|&v| v as f64).collect()),
            Self::Bool(s) => Ok(s.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
            Self::Factor { .. } | Self::Time(_) | Self::Dense { .. } => {
                Err(Error::Unsupported("arithmetic needs numeric columns".into()))
            }
        }
    }
}

/// In-memory columnar frame implementing [`Engine`].
pub struct ArrayFrame<'a, 'h> {
    pub host: &'h mut dyn Interrupt,
    pub position: HashMap<String, usize>,
    pub numeric: HashSet<String>,
    pub group_keys: HashSet<String>,
    pub keys: Option<Vec<String>>,
    pub n_obs: usize,
    pub dropped_nonfinite: usize,
    pub dropped_singletons: usize,
    x: HashMap<String, Cow<'a, [f64]>>,
    raw: HashMap<String, KeyData<'a>>,
    codes: HashMap<String, (Vec<u32>, usize)>,
    off: HashMap<String, f64>,
    /// Sum of the logs of the scaled analytic weights.
    pub log_weights: f64,
    /// Weight of each row in sums and cross-products: the observations it stands for times `analytic`.
    weight: Option<Vec<f64>>,
    /// Analytic weight of the observations in each row, scaled to a mean of 1 by `weight_scale`.
    analytic: Option<Vec<f64>>,
    weight_scale: f64,
    within: Option<Vec<f64>>,
    within_cols: Vec<String>,
}

pub struct Absorbed<'a, 'h> {
    pub frame: ArrayFrame<'a, 'h>,
    pub levels: HashMap<String, usize>,
    pub redundant: HashSet<String>,
    pub ss_before: HashMap<String, f64>,
    pub method: String,
}

impl<'a, 'h> ArrayFrame<'a, 'h> {
    pub fn rows(&self) -> usize {
        self.weight.as_ref().map_or(self.n_obs, Vec::len)
    }

    fn need_numeric(&self, name: &str) -> Result<()> {
        if !self.position.contains_key(name) {
            return Err(Error::Message(format!("no column '{name}' in the frame")));
        }
        if !self.numeric.contains(name) {
            return Err(Error::Message(format!("column '{name}' is not numeric")));
        }
        Ok(())
    }

    fn need_group(&self, name: &str) -> Result<()> {
        if !self.position.contains_key(name) {
            return Err(Error::Message(format!("no column '{name}' in the frame")));
        }
        if !self.group_keys.contains(name) {
            return Err(Error::Message(format!(
                "column '{name}' is not a grouping key of the frame"
            )));
        }
        Ok(())
    }

    fn ensure_x(&mut self, name: &str) -> Result<()> {
        self.need_numeric(name)?;
        if !self.x.contains_key(name) {
            let raw = self
                .raw
                .get(name)
                .ok_or_else(|| Error::Message(format!("missing value column for '{name}'")))?;
            self.x
                .insert(name.to_string(), Cow::Owned(raw.to_f64_vec()?));
        }
        Ok(())
    }

    fn ensure_codes(&mut self, name: &str) -> Result<()> {
        self.need_group(name)?;
        if !self.codes.contains_key(name) {
            let key = self
                .raw
                .get(name)
                .ok_or_else(|| Error::Message(format!("missing key column for '{name}'")))?;
            let coded = factorize_key(self.host, key)?;
            self.codes.insert(name.to_string(), coded);
        }
        Ok(())
    }
}

impl ArrayFrame<'_, '_> {
    fn check_scores(&mut self, scores: &Scores) -> Result<()> {
        for c in scores.cols {
            if c != INTERCEPT_MARKER {
                self.ensure_x(c)?;
                if self.keys.is_some() && !self.keys.as_ref().is_some_and(|ks| ks.contains(c)) {
                    return Err(Error::Message(format!(
                        "column '{c}' is not a key of the compressed frame"
                    )));
                }
            }
        }
        for (c, _) in scores.resid {
            if c != INTERCEPT_MARKER {
                self.ensure_x(c)?;
            }
        }
        Ok(())
    }

    /// The columns of `engine::retain_rows`, in the same order.
    pub fn retain_rows(&self, regressors: &[String], outcome: &str, clusters: &[String]) -> Vec<OwnedColumn> {
        let value = |name: &String| {
            let off = self.off.get(name).copied().unwrap_or(0.0);
            OwnedColumn::Float(self.x[name].iter().map(|v| v + off).collect())
        };
        let mut out: Vec<OwnedColumn> = regressors.iter().map(value).collect();
        out.extend(clusters.iter().map(|g| match &self.raw[g] {
            KeyData::Float(s) => OwnedColumn::Float(s.to_vec()),
            KeyData::Integer(s) | KeyData::Time(s) => OwnedColumn::Integer(s.to_vec()),
            KeyData::Bool(s) => OwnedColumn::Integer(s.iter().map(|&b| i64::from(b)).collect()),
            KeyData::Factor { codes, .. } => OwnedColumn::Integer(codes.iter().map(|&c| i64::from(c)).collect()),
            KeyData::Dense { codes, .. } => OwnedColumn::Integer(codes.iter().map(|&c| i64::from(c)).collect()),
        }));
        let rows = self.rows();
        out.push(OwnedColumn::Integer(match (&self.weight, &self.analytic) {
            (Some(n), None) => n.iter().map(|&n| n as i64).collect(),
            (Some(n), Some(w)) => n.iter().zip(w).map(|(n, w)| (n / w).round() as i64).collect(),
            (None, _) => vec![1; rows],
        }));
        out.push(value(&outcome.to_string()));
        // an outcome that is also a regressor does not vary within a row
        let q = self.within_cols.len();
        let at = self.within_cols.iter().position(|c| c == outcome);
        out.push(OwnedColumn::Float(match (&self.within, at) {
            (Some(w), Some(i)) => {
                let one = |row: usize| self.analytic.as_ref().map_or(1.0, |a| a[row]);
                (0..rows).map(|row| w[row * q * q + i * q + i] / one(row)).collect()
            }
            _ => vec![0.0; rows],
        }));
        if let Some(w) = &self.analytic {
            out.push(OwnedColumn::Float(w.iter().map(|w| w / self.weight_scale).collect()));
        }
        out
    }
}

impl Engine for ArrayFrame<'_, '_> {
    fn sums(&mut self, cols: &[String]) -> Result<Vec<f64>> {
        cols.iter()
            .map(|c| {
                self.ensure_x(c)?;
                let x = self.x[c].as_ref();
                Ok(self.weight.as_deref().map_or_else(|| x.iter().sum(), |w| dot_unrolled8(x, w)))
            })
            .collect()
    }

    fn gram(&mut self, cols: &[String]) -> Result<Gram> {
        for c in cols {
            self.ensure_x(c)?;
        }
        let k = cols.len();
        let n = self.n_obs;
        if n == 0 {
            return Ok(Gram {
                n: 0,
                means: vec![f64::NAN; k],
                cross: vec![0.0; k * k],
            });
        }
        if k == 0 {
            return Ok(Gram {
                n,
                means: Vec::new(),
                cross: Vec::new(),
            });
        }

        let rows = self.rows();
        let n_dbl = n as f64;
        let slices: Vec<&[f64]> = cols.iter().map(|c| self.x[c].as_ref()).collect();
        let w_opt = self.weight.as_deref();
        let mut timer = InterruptTimer::new();

        // Pass 1: means + min/max for exact constant detection.
        let mut mean = vec![0.0f64; k];
        let mut mins = vec![f64::INFINITY; k];
        let mut maxs = vec![f64::NEG_INFINITY; k];
        for start in (0..rows).step_by(BLOCK_ROWS) {
            timer.poll(self.host)?;
            let end = (start + BLOCK_ROWS).min(rows);
            for (j, &s) in slices.iter().enumerate() {
                let blk = &s[start..end];
                let mut mn = mins[j];
                let mut mx = maxs[j];
                for &v in blk {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                mins[j] = mn;
                maxs[j] = mx;
                mean[j] += match w_opt {
                    Some(w) => dot_unrolled8(blk, &w[start..end]),
                    None => sum_unrolled8(blk),
                };
            }
        }
        for m in &mut mean {
            *m /= n_dbl;
        }

        // Pass 2: blocked centred cross-products.
        let mut rest = vec![0.0f64; k];
        let mut cross = vec![0.0f64; k * k];
        let mut buf: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; BLOCK_ROWS]).collect();
        let mut wbuf = vec![0.0f64; BLOCK_ROWS];

        for start in (0..rows).step_by(BLOCK_ROWS) {
            timer.poll(self.host)?;
            let end = (start + BLOCK_ROWS).min(rows);
            let len = end - start;
            for (j, &s) in slices.iter().enumerate() {
                let mj = mean[j];
                let dst = &mut buf[j][..len];
                for (d, &v) in dst.iter_mut().zip(&s[start..end]) {
                    *d = v - mj;
                }
                rest[j] += match w_opt {
                    Some(w) => dot_unrolled8(dst, &w[start..end]),
                    None => sum_unrolled8(dst),
                };
            }
            for i in 0..k {
                let left = match w_opt {
                    Some(w) => {
                        for ((dst, &bi), &wi) in wbuf[..len]
                            .iter_mut()
                            .zip(&buf[i][..len])
                            .zip(&w[start..end])
                        {
                            *dst = bi * wi;
                        }
                        &wbuf[..len]
                    }
                    None => &buf[i][..len],
                };
                for j in i..k {
                    cross[i * k + j] += dot_unrolled8(left, &buf[j][..len]);
                }
            }
        }

        for i in 0..k {
            for j in i..k {
                cross[i * k + j] -= rest[i] * rest[j] / n_dbl;
            }
        }

        let mut within_diags = vec![0.0f64; k];
        if let Some(within) = self.within.as_deref() {
            let q = self.within_cols.len();
            let pos_map: HashMap<&str, usize> = self
                .within_cols
                .iter()
                .enumerate()
                .map(|(idx, name)| (name.as_str(), idx))
                .collect();
            let mut total = vec![0.0f64; q * q];
            for p in 0..rows {
                if p & 4095 == 0 {
                    timer.poll(self.host)?;
                }
                let src = &within[p * q * q..(p + 1) * q * q];
                for (dst, &val) in total.iter_mut().zip(src) {
                    *dst += val;
                }
            }
            for i in 0..k {
                if let Some(&pi) = pos_map.get(cols[i].as_str()) {
                    within_diags[i] = total[pi * q + pi];
                    for j in i..k {
                        if let Some(&pj) = pos_map.get(cols[j].as_str()) {
                            cross[i * k + j] += total[pi * q + pj];
                        }
                    }
                }
            }
        }

        for i in 0..k {
            for j in 0..i {
                cross[i * k + j] = cross[j * k + i];
            }
        }

        for i in 0..k {
            if mins[i] == maxs[i] && within_diags[i] == 0.0 {
                for j in 0..k {
                    cross[i * k + j] = 0.0;
                    cross[j * k + i] = 0.0;
                }
            }
        }

        let means: Vec<f64> = (0..k)
            .map(|i| mean[i] + rest[i] / n_dbl + self.off.get(&cols[i]).copied().unwrap_or(0.0))
            .collect();

        Ok(Gram { n, means, cross })
    }

    fn count_groups(&mut self, keys: &[String]) -> Result<usize> {
        for k in keys {
            self.need_group(k)?;
        }
        let rows = self.rows();
        if keys.is_empty() {
            return Ok(usize::from(self.n_obs > 0));
        }
        if rows == 0 {
            return Ok(0);
        }
        if keys.len() == 1 {
            self.ensure_codes(&keys[0])?;
            return Ok(self.codes[&keys[0]].1);
        }
        if keys.len() == 2 {
            self.ensure_codes(&keys[0])?;
            self.ensure_codes(&keys[1])?;
            let (ref ca, na) = self.codes[&keys[0]];
            let (ref cb, nb) = self.codes[&keys[1]];
            return count_code_pairs(self.host, ca, na, cb, nb);
        }
        for k in keys {
            self.ensure_codes(k)?;
        }
        let coded: Vec<&[u32]> = keys.iter().map(|k| self.codes[k].0.as_slice()).collect();
        let (_, n_groups) = group_many_u32(self.host, &coded)?;
        Ok(n_groups)
    }

    fn periods(&mut self, time: &str) -> Result<Vec<i64>> {
        let mut times = self.times(time)?;
        times.sort_unstable();
        times.dedup();
        self.host.check_interrupt()?;
        Ok(times)
    }

    fn meat(&mut self, scores: &Scores, by: &[Group]) -> Result<Vec<Meat>> {
        if scores.leverage.is_some() && by.iter().any(|g| *g != Group::default()) {
            return Err(Error::Message(
                "leverage is not defined for grouped scores".into(),
            ));
        }
        self.check_scores(scores)?;
        for key in by.iter().flat_map(|g| &g.cols) {
            self.ensure_codes(key)?;
        }
        let grouped_ids: Vec<Option<(Vec<u32>, usize)>> = by
            .iter()
            .map(|Group { cols: g, near, dist }| {
                if g.len() <= 1 || near.is_some() || dist.is_some() {
                    Ok(None)
                } else if g.len() == 2 {
                    let (ref ca, na) = self.codes[&g[0]];
                    let (ref cb, nb) = self.codes[&g[1]];
                    Ok(Some(factorize_pair(self.host, ca, na, cb, nb)?))
                } else {
                    let coded: Vec<&[u32]> = g.iter().map(|k| self.codes[k].0.as_slice()).collect();
                    Ok(Some(group_many_u32(self.host, &coded)?))
                }
            })
            .collect::<Result<_>>()?;
        let cells: Vec<Option<Cells>> = by
            .iter()
            .map(|g| match (&g.near, &g.dist) {
                (Some(near), None) => self.cells(&g.cols, near).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<_>>()?;
        let mut places = by
            .iter()
            .filter_map(|g| g.dist.as_ref().map(|dist| self.places(&g.cols, g.near.as_ref(), dist)))
            .collect::<Result<Vec<_>>>()?
            .into_iter();

        let k = scores.cols.len();
        let rows = self.rows();

        let (score_sources, resid_sources) = score_sources(&self.x, &self.off, scores);

        // Precompute within-pattern linear combination weights if compressed.
        let within_weights: Option<Vec<f64>> = self.within.as_ref().map(|_| {
            let q = self.within_cols.len();
            let mut cw = vec![0.0f64; q];
            for (j, wc) in self.within_cols.iter().enumerate() {
                for (rc, coef) in scores.resid {
                    if rc == wc {
                        cw[j] += *coef;
                    }
                }
            }
            cw
        });

        let mut timer = InterruptTimer::new();
        let mut out = Vec::with_capacity(by.len());

        // Fast reuse buffers for block computation.
        let mut e_buf = vec![0.0f64; BLOCK_ROWS];
        let mut q_buf = vec![0.0f64; BLOCK_ROWS];
        let mut s_buf: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; BLOCK_ROWS]).collect();
        let mut ws_buf: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; BLOCK_ROWS]).collect();

        for ((group, precomputed), cells) in by.iter().zip(grouped_ids.iter()).zip(&cells) {
            let g = &group.cols;
            if let Some(cells) = cells {
                let sums = sum_scores(
                    self.host, &score_sources, &resid_sources, self.weight.as_deref(), rows, &cells.ids, cells.key.len(),
                )?;
                out.push(near_meat(self.host, &sums, k, cells)?);
            } else if let Some(dist) = &group.dist {
                let Some((ids, mut cells)) = places.next() else {
                    return Err(Error::Message("missing places for dist()".into()));
                };
                cells.sums = sum_scores(
                    self.host, &score_sources, &resid_sources, self.weight.as_deref(), rows, &ids, cells.key.len(),
                )?;
                let lag = group.near.as_ref().map_or(0, |near| near.lag);
                out.push(Meat { matrix: spatial::meat(self.host, &cells, k, dist.km, lag)?, n_groups: 0 });
            } else if g.is_empty() {
                let mut mat = vec![0.0f64; k * k];
                if rows == 0 {
                    out.push(Meat {
                        matrix: mat,
                        n_groups: 0,
                    });
                    continue;
                }
                for start in (0..rows).step_by(BLOCK_ROWS) {
                    timer.poll(self.host)?;
                    let end = (start + BLOCK_ROWS).min(rows);
                    let len = end - start;

                    // Fill e_buf[..len]
                    e_buf[..len].fill(0.0);
                    for (src, coef) in &resid_sources {
                        let b = *coef;
                        match src {
                            ScoreSource::Const(v) => {
                                let add = b * v;
                                for ev in &mut e_buf[..len] {
                                    *ev += add;
                                }
                            }
                            ScoreSource::Col(col, shift) => {
                                let s = *shift;
                                let blk = &col[start..end];
                                if s == 0.0 && b == 1.0 {
                                    for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                                        *ev += x;
                                    }
                                } else if s == 0.0 && b == -1.0 {
                                    for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                                        *ev -= x;
                                    }
                                } else if s == 0.0 {
                                    for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                                        *ev += b * x;
                                    }
                                } else {
                                    for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                                        *ev += b * (x - s);
                                    }
                                }
                            }
                        }
                    }

                    // Fill q_buf[..len] = w * e^2 (+ within)
                    match self.weight.as_deref() {
                        Some(w) => {
                            for ((qv, &ev), &wv) in
                                q_buf[..len].iter_mut().zip(&e_buf[..len]).zip(&w[start..end])
                            {
                                *qv = wv * ev * ev;
                            }
                        }
                        None => {
                            for (qv, &ev) in q_buf[..len].iter_mut().zip(&e_buf[..len]) {
                                *qv = ev * ev;
                            }
                        }
                    }

                    if let (Some(within), Some(cw)) =
                        (self.within.as_deref(), within_weights.as_deref())
                    {
                        let q = cw.len();
                        for (t, p) in (start..end).enumerate() {
                            let wmat = &within[p * q * q..(p + 1) * q * q];
                            let mut wp = 0.0f64;
                            for i in 0..q {
                                let ci = cw[i];
                                if ci == 0.0 {
                                    continue;
                                }
                                let row = &wmat[i * q..(i + 1) * q];
                                let mut row_sum = 0.0f64;
                                for j in 0..q {
                                    row_sum += cw[j] * row[j];
                                }
                                wp += ci * row_sum;
                            }
                            q_buf[t] += wp;
                        }
                    }

                    // Fill s_buf[j][..len]
                    for (j, src) in score_sources.iter().enumerate() {
                        let dst = &mut s_buf[j][..len];
                        match src {
                            ScoreSource::Const(v) => dst.fill(*v),
                            ScoreSource::Col(col, shift) => {
                                let s = *shift;
                                if s == 0.0 {
                                    dst.copy_from_slice(&col[start..end]);
                                } else {
                                    for (dv, &x) in dst.iter_mut().zip(&col[start..end]) {
                                        *dv = x - s;
                                    }
                                }
                            }
                        }
                    }

                    let analytic = self.analytic.as_ref().map(|a| &a[start..end]);
                    // Leverage adjustment for HC2 / HC3
                    if let Some((bread, power)) = scores.leverage {
                        let exp_neg2p = -2.0 * power;
                        for t in 0..len {
                            let mut h = 0.0f64;
                            for i in 0..k {
                                let si = s_buf[i][t];
                                let b_row = &bread[i * k..(i + 1) * k];
                                let mut sum = 0.0f64;
                                for j in 0..k {
                                    sum += b_row[j] * s_buf[j][t];
                                }
                                h += si * sum;
                            }
                            if let Some(a) = analytic {
                                h *= a[t];
                            }
                            let one_minus_h = (1.0 - h).max(1e-10);
                            let factor = if power == 0.5 {
                                1.0 / one_minus_h
                            } else if power == 1.0 {
                                1.0 / (one_minus_h * one_minus_h)
                            } else {
                                one_minus_h.powf(exp_neg2p)
                            };
                            q_buf[t] *= factor;
                        }
                    }

                    // the weight is in `q_buf` once already
                    if let (Some(a), true) = (analytic, scores.robust) {
                        for (qv, &av) in q_buf[..len].iter_mut().zip(a) {
                            *qv *= av;
                        }
                    }

                    for i in 0..k {
                        for ((dst, &si), &qi) in ws_buf[i][..len]
                            .iter_mut()
                            .zip(&s_buf[i][..len])
                            .zip(&q_buf[..len])
                        {
                            *dst = si * qi;
                        }
                        for j in i..k {
                            mat[i * k + j] +=
                                dot_unrolled8(&ws_buf[i][..len], &s_buf[j][..len]);
                        }
                    }
                }
                for i in 0..k {
                    for j in 0..i {
                        mat[i * k + j] = mat[j * k + i];
                    }
                }
                out.push(Meat {
                    matrix: mat,
                    n_groups: self.n_obs,
                });
            } else {
                // Grouped meat
                let (ids_cow, n_groups): (Cow<'_, [u32]>, usize) = if g.len() == 1 {
                    let (ref codes, n_g) = self.codes[&g[0]];
                    (Cow::Borrowed(codes.as_slice()), n_g)
                } else {
                    let (ref ids, n_g) = precomputed.as_ref().expect("precomputed grouped ids");
                    (Cow::Borrowed(ids.as_slice()), *n_g)
                };

                let agg = sum_scores(
                    self.host, &score_sources, &resid_sources, self.weight.as_deref(), rows, ids_cow.as_ref(), n_groups,
                )?;

                let mut mat = vec![0.0f64; k * k];
                for (grp, row) in agg.chunks_exact(k).enumerate() {
                    if grp & 4095 == 0 {
                        timer.poll(self.host)?;
                    }
                    for i in 0..k {
                        let ai = row[i];
                        if ai == 0.0 {
                            continue;
                        }
                        for j in i..k {
                            mat[i * k + j] += ai * row[j];
                        }
                    }
                }
                for i in 0..k {
                    for j in 0..i {
                        mat[i * k + j] = mat[j * k + i];
                    }
                }
                out.push(Meat {
                    matrix: mat,
                    n_groups,
                });
            }
        }

        Ok(out)
    }

    fn cross_meat(&mut self, left: &Scores, right: &Scores, by: &[Vec<String>]) -> Result<Vec<Vec<f64>>> {
        self.check_scores(left)?;
        self.check_scores(right)?;
        let mut out = Vec::with_capacity(by.len());
        for g in by {
            for key in g {
                self.ensure_codes(key)?;
            }
            let (ids, n_groups) = match g.as_slice() {
                [key] => {
                    let (ref codes, n) = self.codes[key];
                    (Cow::Borrowed(codes.as_slice()), n)
                }
                _ => {
                    let coded: Vec<&[u32]> = g.iter().map(|k| self.codes[k].0.as_slice()).collect();
                    let (ids, n) = group_many_u32(self.host, &coded)?;
                    (Cow::Owned(ids), n)
                }
            };
            let rows = self.rows();
            let mut sums = Vec::with_capacity(2);
            for scores in [left, right] {
                let (cols, resid) = score_sources(&self.x, &self.off, scores);
                sums.push(sum_scores(
                    self.host, &cols, &resid, self.weight.as_deref(), rows, &ids, n_groups,
                )?);
            }
            let (p, q) = (left.cols.len(), right.cols.len());
            let mut mat = vec![0.0f64; p * q];
            for (a, b) in sums[0].chunks_exact(p).zip(sums[1].chunks_exact(q)) {
                for (row, &ai) in mat.chunks_exact_mut(q).zip(a) {
                    for (m, &bj) in row.iter_mut().zip(b) {
                        *m += ai * bj;
                    }
                }
            }
            out.push(mat);
        }
        Ok(out)
    }
}

impl ArrayFrame<'_, '_> {
    /// The values of the time column of near().
    fn times(&self, name: &str) -> Result<Vec<i64>> {
        self.need_group(name)?;
        let bad = |found: String| Err(bad_near_time(name, &found));
        match self.raw.get(name) {
            Some(KeyData::Integer(s)) => match s.iter().find(|v| v.unsigned_abs() >= MAX_TIME) {
                Some(v) => bad(format!("has the value {v}")),
                None => Ok(s.to_vec()),
            },
            Some(KeyData::Float(s)) => match s.iter().find(|v| !(v.abs() < 1e15 && v.fract() == 0.0)) {
                Some(v) => bad(format!("has the value {v}")),
                None => Ok(s.iter().map(|&v| v as i64).collect()),
            },
            Some(KeyData::Bool(_)) => bad("is true or false".into()),
            Some(KeyData::Time(_)) => bad("holds dates".into()),
            Some(KeyData::Factor { .. } | KeyData::Dense { .. }) => bad("is text".into()),
            None => Err(Error::Message(format!("missing key column for '{name}'"))),
        }
    }

    /// Codes of the combinations of the columns, and their number.
    fn group_ids(&mut self, cols: &[&String]) -> Result<(Vec<u32>, usize)> {
        for key in cols {
            self.ensure_codes(key)?;
        }
        match cols {
            [] => Ok((vec![0; self.rows()], 1)),
            [key] => Ok(self.codes[*key].clone()),
            _ => {
                let coded: Vec<&[u32]> = cols.iter().map(|k| self.codes[*k].0.as_slice()).collect();
                group_many_u32(self.host, &coded)
            }
        }
    }

    fn cells(&mut self, cols: &[String], near: &Near) -> Result<Cells> {
        let times = self.times(&near.time)?;
        let mut names: Vec<&String> = cols.iter().collect();
        let (groups, _) = self.group_ids(&names)?;
        names.push(&near.time);
        let (ids, n_cells) = self.group_ids(&names)?;
        let mut key = vec![(0u32, 0i64); n_cells];
        for (row, &cell) in ids.iter().enumerate() {
            key[cell as usize] = (groups[row], times[row]);
        }
        Ok(Cells { ids, key, lag: near.lag })
    }

    /// The values of a column of dist().
    fn degrees(&self, name: &str, is_lat: bool) -> Result<Vec<f64>> {
        self.need_group(name)?;
        let values: Vec<f64> = match self.raw.get(name) {
            Some(KeyData::Float(s)) => s.to_vec(),
            Some(KeyData::Integer(s)) => s.iter().map(|&v| v as f64).collect(),
            _ => return Err(spatial::bad_place(name, is_lat, "holds no numbers")),
        };
        let limit = if is_lat { 90.0 } else { 360.0 };
        match values.iter().find(|v| !(-limit..=limit).contains(*v)) {
            Some(v) => Err(spatial::bad_place(name, is_lat, &format!("has the value {v}"))),
            None => Ok(values),
        }
    }

    /// The combinations of the columns, the time of near() and the place: that of each row, and their
    /// keys. The scores are still missing.
    fn places(&mut self, cols: &[String], near: Option<&Near>, dist: &Dist) -> Result<(Vec<u32>, spatial::Cells)> {
        let (lat, lon) = (self.degrees(&dist.lat, true)?, self.degrees(&dist.lon, false)?);
        let times = near.map(|near| self.times(&near.time)).transpose()?;
        let mut names: Vec<&String> = cols.iter().collect();
        let (groups, _) = self.group_ids(&names)?;
        names.extend(near.map(|near| &near.time));
        names.extend([&dist.lat, &dist.lon]);
        let (ids, n_cells) = self.group_ids(&names)?;
        let mut first = vec![usize::MAX; n_cells];
        for (row, &cell) in ids.iter().enumerate() {
            first[cell as usize] = row;
        }
        let key = first.iter().map(|&row| (groups[row], times.as_ref().map_or(0, |t| t[row]))).collect();
        let place = first.iter().map(|&row| spatial::point(lat[row], lon[row])).collect();
        Ok((ids, spatial::Cells { key, place, sums: Vec::new() }))
    }
}

/// The combinations of the columns and the time of a group with near().
struct Cells {
    /// The cell of each row.
    ids: Vec<u32>,
    /// The group of the columns and the time of each cell.
    key: Vec<(u32, i64)>,
    lag: u32,
}

/// The meat of a group with near() from the scores summed by cell: sorted by group and time, each sum
/// is weighted with those of at most `lag` times before it. `n_groups` is left at 0.
fn near_meat(host: &mut dyn Interrupt, sums: &[f64], k: usize, cells: &Cells) -> Result<Meat> {
    let key = &cells.key;
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_unstable_by_key(|&cell| key[cell]);

    let mut timer = InterruptTimer::new();
    let mut matrix = vec![0.0f64; k * k];
    let (lag, width) = (u64::from(cells.lag), f64::from(cells.lag) + 1.0);
    let mut earlier = vec![0.0f64; k];
    // shortcut: one step per pair of periods in the window, running sums if lags of thousands become common
    for (at, &cell) in order.iter().enumerate() {
        timer.poll(host)?;
        let ((group, time), row) = (key[cell], &sums[cell * k..][..k]);
        earlier.fill(0.0);
        for &before in order[..at].iter().rev() {
            let (other, past) = key[before];
            let d = time.abs_diff(past);
            if other != group || d > lag {
                break;
            }
            let weight = 1.0 - d as f64 / width;
            earlier.iter_mut().zip(&sums[before * k..][..k]).for_each(|(e, s)| *e += weight * s);
        }
        for i in 0..k {
            for j in 0..k {
                matrix[i * k + j] += row[i] * (row[j] + earlier[j]) + earlier[i] * row[j];
            }
        }
    }
    Ok(Meat { matrix, n_groups: 0 })
}

/// A score or residual column with the shift to subtract from it.
enum ScoreSource<'a> {
    Const(f64),
    Col(&'a [f64], f64),
}

type ScoreSources<'a> = (Vec<ScoreSource<'a>>, Vec<(ScoreSource<'a>, f64)>);

fn score_sources<'a>(
    x: &'a HashMap<String, Cow<'a, [f64]>>,
    off: &HashMap<String, f64>,
    scores: &Scores,
) -> ScoreSources<'a> {
    let source = |c: &String| {
        let center = scores.centers.get(c).copied().unwrap_or(0.0);
        if c == INTERCEPT_MARKER {
            ScoreSource::Const(1.0 - center)
        } else {
            ScoreSource::Col(x[c].as_ref(), center - off.get(c).copied().unwrap_or(0.0))
        }
    };
    (
        scores.cols.iter().map(source).collect(),
        scores.resid.iter().map(|(c, coef)| (source(c), *coef)).collect(),
    )
}

/// Scores summed within each group: one row per group, one column per score.
fn sum_scores(
    host: &mut dyn Interrupt,
    score_sources: &[ScoreSource<'_>],
    resid_sources: &[(ScoreSource<'_>, f64)],
    weight: Option<&[f64]>,
    rows: usize,
    ids: &[u32],
    n_groups: usize,
) -> Result<Vec<f64>> {
    let k = score_sources.len();
    let mut timer = InterruptTimer::new();
    let mut e_buf = vec![0.0f64; BLOCK_ROWS];
    let mut s_buf: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; BLOCK_ROWS]).collect();
    let mut agg = vec![0.0f64; n_groups * k];
    for start in (0..rows).step_by(BLOCK_ROWS) {
        timer.poll(host)?;
        let end = (start + BLOCK_ROWS).min(rows);
        let len = end - start;

        e_buf[..len].fill(0.0);
        for (src, coef) in resid_sources {
            let b = *coef;
            match src {
                ScoreSource::Const(v) => {
                    let add = b * v;
                    for ev in &mut e_buf[..len] {
                        *ev += add;
                    }
                }
                ScoreSource::Col(col, shift) => {
                    let s = *shift;
                    let blk = &col[start..end];
                    if s == 0.0 && b == 1.0 {
                        for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                            *ev += x;
                        }
                    } else if s == 0.0 && b == -1.0 {
                        for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                            *ev -= x;
                        }
                    } else if s == 0.0 {
                        for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                            *ev += b * x;
                        }
                    } else {
                        for (ev, &x) in e_buf[..len].iter_mut().zip(blk) {
                            *ev += b * (x - s);
                        }
                    }
                }
            }
        }

        if let Some(w) = weight {
            for (ev, &wv) in e_buf[..len].iter_mut().zip(&w[start..end]) {
                *ev *= wv;
            }
        }

        for (j, src) in score_sources.iter().enumerate() {
            let dst = &mut s_buf[j][..len];
            match src {
                ScoreSource::Const(v) => dst.fill(*v),
                ScoreSource::Col(col, shift) => {
                    let s = *shift;
                    if s == 0.0 {
                        dst.copy_from_slice(&col[start..end]);
                    } else {
                        for (dv, &x) in dst.iter_mut().zip(&col[start..end]) {
                            *dv = x - s;
                        }
                    }
                }
            }
        }

        for (t, &gid) in ids[start..end].iter().enumerate() {
            let we = e_buf[t];
            let row = &mut agg[gid as usize * k..(gid as usize + 1) * k];
            for j in 0..k {
                row[j] += we * s_buf[j][t];
            }
        }
    }
    Ok(agg)
}

/// Check the codes of factors, and give duplicate levels the code of their first occurrence.
pub(crate) fn canonical_factors(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
) -> Result<HashMap<String, Vec<i32>>> {
    let mut canonical_factors: HashMap<String, Vec<i32>> = HashMap::new();
    let mut timer = InterruptTimer::new();
    for (cname, col) in columns {
        if let ArrayColumn::Factor { codes, levels } = col {
            let n_lv = levels.len();
            for (idx, &c) in codes.iter().enumerate() {
                if idx & 65535 == 0 {
                    timer.poll(host)?;
                }
                if c >= 0 && (c as usize) >= n_lv {
                    return Err(Error::Message(format!(
                        "factor column '{cname}' has out-of-bounds code {c} (levels={n_lv})"
                    )));
                }
            }
            if let Some(first_occ) = check_duplicate_levels(levels) {
                let mut new_codes = Vec::with_capacity(codes.len());
                for (idx, &c) in codes.iter().enumerate() {
                    if idx & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    new_codes.push(if c < 0 { -1 } else { first_occ[c as usize] as i32 });
                }
                canonical_factors.insert(cname.clone(), new_codes);
            }
        }
    }
    Ok(canonical_factors)
}

/// Rows in the sample without a missing value in `term_cols`.
fn keep_rows(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
    canonical_factors: &HashMap<String, Vec<i32>>,
    term_cols: &[String],
    where_expr: Option<&Expr>,
    n_raw: usize,
) -> Result<Vec<bool>> {
    let mut timer = InterruptTimer::new();
    // Evaluate sample.where.
    let mut base_keep = vec![true; n_raw];
    if let Some(w) = where_expr {
        let (val, mask) = eval_expr(host, w, columns, canonical_factors, n_raw)?;
        let nums = val.as_f64_slice()?;
        for i in 0..n_raw {
            if i & 65535 == 0 {
                timer.poll(host)?;
            }
            let missing = mask.as_ref().is_some_and(|m| m[i]);
            let v = match nums {
                NumView::Slice(s) => s[i],
                NumView::Bool(b) => f64::from(u8::from(b[i])),
                NumView::Int(s) => s[i] as f64,
                NumView::Scalar(v) => v,
            };
            if missing || v == 0.0 || !v.is_finite() {
                base_keep[i] = false;
            }
        }
    }

    // Check missingness/finiteness of every source column referenced by terms.
    for c in term_cols {
        match &columns[c] {
            ArrayColumn::Float(s) => {
                for (i, &v) in s.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if !v.is_finite() {
                        base_keep[i] = false;
                    }
                }
            }
            ArrayColumn::Integer(_) | ArrayColumn::Bool(_) => {}
            ArrayColumn::Factor { codes, .. } => {
                for (i, &code) in codes.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if code < 0 {
                        base_keep[i] = false;
                    }
                }
            }
            ArrayColumn::Time(s) => {
                for (i, &v) in s.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if v == i64::MIN {
                        base_keep[i] = false;
                    }
                }
            }
        }
    }
    Ok(base_keep)
}

/// The same for columns that were not checked yet.
pub fn sample_rows(
    host: &mut dyn Interrupt,
    columns: &HashMap<String, ArrayColumn<'_>>,
    term_cols: &[String],
    where_expr: Option<&Expr>,
) -> Result<Vec<bool>> {
    let mut used: Vec<&str> = term_cols.iter().map(String::as_str).collect();
    if let Some(w) = where_expr {
        w.collect_columns(&mut used);
    }
    let n = columns.values().next().map_or(0, ArrayColumn::len);
    for c in used {
        match columns.get(c) {
            None => return Err(Error::Message(format!("no column '{c}' in input"))),
            Some(column) if column.len() != n => {
                return Err(Error::Message(format!(
                    "column '{c}' length ({}) does not match length ({n})",
                    column.len()
                )))
            }
            _ => {}
        }
    }
    let canonical_factors = canonical_factors(host, columns)?;
    keep_rows(host, columns, &canonical_factors, term_cols, where_expr, n)
}

/// The distinct pairs of two numeric columns in the kept rows.
pub fn distinct_pairs(
    a: &ArrayColumn<'_>,
    b: &ArrayColumn<'_>,
    keep: &[bool],
    names: [&str; 2],
) -> Result<HashSet<(u64, u64)>> {
    let value = |column: &ArrayColumn<'_>, i: usize, name: &str| match column {
        // -0.0 and 0.0 are one value
        ArrayColumn::Float(s) => Ok((s[i] + 0.0).to_bits()),
        ArrayColumn::Integer(s) => Ok((s[i] as f64).to_bits()),
        _ => Err(crate::factor::not_whole(name)),
    };
    let mut found = HashSet::new();
    for i in (0..keep.len()).filter(|&i| keep[i]) {
        found.insert((value(a, i, names[0])?, value(b, i, names[1])?));
        if found.len() > crate::factor::MAX_PAIRS {
            return Err(crate::factor::too_many_pairs(names[0], names[1]));
        }
    }
    Ok(found)
}

/// The distinct values of `column` in the kept rows.
pub fn distinct_levels(column: &ArrayColumn<'_>, keep: &[bool], name: &str) -> Result<FactorLevels> {
    let rows = || (0..keep.len()).filter(|&i| keep[i]);
    Ok(match column {
        ArrayColumn::Float(s) => {
            // -0.0 and 0.0 are one level
            let bits: HashSet<u64> = rows().map(|i| (s[i] + 0.0).to_bits()).collect();
            FactorLevels::Number(bits.into_iter().map(f64::from_bits).collect())
        }
        ArrayColumn::Integer(s) => {
            let values: HashSet<i64> = rows().map(|i| s[i]).collect();
            FactorLevels::Number(values.into_iter().map(|v| v as f64).collect())
        }
        ArrayColumn::Bool(s) => {
            let values: HashSet<bool> = rows().map(|i| s[i]).collect();
            FactorLevels::Bool(values.into_iter().collect())
        }
        ArrayColumn::Factor { codes, levels } => {
            let mut used = vec![false; levels.len()];
            rows().for_each(|i| used[codes[i] as usize] = true);
            let values: HashSet<&String> = levels.iter().zip(used).filter(|(_, u)| *u).map(|(l, _)| l).collect();
            FactorLevels::Text(values.into_iter().cloned().collect())
        }
        ArrayColumn::Time(_) => {
            return Err(Error::Unsupported(format!("DuckDB must read the dates in the factor '{name}'")))
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub fn prepare<'a, 'h>(
    host: &'h mut dyn Interrupt,
    columns: &'a HashMap<String, ArrayColumn<'a>>,
    terms: Vec<Term>,
    spec: &ModelSpec,
    effects: &[String],
    keys: &[String],
    warnings: &mut Vec<String>,
) -> Result<ArrayFrame<'a, 'h>> {
    let (term_order, by_name) = dedupe_terms(terms)?;
    let mut group_keys_set = HashSet::new();
    for k in effects.iter().chain(keys.iter()) {
        if group_keys_set.insert(k.clone()) && !by_name.contains_key(k) {
            return Err(Error::Message(format!("no column '{k}' in terms")));
        }
    }

    let n_raw = match columns.values().next() {
        Some(first) => {
            let n = first.len();
            for (cname, col) in columns {
                if col.len() != n {
                    return Err(Error::Message(format!(
                        "column '{cname}' length ({}) does not match length ({n})",
                        col.len()
                    )));
                }
            }
            n
        }
        None => 0,
    };

    // Collect and validate source columns referenced by terms & where.
    let mut term_cols = Vec::new();
    let mut term_cols_set = HashSet::new();
    for name in &term_order {
        let mut cols = Vec::new();
        by_name[name].collect_columns(&mut cols);
        for c in cols {
            if !columns.contains_key(c) {
                return Err(Error::Message(format!("no column '{c}' in input")));
            }
            if term_cols_set.insert(c.to_string()) {
                term_cols.push(c.to_string());
            }
        }
    }
    if let Some(ref w) = spec.sample.where_expr {
        let mut cols = Vec::new();
        w.collect_columns(&mut cols);
        for c in cols {
            if !columns.contains_key(c) {
                return Err(Error::Message(format!("no column '{c}' in input")));
            }
        }
    }

    let canonical_factors = canonical_factors(host, columns)?;
    let base_keep = keep_rows(host, columns, &canonical_factors, &term_cols, spec.sample.where_expr.as_ref(), n_raw)?;
    let mut timer = InterruptTimer::new();

    let mut keep = base_keep.clone();
    let mut numeric = HashSet::new();
    let mut raw: HashMap<String, KeyData<'a>> = HashMap::new();
    let mut x: HashMap<String, Cow<'a, [f64]>> = HashMap::new();

    for name in &term_order {
        let expr = &by_name[name];
        if let Expr::Col(cname) = expr {
            match &columns[cname] {
                ArrayColumn::Float(s) => {
                    numeric.insert(name.clone());
                    x.insert(name.clone(), Cow::Borrowed(*s));
                    if group_keys_set.contains(name) {
                        raw.insert(name.clone(), KeyData::Float(Cow::Borrowed(*s)));
                    }
                }
                ArrayColumn::Integer(s) => {
                    numeric.insert(name.clone());
                    if group_keys_set.contains(name) {
                        raw.insert(name.clone(), KeyData::Integer(Cow::Borrowed(*s)));
                    } else {
                        x.insert(
                            name.clone(),
                            Cow::Owned(s.iter().map(|&v| v as f64).collect()),
                        );
                    }
                }
                ArrayColumn::Bool(s) => {
                    numeric.insert(name.clone());
                    if group_keys_set.contains(name) {
                        raw.insert(name.clone(), KeyData::Bool(Cow::Borrowed(*s)));
                    } else {
                        x.insert(
                            name.clone(),
                            Cow::Owned(s.iter().map(|&b| f64::from(u8::from(b))).collect()),
                        );
                    }
                }
                ArrayColumn::Factor { codes, levels } => {
                    let eff_codes = canonical_factors.get(cname).map_or(
                        Cow::Borrowed(codes.as_ref()),
                        |c| Cow::Owned(c.clone()),
                    );
                    raw.insert(
                        name.clone(),
                        KeyData::Factor {
                            codes: eff_codes,
                            levels: levels.as_slice(),
                        },
                    );
                }
                ArrayColumn::Time(s) => {
                    raw.insert(name.clone(), KeyData::Time(Cow::Borrowed(*s)));
                }
            }
            continue;
        }

        let (eval_col, mask) = eval_expr(host, expr, columns, &canonical_factors, n_raw)?;
        if let Some(m) = mask {
            for i in 0..n_raw {
                if m[i] {
                    keep[i] = false;
                }
            }
        }
        match eval_col {
            EvalCol::Float(vec) => {
                numeric.insert(name.clone());
                for (i, &v) in vec.iter().enumerate() {
                    if !v.is_finite() {
                        keep[i] = false;
                    }
                }
                if group_keys_set.contains(name) {
                    raw.insert(name.clone(), KeyData::Float(Cow::Owned(vec.to_vec())));
                }
                x.insert(name.clone(), vec);
            }
            EvalCol::Integer(vec) => {
                numeric.insert(name.clone());
                if group_keys_set.contains(name) {
                    raw.insert(name.clone(), KeyData::Integer(Cow::Owned(vec.to_vec())));
                } else {
                    x.insert(
                        name.clone(),
                        Cow::Owned(vec.iter().map(|&v| v as f64).collect()),
                    );
                }
            }
            EvalCol::Bool(vec) => {
                numeric.insert(name.clone());
                if group_keys_set.contains(name) {
                    raw.insert(name.clone(), KeyData::Bool(Cow::Owned(vec.to_vec())));
                } else {
                    x.insert(
                        name.clone(),
                        Cow::Owned(vec.iter().map(|&b| f64::from(u8::from(b))).collect()),
                    );
                }
            }
            EvalCol::Factor { codes, levels } => {
                raw.insert(name.clone(), KeyData::Factor { codes, levels });
            }
            EvalCol::Time(vec) => {
                raw.insert(name.clone(), KeyData::Time(vec));
            }
            EvalCol::ScalarNum(v) => {
                numeric.insert(name.clone());
                if !v.is_finite() {
                    keep.fill(false);
                }
                let vec = vec![v; n_raw];
                if group_keys_set.contains(name) {
                    raw.insert(name.clone(), KeyData::Float(Cow::Owned(vec.clone())));
                }
                x.insert(name.clone(), Cow::Owned(vec));
            }
            EvalCol::ScalarStr(_) => {
                raw.insert(
                    name.clone(),
                    KeyData::Dense {
                        codes: vec![0; n_raw],
                        n_levels: usize::from(n_raw > 0),
                    },
                );
            }
            EvalCol::Dense { codes, n_levels } => {
                raw.insert(name.clone(), KeyData::Dense { codes, n_levels });
            }
        }
    }

    for t in spec.numeric_terms() {
        if !numeric.contains(&t.name) {
            return Err(Error::Message(format!(
                "column '{}' must be numeric",
                t.name
            )));
        }
    }

    let has_num_or_cell_expr = term_order.iter().any(|name| {
        (numeric.contains(name) || matches!(by_name[name], Expr::Cell(_)))
            && by_name[name].has_expr()
    });
    let nonfinite = if has_num_or_cell_expr {
        base_keep
            .iter()
            .zip(&keep)
            .filter(|(&b, &k)| b && !k)
            .count()
    } else {
        0
    };
    if nonfinite > 0 {
        warnings.push(format!(
            "Dropped {nonfinite} row(s) with non-finite transformed values (e.g. log of zero or of a negative number)."
        ));
    }

    // Filter rows if any dropped (zero-copy when all rows survive).
    let n_keep = keep.iter().filter(|&&k| k).count();
    let mut n_obs = n_keep;
    if n_keep < n_raw {
        for val in x.values_mut() {
            *val = Cow::Owned(filter_slice(val, &keep, n_keep));
        }
        for key in raw.values_mut() {
            *key = key.filter(&keep, n_keep);
        }
    }

    let mut weight: Option<Vec<f64>> = None;
    if let Some(w) = &spec.weights {
        let name = &w.term.name;
        let mut values = match x.get(name) {
            Some(v) => v.to_vec(),
            None => raw[name].to_f64_vec()?,
        };
        let count = |test: &dyn Fn(f64) -> bool| values.iter().filter(|&&v| test(v)).count();
        let zero = count(&|v| v == 0.0);
        check_weights(w, zero, count(&|v| v < 0.0), count(&|v| v.fract() != 0.0), warnings)?;
        if zero > 0 {
            let positive: Vec<bool> = values.iter().map(|&v| v > 0.0).collect();
            n_obs -= zero;
            for val in x.values_mut() {
                *val = Cow::Owned(filter_slice(val, &positive, n_obs));
            }
            for key in raw.values_mut() {
                *key = key.filter(&positive, n_obs);
            }
            values = filter_slice(&values, &positive, n_obs);
        }
        weight = Some(values);
    }
    let frequency = weight.as_deref().filter(|_| spec.weights.as_ref().is_some_and(|w| !w.analytic));

    // Drop singletons of `effects`.
    let mut singletons_dropped = 0usize;
    let mut codes_map: HashMap<String, (Vec<u32>, usize)> = HashMap::new();
    let uniq_effects: Vec<String> = {
        let mut seen = HashSet::new();
        effects
            .iter()
            .filter(|e| seen.insert((*e).clone()))
            .cloned()
            .collect()
    };

    if !uniq_effects.is_empty() && spec.sample.singletons != "keep" && n_obs > 0 {
        let mut fe_codes = Vec::with_capacity(uniq_effects.len());
        let mut max_levels = Vec::with_capacity(uniq_effects.len());
        for e in &uniq_effects {
            let (c, nl) = factorize_key(host, &raw[e])?;
            fe_codes.push(c);
            max_levels.push(nl);
        }

        let mut s_keep = vec![true; n_obs];
        let mut counts: Vec<Vec<u32>> = max_levels.iter().map(|&nl| vec![0u32; nl]).collect();
        let mut first_pass = true;
        let mut active_n = n_obs;

        loop {
            timer.poll(host)?;
            let prev_n = active_n;
            for (f, code) in fe_codes.iter().enumerate() {
                if !first_pass {
                    counts[f].fill(0);
                }
                for (i, &c) in code.iter().enumerate() {
                    if first_pass || s_keep[i] {
                        // a row with a larger frequency weight is several observations
                        counts[f][c as usize] += if frequency.is_some_and(|w| w[i] > 1.0) { 2 } else { 1 };
                    }
                }
            }
            first_pass = false;
            for i in 0..n_obs {
                if !s_keep[i] {
                    continue;
                }
                for (f, code) in fe_codes.iter().enumerate() {
                    if counts[f][code[i] as usize] < 2 {
                        s_keep[i] = false;
                        active_n -= 1;
                        break;
                    }
                }
            }
            if spec.sample.singletons == "one_pass" || active_n == prev_n || active_n == 0 {
                break;
            }
        }

        singletons_dropped = n_obs - active_n;
        if singletons_dropped > 0 {
            for val in x.values_mut() {
                *val = Cow::Owned(filter_slice(val, &s_keep, active_n));
            }
            for key in raw.values_mut() {
                *key = key.filter(&s_keep, active_n);
            }
            weight = weight.map(|w| filter_slice(&w, &s_keep, active_n));
            for (e, (c, nl)) in uniq_effects.iter().zip(fe_codes.into_iter().zip(max_levels)) {
                let filtered = filter_slice(&c, &s_keep, active_n);
                let compacted = compact_u32(&filtered, nl);
                codes_map.insert(e.clone(), compacted);
            }
            n_obs = active_n;
        } else {
            for (e, (c, nl)) in uniq_effects.into_iter().zip(fe_codes.into_iter().zip(max_levels)) {
                codes_map.insert(e, (c, nl));
            }
        }
    }

    let (mut analytic, mut scale, mut log_weights) = (None, 1.0, 0.0);
    if let (Some(w), Some(values)) = (&spec.weights, &mut weight) {
        let sum: f64 = values.iter().sum();
        if !w.analytic {
            n_obs = sum as usize;
        } else if n_obs > 0 {
            (scale, log_weights) = weight_scale(n_obs as f64, sum, values.iter().map(|w| w.ln()).sum());
            values.iter_mut().for_each(|w| *w *= scale);
            analytic = Some(values.clone());
        }
    }

    let position: HashMap<String, usize> = term_order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();

    Ok(ArrayFrame {
        host,
        position,
        numeric,
        group_keys: group_keys_set,
        keys: None,
        n_obs,
        dropped_nonfinite: nonfinite,
        dropped_singletons: singletons_dropped,
        x,
        raw,
        codes: codes_map,
        off: HashMap::new(),
        log_weights,
        weight,
        analytic,
        weight_scale: scale,
        within: None,
        within_cols: Vec::new(),
    })
}

pub fn distinct_ratio(
    frame: &mut ArrayFrame<'_, '_>,
    value_keys: &[String],
    identity_keys: &[String],
    seed: i64,
) -> Result<f64> {
    if value_keys.is_empty() && identity_keys.is_empty() && frame.weight.is_none() {
        return Ok(0.0);
    }
    let rows = frame.rows();
    if rows == 0 {
        return Ok(0.0);
    }
    for k in value_keys {
        frame.ensure_x(k)?;
    }
    for k in identity_keys {
        frame.need_group(k)?;
    }

    let mut val_slices: Vec<&[f64]> = value_keys.iter().map(|k| frame.x[k].as_ref()).collect();
    val_slices.extend(frame.weight.as_deref());
    let id_keys: Vec<&KeyData<'_>> = identity_keys.iter().map(|k| &frame.raw[k]).collect();

    let mut timer = InterruptTimer::new();

    if val_slices.len() == 1 && id_keys.is_empty() {
        let s = val_slices[0];
        let mut set = U64Set::with_capacity(1024);
        let sampled = visit_sample_rows(rows, seed, |start, end| {
            timer.poll(frame.host)?;
            for &v in &s[start..end] {
                set.insert(canon_f64_bits(v));
            }
            Ok(())
        })?;
        return Ok(if sampled > 0 {
            set.len() as f64 / sampled as f64
        } else {
            0.0
        });
    }

    let mut map = RowGroupMap::with_capacity(1024);
    let sampled = visit_sample_rows(rows, seed, |start, end| {
        timer.poll(frame.host)?;
        for r in start..end {
            let h = hash_row_keys(&val_slices, &id_keys, r);
            map.get_or_insert(r, h, |a, b| eq_row_keys(&val_slices, &id_keys, a, b));
        }
        Ok(())
    })?;

    Ok(if sampled > 0 {
        map.len() as f64 / sampled as f64
    } else {
        0.0
    })
}

pub fn compress<'a, 'h>(
    mut frame: ArrayFrame<'a, 'h>,
    keys: &[String],
    cols: &[String],
    by: &[String],
    digits: Option<u32>,
) -> Result<ArrayFrame<'a, 'h>> {
    if frame.keys.is_some() {
        return Err(Error::Message("the frame is already compressed".into()));
    }

    let mut uniq_keys = Vec::new();
    let mut seen_keys = HashSet::new();
    for k in keys {
        if seen_keys.insert(k.clone()) {
            frame.ensure_x(k)?;
            uniq_keys.push(k.clone());
        }
    }

    let mut uniq_by = Vec::new();
    let mut seen_by = HashSet::new();
    for b in by {
        if seen_by.insert(b.clone()) {
            frame.need_group(b)?;
            uniq_by.push(b.clone());
        }
    }

    let mut uniq_cols = Vec::new();
    let mut seen_cols = HashSet::new();
    for c in cols {
        if !seen_keys.contains(c) && seen_cols.insert(c.clone()) {
            frame.ensure_x(c)?;
            uniq_cols.push(c.clone());
        }
    }
    uniq_cols.sort_by_key(|c| frame.position.get(c).copied().unwrap_or(usize::MAX));

    let n_rows = frame.rows();
    let q = uniq_cols.len();
    let mut timer = InterruptTimer::new();

    if n_rows == 0 {
        let mut out_x = HashMap::new();
        for k in uniq_keys.iter().chain(uniq_cols.iter()) {
            out_x.insert(k.clone(), Cow::Owned(Vec::new()));
        }
        let mut out_raw = HashMap::new();
        let mut out_codes = HashMap::new();
        for b in &uniq_by {
            out_raw.insert(b.clone(), frame.raw[b].gather(&[]));
            out_codes.insert(b.clone(), (Vec::new(), 0));
        }
        let mut out_numeric = HashSet::new();
        for c in uniq_keys.iter().chain(uniq_cols.iter()) {
            if frame.numeric.contains(c) {
                out_numeric.insert(c.clone());
            }
        }
        return Ok(ArrayFrame {
            host: frame.host,
            position: frame.position,
            numeric: out_numeric,
            group_keys: seen_by,
            keys: Some(uniq_keys),
            n_obs: 0,
            dropped_nonfinite: frame.dropped_nonfinite,
            dropped_singletons: frame.dropped_singletons,
            x: out_x,
            raw: out_raw,
            codes: out_codes,
            off: HashMap::new(),
            log_weights: 0.0,
            weight: Some(Vec::new()),
            analytic: None,
            weight_scale: 1.0,
            within: Some(Vec::new()),
            within_cols: uniq_cols,
        });
    }

    // Prepare key values (rounded if digits is set).
    let rounded_keys: Vec<Cow<'_, [f64]>> = match digits {
        Some(d) => {
            let scale = 10.0_f64.powi(d as i32);
            let mut out = Vec::with_capacity(uniq_keys.len());
            for k in &uniq_keys {
                let src = frame.x[k].as_ref();
                let mut vec = Vec::with_capacity(n_rows);
                for (i, &v) in src.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(frame.host)?;
                    }
                    vec.push(round_half_away(v, scale));
                }
                out.push(Cow::Owned(vec));
            }
            out
        }
        None => uniq_keys
            .iter()
            .map(|k| Cow::Borrowed(frame.x[k].as_ref()))
            .collect(),
    };

    let mut key_slices: Vec<&[f64]> = rounded_keys.iter().map(Cow::as_ref).collect();
    // The rows of a pattern have the same weight, so everything below only scales with it.
    key_slices.extend(frame.weight.as_deref());
    let by_refs: Vec<&KeyData<'_>> = uniq_by.iter().map(|b| &frame.raw[b]).collect();

    // Group rows into patterns.
    let (ids, first_row): (Vec<u32>, Vec<u32>) = if key_slices.is_empty() && by_refs.is_empty() {
        (vec![0u32; n_rows], vec![0u32])
    } else if key_slices.len() == 1 && by_refs.is_empty() {
        let s = key_slices[0];
        let mut map = U64IdMap::with_capacity(1024);
        let mut first = Vec::new();
        let mut ids = Vec::with_capacity(n_rows);
        for (r, &v) in s.iter().enumerate() {
            if r & 16383 == 0 {
                timer.poll(frame.host)?;
            }
            let prev_len = map.len();
            let id = map.get_or_insert(canon_f64_bits(v));
            if map.len() > prev_len {
                first.push(r as u32);
            }
            ids.push(id);
        }
        (ids, first)
    } else {
        let mut map = RowGroupMap::with_capacity(1024);
        let mut ids = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            if r & 8191 == 0 {
                timer.poll(frame.host)?;
            }
            let h = hash_row_keys(&key_slices, &by_refs, r);
            let id = map.get_or_insert(r, h, |a, b| eq_row_keys(&key_slices, &by_refs, a, b));
            ids.push(id);
        }
        (ids, map.first_row)
    };

    let n_patterns = first_row.len();
    let mut n_pat = vec![0.0f64; n_patterns];
    for (r, &id) in ids.iter().enumerate() {
        if r & 65535 == 0 {
            timer.poll(frame.host)?;
        }
        n_pat[id as usize] += 1.0;
    }

    let col_slices: Vec<&[f64]> = uniq_cols.iter().map(|c| frame.x[c].as_ref()).collect();
    let mut off_local = vec![0.0f64; q];
    for (j, &s) in col_slices.iter().enumerate() {
        let mut sum = 0.0f64;
        for start in (0..n_rows).step_by(BLOCK_ROWS) {
            timer.poll(frame.host)?;
            let end = (start + BLOCK_ROWS).min(n_rows);
            sum += sum_unrolled8(&s[start..end]);
        }
        off_local[j] = sum / (n_rows as f64);
    }

    // Pattern means of centred values.
    let mut sums = vec![0.0f64; n_patterns * q];
    if q > 0 {
        for (r, &id) in ids.iter().enumerate() {
            if r & 16383 == 0 {
                timer.poll(frame.host)?;
            }
            let row = &mut sums[id as usize * q..(id as usize + 1) * q];
            for j in 0..q {
                row[j] += col_slices[j][r] - off_local[j];
            }
        }
        for (p, row) in sums.chunks_exact_mut(q).enumerate() {
            let np = n_pat[p];
            for v in row {
                *v /= np;
            }
        }
    }

    // Within-pattern cross-products.
    let mut within = vec![0.0f64; n_patterns * q * q];
    if q == 1 {
        let s = col_slices[0];
        let o0 = off_local[0];
        for (r, &id) in ids.iter().enumerate() {
            if r & 16383 == 0 {
                timer.poll(frame.host)?;
            }
            let d = (s[r] - o0) - sums[id as usize];
            within[id as usize] += d * d;
        }
    } else if q > 1 {
        let mut d = vec![0.0f64; q];
        for (r, &id) in ids.iter().enumerate() {
            if r & 16383 == 0 {
                timer.poll(frame.host)?;
            }
            let mean_row = &sums[id as usize * q..(id as usize + 1) * q];
            for j in 0..q {
                d[j] = (col_slices[j][r] - off_local[j]) - mean_row[j];
            }
            let wmat = &mut within[id as usize * q * q..(id as usize + 1) * q * q];
            for i in 0..q {
                let di = d[i];
                for j in i..q {
                    wmat[i * q + j] += di * d[j];
                }
            }
        }
        for wmat in within.chunks_exact_mut(q * q) {
            for i in 0..q {
                for j in 0..i {
                    wmat[i * q + j] = wmat[j * q + i];
                }
            }
        }
    }

    if let Some(w) = &frame.weight {
        for (p, &r) in first_row.iter().enumerate() {
            let wp = w[r as usize];
            n_pat[p] *= wp;
            within[p * q * q..(p + 1) * q * q].iter_mut().for_each(|v| *v *= wp);
        }
    }

    let mut out_x: HashMap<String, Cow<'a, [f64]>> = HashMap::new();
    for (k, ks) in uniq_keys.iter().zip(key_slices.iter()) {
        out_x.insert(
            k.clone(),
            Cow::Owned(first_row.iter().map(|&r| ks[r as usize]).collect()),
        );
    }
    for (j, c) in uniq_cols.iter().enumerate() {
        let mut mean_col = Vec::with_capacity(n_patterns);
        for p in 0..n_patterns {
            mean_col.push(sums[p * q + j]);
        }
        out_x.insert(c.clone(), Cow::Owned(mean_col));
    }

    let mut out_raw: HashMap<String, KeyData<'a>> = HashMap::new();
    let mut out_codes: HashMap<String, (Vec<u32>, usize)> = HashMap::new();
    for b in &uniq_by {
        out_raw.insert(b.clone(), frame.raw[b].gather(&first_row));
        if let Some((codes, nl)) = frame.codes.get(b) {
            let gathered: Vec<u32> = first_row.iter().map(|&r| codes[r as usize]).collect();
            out_codes.insert(b.clone(), compact_u32(&gathered, *nl));
        }
    }

    let mut total_off = HashMap::new();
    for (j, c) in uniq_cols.iter().enumerate() {
        total_off.insert(c.clone(), off_local[j] + frame.off.get(c).copied().unwrap_or(0.0));
    }

    let mut out_numeric = HashSet::new();
    for c in uniq_keys.iter().chain(uniq_cols.iter()) {
        if frame.numeric.contains(c) {
            out_numeric.insert(c.clone());
        }
    }

    Ok(ArrayFrame {
        host: frame.host,
        position: frame.position,
        numeric: out_numeric,
        group_keys: seen_by,
        keys: Some(uniq_keys),
        n_obs: frame.n_obs,
        dropped_nonfinite: frame.dropped_nonfinite,
        dropped_singletons: frame.dropped_singletons,
        x: out_x,
        raw: out_raw,
        codes: out_codes,
        off: total_off,
        log_weights: frame.log_weights,
        weight: Some(n_pat),
        analytic: frame.analytic.map(|a| first_row.iter().map(|&r| a[r as usize]).collect()),
        weight_scale: frame.weight_scale,
        within: Some(within),
        within_cols: uniq_cols,
    })
}

fn column_mean(host: &mut dyn Interrupt, values: &[f64]) -> Result<f64> {
    let mut timer = InterruptTimer::new();
    let mut sum = 0.0f64;
    for block in values.chunks(BLOCK_ROWS) {
        timer.poll(host)?;
        sum += sum_unrolled8(block);
    }
    Ok(sum / values.len() as f64)
}

/// Rows per level, or the sums of their weights.
fn count_levels(
    host: &mut dyn Interrupt,
    codes: &[u32],
    n_levels: usize,
    weight: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let mut timer = InterruptTimer::new();
    let mut counts = vec![0.0f64; n_levels];
    if let Some(weight) = weight {
        for (codes, weights) in codes.chunks(65536).zip(weight.chunks(65536)) {
            timer.poll(host)?;
            for (&c, w) in codes.iter().zip(weights) {
                counts[c as usize] += w;
            }
        }
        return Ok(counts);
    }
    for block in codes.chunks(65536) {
        timer.poll(host)?;
        for &c in block {
            counts[c as usize] += 1.0;
        }
    }
    Ok(counts)
}

/// `absorb::add_group_means` in memory.
pub fn add_group_means(
    frame: &mut ArrayFrame<'_, '_>,
    effects: &[String],
    outcome: &str,
    regressors: &[String],
) -> Result<(HashMap<String, usize>, Vec<String>)> {
    frame.ensure_x(outcome)?;
    for x in regressors {
        frame.ensure_x(x)?;
    }
    let mut counts = Vec::with_capacity(effects.len());
    for fe in effects {
        frame.ensure_codes(fe)?;
        let (codes, n_levels) = &frame.codes[fe];
        counts.push(count_levels(frame.host, codes, *n_levels, None)?);
    }
    let levels = effects.iter().cloned().zip(counts.iter().map(Vec::len)).collect();
    let all = Levels::new(None, effects.iter().zip(&counts).map(|(fe, n)| (frame.codes[fe].0.as_slice(), n.as_slice())));
    let equal = frame.n_obs > 0 && counts.iter().all(|c| c[0] >= 2.0 && c.iter().all(|&n| n == c[0]));
    let balanced = equal && (effects.len() == 1 || is_complete_grid(frame.host, &all, frame.n_obs)?);
    check_balanced(balanced, effects.len())?;

    // Only the outcome is centred: means of integers stay exact, so equal means stay equal.
    let mean = column_mean(frame.host, &frame.x[outcome])?;
    let mut columns = vec![frame.x[outcome].iter().map(|v| v - mean).collect::<Vec<f64>>()];
    columns.extend(regressors.iter().map(|x| frame.x[x].to_vec()));
    let k = columns.len();
    let means = all.means(all.pass(frame.host, &mut columns, None)?);
    let mut demeaned = columns.swap_remove(0);
    drop(columns);
    let mut added = Vec::new();
    for (i, &(codes, first)) in all.codes.iter().enumerate() {
        for (y, &c) in demeaned.iter_mut().zip(codes) {
            *y -= means[(first + c as usize) * k];
        }
        for j in 0..regressors.len() {
            let column: Vec<f64> = codes.iter().map(|&c| means[(first + c as usize) * k + 1 + j]).collect();
            added.push((group_mean_name(&frame.position, i, j), column));
        }
    }
    frame.x.insert(outcome.to_string(), Cow::Owned(demeaned));
    let mut names = Vec::with_capacity(added.len());
    for (name, column) in added {
        frame.position.insert(name.clone(), frame.position.len());
        frame.numeric.insert(name.clone());
        frame.x.insert(name.clone(), Cow::Owned(column));
        names.push(name);
    }
    Ok((levels, names))
}

pub fn absorb<'a, 'h>(
    mut frame: ArrayFrame<'a, 'h>,
    effects: &[String],
    cols: &[String],
    options: &Options,
) -> Result<Absorbed<'a, 'h>> {
    if frame.keys.is_some() {
        return Err(Error::Message("cannot absorb on a compressed frame".into()));
    }
    let uniq_effects: Vec<String> = {
        let mut seen = HashSet::new();
        let mut v = Vec::new();
        for e in effects {
            frame.need_group(e)?;
            if seen.insert(e.clone()) {
                v.push(e.clone());
            }
        }
        v
    };
    let uniq_cols: Vec<String> = {
        let mut seen = HashSet::new();
        let mut v = Vec::new();
        for c in cols {
            frame.ensure_x(c)?;
            if seen.insert(c.clone()) {
                v.push(c.clone());
            }
        }
        v
    };

    let n_rows = frame.rows();
    if n_rows == 0 {
        return Err(Error::Message(
            "No observations remain for estimation after filtering/compression.".into(),
        ));
    }

    for e in &uniq_effects {
        frame.ensure_codes(e)?;
    }

    let mut timer = InterruptTimer::new();
    let n_dbl = frame.n_obs as f64;
    let weight = frame.weight.as_deref();

    // 1. Pre-demean sum of squares and SDs.
    let mut ss_before = HashMap::new();
    let mut sd_all = Vec::with_capacity(uniq_cols.len());
    let mut means_all = Vec::with_capacity(uniq_cols.len());
    for c in &uniq_cols {
        let s = frame.x[c].as_ref();
        let m = match weight {
            Some(w) => dot_unrolled8(s, w) / n_dbl,
            None => column_mean(frame.host, s)?,
        };
        means_all.push(m);
        let mut ss = 0.0f64;
        for start in (0..n_rows).step_by(BLOCK_ROWS) {
            timer.poll(frame.host)?;
            let end = (start + BLOCK_ROWS).min(n_rows);
            if let Some(w) = weight {
                ss += s[start..end].iter().zip(&w[start..end]).map(|(v, w)| w * (v - m) * (v - m)).sum::<f64>();
                continue;
            }
            let mut acc = [0.0f64; 4];
            let (chunks, rem) = s[start..end].as_chunks::<4>();
            for ch in chunks {
                for l in 0..4 {
                    let d = ch[l] - m;
                    acc[l] += d * d;
                }
            }
            ss += (acc[0] + acc[1]) + (acc[2] + acc[3]);
            for &v in rem {
                let d = v - m;
                ss += d * d;
            }
        }
        if !ss.is_finite() || ss < 0.0 {
            ss = 0.0;
        }
        let sd = if ss > 0.0 {
            let v = (ss / n_dbl).sqrt();
            if v.is_finite() && v > 0.0 { v } else { 1.0 }
        } else {
            1.0
        };
        ss_before.insert(c.clone(), ss);
        sd_all.push(sd);
    }

    // 2. Levels and counts for each FE.
    let mut levels = HashMap::new();
    let mut counts_list: Vec<Vec<f64>> = Vec::with_capacity(uniq_effects.len());
    for e in &uniq_effects {
        let (ref code, n_lv) = frame.codes[e];
        let cnt = count_levels(frame.host, code, n_lv, weight)?;
        levels.insert(e.clone(), n_lv);
        counts_list.push(cnt);
    }

    // 3. An effect whose levels are unions of another one's levels is spanned by the finer one.
    let mut redundant = HashSet::new();
    for (child, child_counts) in uniq_effects.iter().zip(&counts_list) {
        for (parent, parent_counts) in uniq_effects.iter().zip(&counts_list) {
            if child == parent
                || redundant.contains(child)
                || redundant.contains(parent)
                || parent_counts.len() > child_counts.len()
            {
                continue;
            }
            let mut first = vec![u32::MAX; child_counts.len()];
            let mut nested = true;
            for (i, (&cc, &cp)) in frame.codes[child].0.iter().zip(&frame.codes[parent].0).enumerate() {
                if i & 65535 == 0 {
                    timer.poll(frame.host)?;
                }
                let slot = &mut first[cc as usize];
                if *slot == u32::MAX {
                    *slot = cp;
                } else if *slot != cp {
                    nested = false;
                    break;
                }
            }
            if nested {
                redundant.insert(parent.clone());
            }
        }
    }

    // The effect with most levels first: it is eliminated.
    let mut active: Vec<usize> = (0..uniq_effects.len())
        .filter(|&i| !redundant.contains(&uniq_effects[i]))
        .collect();
    active.sort_by_key(|&i| std::cmp::Reverse(counts_list[i].len()));
    if active.is_empty() {
        return Err(Error::Message(
            "no active fixed effects remain after nesting check".into(),
        ));
    }
    let number = |effects: &[usize]| {
        Levels::new(weight, effects.iter().map(|&i| (frame.codes[&uniq_effects[i]].0.as_slice(), counts_list[i].as_slice())))
    };

    // Centre first: totals of values far from zero would cancel.
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(uniq_cols.len());
    for (c, mean) in uniq_cols.iter().zip(&means_all) {
        timer.poll(frame.host)?;
        out.push(frame.x[c].iter().map(|v| v - mean).collect());
    }

    let host = &mut *frame.host;
    let all = number(&active);
    let method = if out.is_empty() {
        "probe"
    } else if active.len() == 1 || weight.is_none() && is_complete_grid(host, &all, n_rows)? {
        // Group means are exact here.
        let means = all.means(all.pass(host, &mut out, None)?);
        subtract(host, &mut out, &all, &means)?;
        if active.len() == 1 { "one-way" } else { "balanced-panel" }
    } else {
        solve_levels(host, &mut out, &number(&active[..1]), &number(&active[1..]), &sd_all, options)?
    }
    .to_string();

    // Update frame.x (keeping frame.raw and frame.codes untouched).
    for (c, values) in uniq_cols.into_iter().zip(out) {
        frame.x.insert(c, Cow::Owned(values));
    }

    Ok(Absorbed {
        frame,
        levels,
        redundant,
        ss_before,
        method,
    })
}

// --- Expression evaluation ---

/// The levels of one or more effects, numbered through.
struct Levels<'a> {
    /// Codes per row and the number of the first level, per effect.
    codes: Vec<(&'a [u32], usize)>,
    /// Rows per level, or the sums of their weights.
    counts: Vec<f64>,
    weight: Option<&'a [f64]>,
}

impl<'a> Levels<'a> {
    /// From the codes and the rows per level of each effect.
    fn new<'c>(weight: Option<&'a [f64]>, effects: impl Iterator<Item = (&'a [u32], &'c [f64])>) -> Self {
        let mut out = Self { codes: Vec::new(), counts: Vec::new(), weight };
        for (codes, counts) in effects {
            out.codes.push((codes, out.counts.len()));
            out.counts.extend_from_slice(counts);
        }
        out
    }

    /// Subtract the level effects in `minus` from every row, then the (weighted) sums of the rows per
    /// level of `self` (levels x columns).
    fn pass(
        &self,
        host: &mut dyn Interrupt,
        out: &mut [Vec<f64>],
        minus: Option<(&Levels<'_>, &[f64])>,
    ) -> Result<Vec<f64>> {
        let k = out.len();
        let mut timer = InterruptTimer::new();
        let mut sums = vec![0.0f64; self.counts.len() * k];
        for row in 0..out[0].len() {
            if row & 16383 == 0 {
                timer.poll(host)?;
            }
            if let Some((levels, effects)) = minus {
                for &(code, first) in &levels.codes {
                    let l = first + code[row] as usize;
                    for (x, e) in out.iter_mut().zip(&effects[l * k..(l + 1) * k]) {
                        x[row] -= e;
                    }
                }
            }
            for &(code, first) in &self.codes {
                let l = first + code[row] as usize;
                let sums = &mut sums[l * k..(l + 1) * k];
                match self.weight {
                    None => out.iter().zip(sums).for_each(|(x, s)| *s += x[row]),
                    Some(w) => out.iter().zip(sums).for_each(|(x, s)| *s += w[row] * x[row]),
                }
            }
        }
        Ok(sums)
    }

    fn means(&self, mut sums: Vec<f64>) -> Vec<f64> {
        let k = sums.len() / self.counts.len();
        for (row, n) in sums.chunks_exact_mut(k).zip(&self.counts) {
            row.iter_mut().for_each(|s| *s /= n);
        }
        sums
    }

    /// Number of levels of effect `i`.
    fn size(&self, i: usize) -> usize {
        self.codes.get(i + 1).map_or(self.counts.len(), |c| c.1) - self.codes[i].1
    }
}

fn subtract(host: &mut dyn Interrupt, out: &mut [Vec<f64>], levels: &Levels<'_>, effects: &[f64]) -> Result<()> {
    let none = Levels { codes: Vec::new(), counts: Vec::new(), weight: None };
    none.pass(host, out, Some((levels, effects))).map(drop)
}

/// Whether every combination of levels occurs exactly once.
fn is_complete_grid(host: &mut dyn Interrupt, levels: &Levels<'_>, n_obs: usize) -> Result<bool> {
    let cells: f64 = (0..levels.codes.len()).map(|i| levels.size(i) as f64).product();
    if cells != n_obs as f64 {
        return Ok(false);
    }
    let mut timer = InterruptTimer::new();
    let mut seen = vec![false; n_obs];
    for row in 0..n_obs {
        if row & 65535 == 0 {
            timer.poll(host)?;
        }
        let cell = levels
            .codes
            .iter()
            .enumerate()
            .fold(0, |cell, (i, (code, _))| cell * levels.size(i) + code[row] as usize);
        if std::mem::replace(&mut seen[cell], true) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Absorb two or more effects from the centred columns `out`: eliminate `a` and solve for the
/// levels of `rest`.
fn solve_levels(
    host: &mut dyn Interrupt,
    out: &mut [Vec<f64>],
    a: &Levels<'_>,
    rest: &Levels<'_>,
    sd: &[f64],
    options: &Options,
) -> Result<&'static str> {
    let (r, k) = (rest.counts.len(), out.len());
    let code_a = a.codes[0].0;
    let mut n_parts = Vec::with_capacity(rest.codes.len());
    let mut g_parts = Vec::new();
    for (i, &(code, first)) in rest.codes.iter().enumerate() {
        n_parts.push((0, first, count_pairs(host, a.weight, code_a, &a.counts, code, rest.size(i))?));
        let counts = &rest.counts[first..first + rest.size(i)];
        for (h, &(other, other_first)) in rest.codes.iter().enumerate().skip(i + 1) {
            let g = count_pairs(host, a.weight, code, counts, other, rest.size(h))?;
            g_parts.push((other_first, first, g.transpose()));
            g_parts.push((first, other_first, g));
        }
    }
    let g_mat = (!g_parts.is_empty()).then(|| CsrMatrix::from_blocks(r, r, g_parts));
    let n_mat = CsrMatrix::from_blocks(a.counts.len(), r, n_parts);

    let means = a.means(a.pass(host, out, None)?);
    let b = rest.pass(host, out, Some((a, &means)))?;
    let (method, gamma) = if r <= MAX_DENSE_LEVELS {
        let reduced = build_reduced_matrix(host, &n_mat, g_mat.as_ref(), &a.counts, &rest.counts)?;
        ("direct", solve_reduced(host, &reduced, &rest.counts, &b, r, k)?)
    } else {
        let stop: Vec<f64> = sd.iter().map(|s| 0.1 * options.tolerance * s).collect();
        let max_iter = options.max_iterations.unwrap_or((2 * r).max(200));
        let gamma = solve_pcg(host, &n_mat, g_mat.as_ref(), &a.counts, &rest.counts, &b, &stop, max_iter)?;
        ("pcg-memory", gamma)
    };
    let means = a.means(a.pass(host, out, Some((rest, &gamma)))?);

    // The group means that are left must be small relative to the spread of the input.
    let left = rest.means(rest.pass(host, out, Some((a, &means)))?);
    let mut worst = 0.0f64;
    for row in left.chunks_exact(k) {
        for (mean, sd) in row.iter().zip(sd) {
            let rel = mean.abs() / sd;
            if !rel.is_finite() || rel > worst {
                worst = rel;
            }
        }
    }
    if !worst.is_finite() || worst > options.tolerance {
        return Err(Error::NotConverged(format!(
            "{method} solve left relative group means {worst:.2e} > {:.1e}",
            options.tolerance
        )));
    }
    Ok(method)
}

enum EvalCol<'a> {
    Float(Cow<'a, [f64]>),
    Integer(Cow<'a, [i64]>),
    Bool(Cow<'a, [bool]>),
    Factor {
        codes: Cow<'a, [i32]>,
        levels: &'a [String],
    },
    Time(Cow<'a, [i64]>),
    ScalarNum(f64),
    ScalarStr(String),
    Dense {
        codes: Vec<u32>,
        n_levels: usize,
    },
}

enum NumView<'a> {
    Slice(&'a [f64]),
    Int(&'a [i64]),
    Bool(&'a [bool]),
    Scalar(f64),
}

impl EvalCol<'_> {
    fn as_f64_slice(&self) -> Result<NumView<'_>> {
        match self {
            Self::Float(s) => Ok(NumView::Slice(s)),
            Self::Integer(s) => Ok(NumView::Int(s)),
            Self::Bool(s) => Ok(NumView::Bool(s)),
            Self::ScalarNum(v) => Ok(NumView::Scalar(*v)),
            Self::Factor { .. }
            | Self::Time(_)
            | Self::ScalarStr(_)
            | Self::Dense { .. } => Err(Error::Unsupported("arithmetic needs numeric columns".into())),
        }
    }

    fn is_time(&self) -> bool {
        matches!(self, Self::Time(_))
    }

    fn is_text(&self) -> bool {
        matches!(self, Self::Factor { .. } | Self::ScalarStr(_))
    }
}

fn combine_masks(a: Option<Vec<bool>>, b: Option<Vec<bool>>, n: usize) -> Option<Vec<bool>> {
    match (a, b) {
        (None, None) => None,
        (Some(m), None) | (None, Some(m)) => Some(m),
        (Some(mut ma), Some(mb)) => {
            for i in 0..n {
                ma[i] |= mb[i];
            }
            Some(ma)
        }
    }
}

fn eval_expr<'a>(
    host: &mut dyn Interrupt,
    expr: &Expr,
    columns: &'a HashMap<String, ArrayColumn<'a>>,
    canon_factors: &HashMap<String, Vec<i32>>,
    n: usize,
) -> Result<(EvalCol<'a>, Option<Vec<bool>>)> {
    let mut timer = InterruptTimer::new();
    match expr {
        Expr::Col(name) => match columns.get(name) {
            Some(ArrayColumn::Float(s)) => {
                let mut mask = None;
                for (i, &v) in s.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if !v.is_finite() {
                        mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    }
                }
                Ok((EvalCol::Float(Cow::Borrowed(*s)), mask))
            }
            Some(ArrayColumn::Integer(s)) => Ok((EvalCol::Integer(Cow::Borrowed(*s)), None)),
            Some(ArrayColumn::Bool(s)) => Ok((EvalCol::Bool(Cow::Borrowed(*s)), None)),
            Some(ArrayColumn::Factor { codes, levels }) => {
                let mut mask = None;
                for (i, &c) in codes.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if c < 0 {
                        mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    }
                }
                let eff_codes = canon_factors
                    .get(name)
                    .map_or(Cow::Borrowed(codes.as_ref()), |c| Cow::Owned(c.clone()));
                Ok((
                    EvalCol::Factor {
                        codes: eff_codes,
                        levels: levels.as_slice(),
                    },
                    mask,
                ))
            }
            Some(ArrayColumn::Time(s)) => {
                let mut mask = None;
                for (i, &v) in s.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if v == i64::MIN {
                        mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    }
                }
                Ok((EvalCol::Time(Cow::Borrowed(*s)), mask))
            }
            None => Err(Error::Message(format!("no column '{name}' in input"))),
        },
        Expr::Num(v) => Ok((EvalCol::ScalarNum(*v), None)),
        Expr::Str(s) => Ok((EvalCol::ScalarStr(s.clone()), None)),
        Expr::Factor { .. } | Expr::Sunab { .. } => unreachable!("factors are expanded first"),
        Expr::Shift(..) => unreachable!("shifts are replaced first"),
        Expr::Sql(text, _) => Err(Error::Unsupported(format!(
            "this engine cannot evaluate SQL text: {text:?}"
        ))),
        Expr::Cell(args) => {
            let mut vals = Vec::with_capacity(args.len());
            let mut mask: Option<Vec<bool>> = None;
            for arg in args {
                let (v, m) = eval_expr(host, arg, columns, canon_factors, n)?;
                mask = combine_masks(mask, m, n);
                vals.push(v);
            }
            if n == 0 {
                return Ok((
                    EvalCol::Dense {
                        codes: Vec::new(),
                        n_levels: 0,
                    },
                    mask,
                ));
            }
            let keys: Vec<KeyData<'_>> = vals
                .into_iter()
                .map(|v| match v {
                    EvalCol::Float(s) => KeyData::Float(s),
                    EvalCol::Integer(s) => KeyData::Integer(s),
                    EvalCol::Bool(s) => KeyData::Bool(s),
                    EvalCol::Factor { codes, levels } => KeyData::Factor { codes, levels },
                    EvalCol::Time(s) => KeyData::Time(s),
                    EvalCol::ScalarNum(x) => KeyData::Float(Cow::Owned(vec![x; n])),
                    EvalCol::ScalarStr(_) => KeyData::Dense {
                        codes: vec![0; n],
                        n_levels: 1,
                    },
                    EvalCol::Dense { codes, n_levels } => KeyData::Dense { codes, n_levels },
                })
                .collect();
            let key_refs: Vec<&KeyData<'_>> = keys.iter().collect();
            let mut map = RowGroupMap::with_capacity(1024);
            let mut ids = Vec::with_capacity(n);
            for r in 0..n {
                if r & 8191 == 0 {
                    timer.poll(host)?;
                }
                if mask.as_ref().is_some_and(|m| m[r]) {
                    ids.push(0);
                    continue;
                }
                let h = hash_row_keys(&[], &key_refs, r);
                let id = map.get_or_insert(r, h, |a, b| eq_row_keys(&[], &key_refs, a, b));
                ids.push(id);
            }
            let n_levels = map.len();
            Ok((EvalCol::Dense { codes: ids, n_levels }, mask))
        }
        Expr::Unary { op, arg } => {
            let (val, mut mask) = eval_expr(host, arg, columns, canon_factors, n)?;
            let view = val.as_f64_slice()?;
            if *op == UnaryOp::Not {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    let v = match view {
                        NumView::Slice(s) => s[i],
                        NumView::Int(s) => s[i] as f64,
                        NumView::Bool(b) => f64::from(u8::from(b[i])),
                        NumView::Scalar(v) => v,
                    };
                    out.push(v == 0.0);
                }
                return Ok((EvalCol::Bool(Cow::Owned(out)), mask));
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if i & 32767 == 0 {
                    timer.poll(host)?;
                }
                if mask.as_ref().is_some_and(|m| m[i]) {
                    out.push(f64::NAN);
                    continue;
                }
                let a = match view {
                    NumView::Slice(s) => s[i],
                    NumView::Int(s) => s[i] as f64,
                    NumView::Bool(b) => f64::from(u8::from(b[i])),
                    NumView::Scalar(v) => v,
                };
                let (ok, res) = match op {
                    UnaryOp::Neg => (true, -a),
                    UnaryOp::Log => (a > 0.0, a.ln()),
                    UnaryOp::Log1p => (a > -1.0, a.ln_1p()),
                    UnaryOp::Exp => (true, a.exp()),
                    UnaryOp::Sqrt => (a >= 0.0, a.sqrt()),
                    UnaryOp::Not => unreachable!(),
                };
                if !ok || res.is_nan() {
                    mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    out.push(f64::NAN);
                } else {
                    out.push(res);
                }
            }
            Ok((EvalCol::Float(Cow::Owned(out)), mask))
        }
        Expr::Binary { op, left, right } => {
            let (lval, lmask) = eval_expr(host, left, columns, canon_factors, n)?;
            let (rval, rmask) = eval_expr(host, right, columns, canon_factors, n)?;

            if matches!(op, BinaryOp::And | BinaryOp::Or) {
                let lv = lval.as_f64_slice()?;
                let rv = rval.as_f64_slice()?;
                let settles = *op == BinaryOp::Or;
                let mut out = Vec::with_capacity(n);
                let mut out_mask: Option<Vec<bool>> = None;
                for i in 0..n {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    let lm = lmask.as_ref().is_some_and(|m| m[i]);
                    let rm = rmask.as_ref().is_some_and(|m| m[i]);
                    let lt = !lm
                        && match lv {
                            NumView::Slice(s) => s[i] != 0.0,
                            NumView::Int(s) => s[i] != 0,
                            NumView::Bool(b) => b[i],
                            NumView::Scalar(v) => v != 0.0,
                        };
                    let rt = !rm
                        && match rv {
                            NumView::Slice(s) => s[i] != 0.0,
                            NumView::Int(s) => s[i] != 0,
                            NumView::Bool(b) => b[i],
                            NumView::Scalar(v) => v != 0.0,
                        };
                    let l_settles = !lm && (lt == settles);
                    let r_settles = !rm && (rt == settles);
                    let settled = l_settles || r_settles;
                    out.push(if settles { settled } else { !settled });
                    if (lm || rm) && !settled {
                        out_mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    }
                }
                return Ok((EvalCol::Bool(Cow::Owned(out)), out_mask));
            }

            if matches!(
                op,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
            ) {
                let mask = combine_masks(lmask, rmask, n);
                if lval.is_time() || rval.is_time() {
                    let (EvalCol::Time(a), EvalCol::Time(b)) = (&lval, &rval) else {
                        return Err(Error::Unsupported(
                            "this engine cannot compare Time with non-Time".into(),
                        ));
                    };
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        if i & 65535 == 0 {
                            timer.poll(host)?;
                        }
                        if mask.as_ref().is_some_and(|m| m[i]) {
                            out.push(false);
                        } else {
                            out.push(cmp_ord(op, a[i].cmp(&b[i])));
                        }
                    }
                    return Ok((EvalCol::Bool(Cow::Owned(out)), mask));
                }

                if matches!(lval, EvalCol::Dense { .. }) || matches!(rval, EvalCol::Dense { .. }) {
                    return Err(Error::Message("cannot compare composite keys".into()));
                }

                if lval.is_text() || rval.is_text() {
                    if !lval.is_text() || !rval.is_text() {
                        return Err(Error::Unsupported(format!(
                            "cannot compare a number with text ({})",
                            op_symbol(op)
                        )));
                    }
                    let mut out = Vec::with_capacity(n);
                    match (&lval, &rval) {
                        (
                            EvalCol::Factor { codes, levels },
                            EvalCol::ScalarStr(target),
                        ) => {
                            let target_idx = levels.iter().position(|lv| lv == target);
                            for (i, &c) in codes.iter().enumerate() {
                                if i & 65535 == 0 {
                                    timer.poll(host)?;
                                }
                                if mask.as_ref().is_some_and(|m| m[i]) {
                                    out.push(false);
                                } else if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
                                    let eq = target_idx.is_some_and(|t| c as usize == t);
                                    out.push(if *op == BinaryOp::Eq { eq } else { !eq });
                                } else {
                                    out.push(cmp_ord(
                                        op,
                                        levels[c as usize].as_str().cmp(target.as_str()),
                                    ));
                                }
                            }
                        }
                        (
                            EvalCol::ScalarStr(target),
                            EvalCol::Factor { codes, levels },
                        ) => {
                            let target_idx = levels.iter().position(|lv| lv == target);
                            for (i, &c) in codes.iter().enumerate() {
                                if i & 65535 == 0 {
                                    timer.poll(host)?;
                                }
                                if mask.as_ref().is_some_and(|m| m[i]) {
                                    out.push(false);
                                } else if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
                                    let eq = target_idx.is_some_and(|t| c as usize == t);
                                    out.push(if *op == BinaryOp::Eq { eq } else { !eq });
                                } else {
                                    out.push(cmp_ord(
                                        op,
                                        target.as_str().cmp(levels[c as usize].as_str()),
                                    ));
                                }
                            }
                        }
                        (
                            EvalCol::Factor { codes: ca, levels: la },
                            EvalCol::Factor { codes: cb, levels: lb },
                        ) => {
                            for i in 0..n {
                                if i & 65535 == 0 {
                                    timer.poll(host)?;
                                }
                                if mask.as_ref().is_some_and(|m| m[i]) {
                                    out.push(false);
                                } else {
                                    out.push(cmp_ord(
                                        op,
                                        la[ca[i] as usize]
                                            .as_str()
                                            .cmp(lb[cb[i] as usize].as_str()),
                                    ));
                                }
                            }
                        }
                        (EvalCol::ScalarStr(a), EvalCol::ScalarStr(b)) => {
                            let res = cmp_ord(op, a.as_str().cmp(b.as_str()));
                            out.resize(n, res);
                        }
                        _ => unreachable!(),
                    }
                    return Ok((EvalCol::Bool(Cow::Owned(out)), mask));
                }

                // Numeric comparison (exact i64 when both are Integer).
                let mut out = Vec::with_capacity(n);
                if let (EvalCol::Integer(a), EvalCol::Integer(b)) = (&lval, &rval) {
                    for i in 0..n {
                        if i & 65535 == 0 {
                            timer.poll(host)?;
                        }
                        if mask.as_ref().is_some_and(|m| m[i]) {
                            out.push(false);
                        } else {
                            out.push(cmp_ord(op, a[i].cmp(&b[i])));
                        }
                    }
                    return Ok((EvalCol::Bool(Cow::Owned(out)), mask));
                }
                let lv = lval.as_f64_slice()?;
                let rv = rval.as_f64_slice()?;
                for i in 0..n {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    if mask.as_ref().is_some_and(|m| m[i]) {
                        out.push(false);
                        continue;
                    }
                    let a = match lv {
                        NumView::Slice(s) => s[i],
                        NumView::Int(s) => s[i] as f64,
                        NumView::Bool(b) => f64::from(u8::from(b[i])),
                        NumView::Scalar(v) => v,
                    };
                    let b = match rv {
                        NumView::Slice(s) => s[i],
                        NumView::Int(s) => s[i] as f64,
                        NumView::Bool(b) => f64::from(u8::from(b[i])),
                        NumView::Scalar(v) => v,
                    };
                    let res = match op {
                        BinaryOp::Eq => a == b,
                        BinaryOp::Ne => a != b,
                        BinaryOp::Lt => a < b,
                        BinaryOp::Le => a <= b,
                        BinaryOp::Gt => a > b,
                        BinaryOp::Ge => a >= b,
                        _ => unreachable!(),
                    };
                    out.push(res);
                }
                return Ok((EvalCol::Bool(Cow::Owned(out)), mask));
            }

            // Arithmetic binary ops.
            let lv = lval.as_f64_slice()?;
            let rv = rval.as_f64_slice()?;
            let mut mask = combine_masks(lmask, rmask, n);
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if i & 32767 == 0 {
                    timer.poll(host)?;
                }
                if mask.as_ref().is_some_and(|m| m[i]) {
                    out.push(f64::NAN);
                    continue;
                }
                let a = match lv {
                    NumView::Slice(s) => s[i],
                    NumView::Int(s) => s[i] as f64,
                    NumView::Bool(b) => f64::from(u8::from(b[i])),
                    NumView::Scalar(v) => v,
                };
                let b = match rv {
                    NumView::Slice(s) => s[i],
                    NumView::Int(s) => s[i] as f64,
                    NumView::Bool(b) => f64::from(u8::from(b[i])),
                    NumView::Scalar(v) => v,
                };
                if *op == BinaryOp::Div && b == 0.0 {
                    mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    out.push(f64::NAN);
                    continue;
                }
                let res = match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Sub => a - b,
                    BinaryOp::Mul => a * b,
                    BinaryOp::Div => a / b,
                    BinaryOp::Pow => a.powf(b),
                    _ => unreachable!(),
                };
                if res.is_nan() {
                    mask.get_or_insert_with(|| vec![false; n])[i] = true;
                    out.push(f64::NAN);
                } else {
                    out.push(res);
                }
            }
            Ok((EvalCol::Float(Cow::Owned(out)), mask))
        }
    }
}

fn cmp_ord(op: &BinaryOp, ord: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::*;
    match op {
        BinaryOp::Eq => ord == Equal,
        BinaryOp::Ne => ord != Equal,
        BinaryOp::Lt => ord == Less,
        BinaryOp::Le => ord != Greater,
        BinaryOp::Gt => ord == Greater,
        BinaryOp::Ge => ord != Less,
        _ => unreachable!(),
    }
}

fn op_symbol(op: &BinaryOp) -> &'static str {
    match op {
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
        _ => "?",
    }
}

// --- Grouping, hashing, and fast numeric helpers ---

#[inline]
fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn round_half_away(v: f64, scale: f64) -> f64 {
    let out = (v * scale).round() / scale;
    if out.is_finite() {
        if out == 0.0 { 0.0 } else { out }
    } else {
        v
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_combine(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95)
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for ch in chunks {
        h = hash_combine(h, u64::from_le_bytes(*ch));
    }
    for &b in rem {
        h = hash_combine(h, u64::from(b));
    }
    mix64(h)
}

struct U64IdMap {
    keys: Vec<u64>,
    ids: Vec<u32>,
    mask: usize,
    len: usize,
}

impl U64IdMap {
    fn with_capacity(min_entries: usize) -> Self {
        let cap = (min_entries * 2).next_power_of_two().max(16);
        Self {
            keys: vec![0; cap],
            ids: vec![u32::MAX; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get_or_insert(&mut self, key: u64) -> u32 {
        if self.len * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let mut slot = (mix64(key) as usize) & self.mask;
        loop {
            let id = self.ids[slot];
            if id == u32::MAX {
                let new_id = self.len as u32;
                self.keys[slot] = key;
                self.ids[slot] = new_id;
                self.len += 1;
                return new_id;
            }
            if self.keys[slot] == key {
                return id;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_ids = vec![u32::MAX; new_cap];
        for (&k, &id) in self.keys.iter().zip(&self.ids) {
            if id == u32::MAX {
                continue;
            }
            let mut slot = (mix64(k) as usize) & new_mask;
            while new_ids[slot] != u32::MAX {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = k;
            new_ids[slot] = id;
        }
        self.keys = new_keys;
        self.ids = new_ids;
        self.mask = new_mask;
    }
}

struct U64Set {
    keys: Vec<u64>,
    used: Vec<bool>,
    mask: usize,
    len: usize,
}

impl U64Set {
    fn with_capacity(min_entries: usize) -> Self {
        let cap = (min_entries * 2).next_power_of_two().max(16);
        Self {
            keys: vec![0; cap],
            used: vec![false; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn insert(&mut self, key: u64) {
        if self.len * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let mut slot = (mix64(key) as usize) & self.mask;
        loop {
            if !self.used[slot] {
                self.keys[slot] = key;
                self.used[slot] = true;
                self.len += 1;
                return;
            }
            if self.keys[slot] == key {
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_used = vec![false; new_cap];
        for (&k, &u) in self.keys.iter().zip(&self.used) {
            if !u {
                continue;
            }
            let mut slot = (mix64(k) as usize) & new_mask;
            while new_used[slot] {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = k;
            new_used[slot] = true;
        }
        self.keys = new_keys;
        self.used = new_used;
        self.mask = new_mask;
    }
}

struct RowGroupMap {
    slots: Vec<u32>,
    first_row: Vec<u32>,
    hashes: Vec<u64>,
    mask: usize,
}

impl RowGroupMap {
    fn with_capacity(min_entries: usize) -> Self {
        let cap = (min_entries * 2).next_power_of_two().max(16);
        Self {
            slots: vec![u32::MAX; cap],
            first_row: Vec::new(),
            hashes: Vec::new(),
            mask: cap - 1,
        }
    }

    fn len(&self) -> usize {
        self.first_row.len()
    }

    #[inline]
    fn get_or_insert(
        &mut self,
        row: usize,
        hash: u64,
        eq_row: impl Fn(usize, usize) -> bool,
    ) -> u32 {
        if self.first_row.len() * 10 >= (self.mask + 1) * 7 {
            self.grow();
        }
        let mut slot = (hash as usize) & self.mask;
        loop {
            let id = self.slots[slot];
            if id == u32::MAX {
                let new_id = self.first_row.len() as u32;
                self.first_row.push(row as u32);
                self.hashes.push(hash);
                self.slots[slot] = new_id;
                return new_id;
            }
            if self.hashes[id as usize] == hash && eq_row(row, self.first_row[id as usize] as usize)
            {
                return id;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (id, &h) in self.hashes.iter().enumerate() {
            let mut slot = (h as usize) & new_mask;
            while new_slots[slot] != u32::MAX {
                slot = (slot + 1) & new_mask;
            }
            new_slots[slot] = id as u32;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

#[inline]
fn hash_row_keys(f64_keys: &[&[f64]], raw_keys: &[&KeyData<'_>], r: usize) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64;
    for s in f64_keys {
        h = hash_combine(h, canon_f64_bits(s[r]));
    }
    for k in raw_keys {
        let v = match k {
            KeyData::Float(s) => canon_f64_bits(s[r]),
            KeyData::Integer(s) | KeyData::Time(s) => s[r] as u64,
            KeyData::Bool(s) => u64::from(s[r]),
            KeyData::Factor { codes, .. } => codes[r] as u64,
            KeyData::Dense { codes, .. } => u64::from(codes[r]),
        };
        h = hash_combine(h, v);
    }
    mix64(h)
}

#[inline]
fn eq_row_keys(f64_keys: &[&[f64]], raw_keys: &[&KeyData<'_>], a: usize, b: usize) -> bool {
    for s in f64_keys {
        if canon_f64_bits(s[a]) != canon_f64_bits(s[b]) {
            return false;
        }
    }
    for k in raw_keys {
        let same = match k {
            KeyData::Float(s) => canon_f64_bits(s[a]) == canon_f64_bits(s[b]),
            KeyData::Integer(s) | KeyData::Time(s) => s[a] == s[b],
            KeyData::Bool(s) => s[a] == s[b],
            KeyData::Factor { codes, .. } => codes[a] == codes[b],
            KeyData::Dense { codes, .. } => codes[a] == codes[b],
        };
        if !same {
            return false;
        }
    }
    true
}

fn check_duplicate_levels(levels: &[String]) -> Option<Vec<usize>> {
    let n = levels.len();
    if n <= 1 {
        return None;
    }
    let cap = (n * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut slots = vec![u32::MAX; cap];
    let mut hashes = Vec::with_capacity(n);
    let mut first_occ = Vec::with_capacity(n);
    let mut has_dup = false;

    for (i, lv) in levels.iter().enumerate() {
        let h = hash_bytes(lv.as_bytes());
        let mut slot = (h as usize) & mask;
        loop {
            let existing = slots[slot];
            if existing == u32::MAX {
                slots[slot] = i as u32;
                hashes.push(h);
                first_occ.push(i);
                break;
            }
            let ex = existing as usize;
            if hashes[ex] == h && levels[ex] == *lv {
                first_occ.push(ex);
                has_dup = true;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    has_dup.then_some(first_occ)
}

fn factorize_key(host: &mut dyn Interrupt, key: &KeyData<'_>) -> Result<(Vec<u32>, usize)> {
    let n = key.len();
    if n == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut timer = InterruptTimer::new();
    match key {
        KeyData::Bool(s) => {
            let mut table = [u32::MAX; 2];
            let mut next_id = 0u32;
            let mut ids = Vec::with_capacity(n);
            for (i, &b) in s.iter().enumerate() {
                if i & 65535 == 0 {
                    timer.poll(host)?;
                }
                let idx = usize::from(b);
                let slot = &mut table[idx];
                if *slot == u32::MAX {
                    *slot = next_id;
                    next_id += 1;
                }
                ids.push(*slot);
            }
            Ok((ids, next_id as usize))
        }
        KeyData::Factor { codes, levels } => {
            let limit = (4 * n).clamp(4096, MAX_TABLE_RANGE);
            if levels.len() <= limit {
                let mut table = vec![u32::MAX; levels.len()];
                let mut next_id = 0u32;
                let mut ids = Vec::with_capacity(n);
                for (i, &c) in codes.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    let slot = &mut table[c as usize];
                    if *slot == u32::MAX {
                        *slot = next_id;
                        next_id += 1;
                    }
                    ids.push(*slot);
                }
                Ok((ids, next_id as usize))
            } else {
                let mut map = U64IdMap::with_capacity(n.min(4096));
                let mut ids = Vec::with_capacity(n);
                for (i, &c) in codes.iter().enumerate() {
                    if i & 32767 == 0 {
                        timer.poll(host)?;
                    }
                    ids.push(map.get_or_insert(c as u64));
                }
                Ok((ids, map.len()))
            }
        }
        KeyData::Dense { codes, n_levels } => Ok((codes.clone(), *n_levels)),
        KeyData::Integer(s) | KeyData::Time(s) => {
            let mut min_v = i64::MAX;
            let mut max_v = i64::MIN;
            for (i, &v) in s.iter().enumerate() {
                if i & 65535 == 0 {
                    timer.poll(host)?;
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let range = (max_v as i128) - (min_v as i128) + 1;
            let limit = (4 * n).clamp(4096, MAX_TABLE_RANGE) as i128;
            if range <= limit {
                let mut table = vec![u32::MAX; range as usize];
                let mut next_id = 0u32;
                let mut ids = Vec::with_capacity(n);
                for (i, &v) in s.iter().enumerate() {
                    if i & 65535 == 0 {
                        timer.poll(host)?;
                    }
                    let idx = ((v as i128) - (min_v as i128)) as usize;
                    let slot = &mut table[idx];
                    if *slot == u32::MAX {
                        *slot = next_id;
                        next_id += 1;
                    }
                    ids.push(*slot);
                }
                Ok((ids, next_id as usize))
            } else {
                let mut map = U64IdMap::with_capacity(n.min(4096));
                let mut ids = Vec::with_capacity(n);
                for (i, &v) in s.iter().enumerate() {
                    if i & 32767 == 0 {
                        timer.poll(host)?;
                    }
                    ids.push(map.get_or_insert(v as u64));
                }
                Ok((ids, map.len()))
            }
        }
        KeyData::Float(s) => {
            let mut map = U64IdMap::with_capacity(n.min(4096));
            let mut ids = Vec::with_capacity(n);
            for (i, &v) in s.iter().enumerate() {
                if i & 32767 == 0 {
                    timer.poll(host)?;
                }
                ids.push(map.get_or_insert(canon_f64_bits(v)));
            }
            Ok((ids, map.len()))
        }
    }
}

fn count_code_pairs(
    host: &mut dyn Interrupt,
    ca: &[u32],
    na: usize,
    cb: &[u32],
    nb: usize,
) -> Result<usize> {
    let n = ca.len();
    let mut timer = InterruptTimer::new();
    let prod = (na as u128).saturating_mul(nb as u128);
    let limit = (4 * n).clamp(4096, MAX_TABLE_RANGE) as u128;
    if prod <= limit {
        let mut seen = vec![false; prod as usize];
        let mut cnt = 0usize;
        for (i, (&a, &b)) in ca.iter().zip(cb).enumerate() {
            if i & 65535 == 0 {
                timer.poll(host)?;
            }
            let idx = a as usize * nb + b as usize;
            if !seen[idx] {
                seen[idx] = true;
                cnt += 1;
            }
        }
        Ok(cnt)
    } else {
        let mut set = U64Set::with_capacity(n.min(4096));
        for (i, (&a, &b)) in ca.iter().zip(cb).enumerate() {
            if i & 32767 == 0 {
                timer.poll(host)?;
            }
            set.insert(((a as u64) << 32) | (b as u64));
        }
        Ok(set.len())
    }
}

fn factorize_pair(
    host: &mut dyn Interrupt,
    ca: &[u32],
    na: usize,
    cb: &[u32],
    nb: usize,
) -> Result<(Vec<u32>, usize)> {
    let n = ca.len();
    let mut timer = InterruptTimer::new();
    let prod = (na as u128).saturating_mul(nb as u128);
    let limit = (4 * n).clamp(4096, MAX_TABLE_RANGE) as u128;
    if prod <= limit {
        let mut table = vec![u32::MAX; prod as usize];
        let mut next_id = 0u32;
        let mut ids = Vec::with_capacity(n);
        for (i, (&a, &b)) in ca.iter().zip(cb).enumerate() {
            if i & 65535 == 0 {
                timer.poll(host)?;
            }
            let idx = a as usize * nb + b as usize;
            let slot = &mut table[idx];
            if *slot == u32::MAX {
                *slot = next_id;
                next_id += 1;
            }
            ids.push(*slot);
        }
        Ok((ids, next_id as usize))
    } else {
        let mut map = U64IdMap::with_capacity(n.min(4096));
        let mut ids = Vec::with_capacity(n);
        for (i, (&a, &b)) in ca.iter().zip(cb).enumerate() {
            if i & 32767 == 0 {
                timer.poll(host)?;
            }
            ids.push(map.get_or_insert(((a as u64) << 32) | (b as u64)));
        }
        Ok((ids, map.len()))
    }
}

fn group_many_u32(host: &mut dyn Interrupt, cols: &[&[u32]]) -> Result<(Vec<u32>, usize)> {
    let n = cols.first().map_or(0, |s| s.len());
    let mut timer = InterruptTimer::new();
    let mut map = RowGroupMap::with_capacity(n.min(4096));
    let mut ids = Vec::with_capacity(n);
    for r in 0..n {
        if r & 16383 == 0 {
            timer.poll(host)?;
        }
        let mut h = 0x517c_c1b7_2722_0a95u64;
        for col in cols {
            h = hash_combine(h, u64::from(col[r]));
        }
        h = mix64(h);
        let id = map.get_or_insert(r, h, |a, b| cols.iter().all(|c| c[a] == c[b]));
        ids.push(id);
    }
    Ok((ids, map.len()))
}

fn compact_u32(codes: &[u32], max_levels: usize) -> (Vec<u32>, usize) {
    if codes.is_empty() {
        return (Vec::new(), 0);
    }
    let limit = (4 * codes.len()).clamp(4096, MAX_TABLE_RANGE);
    if max_levels <= limit {
        let mut table = vec![u32::MAX; max_levels];
        let mut next_id = 0u32;
        let mut out = Vec::with_capacity(codes.len());
        for &c in codes {
            let slot = &mut table[c as usize];
            if *slot == u32::MAX {
                *slot = next_id;
                next_id += 1;
            }
            out.push(*slot);
        }
        (out, next_id as usize)
    } else {
        let mut map = U64IdMap::with_capacity(codes.len().min(4096));
        let mut out = Vec::with_capacity(codes.len());
        for &c in codes {
            out.push(map.get_or_insert(u64::from(c)));
        }
        (out, map.len())
    }
}

fn filter_slice<T: Copy>(src: &[T], keep: &[bool], n_keep: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n_keep);
    for (&v, &k) in src.iter().zip(keep) {
        if k {
            out.push(v);
        }
    }
    out
}

/// Rows per pair of levels, or the sums of their weights. `n_a` are those per level of `code_a`.
fn count_pairs(
    host: &mut dyn Interrupt,
    weight: Option<&[f64]>,
    code_a: &[u32],
    n_a: &[f64],
    code_b: &[u32],
    r: usize,
) -> Result<CsrMatrix> {
    let Some(weight) = weight else {
        return build_csr_from_pair(host, code_a, n_a, code_b, r);
    };
    let (ids, n_pairs) = factorize_pair(host, code_a, n_a.len(), code_b, r)?;
    let (mut rows, mut cols, mut sums) = (vec![0.0; n_pairs], vec![0.0; n_pairs], vec![0.0; n_pairs]);
    for (((&id, &a), &b), w) in ids.iter().zip(code_a).zip(code_b).zip(weight) {
        let id = id as usize;
        rows[id] = f64::from(a);
        cols[id] = f64::from(b);
        sums[id] += w;
    }
    Ok(CsrMatrix::from_cells(n_a.len(), r, &rows, &cols, &sums))
}

fn build_csr_from_pair(
    host: &mut dyn Interrupt,
    code_a: &[u32],
    n_a: &[f64],
    code_b: &[u32],
    r: usize,
) -> Result<CsrMatrix> {
    let (l_a, n_obs) = (n_a.len(), code_a.len());
    let mut timer = InterruptTimer::new();

    let mut row_ptr = Vec::with_capacity(l_a + 1);
    row_ptr.push(0usize);
    for &c in n_a {
        row_ptr.push(row_ptr[row_ptr.len() - 1] + c as usize);
    }

    let mut b_per_a = vec![0u32; n_obs];
    let mut next = row_ptr[..l_a].to_vec();
    for (i, (&ca, &cb)) in code_a.iter().zip(code_b).enumerate() {
        if i & 65535 == 0 {
            timer.poll(host)?;
        }
        let pos = &mut next[ca as usize];
        b_per_a[*pos] = cb;
        *pos += 1;
    }

    let mut csr_ptr = Vec::with_capacity(l_a + 1);
    csr_ptr.push(0usize);
    let mut col_idx = Vec::with_capacity(n_obs.min(l_a.saturating_mul(8)));
    let mut values = Vec::with_capacity(col_idx.capacity());
    let mut scratch = Vec::new();

    for a in 0..l_a {
        if a & 4095 == 0 {
            timer.poll(host)?;
        }
        let slice = &mut b_per_a[row_ptr[a]..row_ptr[a + 1]];
        if slice.is_empty() {
            csr_ptr.push(col_idx.len());
            continue;
        }
        if slice.len() == 1 {
            col_idx.push(slice[0]);
            values.push(1.0);
        } else if slice.len() > 2 * r && r <= 65_536 {
            if scratch.is_empty() {
                scratch.resize(r, 0u32);
            }
            for &cb in slice.iter() {
                scratch[cb as usize] += 1;
            }
            for (b, cnt) in scratch.iter_mut().enumerate() {
                if *cnt > 0 {
                    col_idx.push(b as u32);
                    values.push(f64::from(*cnt));
                    *cnt = 0;
                }
            }
        } else {
            slice.sort_unstable();
            let mut cur = slice[0];
            let mut cnt = 1u32;
            for &cb in &slice[1..] {
                if cb == cur {
                    cnt += 1;
                } else {
                    col_idx.push(cur);
                    values.push(f64::from(cnt));
                    cur = cb;
                    cnt = 1;
                }
            }
            col_idx.push(cur);
            values.push(f64::from(cnt));
        }
        csr_ptr.push(col_idx.len());
    }

    Ok(CsrMatrix {
        nrows: l_a,
        ncols: r,
        row_ptr: csr_ptr,
        col_idx,
        values,
    })
}

fn visit_sample_rows(
    n: usize,
    seed: i64,
    mut f: impl FnMut(usize, usize) -> Result<()>,
) -> Result<usize> {
    if n <= SAMPLE_EXACT_LIMIT {
        for start in (0..n).step_by(BLOCK_ROWS) {
            let end = (start + BLOCK_ROWS).min(n);
            f(start, end)?;
        }
        return Ok(n);
    }

    let n_blocks = n / SAMPLE_BLOCK_LEN;
    let take = SAMPLE_BLOCKS.min(n_blocks);
    let mut state = (seed as u64) ^ 0x9e37_79b9_7f4a_7c15;
    let mut chosen = Vec::with_capacity(take);
    while chosen.len() < take {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let blk = (mix64(state) as usize) % n_blocks;
        if !chosen.contains(&blk) {
            chosen.push(blk);
        }
    }
    chosen.sort_unstable();
    let mut total = 0usize;
    for blk in chosen {
        let start = blk * SAMPLE_BLOCK_LEN;
        let end = start + SAMPLE_BLOCK_LEN;
        f(start, end)?;
        total += end - start;
    }
    Ok(total)
}

#[inline]
fn sum_unrolled8(a: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, rem) = a.as_chunks::<8>();
    for ch in chunks {
        for l in 0..8 {
            acc[l] += ch[l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for &v in rem {
        s += v;
    }
    s
}

#[inline]
fn dot_unrolled8(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyInterrupt;
    impl Interrupt for DummyInterrupt {
        fn check_interrupt(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn neg_zero_and_large_int_keys() {
        let mut h = DummyInterrupt;
        let f_vals = [-0.0, 0.0, 1.5, -0.0];
        let (ids, nl) = factorize_key(&mut h, &KeyData::Float(Cow::Borrowed(&f_vals))).unwrap();
        assert_eq!(nl, 2);
        assert_eq!(ids, vec![0, 0, 1, 0]);

        let i_vals = [9_007_199_254_740_992_i64, 9_007_199_254_740_993_i64, 9_007_199_254_740_992_i64];
        let (i_ids, i_nl) = factorize_key(&mut h, &KeyData::Integer(Cow::Borrowed(&i_vals))).unwrap();
        assert_eq!(i_nl, 2);
        assert_eq!(i_ids, vec![0, 1, 0]);
    }
}
