use std::time::{Duration, Instant};

use crate::host::{Error, Interrupt, Result};

const FALLBACK_RIDGE: f64 = 1e-7;
const INTERRUPT_INTERVAL: Duration = Duration::from_millis(150);

/// Sparse CSR matrix (rows x cols) with f64 values.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Entry `i` is `values[i]` at (`rows[i]`, `cols[i]`), in any order, each pair once.
    /// Columns are sorted within a row: products then read memory in order.
    pub fn from_cells(nrows: usize, ncols: usize, rows: &[f64], cols: &[f64], values: &[f64]) -> Self {
        Self::by_column(nrows, ncols, rows, cols, values).transpose()
    }

    /// The transposed matrix, with entries in the order given.
    fn by_column(nrows: usize, ncols: usize, rows: &[f64], cols: &[f64], values: &[f64]) -> Self {
        let mut row_ptr = vec![0usize; ncols + 1];
        for &c in cols {
            row_ptr[c as usize + 1] += 1;
        }
        for i in 0..ncols {
            row_ptr[i + 1] += row_ptr[i];
        }
        let mut col_idx = vec![0u32; values.len()];
        let mut out = vec![0.0f64; values.len()];
        let mut next = row_ptr[..ncols].to_vec();
        for ((&r, &c), &v) in rows.iter().zip(cols).zip(values) {
            let pos = &mut next[c as usize];
            col_idx[*pos] = r as u32;
            out[*pos] = v;
            *pos += 1;
        }
        Self {
            nrows: ncols,
            ncols: nrows,
            row_ptr,
            col_idx,
            values: out,
        }
    }

    /// One matrix from blocks at (first row, first column) that do not overlap.
    pub fn from_blocks(nrows: usize, ncols: usize, mut blocks: Vec<(usize, usize, Self)>) -> Self {
        if blocks.len() == 1 && (blocks[0].2.nrows, blocks[0].2.ncols) == (nrows, ncols) {
            return blocks.remove(0).2;
        }
        blocks.sort_by_key(|&(_, col, _)| col);
        let nnz = blocks.iter().map(|b| b.2.nnz()).sum();
        let mut row_ptr = vec![0usize; 1];
        let (mut col_idx, mut values) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        for row in 0..nrows {
            for (first_row, first_col, m) in &blocks {
                if (*first_row..first_row + m.nrows).contains(&row) {
                    let cells = m.row_ptr[row - first_row]..m.row_ptr[row - first_row + 1];
                    col_idx.extend(m.col_idx[cells.clone()].iter().map(|c| c + *first_col as u32));
                    values.extend_from_slice(&m.values[cells]);
                }
            }
            row_ptr.push(values.len());
        }
        Self { nrows, ncols, row_ptr, col_idx, values }
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.ncols];
        for &c in &self.col_idx {
            counts[c as usize] += 1;
        }
        let mut row_ptr = Vec::with_capacity(self.ncols + 1);
        row_ptr.push(0);
        for c in &counts {
            row_ptr.push(row_ptr[row_ptr.len() - 1] + c);
        }
        let nnz = self.values.len();
        let mut col_idx = vec![0u32; nnz];
        let mut values = vec![0.0f64; nnz];
        let mut next = row_ptr[..self.ncols].to_vec();
        for r in 0..self.nrows {
            for pos in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[pos] as usize;
                let dst = next[c];
                col_idx[dst] = r as u32;
                values[dst] = self.values[pos];
                next[c] += 1;
            }
        }
        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            row_ptr,
            col_idx,
            values,
        }
    }
}

pub struct InterruptTimer {
    last: Instant,
}

impl InterruptTimer {
    pub fn new() -> Self {
        Self {
            last: Instant::now(),
        }
    }

    #[inline]
    pub fn poll(&mut self, conn: &mut dyn Interrupt) -> Result<()> {
        if self.last.elapsed() >= INTERRUPT_INTERVAL {
            conn.check_interrupt()?;
            self.last = Instant::now();
        }
        Ok(())
    }
}

/// Indices of columns of `xtx` (n x n row-major) that are collinear with earlier columns
/// or have zero/absorbed variance. Matches `omnireg.core.linalg.collinear_columns`.
pub fn collinear_columns(
    xtx: &[f64],
    n: usize,
    tol: f64,
    pre_demean_ss: Option<&[Option<f64>]>,
) -> Result<Vec<usize>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(pre) = pre_demean_ss {
        if pre.len() != n {
            return Err(Error::Message(format!(
                "pre_demean_ss length ({}) must match XtX columns ({n})",
                pre.len()
            )));
        }
    }

    let mut d = Vec::with_capacity(n);
    let mut s = Vec::with_capacity(n);
    for j in 0..n {
        let dj = xtx[j * n + j];
        d.push(dj);
        if dj.is_finite() && dj > 0.0 {
            s.push(dj.sqrt());
        } else {
            s.push(0.0);
        }
    }

    // Incremental lower-triangular Cholesky factor L of the kept correlation matrix C_kept.
    let mut kept: Vec<usize> = Vec::new();
    let mut flagged: Vec<usize> = Vec::new();
    let mut chol_l: Vec<f64> = Vec::new(); // row-major m x m, stored row by row

    for j in 0..n {
        let dj = d[j];
        if !dj.is_finite() || dj <= 0.0 {
            flagged.push(j);
            continue;
        }
        if let Some(pre) = pre_demean_ss {
            if let Some(pre_ss) = pre[j] {
                if !pre_ss.is_finite() || pre_ss <= 0.0 || dj <= tol * pre_ss {
                    flagged.push(j);
                    continue;
                }
            }
        }
        let m = kept.len();
        if m > 0 {
            // Compute correlation vector c_k = xtx[kept[k], j] / (s[kept[k]] * s[j])
            // and solve L w = c by forward substitution.
            let mut w = Vec::with_capacity(m);
            let mut valid = true;
            let mut r2 = 0.0f64;
            for (row_idx, &ki) in kept.iter().enumerate() {
                let c_val = (xtx[ki * n + j] / s[ki]) / s[j];
                if !c_val.is_finite() {
                    valid = false;
                    break;
                }
                let row_start = row_idx * (row_idx + 1) / 2;
                let mut sum = c_val;
                for col_idx in 0..row_idx {
                    sum -= chol_l[row_start + col_idx] * w[col_idx];
                }
                let diag_l = chol_l[row_start + row_idx];
                let wi = sum / diag_l;
                if !wi.is_finite() {
                    valid = false;
                    break;
                }
                r2 += wi * wi;
                w.push(wi);
            }
            let new_diag = 1.0 - r2;
            if !valid || !new_diag.is_finite() || new_diag <= tol {
                flagged.push(j);
                continue;
            }
            chol_l.extend_from_slice(&w);
            chol_l.push(new_diag.sqrt());
        } else {
            chol_l.push(1.0);
        }
        kept.push(j);
    }

    Ok(flagged)
}

/// Dense Gaussian elimination with partial pivoting solving A * X = B,
/// where A is n x n (row-major) and B is n x k (row-major).
fn lu_solve_multi(a_in: &[f64], b_in: &[f64], n: usize, k: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut rhs = b_in.to_vec();

    for col in 0..n {
        let mut pvt = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_val {
                max_val = v;
                pvt = row;
            }
        }
        if !max_val.is_finite() || max_val == 0.0 {
            return None;
        }
        if pvt != col {
            for j in col..n {
                a.swap(col * n + j, pvt * n + j);
            }
            for j in 0..k {
                rhs.swap(col * k + j, pvt * k + j);
            }
        }
        let piv_val = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv_val;
            if factor == 0.0 {
                continue;
            }
            let (top, bot) = a.split_at_mut(row * n);
            let piv_row = &top[col * n..(col + 1) * n];
            let cur_row = &mut bot[..n];
            for j in (col + 1)..n {
                cur_row[j] -= factor * piv_row[j];
            }
            cur_row[col] = 0.0;

            let (rtop, rbot) = rhs.split_at_mut(row * k);
            let rpiv = &rtop[col * k..(col + 1) * k];
            let rcur = &mut rbot[..k];
            for j in 0..k {
                rcur[j] -= factor * rpiv[j];
            }
        }
    }

    for row in (0..n).rev() {
        let diag = a[row * n + row];
        if !diag.is_finite() || diag == 0.0 {
            return None;
        }
        for col in (row + 1)..n {
            let factor = a[row * n + col];
            if factor == 0.0 {
                continue;
            }
            let (rtop, rbot) = rhs.split_at_mut(col * k);
            let lower_row = &rbot[..k];
            let cur_row = &mut rtop[row * k..(row + 1) * k];
            for j in 0..k {
                cur_row[j] -= factor * lower_row[j];
            }
        }
        let cur_row = &mut rhs[row * k..(row + 1) * k];
        for val in cur_row.iter_mut() {
            *val /= diag;
            if !val.is_finite() {
                return None;
            }
        }
    }
    Some(rhs)
}

pub fn safe_solve(a: &[f64], b: &[f64], n: usize, warnings: &mut Vec<String>) -> Result<Vec<f64>> {
    if let Some(x) = lu_solve_multi(a, b, n, 1) {
        return Ok(x);
    }
    warnings.push(format!(
        "Singular matrix in solve; falling back to ridge regularization ({FALLBACK_RIDGE:.2e})."
    ));
    let mut reg = a.to_vec();
    for i in 0..n {
        reg[i * n + i] += FALLBACK_RIDGE;
    }
    lu_solve_multi(&reg, b, n, 1)
        .ok_or_else(|| Error::Message("Linear solve failed even with ridge regularization".into()))
}

pub fn safe_inv(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut eye = vec![0.0f64; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    if let Some(inv) = lu_solve_multi(a, &eye, n, n) {
        return Ok(inv);
    }
    let mut reg = a.to_vec();
    for i in 0..n {
        reg[i * n + i] += FALLBACK_RIDGE;
    }
    lu_solve_multi(&reg, &eye, n, n)
        .ok_or_else(|| Error::Message("Matrix inversion failed even with ridge regularization".into()))
}

pub fn matmul(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * k];
    for i in 0..m {
        let a_row = &a[i * n..(i + 1) * n];
        let o_row = &mut out[i * k..(i + 1) * k];
        for p in 0..n {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * k..(p + 1) * k];
            for j in 0..k {
                o_row[j] += av * b_row[j];
            }
        }
    }
    out
}

/// Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic Jacobi rotations.
/// Meant for variance matrices, which have one row per coefficient.
pub fn eigh(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let (app, aqq) = (a[p * n + p], a[q * n + q]);
                if apq == 0.0 || apq.abs() <= f64::EPSILON * 1e-2 * (app.abs() * aqq.abs()).sqrt() {
                    continue;
                }
                rotated = true;
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for i in 0..n {
                    let (x, y) = (a[i * n + p], a[i * n + q]);
                    a[i * n + p] = c * x - s * y;
                    a[i * n + q] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (a[p * n + i], a[q * n + i]);
                    a[p * n + i] = c * x - s * y;
                    a[q * n + i] = s * x + c * y;
                }
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for i in 0..n {
                    let (x, y) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * x - s * y;
                    v[i * n + q] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

pub fn symmetrize(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

const BLOCK: usize = 64;

/// `row -= sum over the rows u of the block of u[pivot] * u[from..]`, four rows at a time.
fn subtract_rows(row: &mut [f64], block: &[f64], r: usize, from: usize, pivot: usize) {
    let mut fours = block.chunks_exact(4 * r);
    for four in &mut fours {
        let (u0, rest) = four.split_at(r);
        let (u1, rest) = rest.split_at(r);
        let (u2, u3) = rest.split_at(r);
        subtract_four(row, [&u0[from..], &u1[from..], &u2[from..], &u3[from..]],
            [u0[pivot], u1[pivot], u2[pivot], u3[pivot]]);
    }
    for u in fours.remainder().chunks_exact(r) {
        let f = u[pivot];
        for (x, &v) in row.iter_mut().zip(&u[from..]) {
            *x -= f * v;
        }
    }
}

/// `row -= sum of f[i] * u[i]`. One pass for four rows saves most reads and writes of `row`.
fn subtract_four(row: &mut [f64], u: [&[f64]; 4], f: [f64; 4]) {
    let n = row.len();
    let [u0, u1, u2, u3] = u.map(|x| &x[..n]);
    for (j, x) in row.iter_mut().enumerate() {
        *x -= f[0] * u0[j] + f[1] * u1[j] + f[2] * u2[j] + f[3] * u3[j];
    }
}

/// Exact solve of `A * gamma = B` by complete pivoted Cholesky on scaled A,
/// matching `two_way_solve.solve_reduced` (`dpstrf` with `tol = 1e-10`).
/// `A` is `r x r` row-major symmetric PSD, `n_l` has length `r`, `b` is `r x k` row-major.
pub fn solve_reduced(
    conn: &mut dyn Interrupt,
    a_mat: &[f64],
    n_l: &[f64],
    b_mat: &[f64],
    r: usize,
    k: usize,
) -> Result<Vec<f64>> {
    if r == 0 || k == 0 {
        return Ok(vec![0.0; r * k]);
    }
    let mut timer = InterruptTimer::new();

    let s: Vec<f64> = n_l
        .iter()
        .map(|&v| if v > 0.0 { 1.0 / v.sqrt() } else { 0.0 })
        .collect();

    // Build scaled symmetric matrix `w[i, j] = a[i, j] * s[i] * s[j]`.
    let mut w = vec![0.0f64; r * r];
    for i in 0..r {
        if i & 63 == 0 {
            timer.poll(conn)?;
        }
        let si = s[i];
        let a_row = &a_mat[i * r..(i + 1) * r];
        let w_row = &mut w[i * r..(i + 1) * r];
        for j in i..r {
            let val = a_row[j] * si * s[j];
            w_row[j] = val;
        }
    }
    for i in 0..r {
        for j in 0..i {
            w[i * r + j] = w[j * r + i];
        }
    }

    let mut piv: Vec<usize> = (0..r).collect();
    let mut diag: Vec<f64> = (0..r).map(|i| w[i * r + i]).collect();
    let tol = 1e-10_f64;
    let mut rank = 0usize;

    // Upper-triangular Cholesky with complete pivoting, in blocks as in LAPACK's `dpstrf`: a row
    // is brought up to date when it becomes the pivot, the rest of the matrix after each block.
    'blocks: for start in (0..r).step_by(BLOCK) {
        timer.poll(conn)?;
        let end = (start + BLOCK).min(r);
        for step in start..end {
            let mut pvt = step;
            for idx in step + 1..r {
                if diag[idx] > diag[pvt] {
                    pvt = idx;
                }
            }
            if !diag[pvt].is_finite() || diag[pvt] <= tol {
                break 'blocks;
            }
            if pvt != step {
                // Swap in the upper triangle only, so that stale entries below it are never read.
                for row in 0..step {
                    w.swap(row * r + step, row * r + pvt);
                }
                w.swap(step * r + step, pvt * r + pvt);
                for k_idx in (step + 1)..pvt {
                    w.swap(step * r + k_idx, k_idx * r + pvt);
                }
                for j in (pvt + 1)..r {
                    w.swap(step * r + j, pvt * r + j);
                }
                piv.swap(step, pvt);
                diag.swap(step, pvt);
            }
            let (head, tail) = w.split_at_mut(step * r);
            let row = &mut tail[step + 1..r];
            subtract_rows(row, &head[start * r..], r, step + 1, step);
            let u_kk = diag[step].sqrt();
            for (x, d) in row.iter_mut().zip(&mut diag[step + 1..]) {
                *x /= u_kk;
                *d -= *x * *x;
            }
            tail[step] = u_kk;
            rank += 1;
        }
        let (head, tail) = w.split_at_mut(end * r);
        for (i, row) in tail.chunks_mut(r).enumerate() {
            subtract_rows(&mut row[end + i..], &head[start * r..], r, end + i, end + i);
        }
    }

    let mut gamma = vec![0.0f64; r * k];
    if rank == 0 {
        return Ok(gamma);
    }

    // Solve U^T * U * y = s[keep] * B[keep]
    let mut y = vec![0.0f64; rank * k];
    for i in 0..rank {
        let orig = piv[i];
        let si = s[orig];
        for col in 0..k {
            y[i * k + col] = si * b_mat[orig * k + col];
        }
    }

    // Forward substitution: U^T * z = y
    for i in 0..rank {
        let u_row = &w[i * r..i * r + rank];
        let inv_diag = 1.0 / u_row[i];
        for col in 0..k {
            y[i * k + col] *= inv_diag;
        }
        let (top, bot) = y.split_at_mut((i + 1) * k);
        let y_i = &top[i * k..(i + 1) * k];
        for j in (i + 1)..rank {
            let u_ij = u_row[j];
            if u_ij == 0.0 {
                continue;
            }
            let y_j = &mut bot[(j - i - 1) * k..(j - i) * k];
            for col in 0..k {
                y_j[col] -= u_ij * y_i[col];
            }
        }
    }

    // Back substitution: U * x = z
    for i in (0..rank).rev() {
        let u_row = &w[i * r..i * r + rank];
        let (top, bot) = y.split_at_mut((i + 1) * k);
        let y_i = &mut top[i * k..(i + 1) * k];
        for j in (i + 1)..rank {
            let u_ij = u_row[j];
            if u_ij == 0.0 {
                continue;
            }
            let y_j = &bot[(j - i - 1) * k..(j - i) * k];
            for col in 0..k {
                y_i[col] -= u_ij * y_j[col];
            }
        }
        let inv_diag = 1.0 / u_row[i];
        for val in y_i.iter_mut() {
            *val *= inv_diag;
        }
    }

    for i in 0..rank {
        let orig = piv[i];
        let si = s[orig];
        for col in 0..k {
            gamma[orig * k + col] = si * y[i * k + col];
        }
    }
    Ok(gamma)
}

/// Build `A = diag(n_rest) + G - N^T diag(1 / n_a) N`. `N` holds the rows per level of the
/// eliminated effect (L_a) and per level of the others (R, stacked); `G` the rows per pair of
/// levels of two different other effects, `None` if there is only one.
pub fn build_reduced_matrix(
    conn: &mut dyn Interrupt,
    n_mat: &CsrMatrix,
    g_mat: Option<&CsrMatrix>,
    n_a: &[f64],
    n_rest: &[f64],
) -> Result<Vec<f64>> {
    let l_a = n_mat.nrows;
    let r = n_mat.ncols;
    let mut timer = InterruptTimer::new();
    let mut a = vec![0.0f64; r * r];
    for i in 0..r {
        a[i * r + i] = n_rest[i];
    }
    if let Some(g) = g_mat {
        for row in 0..r {
            for pos in g.row_ptr[row]..g.row_ptr[row + 1] {
                a[row * r + g.col_idx[pos] as usize] += g.values[pos];
            }
        }
    }

    let dense_threshold = l_a.saturating_mul(r) / 4;
    if n_mat.nnz() > dense_threshold {
        let mut s_dense = vec![0.0f64; l_a * r];
        for row in 0..l_a {
            let inv_sqrt = if n_a[row] > 0.0 { 1.0 / n_a[row].sqrt() } else { 0.0 };
            let s_row = &mut s_dense[row * r..(row + 1) * r];
            for pos in n_mat.row_ptr[row]..n_mat.row_ptr[row + 1] {
                s_row[n_mat.col_idx[pos] as usize] = n_mat.values[pos] * inv_sqrt;
            }
        }
        // Blocks of rows that stay in the cache while every row of `a` takes its share.
        for block in s_dense.chunks(BLOCK * r) {
            timer.poll(conn)?;
            for j in 0..r {
                subtract_rows(&mut a[j * r + j..(j + 1) * r], block, r, j, j);
            }
        }
    } else {
        for row in 0..l_a {
            if row & 4095 == 0 {
                timer.poll(conn)?;
            }
            let inv_n = if n_a[row] > 0.0 { 1.0 / n_a[row] } else { 0.0 };
            let start = n_mat.row_ptr[row];
            let end = n_mat.row_ptr[row + 1];
            for p1 in start..end {
                let j = n_mat.col_idx[p1] as usize;
                let vj = n_mat.values[p1] * inv_n;
                for p2 in start..end {
                    let k = n_mat.col_idx[p2] as usize;
                    if k >= j {
                        a[j * r + k] -= vj * n_mat.values[p2];
                    }
                }
            }
        }
    }

    for i in 0..r {
        for j in 0..i {
            a[i * r + j] = a[j * r + i];
        }
    }
    Ok(a)
}

/// `ap -= N^T diag(inv_na) N p` in one pass over the cells. A fixed `K` lets the compiler
/// unroll the loops over columns, which take most of the time of a large solve.
fn subtract_cross<const K: usize>(n_mat: &CsrMatrix, inv_na: &[f64], p: &[f64], ap: &mut [f64]) {
    let (p, _) = p.as_chunks::<K>();
    let (ap, _) = ap.as_chunks_mut::<K>();
    for (row, &inv) in inv_na.iter().enumerate() {
        let cells = n_mat.row_ptr[row]..n_mat.row_ptr[row + 1];
        let (cols, values) = (&n_mat.col_idx[cells.clone()], &n_mat.values[cells]);
        let mut t = [0.0f64; K];
        for (&col, &v) in cols.iter().zip(values) {
            let p_row = &p[col as usize];
            for c in 0..K {
                t[c] += v * p_row[c];
            }
        }
        for x in &mut t {
            *x *= inv;
        }
        for (&col, &v) in cols.iter().zip(values) {
            let ap_row = &mut ap[col as usize];
            for c in 0..K {
                ap_row[c] -= v * t[c];
            }
        }
    }
}

/// [`subtract_cross`] for any number of columns `k`.
fn subtract_cross_any(n_mat: &CsrMatrix, inv_na: &[f64], p: &[f64], ap: &mut [f64], k: usize) {
    let mut t = vec![0.0f64; k];
    for (row, &inv) in inv_na.iter().enumerate() {
        let cells = n_mat.row_ptr[row]..n_mat.row_ptr[row + 1];
        let (cols, values) = (&n_mat.col_idx[cells.clone()], &n_mat.values[cells]);
        t.fill(0.0);
        for (&col, &v) in cols.iter().zip(values) {
            for (x, &pv) in t.iter_mut().zip(&p[col as usize * k..]) {
                *x += v * inv * pv;
            }
        }
        for (&col, &v) in cols.iter().zip(values) {
            for (x, &tv) in ap[col as usize * k..].iter_mut().zip(&t) {
                *x -= v * tv;
            }
        }
    }
}

/// Solve `A g = b` by conjugate gradients with the matrices of [`build_reduced_matrix`] in memory.
#[allow(clippy::too_many_arguments)]
pub fn solve_pcg(
    conn: &mut dyn Interrupt,
    n_mat: &CsrMatrix,
    g_mat: Option<&CsrMatrix>,
    n_a: &[f64],
    n_rest: &[f64],
    b_mat: &[f64],
    stop: &[f64],
    max_iter: usize,
) -> Result<Vec<f64>> {
    let l_a = n_mat.nrows;
    let k = stop.len();
    let mut timer = InterruptTimer::new();

    // Jacobi diagonal: diag[l] = n_rest[l] - sum_a (N_{a, l}^2 / n_a)
    let mut diag = n_rest.to_vec();
    for row in 0..l_a {
        let na = n_a[row];
        if na <= 0.0 {
            continue;
        }
        let inv_na = 1.0 / na;
        for pos in n_mat.row_ptr[row]..n_mat.row_ptr[row + 1] {
            let col = n_mat.col_idx[pos] as usize;
            let v = n_mat.values[pos];
            diag[col] -= v * v * inv_na;
        }
    }

    let inv_na: Vec<f64> = n_a
        .iter()
        .map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 })
        .collect();

    pcg(&diag, n_rest, b_mat, stop, max_iter, |p, ap| {
        timer.poll(conn)?;
        // ap = (diag(n_rest) + G - N^T * diag(1 / n_a) * N) * p
        for ((ap_row, p_row), &n) in ap.chunks_mut(k).zip(p.chunks(k)).zip(n_rest) {
            for (x, &pv) in ap_row.iter_mut().zip(p_row) {
                *x = n * pv;
            }
        }
        if let Some(g) = g_mat {
            for (row, ap_row) in ap.chunks_mut(k).enumerate() {
                for pos in g.row_ptr[row]..g.row_ptr[row + 1] {
                    let v = g.values[pos];
                    for (x, &pv) in ap_row.iter_mut().zip(&p[g.col_idx[pos] as usize * k..]) {
                        *x += v * pv;
                    }
                }
            }
        }
        match k {
            1 => subtract_cross::<1>(n_mat, &inv_na, p, ap),
            2 => subtract_cross::<2>(n_mat, &inv_na, p, ap),
            3 => subtract_cross::<3>(n_mat, &inv_na, p, ap),
            4 => subtract_cross::<4>(n_mat, &inv_na, p, ap),
            5 => subtract_cross::<5>(n_mat, &inv_na, p, ap),
            6 => subtract_cross::<6>(n_mat, &inv_na, p, ap),
            7 => subtract_cross::<7>(n_mat, &inv_na, p, ap),
            8 => subtract_cross::<8>(n_mat, &inv_na, p, ap),
            _ => subtract_cross_any(n_mat, &inv_na, p, ap, k),
        }
        Ok(())
    })
}

/// Conjugate gradients with a Jacobi preconditioner for `A g = b`, on all columns of `b` (row-major,
/// one column per entry of `stop`) at once. `apply(p, ap)` writes `A p` to `ap`, `diag` is the
/// diagonal of `A`, `n_l` the rows per level. A column stops when `max |residual| / n_l <= stop`.
pub fn pcg(
    diag: &[f64],
    n_l: &[f64],
    b_mat: &[f64],
    stop: &[f64],
    max_iter: usize,
    mut apply: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<Vec<f64>> {
    let (r, k) = (n_l.len(), stop.len());
    if r == 0 || k == 0 {
        return Ok(vec![0.0; r * k]);
    }
    // Levels that the eliminated effect already determines are fixed at 0.
    let mut free = vec![false; r];
    let mut inv_m = vec![0.0f64; r];
    for l in 0..r {
        if diag[l] > 1e-10 * n_l[l] {
            free[l] = true;
            inv_m[l] = 1.0 / diag[l];
        }
    }

    let mut g = vec![0.0f64; r * k];
    let mut res = vec![0.0f64; r * k];
    let mut z = vec![0.0f64; r * k];
    let mut p = vec![0.0f64; r * k];
    let mut rz = vec![0.0f64; k];

    for l in 0..r {
        if !free[l] {
            continue;
        }
        let im = inv_m[l];
        for c in 0..k {
            let rv = b_mat[l * k + c];
            let zv = im * rv;
            res[l * k + c] = rv;
            z[l * k + c] = zv;
            p[l * k + c] = zv;
            rz[c] += rv * zv;
        }
    }

    let mut ap = vec![0.0f64; r * k];
    let mut max_rel = vec![0.0f64; k];
    let mut pap = vec![0.0f64; k];
    let mut rz_new = vec![0.0f64; k];

    for _iter in 0..max_iter {
        max_rel.fill(0.0);
        for l in 0..r {
            let nl = n_l[l];
            for c in 0..k {
                let rel = res[l * k + c].abs() / nl;
                if !rel.is_finite() {
                    max_rel[c] = f64::INFINITY;
                } else if rel > max_rel[c] {
                    max_rel[c] = rel;
                }
            }
        }
        if (0..k).all(|c| max_rel[c] <= stop[c]) {
            return Ok(g);
        }

        apply(&p, &mut ap)?;
        pap.fill(0.0);
        for ((ap_row, p_row), &is_free) in ap.chunks_mut(k).zip(p.chunks(k)).zip(&free) {
            if !is_free {
                ap_row.fill(0.0);
            }
            for ((sum, &x), &pv) in pap.iter_mut().zip(&*ap_row).zip(p_row) {
                *sum += pv * x;
            }
        }

        let mut alpha = vec![0.0f64; k];
        for c in 0..k {
            alpha[c] = if pap[c] > 0.0 { rz[c] / pap[c] } else { 0.0 };
        }

        rz_new.fill(0.0);
        for (l, &im) in inv_m.iter().enumerate().take(r) {
            for c in 0..k {
                let idx = l * k + c;
                g[idx] += alpha[c] * p[idx];
                res[idx] -= alpha[c] * ap[idx];
                let zv = im * res[idx];
                z[idx] = zv;
                rz_new[c] += res[idx] * zv;
            }
        }

        let mut beta = vec![0.0f64; k];
        for c in 0..k {
            beta[c] = if rz[c] > 0.0 { rz_new[c] / rz[c] } else { 0.0 };
        }

        for l in 0..r {
            for (c, &b_val) in beta.iter().enumerate().take(k) {
                let idx = l * k + c;
                p[idx] = z[idx] + b_val * p[idx];
            }
        }
        rz.copy_from_slice(&rz_new);
    }

    Err(Error::NotConverged(format!(
        "PCG did not converge after {max_iter} iterations"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_and_any_width_agree() {
        let cells: Vec<_> = (0..40).map(|i| (i % 8, i % 5, 1.0 + (i % 3) as f64)).collect();
        let n_mat = from_triplets(8, 5, &cells);
        let inv_na = [0.5, 0.25, 0.2, 0.1, 1.0, 0.0, 0.3, 0.7];
        let p: Vec<f64> = (0..15).map(|i| (i as f64).sin()).collect();
        let (mut a, mut b) = (vec![1.0; 15], vec![1.0; 15]);
        subtract_cross::<3>(&n_mat, &inv_na, &p, &mut a);
        subtract_cross_any(&n_mat, &inv_na, &p, &mut b, 3);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
    }

    fn from_triplets(nrows: usize, ncols: usize, cells: &[(usize, usize, f64)]) -> CsrMatrix {
        let rows: Vec<f64> = cells.iter().map(|c| c.0 as f64).collect();
        let cols: Vec<f64> = cells.iter().map(|c| c.1 as f64).collect();
        let values: Vec<f64> = cells.iter().map(|c| c.2).collect();
        CsrMatrix::from_cells(nrows, ncols, &rows, &cols, &values)
    }

    struct DummyConn;
    impl Interrupt for DummyConn {
        fn check_interrupt(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_collinear_columns() {
        // 3x3: col 2 = col 0 + 2 * col 1
        // X = [[1,0,1],[0,1,2],[1,1,3],[2,0,2]]
        // XtX = [[6,1,8],[1,2,5],[8,5,18]]
        let xtx = [6.0, 1.0, 8.0, 1.0, 2.0, 5.0, 8.0, 5.0, 18.0];
        let bad = collinear_columns(&xtx, 3, 1e-12, None).unwrap();
        assert_eq!(bad, vec![2]);

        // Absorbed via pre_demean_ss
        let xtx2 = [1e-14, 0.0, 0.0, 10.0];
        let pre = [Some(10.0), Some(10.0)];
        let bad2 = collinear_columns(&xtx2, 2, 1e-12, Some(&pre)).unwrap();
        assert_eq!(bad2, vec![0]);
    }

    #[test]
    fn eigh_rebuilds_the_matrix() {
        // scales far apart, a zero diagonal and an indefinite block
        let a = [4e8, 2e3, 0.0, 1.0, 2e3, 1.0, 0.5, 0.0, 0.0, 0.5, 0.0, 3.0, 1.0, 0.0, 3.0, -2.0];
        let (w, v) = eigh(&a, 4);
        for i in 0..4 {
            for j in 0..4 {
                let back: f64 = (0..4).map(|k| v[i * 4 + k] * w[k] * v[j * 4 + k]).sum();
                let dot: f64 = (0..4).map(|k| v[k * 4 + i] * v[k * 4 + j]).sum();
                assert!((back - a[i * 4 + j]).abs() < 1e-6, "{i} {j}: {back}");
                assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-13);
            }
        }
        assert!(w.iter().any(|&x| x < 0.0));
    }

    #[test]
    fn test_safe_solve_and_inv_small_scale() {
        let mut w = Vec::new();
        // Scale 1e-6: diagonal 1e-12 should NOT trigger ridge fallback
        let a = [1e-12, 0.0, 0.0, 2e-12];
        let b = [3e-12, 8e-12];
        let x = safe_solve(&a, &b, 2, &mut w).unwrap();
        assert!(w.is_empty());
        assert!((x[0] - 3.0).abs() < 1e-10);
        assert!((x[1] - 4.0).abs() < 1e-10);

        let inv = safe_inv(&a, 2).unwrap();
        assert!((inv[0] - 1e12).abs() / 1e12 < 1e-10);
        assert!((inv[3] - 0.5e12).abs() / 0.5e12 < 1e-10);
    }

    #[test]
    fn test_solve_reduced_singular_and_disconnected() {
        let mut conn = DummyConn;
        // 3 levels of FE_b, 4 levels of FE_a in two disconnected components:
        // comp 1: (a=0,b=0):2, (a=1,b=0):1, (a=1,b=1):3, (a=0,b=1):2
        // comp 2: (a=2,b=2):4, (a=3,b=2):5
        let triplets = vec![
            (0, 0, 2.0),
            (0, 1, 2.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (2, 2, 4.0),
            (3, 2, 5.0),
        ];
        let n_mat = from_triplets(4, 3, &triplets);
        let n_a = vec![4.0, 4.0, 4.0, 5.0];
        let n_rest = vec![3.0, 5.0, 9.0];
        let a_mat = build_reduced_matrix(&mut conn, &n_mat, None, &n_a, &n_rest).unwrap();

        // Consistent RHS: b = A * [1.5, -0.5, 2.0]^T (two columns)
        let g_true = [1.5, 0.3, -0.5, -0.7, 2.0, 1.1];
        let mut b = vec![0.0; 3 * 2];
        for i in 0..3 {
            for j in 0..3 {
                b[i * 2] += a_mat[i * 3 + j] * g_true[j * 2];
                b[i * 2 + 1] += a_mat[i * 3 + j] * g_true[j * 2 + 1];
            }
        }

        let g_chol = solve_reduced(&mut conn, &a_mat, &n_rest, &b, 3, 2).unwrap();
        let mut res_chol = [0.0; 6];
        for i in 0..3 {
            for j in 0..3 {
                res_chol[i * 2] += a_mat[i * 3 + j] * g_chol[j * 2];
                res_chol[i * 2 + 1] += a_mat[i * 3 + j] * g_chol[j * 2 + 1];
            }
        }
        for idx in 0..6 {
            assert!((res_chol[idx] - b[idx]).abs() < 1e-11);
        }

        // Also test PCG on the same system (including a zero-RHS column)
        let b_pcg = [b[0], 0.0, b[2], 0.0, b[4], 0.0];
        let stop = [1e-11, 1e-11];
        let g_pcg = solve_pcg(&mut conn, &n_mat, None, &n_a, &n_rest, &b_pcg, &stop, 200).unwrap();
        assert_eq!(g_pcg[1], 0.0);
        assert_eq!(g_pcg[3], 0.0);
        assert_eq!(g_pcg[5], 0.0);
        for i in 0..3 {
            let mut ax = 0.0;
            for j in 0..3 {
                ax += a_mat[i * 3 + j] * g_pcg[j * 2];
            }
            assert!((ax - b[i * 2]).abs() < 1e-9);
        }
    }

    #[test]
    fn test_solve_reduced_larger_pivoting() {
        let mut conn = DummyConn;
        // 30 workers x 12 firms with non-trivial connectivity so rank = 11 and pivoting occurs
        let mut triplets = Vec::new();
        let mut n_a = vec![0.0; 30];
        let mut n_rest = vec![0.0; 12];
        for (w, na_w) in n_a.iter_mut().enumerate() {
            let f1 = (w * 3) % 12;
            let f2 = (w * 3 + 5) % 12;
            let c1 = ((w % 4) + 1) as f64;
            let c2 = (((w + 1) % 3) + 1) as f64;
            triplets.push((w, f1, c1));
            *na_w += c1;
            n_rest[f1] += c1;
            if f2 != f1 {
                triplets.push((w, f2, c2));
                *na_w += c2;
                n_rest[f2] += c2;
            }
        }
        let n_mat = from_triplets(30, 12, &triplets);
        let a_mat = build_reduced_matrix(&mut conn, &n_mat, None, &n_a, &n_rest).unwrap();
        let g_true: Vec<f64> = (0..12).map(|i| (i as f64) * 0.7 - 2.0).collect();
        let mut b = vec![0.0; 12];
        for i in 0..12 {
            for j in 0..12 {
                b[i] += a_mat[i * 12 + j] * g_true[j];
            }
        }
        let g_chol = solve_reduced(&mut conn, &a_mat, &n_rest, &b, 12, 1).unwrap();
        for i in 0..12 {
            let mut ax = 0.0;
            for j in 0..12 {
                ax += a_mat[i * 12 + j] * g_chol[j];
            }
            assert!((ax - b[i]).abs() < 1e-10, "row {i}: {ax} != {}", b[i]);
        }
    }
}

