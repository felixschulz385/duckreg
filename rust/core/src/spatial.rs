//! Scores of nearby places, for `dist()` in `vcov`.

use crate::host::{Interrupt, Result};
use crate::linalg::InterruptTimer;

/// The radius that `fixest` uses for its "spherical" distance, in km.
const EARTH_RADIUS: f64 = 6376.0;
const LEAF: usize = 16;

/// Scores summed by group, time and place, `k` per cell.
pub struct Cells {
    /// Group and time of each cell; the time is 0 without near().
    pub key: Vec<(u32, i64)>,
    pub place: Vec<[f64; 3]>,
    pub sums: Vec<f64>,
}

/// A place as a point on the unit sphere, so that the distance needs no trigonometry, also across
/// the date line.
pub fn point(lat: f64, lon: f64) -> [f64; 3] {
    let (lat, lon) = (lat.to_radians(), lon.to_radians());
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// What is wrong with a latitude or longitude.
pub fn bad_place(name: &str, is_lat: bool, found: &str) -> crate::host::Error {
    let (what, limit) = if is_lat { ("latitude", 90) } else { ("longitude", 360) };
    crate::host::Error::Message(format!(
        "the {what} in dist() must be degrees from -{limit} to {limit}, but '{name}' {found}; the order is \
         dist(lat, lon, km)"
    ))
}

/// The square of the largest chord between two points at most `km` apart.
fn chord2(km: f64) -> f64 {
    let half = km / (2.0 * EARTH_RADIUS);
    if half >= std::f64::consts::FRAC_PI_2 { f64::INFINITY } else { (2.0 * half.sin()).powi(2) }
}

/// A box around some of the points, with the sum of their scores.
struct Node {
    min: [f64; 3],
    max: [f64; 3],
    from: usize,
    to: usize,
    /// The second child; the first one follows its parent. 0 for a leaf.
    second: usize,
}

/// A k-d tree. The sums per node let a query skip the points of every box that is wholly inside
/// the distance, so that dense places do not cost one step per pair.
#[derive(Default)]
struct Tree {
    k: usize,
    /// Points with the index of their cell and their weight.
    points: Vec<([f64; 3], usize, f64)>,
    nodes: Vec<Node>,
    node_sums: Vec<f64>,
    /// The weighted scores in the order of `points`.
    scores: Vec<f64>,
}

impl Tree {
    fn build(&mut self, sums: &[f64]) {
        self.nodes.clear();
        self.node_sums.clear();
        self.split(0, self.points.len());
        self.scores.clear();
        for &(_, cell, w) in &self.points {
            self.scores.extend(sums[cell * self.k..][..self.k].iter().map(|s| w * s));
        }
        // children come after their parents
        self.node_sums.resize(self.nodes.len() * self.k, 0.0);
        for at in (0..self.nodes.len()).rev() {
            let Node { from, to, second, .. } = self.nodes[at];
            for i in 0..self.k {
                self.node_sums[at * self.k + i] = if second == 0 {
                    (from..to).map(|p| self.scores[p * self.k + i]).sum()
                } else {
                    self.node_sums[(at + 1) * self.k + i] + self.node_sums[second * self.k + i]
                };
            }
        }
    }

    fn split(&mut self, from: usize, to: usize) {
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (p, ..) in &self.points[from..to] {
            for d in 0..3 {
                min[d] = min[d].min(p[d]);
                max[d] = max[d].max(p[d]);
            }
        }
        let at = self.nodes.len();
        self.nodes.push(Node { min, max, from, to, second: 0 });
        let widest = (0..3).max_by(|&a, &b| (max[a] - min[a]).total_cmp(&(max[b] - min[b]))).unwrap_or(0);
        if to - from > LEAF && max[widest] > min[widest] {
            let half = (to - from) / 2;
            self.points[from..to].select_nth_unstable_by(half, |a, b| a.0[widest].total_cmp(&b.0[widest]));
            self.split(from, from + half);
            self.nodes[at].second = self.nodes.len();
            self.split(from + half, to);
        }
    }

    /// Add the scores of all points within the chord around `p` to `out`.
    fn add_near(&self, p: &[f64; 3], limit: f64, stack: &mut Vec<usize>, out: &mut [f64]) {
        let k = self.k;
        stack.clear();
        stack.push(0);
        while let Some(at) = stack.pop() {
            let node = &self.nodes[at];
            let (mut closest, mut farthest) = (0.0, 0.0);
            for d in 0..3 {
                let (below, above) = (p[d] - node.min[d], node.max[d] - p[d]);
                closest += (-below).max(-above).max(0.0).powi(2);
                farthest += below.max(above).powi(2);
            }
            if farthest <= limit {
                out.iter_mut().zip(&self.node_sums[at * k..][..k]).for_each(|(o, s)| *o += s);
            } else if closest > limit {
                continue;
            } else if node.second != 0 {
                stack.extend([at + 1, node.second]);
            } else {
                for i in node.from..node.to {
                    let q = &self.points[i].0;
                    if (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>() <= limit {
                        out.iter_mut().zip(&self.scores[i * k..][..k]).for_each(|(o, s)| *o += s);
                    }
                }
            }
        }
    }
}

/// `sum w_ij s_i s_j'` over the cells of the same group at most `km` apart, with the weight
/// `1 - d / (lag + 1)` for times that differ by `d <= lag`.
pub fn meat(host: &mut dyn Interrupt, cells: &Cells, k: usize, km: f64, lag: u32) -> Result<Vec<f64>> {
    let Cells { key, place, sums } = cells;
    let limit = chord2(km);
    let (lag, width) = (u64::from(lag), f64::from(lag) + 1.0);
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_unstable_by_key(|&cell| key[cell]);

    let mut timer = InterruptTimer::new();
    let mut matrix = vec![0.0f64; k * k];
    let mut tree = Tree { k, ..Tree::default() };
    let (mut stack, mut close) = (Vec::new(), vec![0.0f64; k]);
    let (mut first, mut start) = (0, 0);
    while start < order.len() {
        let (group, time) = key[order[start]];
        let end = start + order[start..].partition_point(|&cell| key[cell] == (group, time));
        while key[order[first]].0 != group || time.abs_diff(key[order[first]].1) > lag {
            first += 1;
        }
        // half the weight at the same time, because each pair counts in both directions below
        tree.points.clear();
        tree.points.extend(order[first..end].iter().map(|&cell| {
            let d = time.abs_diff(key[cell].1);
            (place[cell], cell, if d == 0 { 0.5 } else { 1.0 - d as f64 / width })
        }));
        tree.build(sums);
        for &cell in &order[start..end] {
            timer.poll(host)?;
            close.fill(0.0);
            tree.add_near(&place[cell], limit, &mut stack, &mut close);
            let own = &sums[cell * k..][..k];
            for i in 0..k {
                for j in 0..k {
                    matrix[i * k + j] += own[i] * close[j] + close[i] * own[j];
                }
            }
        }
        start = end;
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Never;
    impl Interrupt for Never {
        fn check_interrupt(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn equals_the_sum_over_all_pairs() {
        // a simple generator: clustered places with repeats, also across the date line and at a pole
        let mut state = 1u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut cells = Cells { key: Vec::new(), place: Vec::new(), sums: Vec::new() };
        for i in 0..400 {
            let (lat, lon) = match i % 4 {
                0 => (draw(), 179.5 + draw()),
                1 => (89.5 + draw() / 2.0, 360.0 * draw()),
                2 => (10.0, 20.0),
                _ => (180.0 * draw() - 90.0, 360.0 * draw()),
            };
            cells.key.push(((3.0 * draw()) as u32, (6.0 * draw()) as i64));
            cells.place.push(point(lat, lon));
            cells.sums.extend([draw() - 0.5, draw()]);
        }
        for (km, lag) in [(0.001, 0), (50.0, 0), (50.0, 2), (5000.0, 1), (30000.0, 9)] {
            let mut want = vec![0.0; 4];
            for i in 0..400 {
                for j in 0..400 {
                    let ((g, t), (h, s)) = (cells.key[i], cells.key[j]);
                    let (p, q) = (cells.place[i], cells.place[j]);
                    let angle = 2.0 * ((0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>().sqrt() / 2.0).min(1.0).asin();
                    let d = t.abs_diff(s);
                    if g == h && d <= lag && angle * EARTH_RADIUS <= km {
                        let w = 1.0 - d as f64 / (lag as f64 + 1.0);
                        for a in 0..2 {
                            for b in 0..2 {
                                want[a * 2 + b] += w * cells.sums[i * 2 + a] * cells.sums[j * 2 + b];
                            }
                        }
                    }
                }
            }
            let got = meat(&mut Never, &cells, 2, km, lag as u32).unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-9 * (1.0 + w.abs()), "{km} {lag}: {got:?} {want:?}");
            }
        }
    }
}
