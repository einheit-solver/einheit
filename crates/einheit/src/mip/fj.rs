//! **Feasibility jump**: a primal heuristic that looks for a feasible point by weighted local
//! search, with no LP (Luteberget & Sartor 2023, *Feasibility Jump: an LP-free Lagrangian MIP
//! heuristic*, Mathematical Programming Computation 15).
//!
//! Each finite row side is a constraint with a weight, and the search lowers the weighted sum of
//! the constraints' violations. A move sets one column to its **jump value**: the value in its box
//! that leaves the fewest weighted constraints out of reach with every other column held, a
//! convex piecewise-linear function of the one column with a breakpoint at each end of each
//! constraint's satisfying range, rounded inward for an integer column. A column's jump value is
//! recomputed when the column moves, and its **score**, how much the move lowers the weighted
//! violation, is kept exact as its neighbours move and the weights change.
//!
//! Each step moves the best of a sample of columns whose score is positive. When none has one, a
//! local minimum, every violated constraint's weight grows by one and the best column of one
//! violated constraint moves whatever its score: the Lagrangian step that gives the method its
//! name. It starts from each column's bound nearest zero, reads no objective, and ends at the first
//! point that violates no constraint, which the caller verifies on the model as it verifies every
//! candidate.
//!
//! **Cost.** Moving a column reads its rows; a weight step reads the violated constraints' rows.
//! All of it is charged in row-nonzero visits: the search stops after [`PASSES`] passes over the
//! nonzeros, or [`STALL_PASSES`] since the fewest violated constraints it has reached last fell.
//! Nothing is allocated per move.

use crate::lp::Lp;

use crate::mip::propagate::RowView;

/// The work budget, in passes over the model's nonzeros. Provisional, not fitted: the published
/// implementation's own limit.
pub const PASSES: f64 = 1024.0;

/// The work allowed since the fewest violated constraints last fell, in passes over the
/// nonzeros. Provisional, not fitted: the published implementation's own limit.
pub const STALL_PASSES: f64 = 256.0;

/// The least work a search may spend, in row-nonzero visits.
pub const WORK_FLOOR: u64 = 1_000_000;

/// Improving columns sampled before each move. The published method's value.
pub const SAMPLE: usize = 25;

/// The sampling seed the search uses, so a model gives the same search every run.
pub const SEED: u64 = 0x5eed_f00d_cafe_b0b5;

/// How close two values must be to count as one.
const SAME: f64 = 1e-9;

/// Why a search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FjStop {
    /// The search did not run.
    #[default]
    NotRun,
    /// Every constraint holds: the point is a candidate.
    Found,
    /// The work budget ran out first.
    Work,
    /// The caller asked it to stop.
    Stopped,
}

impl FjStop {
    /// The lowercase token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            FjStop::NotRun => "not-run",
            FjStop::Found => "found",
            FjStop::Work => "work",
            FjStop::Stopped => "stopped",
        }
    }
}

/// What a search did.
#[derive(Debug, Default)]
pub struct FjOutcome {
    /// Why it ended.
    pub stop: FjStop,
    /// Moves taken.
    pub moves: u64,
    /// Weight steps taken at local minima.
    pub weight_steps: u64,
    /// Row-nonzero visits spent.
    pub work: u64,
    /// Constraints still violated when it ended, and the fewest at any point of the search.
    pub violated: usize,
    pub fewest_violated: usize,
    /// The point, when every constraint holds within the tolerance; not yet verified.
    pub point: Option<Vec<f64>>,
}

/// The search's state over one model. Constraint `2i` is row `i`'s lower side and `2i + 1` its
/// upper side; a side that is infinite is never violated and never weighed.
struct Search<'a> {
    lp: &'a Lp,
    rows: &'a RowView,
    tol: f64,
    x: Vec<f64>,
    lhs: Vec<f64>,
    weight: Vec<f64>,
    /// The violated constraints, and each one's position among them (`usize::MAX` when it holds).
    violated: Vec<u32>,
    at: Vec<usize>,
    /// Each column's jump value, and how much moving it there lowers the weighted violation.
    jump: Vec<f64>,
    score: Vec<f64>,
    /// The columns whose score is positive, and each column's position among them.
    good: Vec<u32>,
    good_at: Vec<usize>,
    breaks: Vec<(f64, f64)>,
    work: u64,
    rng: u64,
    /// The objective row's index and its current right-hand side, when the search runs with one
    /// ([`local_mip`]): it tightens below each point found. `usize::MAX` when there is none.
    obj_row: usize,
    obj_upper: f64,
}

impl Search<'_> {
    /// Row `i`'s upper side: the model's, or the objective row's current cutoff.
    #[inline]
    fn upper(&self, i: usize) -> f64 {
        if i == self.obj_row {
            self.obj_upper
        } else {
            self.lp.row_upper[i]
        }
    }

    /// Constraint `c`'s violation at activity `a`, as a non-positive score: 0 when it holds.
    #[inline]
    fn side_score(&self, c: usize, a: f64) -> f64 {
        let i = c / 2;
        if c.is_multiple_of(2) {
            let lo = self.lp.row_lower[i];
            if lo.is_finite() {
                (a - lo).min(0.0)
            } else {
                0.0
            }
        } else {
            let hi = self.upper(i);
            if hi.is_finite() {
                (hi - a).min(0.0)
            } else {
                0.0
            }
        }
    }

    /// Row `i`'s weighted violation change, as a score, when its activity moves from `from` to
    /// `to`: positive when the move lowers it.
    #[inline]
    fn gain(&self, i: usize, from: f64, to: f64) -> f64 {
        let (lo, hi) = (2 * i, 2 * i + 1);
        self.weight[lo] * (self.side_score(lo, to) - self.side_score(lo, from))
            + self.weight[hi] * (self.side_score(hi, to) - self.side_score(hi, from))
    }

    /// Record whether each side of row `i` is violated beyond the tolerance.
    fn mark(&mut self, i: usize) {
        for c in [2 * i, 2 * i + 1] {
            let bound = if c.is_multiple_of(2) {
                self.lp.row_lower[i]
            } else {
                self.upper(i)
            };
            let bad = self.side_score(c, self.lhs[i]) < -self.tol * bound.abs().max(1.0);
            let pos = self.at[c];
            if bad && pos == usize::MAX {
                self.at[c] = self.violated.len();
                self.violated.push(c as u32);
            } else if !bad && pos != usize::MAX {
                let last = *self.violated.last().expect("a marked constraint is listed");
                self.violated.swap_remove(pos);
                if pos < self.violated.len() {
                    self.at[last as usize] = pos;
                }
                self.at[c] = usize::MAX;
            }
        }
    }

    /// Set column `k`'s score and keep the improving set in step with it.
    #[inline]
    fn set_score(&mut self, k: usize, score: f64) {
        self.score[k] = score;
        let good = score > 0.0;
        let pos = self.good_at[k];
        if good && pos == usize::MAX {
            self.good_at[k] = self.good.len();
            self.good.push(k as u32);
        } else if !good && pos != usize::MAX {
            let last = *self.good.last().expect("a good column is listed");
            self.good.swap_remove(pos);
            if pos < self.good.len() {
                self.good_at[last as usize] = pos;
            }
            self.good_at[k] = usize::MAX;
        }
    }

    #[inline]
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline]
    fn below(&mut self, k: usize) -> usize {
        ((self.next() >> 32) as usize) % k
    }

    /// Whether a draw falls below `p`.
    #[inline]
    fn chance(&mut self, p: f64) -> bool {
        ((self.next() >> 11) as f64) < p * (1u64 << 53) as f64
    }

    /// Recompute column `j`'s jump value and its score.
    fn reset(&mut self, j: usize) {
        let lp = self.lp;
        let (lo, hi, xj) = (lp.col_lower[j], lp.col_upper[j], self.x[j]);
        let integer = lp.is_integer(j);
        self.breaks.clear();
        // Walking up from the lower bound, the weighted count of constraints out of reach falls by
        // a side's weight where its satisfying range starts and rises where it ends.
        let mut slope = 0.0;
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[p], lp.val[p]);
            if a == 0.0 {
                continue;
            }
            let rest = self.lhs[i] - a * xj;
            for (c, side) in [(2 * i, lp.row_lower[i]), (2 * i + 1, self.upper(i))] {
                if !side.is_finite() {
                    continue;
                }
                // The side holds for `a · t + rest` on its own half-line.
                let edge = (side - rest) / a;
                let lower_side = c.is_multiple_of(2);
                let (mut from, mut to) = if lower_side == (a > 0.0) {
                    (edge, f64::INFINITY)
                } else {
                    (f64::NEG_INFINITY, edge)
                };
                if integer {
                    from = (from - SAME).ceil();
                    to = (to + SAME).floor();
                }
                if from > to {
                    continue;
                }
                let w = self.weight[c];
                if from > lo {
                    slope -= w;
                    if from < hi {
                        self.breaks.push((from, w));
                    }
                }
                if to <= lo {
                    slope += w;
                } else if to < hi {
                    self.breaks.push((to, w));
                }
            }
        }
        self.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64;
        if lo.is_finite() {
            self.breaks.push((lo, 0.0));
        }
        if hi.is_finite() {
            self.breaks.push((hi, 0.0));
        }
        self.breaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // The least point other than the column's own value.
        let mut value = self.breaks.first().map_or(xj, |b| b.0);
        let (mut level, mut best_level, mut best) = (0.0, 0.0, value);
        for &(at, w) in &self.breaks {
            level += (at - value) * slope;
            slope += w;
            value = at;
            let stays = (best - xj).abs() <= SAME;
            if stays || ((value - xj).abs() > SAME && level < best_level) {
                best_level = level;
                best = value;
            }
            if (best - xj).abs() > SAME && slope >= 0.0 {
                break;
            }
        }
        self.jump[j] = best;
        // Its score: the weighted violation the move removes over the column's rows.
        let d = best - xj;
        let mut score = 0.0;
        if d != 0.0 {
            for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a) = (lp.row_idx[p], lp.val[p]);
                if a != 0.0 {
                    score += self.gain(i, self.lhs[i], self.lhs[i] + a * d);
                }
            }
        }
        self.set_score(j, score);
    }

    /// Move column `j` to its jump value: update its rows, keep every column sharing one scored
    /// for its stored jump value, and reset `j`.
    fn apply(&mut self, j: usize) {
        let lp = self.lp;
        let rows = self.rows;
        let delta = self.jump[j] - self.x[j];
        self.x[j] = self.jump[j];
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[p], lp.val[p]);
            if a == 0.0 {
                continue;
            }
            let old = self.lhs[i];
            let new = old + a * delta;
            self.lhs[i] = new;
            self.mark(i);
            let (cols, vals) = rows.row(i);
            self.work += cols.len() as u64;
            for (&k, &ak) in cols.iter().zip(vals) {
                let k = k as usize;
                if k == j {
                    continue;
                }
                let d = self.jump[k] - self.x[k];
                if d == 0.0 {
                    continue;
                }
                let change = self.gain(i, new, new + ak * d) - self.gain(i, old, old + ak * d);
                if change != 0.0 {
                    self.set_score(k, self.score[k] + change);
                }
            }
        }
        self.reset(j);
    }

    /// A local minimum: weigh every violated constraint up by one, and keep the scores of its
    /// row's columns exact under the new weight.
    fn weigh_violated(&mut self) {
        let rows = self.rows;
        for v in 0..self.violated.len() {
            let c = self.violated[v] as usize;
            let i = c / 2;
            self.weight[c] += 1.0;
            let (cols, vals) = rows.row(i);
            self.work += cols.len() as u64;
            let lhs = self.lhs[i];
            for (&k, &ak) in cols.iter().zip(vals) {
                let k = k as usize;
                let d = self.jump[k] - self.x[k];
                if d != 0.0 {
                    let change = self.side_score(c, lhs + ak * d) - self.side_score(c, lhs);
                    self.set_score(k, self.score[k] + change);
                }
            }
        }
    }

    /// The column to move next.
    fn pick(&mut self) -> usize {
        let rows = self.rows;
        if !self.good.is_empty() {
            if self.chance(0.001) {
                let k = self.below(self.good.len());
                return self.good[k] as usize;
            }
            let mut best = (usize::MAX, f64::NEG_INFINITY);
            for _ in 0..SAMPLE.min(self.good.len()) {
                let k = self.below(self.good.len());
                let k = self.good[k] as usize;
                if self.score[k] > best.1 {
                    best = (k, self.score[k]);
                }
            }
            self.work += SAMPLE as u64;
            return best.0;
        }
        self.weigh_violated();
        let v = self.below(self.violated.len());
        let i = self.violated[v] as usize / 2;
        let (cols, _) = rows.row(i);
        if self.chance(0.01) {
            return cols[self.below(cols.len())] as usize;
        }
        let mut best = (cols[0] as usize, f64::NEG_INFINITY);
        for &k in cols {
            let k = k as usize;
            if self.score[k] > best.1 {
                best = (k, self.score[k]);
            }
        }
        best.0
    }
}

impl<'a> Search<'a> {
    /// A search over `lp` from the point `x`, every weight 1, with `obj_row` the objective row
    /// whose upper side tightens (`usize::MAX` for none).
    fn new(
        lp: &'a Lp,
        rows: &'a RowView,
        feas_tol: f64,
        seed: u64,
        x: Vec<f64>,
        obj_row: usize,
    ) -> Self {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        let mut lhs = vec![0.0; m];
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    lhs[lp.row_idx[k]] += lp.val[k] * xj;
                }
            }
        }
        let mut s = Search {
            lp,
            rows,
            // Half the verification tolerance, so a point the search accepts passes verification.
            tol: 0.5 * feas_tol,
            jump: x.clone(),
            x,
            lhs,
            weight: vec![1.0; 2 * m],
            violated: Vec::new(),
            at: vec![usize::MAX; 2 * m],
            score: vec![0.0; n],
            good: Vec::new(),
            good_at: vec![usize::MAX; n],
            breaks: Vec::new(),
            work: lp.col_ptr[n] as u64,
            rng: seed | 1,
            obj_row,
            obj_upper: if obj_row < m {
                lp.row_upper[obj_row]
            } else {
                f64::INFINITY
            },
        };
        for i in 0..m {
            s.mark(i);
        }
        for j in 0..n {
            s.reset(j);
        }
        s
    }
}

/// Search `lp` for a point that violates no row side by more than `feas_tol` (relative to the
/// side, at least absolute), with `rows` its row view. `seed` fixes the sampling, so the same model
/// and seed give the same search. `stop` is read every few hundred moves.
pub fn feasibility_jump(
    lp: &Lp,
    rows: &RowView,
    feas_tol: f64,
    seed: u64,
    stop: &dyn Fn() -> bool,
) -> FjOutcome {
    feasibility_jump_within(lp, rows, feas_tol, seed, PASSES, stop)
}

/// [`feasibility_jump`] with a work budget of `passes` passes over the nonzeros, at least
/// [`WORK_FLOOR`].
pub fn feasibility_jump_within(
    lp: &Lp,
    rows: &RowView,
    feas_tol: f64,
    seed: u64,
    passes: f64,
    stop: &dyn Fn() -> bool,
) -> FjOutcome {
    let x: Vec<f64> = (0..lp.num_cols())
        .map(|j| {
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            if lo.is_finite() {
                lo
            } else if hi.is_finite() {
                hi
            } else {
                0.0
            }
        })
        .collect();
    feasibility_jump_from(lp, rows, feas_tol, seed, passes, x, stop)
}

/// [`feasibility_jump_within`] from the point `start` instead of the bound nearest zero: one value
/// per column, clamped into the column's bounds. A start another method produced (a rounding one
/// row short of feasible, say) lets the jump repair it rather than search from scratch.
pub fn feasibility_jump_from(
    lp: &Lp,
    rows: &RowView,
    feas_tol: f64,
    seed: u64,
    passes: f64,
    start: Vec<f64>,
    stop: &dyn Fn() -> bool,
) -> FjOutcome {
    let nnz = rows.nnz() as f64;
    let budget = ((passes * nnz) as u64).max(WORK_FLOOR);
    let stall = ((STALL_PASSES * nnz) as u64).max(WORK_FLOOR);
    let x: Vec<f64> = start
        .into_iter()
        .enumerate()
        .map(|(j, v)| v.clamp(lp.col_lower[j], lp.col_upper[j]))
        .collect();
    let mut s = Search::new(lp, rows, feas_tol, seed, x, usize::MAX);
    let mut out = FjOutcome {
        fewest_violated: s.violated.len(),
        ..FjOutcome::default()
    };
    let mut improved_at = s.work;
    let mut steps = 0u64;
    loop {
        if s.violated.len() < out.fewest_violated {
            out.fewest_violated = s.violated.len();
            improved_at = s.work;
        }
        if s.violated.is_empty() {
            out.stop = FjStop::Found;
            out.point = Some(s.x.clone());
            break;
        }
        if s.work >= budget || s.work - improved_at >= stall {
            out.stop = FjStop::Work;
            break;
        }
        if steps.is_multiple_of(256) && stop() {
            out.stop = FjStop::Stopped;
            break;
        }
        steps += 1;
        let good = s.good.is_empty();
        let j = s.pick();
        if good {
            out.weight_steps += 1;
        }
        if s.jump[j] != s.x[j] {
            s.apply(j);
            out.moves += 1;
        }
    }
    out.work = s.work;
    out.violated = s.violated.len();
    out
}

/// What one [`local_mip`] search did.
#[derive(Debug, Default)]
pub struct LocalOutcome {
    /// Why it ended: [`FjStop::Work`] when its budget or its stall ran out, [`FjStop::Stopped`]
    /// when the caller asked.
    pub stop: FjStop,
    /// Moves taken, lift moves included.
    pub moves: u64,
    /// Points found that beat the start's objective, each better than the last.
    pub improvements: u64,
    /// Row-nonzero visits spent.
    pub work: u64,
    /// The best point found, when any beat the start; not yet verified.
    pub point: Option<Vec<f64>>,
}

/// Work per [`local_mip`] call, in passes over the model's nonzeros. Provisional, not fitted.
pub const LOCAL_PASSES: f64 = 256.0;

/// The work allowed since the last improvement, in passes over the nonzeros. Provisional, not
/// fitted.
pub const LOCAL_STALL_PASSES: f64 = 64.0;

/// **Local-MIP** (Lin, Zou & Cai 2024, *Local-MIP: efficient local search for mixed integer
/// programming*): an objective-driven local search from the feasible point `start`. The objective
/// is one more row of the jump's weighted search, `c·x ≤ z − step` (mirrored when maximising), `z`
/// the best objective so far and `step` at least the relative gap `gap`, or 1 less a hair when
/// every objective term is an integer column with an integral coefficient. Each time the search
/// meets every row, the point is lifted (each objective column moved the improving way as far as
/// its rows' slack allows, until none moves), kept, and the objective row tightens below it.
/// The search ends at the work budget ([`LOCAL_PASSES`]), at [`LOCAL_STALL_PASSES`] since its last
/// improvement, or when `stop` says so.
#[allow(clippy::too_many_arguments)]
pub fn local_mip(
    lp: &Lp,
    start: &[f64],
    feas_tol: f64,
    int_tol: f64,
    gap: f64,
    seed: u64,
    passes: f64,
    stop: &dyn Fn() -> bool,
) -> LocalOutcome {
    let mut out = LocalOutcome::default();
    let n = lp.num_cols();
    let m = lp.num_rows();
    if lp.obj.iter().all(|&c| c == 0.0) {
        out.stop = FjStop::Work;
        return out;
    }
    let sign = if lp.sense == crate::lp::Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let integral = lp
        .obj
        .iter()
        .enumerate()
        .all(|(j, &c)| c == 0.0 || (lp.is_integer(j) && c.fract() == 0.0));
    let step = |z: f64| {
        if integral {
            1.0 - int_tol
        } else {
            gap * z.abs().max(1.0)
        }
    };
    let z0: f64 = lp.obj.iter().zip(start).map(|(c, x)| c * x).sum();
    let ext = crate::mip::submip::with_improvement_row(lp, lp, start, step(z0));
    let rows = RowView::new(&ext);
    let nnz = rows.nnz() as f64;
    let budget = ((passes * nnz) as u64).max(WORK_FLOOR);
    let stall = ((LOCAL_STALL_PASSES * nnz) as u64).max(WORK_FLOOR);
    let mut s = Search::new(&ext, &rows, feas_tol, seed, start[..n].to_vec(), m);
    let mut improved_at = s.work;
    let mut steps = 0u64;
    // The best objective so far, signed so that lower is better.
    let mut best = sign * z0;
    loop {
        if s.violated.is_empty() {
            out.moves += lift(&mut s, m);
            let z = sign * lp.obj.iter().zip(&s.x).map(|(c, x)| c * x).sum::<f64>();
            // A point the row's tolerance let through without a real gain is not kept.
            if z <= best - 0.5 * step(best) {
                best = z;
                out.improvements += 1;
                out.point = Some(s.x.clone());
                improved_at = s.work;
            }
            // Tighten the objective row below the best point and rescore its columns.
            s.obj_upper = best - step(best);
            s.mark(m);
            let (cols, _) = rows.row(m);
            for &k in cols {
                s.reset(k as usize);
            }
            if s.violated.is_empty() {
                // The step sits inside the tolerance: no further point can be told apart.
                out.stop = FjStop::Work;
                break;
            }
            continue;
        }
        if s.work >= budget || s.work - improved_at >= stall {
            out.stop = FjStop::Work;
            break;
        }
        if steps.is_multiple_of(256) && stop() {
            out.stop = FjStop::Stopped;
            break;
        }
        steps += 1;
        let j = s.pick();
        if s.jump[j] != s.x[j] {
            s.apply(j);
            out.moves += 1;
        }
    }
    out.work = s.work;
    out
}

/// **Lift moves** on a point that meets every row: each column of the objective row `obj` moves the
/// way that improves the objective, as far as every other row's slack and its own bounds allow
/// (rounded down for an integer column), until a pass moves none. The moves keep every row met.
/// Returns the moves taken.
fn lift(s: &mut Search<'_>, obj: usize) -> u64 {
    let (lp, rows) = (s.lp, s.rows);
    let mut moves = 0;
    loop {
        let mut moved = false;
        let (cols, vals) = rows.row(obj);
        for (&j, &cj) in cols.iter().zip(vals) {
            let j = j as usize;
            // The objective row is `Σ c·x ≤ cutoff`: improving lowers it.
            let dir = if cj > 0.0 { -1.0 } else { 1.0 };
            let mut t = if dir > 0.0 {
                lp.col_upper[j] - s.x[j]
            } else {
                s.x[j] - lp.col_lower[j]
            };
            for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a) = (lp.row_idx[p], lp.val[p]);
                if i == obj || a == 0.0 {
                    continue;
                }
                let rate = a * dir;
                let room = if rate > 0.0 {
                    s.upper(i) - s.lhs[i]
                } else {
                    s.lhs[i] - lp.row_lower[i]
                };
                t = t.min(room.max(0.0) / rate.abs());
            }
            s.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64;
            if lp.is_integer(j) {
                t = (t + SAME).floor();
            }
            if !t.is_finite() || t <= SAME {
                continue;
            }
            s.jump[j] = s.x[j] + dir * t;
            s.apply(j);
            moves += 1;
            moved = true;
        }
        if !moved {
            return moves;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::mip::incumbent;
    use crate::model::LpBuilder;

    fn run(lp: &Lp) -> FjOutcome {
        feasibility_jump(lp, &RowView::new(lp), 1e-6, 7, &|| false)
    }

    /// A set partition of six binaries into three pairs, each pair's row asking for exactly one:
    /// from all zeros every row is violated, and one move per row satisfies it.
    #[test]
    fn a_partition_is_completed() {
        let mut b = LpBuilder::new();
        let v: Vec<_> = (0..6)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for r in 0..3 {
            b.add_constraint(
                format!("r{r}"),
                &[(v[2 * r], 1.0), (v[2 * r + 1], 1.0)],
                1.0,
                1.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 6];
        let out = run(&lp);
        assert_eq!(out.stop, FjStop::Found);
        let x = out.point.unwrap();
        assert!(incumbent::verify(&lp, &x, 1e-6, 1e-6).is_some());
    }

    /// From a feasible start the jump returns it with no move; from a start one row short it
    /// repairs that row; a start outside the bounds is clamped into them.
    #[test]
    fn a_start_is_kept_repaired_or_clamped() {
        let mut b = LpBuilder::new();
        let v: Vec<_> = (0..6)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for r in 0..3 {
            b.add_constraint(
                format!("r{r}"),
                &[(v[2 * r], 1.0), (v[2 * r + 1], 1.0)],
                1.0,
                1.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 6];
        let rows = RowView::new(&lp);
        let from =
            |start: Vec<f64>| feasibility_jump_from(&lp, &rows, 1e-6, 7, PASSES, start, &|| false);
        let kept = from(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!((kept.stop, kept.moves), (FjStop::Found, 0));
        assert_eq!(kept.point.unwrap(), vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
        let repaired = from(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!((repaired.stop, repaired.moves), (FjStop::Found, 1));
        let clamped = from(vec![3.0, -2.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!((clamped.stop, clamped.moves), (FjStop::Found, 0));
    }

    /// A knapsack-covering mix with general integers and a continuous column: every point the
    /// search returns verifies, and it finds one on most random feasible models.
    #[test]
    fn every_point_it_returns_verifies() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |k: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % k
        };
        let (mut found, mut feasible) = (0, 0);
        for case in 0..300 {
            let n = 4 + next(12) as usize;
            let mut b = LpBuilder::new();
            let mut types = Vec::with_capacity(n);
            // A planted point every row holds, so each model is feasible.
            let mut plant = Vec::with_capacity(n);
            let vars: Vec<_> = (0..n)
                .map(|j| {
                    let (hi, ty) = match next(10) {
                        0 => (4.0, VarType::Continuous),
                        1 | 2 => (3.0, VarType::Integer),
                        _ => (1.0, VarType::Binary),
                    };
                    types.push(ty);
                    plant.push(next(hi as u64 + 1) as f64);
                    b.add_var(format!("x{j}"), 0.0, 0.0, hi)
                })
                .collect();
            for r in 0..2 + next(8) {
                let len = 2 + next(4) as usize;
                let mut terms: Vec<(_, f64)> = Vec::with_capacity(len);
                let mut at = 0.0;
                for _ in 0..len {
                    let j = next(n as u64) as usize;
                    if terms.iter().any(|&(w, _)| w == vars[j]) {
                        continue;
                    }
                    let a = match next(4) {
                        0 => -1.0,
                        1 => 2.0 + next(3) as f64,
                        _ => 1.0,
                    };
                    at += a * plant[j];
                    terms.push((vars[j], a));
                }
                match next(3) {
                    0 => b.add_constraint(format!("r{r}"), &terms, f64::NEG_INFINITY, at),
                    1 => b.add_constraint(format!("r{r}"), &terms, at, f64::INFINITY),
                    _ => b.add_constraint(format!("r{r}"), &terms, at, at),
                };
            }
            let mut lp = b.build().unwrap();
            lp.col_type = types;
            feasible += 1;
            let out = run(&lp);
            if let Some(x) = out.point {
                assert!(
                    incumbent::verify(&lp, &x, 1e-6, 1e-6).is_some(),
                    "case {case}: the search returned a point that does not verify"
                );
                found += 1;
            } else {
                assert_eq!(out.stop, FjStop::Work, "case {case}");
            }
        }
        assert!(found * 10 >= feasible * 8, "found {found} of {feasible}");
    }

    /// A search told to stop stops before its first move and returns no point.
    #[test]
    fn a_search_told_to_stop_stops() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let out = feasibility_jump(&lp, &RowView::new(&lp), 1e-6, 7, &|| true);
        assert_eq!(out.stop, FjStop::Stopped);
        assert!(out.point.is_none());
    }

    /// Lift moves alone reach the optimum of min x + y, x + y ≥ 3 over integers in [0, 10] from
    /// (10, 10): x falls by its whole range, then y by the slack the row leaves, to 3. The search
    /// meets every row at its start, so the first point it keeps is the lifted start.
    #[test]
    fn lift_moves_spend_the_rows_slack_on_the_objective() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 10.0);
        let y = b.add_var("y", 1.0, 0.0, 10.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 3.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 2];
        let out = local_mip(&lp, &[10.0, 10.0], 1e-6, 1e-6, 1e-4, 7, 16.0, &|| false);
        let p = out.point.expect("an improving point");
        assert_eq!(p[0] + p[1], 3.0, "{p:?}");
        assert!(incumbent::verify(&lp, &p, 1e-6, 1e-6).is_some());
    }

    /// From the empty knapsack, a feasible but worthless start, the search finds better points
    /// and each one it returns verifies: max Σ v·x subject to Σ w·x ≤ 10 over six binaries, whose
    /// optimum 17 takes items 1, 3 and 5. The objective row tightens below each point it keeps,
    /// so the last is the best.
    #[test]
    fn the_search_improves_a_feasible_start() {
        let (v, w) = (
            [4.0, 7.0, 3.0, 6.0, 2.0, 4.0],
            [3.0, 5.0, 2.0, 4.0, 3.0, 1.0],
        );
        let mut b = LpBuilder::new();
        let cols: Vec<_> = (0..6)
            .map(|j| b.add_var(format!("x{j}"), v[j], 0.0, 1.0))
            .collect();
        let row: Vec<_> = cols.iter().zip(w).map(|(&c, w)| (c, w)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.sense = crate::lp::Sense::Maximize;
        lp.col_type = vec![VarType::Binary; 6];
        let out = local_mip(&lp, &[0.0; 6], 1e-6, 1e-6, 1e-4, 7, 64.0, &|| false);
        assert!(out.improvements >= 1);
        let p = out.point.expect("an improving point");
        let inc = incumbent::verify(&lp, &p, 1e-6, 1e-6).expect("the point verifies");
        assert!(inc.objective >= 13.0, "{} from {p:?}", inc.objective);
    }
}
