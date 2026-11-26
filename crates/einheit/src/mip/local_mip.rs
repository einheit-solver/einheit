//! **Local-MIP**: an objective-driven local search with no LP (Lin, Zou & Cai 2024, *An
//! efficient local search solver for mixed integer programming*, CP 2024).
//!
//! The search holds one point and changes one column per step. Where feasibility jump
//! ([`crate::mip::fj`]) stops at its first feasible point, this search keeps going: every row
//! and the objective carry a weight, and each step takes the move with the best score.
//!
//! **Moves.**
//! - A **tight move** of a column in a row sets the column to the value that makes the row hold
//!   with no slack, clipped to the column's bounds and rounded for an integer column: on a
//!   violated row the smallest change that repairs it, on a satisfied row the largest change the
//!   row allows.
//! - A **breakthrough move** of a column with a nonzero cost sets it to the value that puts the
//!   objective at the target below the best point found, clipped and rounded the same way. It
//!   breaks rows on purpose; tight moves then repair them.
//! - A **flip** of a binary column.
//! - **Lift moves** on a point that meets every row: each cost column moves the improving way
//!   as far as its rows' slack and its bounds allow, until a pass moves none.
//!
//! **Score.** A move's progress score adds the objective's weight when the objective falls and
//! subtracts it when it rises, and for each row of the column adds the row's weight when the
//! row goes from violated to satisfied, subtracts it for the reverse, and adds or subtracts half
//! when a violated row gets closer to or further from holding. Ties are broken by a bonus: the
//! objective's weight when the move puts the objective below the best point's, and each row's
//! weight when the row holds with slack after the move.
//!
//! **A step** scores a sample of moves and takes the best with a positive progress score, in
//! this order: tight moves in violated rows (with breakthrough moves once a feasible point is
//! known), tight moves in satisfied rows (once one is known), flips. When none is positive the
//! point is a local optimum: the objective's weight grows by one when the point is feasible,
//! otherwise each violated row's does, and the best move of one random violated row and of
//! the breakthrough moves is taken whatever its score. With a small probability the weights
//! are lowered instead. A column that moved may not move back for a few steps.
//!
//! **The target.** A point counts as better when its objective is at or below the target under
//! the best one: the next value of the objective's lattice where the search's prune rule has
//! one, else the best less a relative step. On a lattice through implied integers the target is
//! the lattice value itself, so a breakthrough move of a continuous cost column lands on it.
//!
//! **The published walk** ([`Walk::Published`]) follows Local-MIP 2.0 (Lin, Zou & Cai 2025,
//! *New local search for mixed integer programming*, Artificial Intelligence) where the default
//! walk departs from it:
//! - each finite side of a row is a row of its own with its own weight, as the method normalises
//!   rows to `a x ≤ b`; a side going from violated to satisfied adds twice its weight, the
//!   reverse subtracts it, and a side still violated adds or subtracts its weight as it gets
//!   closer or further; the objective's term is likewise twice its weight;
//! - the tie-break after the bonus is the move's age, the column that moved longest ago first, and
//!   the bonus is the objective's alone;
//! - weights only grow, the violated side's at a local optimum on an infeasible point and the
//!   objective's on a feasible one;
//! - the third phase is *easy* moves of a few random columns to 0, a bound or the middle of their
//!   box, in place of flips;
//! - the escape forbids only the reverse of the move just taken;
//! - the samples and the tabu are the method's defaults.
//!
//! **The by-start walk** ([`Walk::ByStart`], the search's default) takes the published walk from
//! a start that breaks a row and the default walk from a start that meets every row (ADR 0302,
//! Local-MIP chooses its walk by its start).
//!
//! **Cost.** Scoring a move reads the column's rows. All of it is charged in nonzero visits:
//! a search stops after a budget of passes over the model's nonzeros, a smaller one since it
//! last improved, or a smaller one still before its first feasible point ([`Budget`]). Nothing is allocated per step.

use crate::lp::{Model, Sense};

use crate::mip::fj::FjStop;
use crate::mip::propagate::RowView;
use crate::mip::prune::PruneRule;

/// The work budget of one search, in passes over the model's nonzeros. Provisional, not fitted.
pub const PASSES: f64 = 2048.0;

/// The work allowed since the search last improved, in passes over the nonzeros. Provisional,
/// not fitted.
pub const STALL_PASSES: f64 = 512.0;

/// The work a search from a start that breaks a row may spend before its first point that
/// meets every row, in passes over the nonzeros. Provisional, not fitted.
pub const FIRST_PASSES: f64 = 128.0;

/// The work the search from every column's bound nearest zero may spend, in all, before its
/// first point and since it last improved, in passes over the nonzeros: what the published walk
/// needs to reach a first point where one is hard to find. Taken from the mechanism, not fitted
/// (ADR 0299, Local-MIP takes the published walk by default).
pub const FIRST_SEARCH_PASSES: f64 = 8192.0;

/// The least work a search may spend, in nonzero visits.
pub const WORK_FLOOR: u64 = 4_000_000;

/// A search's work budget, in passes over the model's nonzeros; each is at least
/// [`WORK_FLOOR`] visits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budget {
    /// All of the search's work ([`PASSES`] by default).
    pub passes: f64,
    /// The work since the search last improved ([`STALL_PASSES`] by default).
    pub stall_passes: f64,
    /// The work before the first point that meets every row ([`FIRST_PASSES`] by default).
    pub first_passes: f64,
    /// Score moves on the rows alone until the search holds a point that meets every row, and
    /// add the objective's term only from then on. Off, the objective's weight counts from the
    /// start. Not a work budget, but read with it.
    pub feasible_first: bool,
    /// At a local optimum, the escape step forbids only the reverse of the move just taken, as
    /// the published method does, so it always moves when a candidate exists. Off, the escape
    /// keeps every column's tabu, and a step whose candidates are all tabu moves nothing.
    pub escape_last: bool,
    /// Which walk the search takes.
    pub walk: Walk,
}

/// The walk a search takes: how a move is scored and which moves a step samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Walk {
    /// The default walk.
    #[default]
    Default,
    /// Local-MIP 2.0's walk (module docs).
    Published,
    /// Local-MIP 2.0's walk from a start that breaks a row, the default walk from a start that
    /// meets every row: the published walk reaches first points the default one does not, and the
    /// default one improves more from a feasible point on some models where they differ.
    ByStart,
}

impl Walk {
    /// Whether a search from a start that breaks a row (`start_breaks_a_row`) takes the
    /// published walk.
    #[must_use]
    pub fn published_from(self, start_breaks_a_row: bool) -> bool {
        match self {
            Walk::Default => false,
            Walk::Published => true,
            Walk::ByStart => start_breaks_a_row,
        }
    }
}

impl Default for Budget {
    fn default() -> Self {
        Budget {
            passes: PASSES,
            stall_passes: STALL_PASSES,
            first_passes: FIRST_PASSES,
            feasible_first: false,
            escape_last: false,
            walk: Walk::Default,
        }
    }
}

/// The work between two points handed to the caller, in passes over the nonzeros: improvements
/// come in runs, and the caller verifies each point it is handed. Provisional, not fitted.
pub const OFFER_PASSES: f64 = 64.0;

/// The sampling seed, so a model gives the same search every run.
pub const SEED: u64 = 0x10ca_1e5e_a4c4_0b1d;

/// Violated rows sampled per step, and the tight moves scored over them. Provisional, not
/// fitted.
const VIOLATED_ROWS: usize = 12;
const VIOLATED_MOVES: usize = 192;

/// Satisfied rows sampled per step, and the tight moves scored over them. Provisional, not
/// fitted.
const SATISFIED_ROWS: usize = 20;
const SATISFIED_MOVES: usize = 100;

/// Cost columns sampled for breakthrough moves, and binary columns sampled for flips, per step.
/// Provisional, not fitted.
const BREAK_MOVES: usize = 32;
const FLIP_MOVES: usize = 20;

/// Moves scored at a local optimum over the one random violated row. Provisional, not fitted.
const ESCAPE_MOVES: usize = 150;

/// The published walk's samples (Local-MIP 2.0's defaults): violated rows and the tight moves
/// scored over them, satisfied rows and their tight moves, easy-move columns, and the moves
/// scored at a local optimum over the one random violated row.
const PUB_VIOLATED_ROWS: usize = 10;
const PUB_VIOLATED_MOVES: usize = 2250;
const PUB_SATISFIED_ROWS: usize = 1;
const PUB_SATISFIED_MOVES: usize = 80;
const PUB_EASY: usize = 5;
const PUB_ESCAPE_MOVES: usize = 250;

/// The published walk's tabu: `PUB_TABU_BASE` plus up to `PUB_TABU_SPREAD − 1` steps, four to
/// ten (Local-MIP 2.0's defaults).
const PUB_TABU_BASE: u64 = 3;
const PUB_TABU_SPREAD: usize = 7;

/// The probability that a local optimum lowers the weights instead of raising them. The
/// published method's value.
const SMOOTH: f64 = 0.0003;

/// A column that moved may not move back for `TABU_BASE` plus up to `TABU_SPREAD − 1` steps.
/// The published method's values.
const TABU_BASE: u64 = 3;
const TABU_SPREAD: usize = 10;

/// How close two values must be to count as one.
const SAME: f64 = 1e-9;

/// Sweeps over the cost columns one lift pass may take. A pass ends at the first sweep that
/// moves no column, and after this many sweeps in any case: two continuous cost columns that
/// make room for each other along a row they share slide a step a sweep through their whole
/// box, and a pass that waited for them to stop would never return on a wide box. The search
/// reads its budget between passes, so a slide ends there. A safety cap, not fitted.
const LIFT_SWEEPS: usize = 4;

/// What one search did.
#[derive(Debug, Default)]
pub struct LocalOutcome {
    /// Why it ended: [`FjStop::Work`] when its budget or its stall ran out, [`FjStop::Stopped`]
    /// when the caller asked.
    pub stop: FjStop,
    /// Steps taken, moves made (lift moves included) and local optima met.
    pub steps: u64,
    pub moves: u64,
    pub weight_steps: u64,
    /// Points found that beat the best before them, the start's when it meets every row.
    pub improvements: u64,
    /// Nonzero visits spent.
    pub work: u64,
    /// The best point found, when any beat the start; not yet verified.
    pub point: Option<Vec<f64>>,
}

/// The search's state over one model.
struct Search<'a> {
    lp: &'a Model,
    rows: &'a RowView,
    rule: &'a PruneRule,
    /// The relative step a better point must gain where the rule has no lattice.
    min_step: f64,
    /// Each column's cost in key space (negated when maximising) and whether it is integer.
    cost: Vec<f64>,
    integer: Vec<bool>,
    /// The columns with a nonzero cost, and the binary columns.
    cost_cols: Vec<u32>,
    binaries: Vec<u32>,
    /// Each row's sides loosened by the tolerance (a row is violated outside them) and tightened
    /// by it (a row holds with slack inside them).
    lo_out: Vec<f64>,
    hi_out: Vec<f64>,
    lo_in: Vec<f64>,
    hi_in: Vec<f64>,
    x: Vec<f64>,
    lhs: Vec<f64>,
    /// The objective in key space, its constant included: lower is better.
    key: f64,
    weight: Vec<f64>,
    obj_weight: f64,
    /// The violated rows, and each row's position among them (`usize::MAX` when it holds).
    violated: Vec<u32>,
    at: Vec<usize>,
    /// The step before which each column may not move up, and may not move down.
    up_from: Vec<u64>,
    down_from: Vec<u64>,
    /// Whether a feasible point is known, its key, and the key a better point must reach.
    has_best: bool,
    best_key: f64,
    target: f64,
    /// The best move scored this step: its column (`usize::MAX` for none), value, and score.
    pick: usize,
    pick_value: f64,
    pick_score: (f64, f64),
    /// What one pass of lift moves costs, and the work at the last pass.
    lift_cost: u64,
    lifted_at: u64,
    step: u64,
    work: u64,
    /// [`Budget::feasible_first`].
    feasible_first: bool,
    /// [`Budget::escape_last`], whether the step is escaping a local optimum, and the last
    /// move taken: its column (`usize::MAX` before the first) and whether it went up.
    escape_last: bool,
    escaping: bool,
    last_col: usize,
    last_up: bool,
    rng: u64,
    /// Whether the search takes [`Walk::Published`]; then `weight` holds each row's upper side's
    /// weight and `weight_lo` its lower side's.
    published: bool,
    weight_lo: Vec<f64>,
    /// The step each column last moved at, and that of the step's best move so far.
    moved_at: Vec<u64>,
    pick_age: u64,
}

impl<'a> Search<'a> {
    fn new(
        lp: &'a Model,
        rows: &'a RowView,
        rule: &'a PruneRule,
        feas_tol: f64,
        min_step: f64,
        seed: u64,
        start: &[f64],
    ) -> Self {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        let dir = if lp.sense == Sense::Minimize {
            1.0
        } else {
            -1.0
        };
        // Half the verification tolerance, so a point the search accepts passes verification.
        let tol = 0.5 * feas_tol;
        let integer: Vec<bool> = (0..n).map(|j| lp.is_integer(j)).collect();
        let x: Vec<f64> = (0..n)
            .map(|j| {
                let v = start[j].max(lp.col_lower[j]).min(lp.col_upper[j]);
                if integer[j] { v.round() } else { v }
            })
            .collect();
        let cost: Vec<f64> = lp.obj.iter().map(|&c| dir * c).collect();
        let cost_cols: Vec<u32> = (0..n)
            .filter(|&j| cost[j] != 0.0)
            .map(|j| j as u32)
            .collect();
        let binaries: Vec<u32> = (0..n)
            .filter(|&j| integer[j] && lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0)
            .map(|j| j as u32)
            .collect();
        // A side moved by the tolerance; an infinite side stays where it is.
        let shifted = |side: f64, way: f64| {
            if side.is_finite() {
                side + way * tol * side.abs().max(1.0)
            } else {
                side
            }
        };
        let lift_cost = cost_cols
            .iter()
            .map(|&j| (lp.col_ptr[j as usize + 1] - lp.col_ptr[j as usize]) as u64 + 1)
            .sum();
        let mut s = Search {
            lp,
            rows,
            rule,
            min_step,
            cost,
            integer,
            cost_cols,
            binaries,
            lo_out: lp.row_lower.iter().map(|&b| shifted(b, -1.0)).collect(),
            hi_out: lp.row_upper.iter().map(|&b| shifted(b, 1.0)).collect(),
            lo_in: lp.row_lower.iter().map(|&b| shifted(b, 1.0)).collect(),
            hi_in: lp.row_upper.iter().map(|&b| shifted(b, -1.0)).collect(),
            x,
            lhs: vec![0.0; m],
            key: 0.0,
            weight: vec![1.0; m],
            obj_weight: 1.0,
            violated: Vec::new(),
            at: vec![usize::MAX; m],
            up_from: vec![0; n],
            down_from: vec![0; n],
            has_best: false,
            best_key: f64::INFINITY,
            target: f64::INFINITY,
            pick: usize::MAX,
            pick_value: 0.0,
            pick_score: (0.0, 0.0),
            lift_cost,
            lifted_at: 0,
            step: 0,
            work: 0,
            rng: seed | 1,
            feasible_first: false,
            escape_last: false,
            escaping: false,
            last_col: usize::MAX,
            last_up: false,
            published: false,
            weight_lo: Vec::new(),
            moved_at: Vec::new(),
            pick_age: 0,
        };
        s.recompute();
        s
    }

    /// Row activities, the key and the violated rows from the point, from scratch.
    fn recompute(&mut self) {
        let lp = self.lp;
        self.lhs.fill(0.0);
        let mut z = lp.obj_offset;
        for (j, &xj) in self.x.iter().enumerate() {
            z += lp.obj[j] * xj;
            if xj != 0.0 {
                for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    self.lhs[lp.row_idx[p]] += lp.val[p] * xj;
                }
            }
        }
        self.key = if lp.sense == Sense::Minimize { z } else { -z };
        self.work += lp.col_ptr[lp.num_cols()] as u64;
        for i in 0..lp.num_rows() {
            self.mark(i);
        }
    }

    /// How far activity `a` leaves row `i` violated: 0 when the row holds within the tolerance.
    #[inline]
    fn excess(&self, i: usize, a: f64) -> f64 {
        if a < self.lo_out[i] {
            self.lp.row_lower[i] - a
        } else if a > self.hi_out[i] {
            a - self.lp.row_upper[i]
        } else {
            0.0
        }
    }

    /// Keep the violated list in step with row `i`'s activity.
    #[inline]
    fn mark(&mut self, i: usize) {
        let bad = self.excess(i, self.lhs[i]) > 0.0;
        let pos = self.at[i];
        if bad && pos == usize::MAX {
            self.at[i] = self.violated.len();
            self.violated.push(i as u32);
        } else if !bad && pos != usize::MAX {
            let last = *self.violated.last().expect("a marked row is listed");
            self.violated.swap_remove(pos);
            if pos < self.violated.len() {
                self.at[last as usize] = pos;
            }
            self.at[i] = usize::MAX;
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

    /// The key a point must reach to count as better than one at `best`.
    fn target_under(&self, best: f64) -> f64 {
        let eps = 1e-9 * best.abs().max(1.0);
        (self.rule.cutoff(best) - eps).min(best - self.min_step * best.abs().max(1.0))
    }

    /// Whether the point's key is at or below the target.
    #[inline]
    fn beats_best(&self) -> bool {
        self.key <= self.target + 1e-9 * self.target.abs().max(1.0)
    }

    /// The progress score and the bonus of moving column `j` by `d`.
    fn score(&mut self, j: usize, d: f64) -> (f64, f64) {
        if self.published {
            return self.score_published(j, d);
        }
        let lp = self.lp;
        let dk = self.cost[j] * d;
        // Before its first feasible point the search may read the rows alone.
        let rows_only = self.feasible_first && !self.has_best;
        let mut progress = if rows_only {
            0.0
        } else if dk < 0.0 {
            self.obj_weight
        } else if dk > 0.0 {
            -self.obj_weight
        } else {
            0.0
        };
        let below_best =
            self.has_best && self.key + dk <= self.target + 1e-9 * self.target.abs().max(1.0);
        let mut bonus = if below_best { self.obj_weight } else { 0.0 };
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[p], lp.val[p]);
            if a == 0.0 {
                continue;
            }
            let old = self.lhs[i];
            let new = old + a * d;
            let (was, is) = (self.excess(i, old), self.excess(i, new));
            let w = self.weight[i];
            if was > 0.0 {
                if is == 0.0 {
                    progress += w;
                } else if is < was {
                    progress += 0.5 * w;
                } else if is > was {
                    progress -= 0.5 * w;
                }
            } else if is > 0.0 {
                progress -= w;
            }
            if is == 0.0
                && new > self.lo_in[i]
                && new < self.hi_in[i]
                && (lp.row_lower[i].is_finite() || lp.row_upper[i].is_finite())
            {
                bonus += w;
            }
        }
        self.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64 + 1;
        (progress, bonus)
    }

    /// [`Self::score`] under [`Walk::Published`]: each finite side of a row scored as a row of its
    /// own with its own weight, a change of state counting twice the weight, and the bonus the
    /// objective's alone.
    fn score_published(&mut self, j: usize, d: f64) -> (f64, f64) {
        let lp = self.lp;
        let dk = self.cost[j] * d;
        let rows_only = self.feasible_first && !self.has_best;
        let mut progress = if rows_only || dk == 0.0 {
            0.0
        } else if dk < 0.0 {
            2.0 * self.obj_weight
        } else {
            -2.0 * self.obj_weight
        };
        let below_best =
            self.has_best && self.key + dk <= self.target + 1e-9 * self.target.abs().max(1.0);
        let bonus = if below_best { self.obj_weight } else { 0.0 };
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[p], lp.val[p]);
            if a == 0.0 {
                continue;
            }
            let old = self.lhs[i];
            let new = old + a * d;
            // The upper side's excess `a x − hi` and the lower side's `lo − a x`; a side is
            // violated past its tolerance.
            let sides = [
                (
                    lp.row_upper[i],
                    self.hi_out[i],
                    old - lp.row_upper[i],
                    new - lp.row_upper[i],
                    self.weight[i],
                ),
                (
                    lp.row_lower[i],
                    self.lo_out[i],
                    lp.row_lower[i] - old,
                    lp.row_lower[i] - new,
                    self.weight_lo[i],
                ),
            ];
            for (k, (side, out, g0, g1, w)) in sides.into_iter().enumerate() {
                if !side.is_finite() {
                    continue;
                }
                let slack = if k == 0 { out - side } else { side - out };
                let (was, is) = (g0 > slack, g1 > slack);
                if was && !is {
                    progress += 2.0 * w;
                } else if !was && is {
                    progress -= 2.0 * w;
                } else if was {
                    progress += if g1 < g0 { w } else { -w };
                }
            }
        }
        self.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64 + 1;
        (progress, bonus)
    }

    /// Score the move of column `j` to `value` and keep it when it is the step's best so far.
    fn consider(&mut self, j: usize, value: f64) {
        let d = value - self.x[j];
        if d.abs() <= SAME || !d.is_finite() {
            return;
        }
        if self.escaping {
            // The escape forbids only the way back of the move just taken.
            if j == self.last_col && (d > 0.0) != self.last_up {
                return;
            }
        } else {
            let from = if d > 0.0 {
                self.up_from[j]
            } else {
                self.down_from[j]
            };
            if self.step < from {
                return;
            }
        }
        let s = self.score(j, d);
        // The published walk breaks a tie on the bonus by age: the column that moved longest ago.
        let age = if self.published { self.moved_at[j] } else { 0 };
        if self.pick == usize::MAX
            || s.0 > self.pick_score.0
            || (s.0 == self.pick_score.0 && s.1 > self.pick_score.1)
            || (self.published
                && s.0 == self.pick_score.0
                && s.1 == self.pick_score.1
                && age < self.pick_age)
        {
            self.pick = j;
            self.pick_value = value;
            self.pick_score = s;
            self.pick_age = age;
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.pick = usize::MAX;
        self.pick_score = (0.0, 0.0);
        self.pick_age = u64::MAX;
    }

    #[inline]
    fn positive(&self) -> bool {
        self.pick != usize::MAX && self.pick_score.0 > 0.0
    }

    /// Column `j` moved by `d`, rounded for an integer column and clipped to its bounds. A
    /// `repair` rounds away from the column's value, so the move reaches at least `d`; otherwise
    /// it rounds toward it, so the move stays within `d`.
    #[inline]
    fn moved(&self, j: usize, d: f64, repair: bool) -> f64 {
        let mut v = self.x[j] + d;
        if self.integer[j] {
            v = if (d > 0.0) == repair {
                (v - SAME).ceil()
            } else {
                (v + SAME).floor()
            };
        }
        v.max(self.lp.col_lower[j]).min(self.lp.col_upper[j])
    }

    /// The tight moves of up to `cap` columns of row `i`: toward the violated side when the row
    /// is violated, toward each finite side when it holds.
    fn tight_moves(&mut self, i: usize, cap: usize) {
        let rows = self.rows;
        let (cols, vals) = rows.row(i);
        let len = cols.len();
        if len == 0 {
            return;
        }
        let take = len.min(cap.max(1));
        let from = if len > take { self.below(len) } else { 0 };
        let a_i = self.lhs[i];
        let (lo, hi) = (self.lp.row_lower[i], self.lp.row_upper[i]);
        let violated = self.at[i] != usize::MAX;
        for t in 0..take {
            let p = (from + t) % len;
            let (j, a) = (cols[p] as usize, vals[p]);
            if violated {
                let gap = if a_i > hi { hi - a_i } else { lo - a_i };
                let v = self.moved(j, gap / a, true);
                self.consider(j, v);
            } else {
                for side in [lo, hi] {
                    if side.is_finite() && side != a_i {
                        let v = self.moved(j, (side - a_i) / a, false);
                        self.consider(j, v);
                    }
                }
            }
        }
    }

    /// Tight moves over a sample of the violated rows.
    fn violated_moves(&mut self) {
        let (sample, moves) = if self.published {
            (PUB_VIOLATED_ROWS, PUB_VIOLATED_MOVES)
        } else {
            (VIOLATED_ROWS, VIOLATED_MOVES)
        };
        let count = self.violated.len();
        let rows = count.min(sample);
        let cap = moves / rows;
        for t in 0..rows {
            let k = if count > sample { self.below(count) } else { t };
            let i = self.violated[k] as usize;
            self.tight_moves(i, cap);
        }
    }

    /// Tight moves over a sample of the satisfied rows.
    fn satisfied_moves(&mut self) {
        let m = self.lp.num_rows();
        if m == 0 {
            return;
        }
        let (sample, moves) = if self.published {
            (PUB_SATISFIED_ROWS, PUB_SATISFIED_MOVES)
        } else {
            (SATISFIED_ROWS, SATISFIED_MOVES)
        };
        let cap = moves / sample;
        for _ in 0..sample {
            let i = self.below(m);
            if self.at[i] == usize::MAX {
                self.tight_moves(i, cap);
            }
        }
    }

    /// Breakthrough moves over up to `cap` cost columns, when a feasible point is known and the
    /// current point is not already below the target.
    fn break_moves(&mut self, cap: usize) {
        if !self.has_best || self.beats_best() || self.cost_cols.is_empty() {
            return;
        }
        let need = self.target - self.key;
        let len = self.cost_cols.len();
        let take = len.min(cap);
        let from = if len > take { self.below(len) } else { 0 };
        for t in 0..take {
            let j = self.cost_cols[(from + t) % len] as usize;
            let v = self.moved(j, need / self.cost[j], true);
            self.consider(j, v);
        }
    }

    /// Flips of a sample of the binary columns.
    fn flip_moves(&mut self) {
        let len = self.binaries.len();
        if len == 0 {
            return;
        }
        for _ in 0..FLIP_MOVES.min(len) {
            let k = self.below(len);
            let j = self.binaries[k] as usize;
            let v = 1.0 - self.x[j];
            self.consider(j, v);
        }
    }

    /// Easy moves of a few random columns: each to the value of its box nearest zero, to each
    /// nonzero finite bound, and a continuous column with a finite box to its middle.
    fn easy_moves(&mut self) {
        let n = self.lp.num_cols();
        if n == 0 {
            return;
        }
        for _ in 0..PUB_EASY {
            let j = self.below(n);
            let (lo, hi) = (self.lp.col_lower[j], self.lp.col_upper[j]);
            self.work += 1;
            if lo >= hi {
                continue;
            }
            self.consider(j, 0.0f64.max(lo).min(hi));
            if !self.integer[j] && lo.is_finite() && hi.is_finite() {
                self.consider(j, 0.5 * (lo + hi));
            }
            if lo.is_finite() && lo < 0.0 {
                self.consider(j, lo);
            }
            if hi.is_finite() && hi > 0.0 {
                self.consider(j, hi);
            }
        }
    }

    /// Move column `j` to `value` and keep the activities, the key and the violated rows in step.
    fn set(&mut self, j: usize, value: f64) {
        let lp = self.lp;
        let d = value - self.x[j];
        self.x[j] = value;
        self.key += self.cost[j] * d;
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[p], lp.val[p]);
            if a != 0.0 {
                self.lhs[i] += a * d;
                self.mark(i);
            }
        }
        self.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64 + 1;
    }

    /// Take the step's best move, and forbid the column's way back for a few steps.
    fn take(&mut self) {
        let (j, value) = (self.pick, self.pick_value);
        let up = value > self.x[j];
        self.set(j, value);
        self.last_col = j;
        self.last_up = up;
        let until = if self.published {
            self.moved_at[j] = self.step;
            self.step + 1 + PUB_TABU_BASE + self.below(PUB_TABU_SPREAD) as u64
        } else {
            self.step + 1 + TABU_BASE + self.below(TABU_SPREAD) as u64
        };
        if up {
            self.down_from[j] = until;
        } else {
            self.up_from[j] = until;
        }
    }

    /// A local optimum: raise the objective's weight when the point is feasible, else every
    /// violated row's; with probability [`SMOOTH`] lower weights instead.
    fn reweigh(&mut self) {
        if self.published {
            // Weights only grow: the violated side of each violated row, or the objective's.
            if self.violated.is_empty() {
                self.obj_weight += 1.0;
            } else {
                for &i in &self.violated {
                    let i = i as usize;
                    if self.lhs[i] < self.lo_out[i] {
                        self.weight_lo[i] += 1.0;
                    } else {
                        self.weight[i] += 1.0;
                    }
                }
                self.work += self.violated.len() as u64;
            }
            return;
        }
        if !self.chance(SMOOTH) {
            if self.violated.is_empty() {
                self.obj_weight += 1.0;
            } else {
                for &i in &self.violated {
                    self.weight[i as usize] += 1.0;
                }
                self.work += self.violated.len() as u64;
            }
            return;
        }
        if self.has_best && self.key < self.best_key && self.obj_weight > 0.0 {
            self.obj_weight -= 1.0;
        }
        for (w, &pos) in self.weight.iter_mut().zip(&self.at) {
            if pos == usize::MAX && *w > 0.0 {
                *w -= 1.0;
            }
        }
        self.work += self.weight.len() as u64;
    }

    /// One step: score a sample of moves and take one. Returns whether the step met a local
    /// optimum and whether a column moved.
    fn advance(&mut self) -> (bool, bool) {
        self.step += 1;
        self.work += 1;
        self.clear();
        if !self.violated.is_empty() {
            self.violated_moves();
        }
        self.break_moves(BREAK_MOVES);
        if self.positive() {
            self.take();
            return (false, true);
        }
        if self.has_best {
            self.clear();
            self.satisfied_moves();
            if self.positive() {
                self.take();
                return (false, true);
            }
        }
        self.clear();
        if self.published {
            self.easy_moves();
        } else {
            self.flip_moves();
        }
        if self.positive() {
            self.take();
            return (false, true);
        }
        self.reweigh();
        self.clear();
        self.escaping = self.escape_last || self.published;
        let escape = if self.published {
            PUB_ESCAPE_MOVES
        } else {
            ESCAPE_MOVES
        };
        if !self.violated.is_empty() {
            let k = self.below(self.violated.len());
            let i = self.violated[k] as usize;
            self.tight_moves(i, escape);
        }
        self.break_moves(escape);
        self.escaping = false;
        if self.pick == usize::MAX {
            return (true, false);
        }
        self.take();
        (true, true)
    }

    /// Whether a pass of lift moves is due: always on the start and on a point that already
    /// beats the best, else once the steps since the last pass have cost as much as a pass does.
    fn lift_due(&self) -> bool {
        self.step == 0
            || !self.has_best
            || self.beats_best()
            || self.work - self.lifted_at >= self.lift_cost
    }

    /// Lift moves on a point that meets every row: sweeps over the cost columns until one moves
    /// none, at most [`LIFT_SWEEPS`] of them. Returns the moves taken.
    fn lift(&mut self) -> u64 {
        let lp = self.lp;
        let mut moves = 0;
        for _ in 0..LIFT_SWEEPS {
            let mut moved = false;
            for k in 0..self.cost_cols.len() {
                let j = self.cost_cols[k] as usize;
                let dir = if self.cost[j] > 0.0 { -1.0 } else { 1.0 };
                let mut t = if dir > 0.0 {
                    lp.col_upper[j] - self.x[j]
                } else {
                    self.x[j] - lp.col_lower[j]
                };
                for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    let (i, a) = (lp.row_idx[p], lp.val[p]);
                    if a == 0.0 {
                        continue;
                    }
                    let rate = a * dir;
                    let room = if rate > 0.0 {
                        lp.row_upper[i] - self.lhs[i]
                    } else {
                        self.lhs[i] - lp.row_lower[i]
                    };
                    t = t.min(room.max(0.0) / rate.abs());
                }
                self.work += (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u64 + 1;
                if self.integer[j] {
                    t = (t + SAME).floor();
                }
                if !t.is_finite() || t <= SAME {
                    continue;
                }
                self.set(j, self.x[j] + dir * t);
                moves += 1;
                moved = true;
            }
            if !moved {
                break;
            }
        }
        self.lifted_at = self.work;
        moves
    }

    /// The point becomes the best found: the key a better one must reach falls below it.
    fn keep(&mut self) {
        self.has_best = true;
        self.best_key = self.key;
        self.target = self.target_under(self.key);
    }
}

/// Search `lp` from the point `start` (clipped to the bounds, integer columns rounded) for
/// points better than any it has found, with `rows` the model's row view and `rule` the prune
/// rule of the search the points are for. A start that meets every row is the first best
/// point, and only a point that beats it is returned; from any other start the first point that
/// meets every row is. `min_step` is the relative gain a better point must have where the rule
/// has no lattice. `seed` fixes the sampling, so the same inputs give the same search.
///
/// `offer` is handed the best point so far, at most once per [`OFFER_PASSES`] of work and once
/// more when the search ends with a point it has not handed over. The search ends when `budget`
/// is spent or when `stop` says so: it is read every few hundred steps with the
/// key of the search's best point (`+inf` while it has none), the objective with its constant,
/// negated when maximising.
#[allow(clippy::too_many_arguments)]
pub fn local_mip(
    lp: &Model,
    rows: &RowView,
    rule: &PruneRule,
    start: &[f64],
    feas_tol: f64,
    min_step: f64,
    seed: u64,
    budget: Budget,
    offer: &mut dyn FnMut(&[f64]),
    stop: &dyn Fn(f64) -> bool,
) -> LocalOutcome {
    let mut out = LocalOutcome::default();
    let nnz = rows.nnz() as f64;
    let visits = |passes: f64| ((passes * nnz) as u64).max(WORK_FLOOR);
    let (total, stall, first) = (
        visits(budget.passes),
        visits(budget.stall_passes),
        visits(budget.first_passes),
    );
    let offer_gap = (OFFER_PASSES * nnz) as u64;
    let mut s = Search::new(lp, rows, rule, feas_tol, min_step, seed, start);
    s.feasible_first = budget.feasible_first;
    s.escape_last = budget.escape_last;
    if budget.walk.published_from(!s.violated.is_empty()) {
        s.published = true;
        s.weight_lo = vec![1.0; lp.num_rows()];
        s.moved_at = vec![0; lp.num_cols()];
    }
    if s.violated.is_empty() {
        if s.cost_cols.is_empty() {
            // Nothing can beat a feasible start on a model with no objective.
            out.stop = FjStop::Work;
            out.work = s.work;
            return out;
        }
        s.keep();
    }
    let mut improved_at = s.work;
    let mut fewest = s.violated.len();
    // Whether the best point is yet to be handed over, and the work at the last hand-over.
    let (mut pending, mut offered_at) = (false, 0u64);
    loop {
        if s.violated.is_empty() {
            if s.lift_due() {
                out.moves += s.lift();
            }
            if !s.has_best || s.beats_best() {
                // The activities were kept by increments; a point is kept on exact ones.
                s.recompute();
                if s.violated.is_empty() && (!s.has_best || s.beats_best()) {
                    s.keep();
                    out.improvements += 1;
                    match &mut out.point {
                        Some(p) => p.copy_from_slice(&s.x),
                        None => out.point = Some(s.x.clone()),
                    }
                    improved_at = s.work;
                    pending = true;
                }
            }
        } else if !s.has_best && s.violated.len() < fewest {
            fewest = s.violated.len();
            improved_at = s.work;
        }
        if pending
            && (offered_at == 0 || s.work - offered_at >= offer_gap)
            && let Some(point) = &out.point
        {
            offer(point);
            (pending, offered_at) = (false, s.work);
        }
        if s.work >= total || s.work - improved_at >= stall || (!s.has_best && s.work >= first) {
            out.stop = FjStop::Work;
            break;
        }
        if out.steps.is_multiple_of(256) && stop(s.best_key) {
            out.stop = FjStop::Stopped;
            break;
        }
        out.steps += 1;
        let (optimum, moved) = s.advance();
        out.weight_steps += u64::from(optimum);
        out.moves += u64::from(moved);
    }
    if pending && let Some(point) = &out.point {
        offer(point);
    }
    out.work = s.work;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::mip::incumbent;
    use crate::model::ModelBuilder;

    fn search(lp: &Model, rule: &PruneRule, start: &[f64], passes: f64) -> LocalOutcome {
        local_mip(
            lp,
            &RowView::new(lp),
            rule,
            start,
            1e-6,
            1e-4,
            SEED,
            Budget {
                passes,
                ..Budget::default()
            },
            &mut |_| {},
            &|_| false,
        )
    }

    fn objective(lp: &Model, x: &[f64]) -> f64 {
        lp.obj_offset + lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>()
    }

    /// `min Σ x` over `n` binaries with a cover row `x_j + x_{j+1} ≥ 1` for each neighbouring
    /// pair around a ring: the optimum takes every other column.
    fn ring_cover(n: usize) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        for j in 0..n {
            b.add_constraint(
                format!("r{j}"),
                &[(v[j], 1.0), (v[(j + 1) % n], 1.0)],
                1.0,
                f64::INFINITY,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// `min z` with `z ≥ Σ_{j in group g} load_j · x_j` for each of three groups and every item
    /// in exactly one group: a makespan model, its cost on one continuous column.
    fn makespan(loads: &[f64]) -> Model {
        let mut b = ModelBuilder::new();
        let z = b.add_var("z", 1.0, 0.0, f64::INFINITY);
        let x: Vec<Vec<_>> = (0..loads.len())
            .map(|j| {
                (0..3)
                    .map(|g| b.add_var(format!("x{j}_{g}"), 0.0, 0.0, 1.0))
                    .collect()
            })
            .collect();
        for (j, xs) in x.iter().enumerate() {
            let row: Vec<_> = xs.iter().map(|&v| (v, 1.0)).collect();
            b.add_constraint(format!("one{j}"), &row, 1.0, 1.0);
        }
        for g in 0..3 {
            let mut row = vec![(z, 1.0)];
            row.extend(x.iter().zip(loads).map(|(xs, &l)| (xs[g], -l)));
            b.add_constraint(format!("load{g}"), &row, 0.0, f64::INFINITY);
        }
        let mut lp = b.build().unwrap();
        let mut types = vec![VarType::Binary; lp.num_cols()];
        types[0] = VarType::Continuous;
        lp.col_type = types;
        lp
    }

    /// From all zeros no row of the ring holds: tight moves reach a cover, and the search then
    /// improves it to the optimum, every other column.
    /// Before its first feasible point a search with `feasible_first` scores a move on the rows
    /// alone: setting `x0` repairs the cover row whatever it costs, so its progress is the row's
    /// weight; without it the objective's weight takes that back.
    #[test]
    fn a_feasible_first_search_scores_the_rows_alone_before_its_first_point() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x0, 1.0), (x1, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let rows = RowView::new(&lp);
        let rule = PruneRule::for_model(&lp);
        for (first, want) in [(false, 0.0), (true, 1.0)] {
            let mut s = Search::new(&lp, &rows, &rule, 1e-6, 1e-4, SEED, &[0.0, 0.0]);
            s.feasible_first = first;
            assert!(!s.has_best);
            assert_eq!(s.score(0, 1.0).0, want, "feasible_first {first}");
        }
    }

    /// The published walk scores each side of a row with its own weight. On `x0 + x1 = 1` at
    /// `x0 = x1 = 1`, the move of `x0` by −2 to −1 leaves the row violated below by as much as it
    /// was above: the default walk scores no progress, the published one gains the upper side's
    /// weight twice and loses the lower side's twice.
    #[test]
    fn the_published_walk_scores_each_side_of_a_row_with_its_own_weight() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 0.0, -1.0, 1.0);
        let x1 = b.add_var("x1", 0.0, 0.0, 1.0);
        b.add_constraint("eq", &[(x0, 1.0), (x1, 1.0)], 1.0, 1.0);
        let lp = b.build().unwrap();
        let rows = RowView::new(&lp);
        let rule = PruneRule::for_model(&lp);
        let mut s = Search::new(&lp, &rows, &rule, 1e-6, 1e-4, SEED, &[1.0, 1.0]);
        s.feasible_first = true;
        assert_eq!(s.score(0, -2.0).0, 0.0);
        s.published = true;
        s.weight_lo = vec![1.0];
        s.moved_at = vec![0; 2];
        s.weight[0] = 3.0;
        assert_eq!(s.score(0, -2.0).0, 2.0 * 3.0 - 2.0 * 1.0);
        // Moving x0 to 0 satisfies both sides: the upper side's state change counts twice.
        assert_eq!(s.score(0, -1.0).0, 2.0 * 3.0);
    }

    /// The published walk breaks a tie by age: of two moves with the same score and bonus, the
    /// column that moved longest ago is taken.
    #[test]
    fn the_published_walk_breaks_a_tie_by_age() {
        let lp = ring_cover(4);
        let rows = RowView::new(&lp);
        let rule = PruneRule::for_model(&lp);
        let mut s = Search::new(&lp, &rows, &rule, 1e-6, 1e-4, SEED, &[0.0; 4]);
        s.feasible_first = true;
        s.published = true;
        s.weight_lo = vec![1.0; 4];
        s.moved_at = vec![9, 2, 9, 9];
        s.clear();
        for j in 0..4 {
            s.consider(j, 1.0);
        }
        assert_eq!(s.pick, 1);
    }

    /// The published walk reaches the ring cover's optimum, as the default walk does.
    #[test]
    fn the_published_walk_reaches_the_ring_covers_optimum() {
        let lp = ring_cover(12);
        let rule = PruneRule::for_model(&lp);
        let out = local_mip(
            &lp,
            &RowView::new(&lp),
            &rule,
            &[0.0; 12],
            1e-6,
            1e-4,
            SEED,
            Budget {
                walk: Walk::Published,
                feasible_first: true,
                ..Budget::default()
            },
            &mut |_| {},
            &|_| false,
        );
        let x = out.point.expect("a point");
        assert_eq!(objective(&lp, &x), 6.0);
    }

    /// The by-start walk is the published one from a start that breaks a row and the default
    /// one from a start that meets every row; the other two walks ignore the start.
    #[test]
    fn the_by_start_walk_follows_the_start() {
        for (walk, broken, met) in [
            (Walk::ByStart, true, false),
            (Walk::Published, true, true),
            (Walk::Default, false, false),
        ] {
            assert_eq!(
                walk.published_from(true),
                broken,
                "{walk:?} from a broken row"
            );
            assert_eq!(
                walk.published_from(false),
                met,
                "{walk:?} from a feasible start"
            );
        }
    }

    /// The escape with `escape_last` passes over every column's tabu but the way back of the
    /// move just taken; without it a tabu column is no candidate.
    #[test]
    fn the_escape_forbids_only_the_way_back_of_the_last_move() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x0, 1.0), (x1, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let rows = RowView::new(&lp);
        let rule = PruneRule::for_model(&lp);
        let mut s = Search::new(&lp, &rows, &rule, 1e-6, 1e-4, SEED, &[0.0, 0.0]);
        // Both columns tabu upward for many steps; column 1 last moved down.
        s.up_from = vec![u64::MAX; 2];
        s.last_col = 1;
        s.last_up = false;
        for (escaping, col, want) in [(false, 0, usize::MAX), (true, 0, 0), (true, 1, usize::MAX)] {
            s.clear();
            s.escaping = escaping;
            s.consider(col, 1.0);
            assert_eq!(s.pick, want, "escaping {escaping}, column {col}");
        }
        // Down from 1 is not column 1's way back, so the escape takes it.
        s.x[1] = 1.0;
        s.clear();
        s.escaping = true;
        s.down_from = vec![u64::MAX; 2];
        s.last_up = true;
        s.consider(1, 0.0);
        assert_eq!(s.pick, usize::MAX, "the way back of an upward move");
        s.last_up = false;
        s.clear();
        s.consider(1, 0.0);
        assert_eq!(s.pick, 1, "down after a downward move");
    }

    #[test]
    fn a_cover_is_found_and_improved_to_the_optimum() {
        let lp = ring_cover(12);
        let rule = PruneRule::for_model(&lp);
        let out = search(&lp, &rule, &[0.0; 12], 64.0);
        let x = out.point.expect("a cover");
        assert!(incumbent::verify(&lp, &x, 1e-6, 1e-6).is_some());
        assert!((objective(&lp, &x) - 6.0).abs() < 1e-9, "{x:?}");
        assert!(out.improvements >= 1);
    }

    /// From a feasible start only a strictly better point is returned: the full cover improves,
    /// the optimum does not.
    #[test]
    fn only_a_point_better_than_a_feasible_start_is_returned() {
        let lp = ring_cover(12);
        let rule = PruneRule::for_model(&lp);
        let out = search(&lp, &rule, &[1.0; 12], 64.0);
        let x = out.point.expect("a better cover");
        assert!((objective(&lp, &x) - 6.0).abs() < 1e-9);
        let optimum: Vec<f64> = (0..12).map(|j| f64::from(j % 2 == 0)).collect();
        let out = search(&lp, &rule, &optimum, 64.0);
        assert!(out.point.is_none());
        assert_eq!(out.improvements, 0);
    }

    /// Lift moves alone: `min x + y` under `x + y ≥ 3` from (10, 10). The start is feasible, and
    /// one pass of lift moves spends the row's slack.
    #[test]
    fn lift_moves_spend_the_rows_slack_on_the_objective() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 10.0);
        let y = b.add_var("y", 1.0, 0.0, 10.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 3.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 2];
        let rule = PruneRule::for_model(&lp);
        let out = search(&lp, &rule, &[10.0, 10.0], 16.0);
        let p = out.point.expect("an improving point");
        assert_eq!(p[0] + p[1], 3.0, "{p:?}");
        assert!(incumbent::verify(&lp, &p, 1e-6, 1e-6).is_some());
    }

    /// Two continuous cost columns that make room for each other: `min a + b` under `a ≥ b` and
    /// `b ≥ a − 1` in a box of ±1000. From (0, 0) each sweep of lift moves lowers `b` by one and
    /// then `a` by one, a thousand sweeps to the box's corner. A lift pass takes a bounded number
    /// of sweeps and returns, so the search reads its budget between passes; a pass that ran
    /// until no column moved would hold the search for the width of the box.
    #[test]
    fn a_lift_pass_ends_while_two_columns_still_slide() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 1.0, -1000.0, 1000.0);
        let c = b.add_var("b", 1.0, -1000.0, 1000.0);
        b.add_constraint("ahead", &[(a, 1.0), (c, -1.0)], 0.0, f64::INFINITY);
        b.add_constraint("near", &[(c, 1.0), (a, -1.0)], -1.0, f64::INFINITY);
        let lp = b.build().unwrap();
        let rows = RowView::new(&lp);
        let rule = PruneRule::for_model(&lp);
        let mut s = Search::new(&lp, &rows, &rule, 1e-6, 1e-4, SEED, &[0.0, 0.0]);
        assert!(s.violated.is_empty(), "the start meets both rows");
        let moves = s.lift();
        assert!(
            moves >= 2 && moves <= 2 * LIFT_SWEEPS as u64,
            "{moves} moves in one pass"
        );
        // The pass stopped on its sweep count, with the columns still able to move.
        assert!(s.x[0] > -1000.0 && s.x[1] > -1000.0, "{:?}", s.x);
        assert!(s.violated.is_empty(), "every move kept both rows");
        // The search as a whole still ends, on its budget, at a point that verifies.
        let out = search(&lp, &rule, &[0.0, 0.0], 16.0);
        let p = out.point.expect("an improving point");
        assert!(incumbent::verify(&lp, &p, 1e-6, 1e-6).is_some(), "{p:?}");
    }

    /// From the empty knapsack, a feasible but worthless start, the search reaches the optimum:
    /// max Σ v·x subject to Σ w·x ≤ 10 over six binaries, whose optimum 17 takes items 1, 3
    /// and 5.
    #[test]
    fn a_knapsack_is_filled_to_its_optimum() {
        let (v, w) = (
            [4.0, 7.0, 3.0, 6.0, 2.0, 4.0],
            [3.0, 5.0, 2.0, 4.0, 3.0, 1.0],
        );
        let mut b = ModelBuilder::new();
        let cols: Vec<_> = (0..6)
            .map(|j| b.add_var(format!("x{j}"), v[j], 0.0, 1.0))
            .collect();
        let row: Vec<_> = cols.iter().zip(w).map(|(&c, w)| (c, w)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.sense = Sense::Maximize;
        lp.col_type = vec![VarType::Binary; 6];
        let rule = PruneRule::for_model(&lp);
        let out = search(&lp, &rule, &[0.0; 6], 64.0);
        assert!(out.improvements >= 1);
        let p = out.point.expect("an improving point");
        let inc = incumbent::verify(&lp, &p, 1e-6, 1e-6).expect("the point verifies");
        assert_eq!(inc.objective, 17.0, "{p:?}");
    }

    /// A makespan model has its cost on a continuous column. With the lattice through implied
    /// integers the target is the next integer makespan, and the search reaches the optimum, the
    /// loads split 10 / 10 / 10; without the lattice it reaches the same point.
    #[test]
    fn a_cost_on_a_continuous_column_is_driven_down_to_the_optimum() {
        let lp = makespan(&[5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 2.0, 1.0]);
        let mut start = vec![0.0; lp.num_cols()];
        // Everything in the first group, makespan 30.
        start[0] = 30.0;
        for j in 0..9 {
            start[1 + 3 * j] = 1.0;
        }
        for rule in [
            PruneRule::with_implied_integers(&lp),
            PruneRule::for_model(&lp),
        ] {
            let out = search(&lp, &rule, &start, 256.0);
            let x = out.point.expect("a better schedule");
            assert!(incumbent::verify(&lp, &x, 1e-6, 1e-6).is_some());
            assert!((objective(&lp, &x) - 10.0).abs() < 1e-6, "{}", x[0]);
        }
        assert_eq!(PruneRule::with_implied_integers(&lp).granularity, 1.0);
    }

    /// Every point the search returns verifies on the model and beats a feasible start, over
    /// random covering and packing mixes with general integers and a continuous column.
    #[test]
    fn every_point_it_returns_verifies_and_improves() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = |k: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % k
        };
        let mut returned = 0;
        for case in 0..40 {
            let n = 6 + draw(6) as usize;
            let mut b = ModelBuilder::new();
            let v: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("x{j}"), 1.0 + draw(5) as f64, 0.0, 4.0))
                .collect();
            for r in 0..n {
                let mut terms = Vec::new();
                for &col in &v {
                    if draw(3) == 0 {
                        terms.push((col, 1.0 + draw(3) as f64));
                    }
                }
                if terms.is_empty() {
                    continue;
                }
                let need = 1.0 + draw(4) as f64;
                b.add_constraint(format!("r{r}"), &terms, need, f64::INFINITY);
            }
            let mut lp = b.build().unwrap();
            let mut types = vec![VarType::Integer; n];
            types[n - 1] = VarType::Continuous;
            lp.col_type = types;
            let rule = PruneRule::for_model(&lp);
            // Every column at its upper bound meets every covering row.
            let start = vec![4.0; n];
            let out = search(&lp, &rule, &start, 32.0);
            if let Some(x) = out.point {
                returned += 1;
                assert!(
                    incumbent::verify(&lp, &x, 1e-6, 1e-6).is_some(),
                    "case {case}"
                );
                assert!(objective(&lp, &x) < objective(&lp, &start), "case {case}");
            }
        }
        assert!(returned >= 30, "improved {returned} of 40");
    }

    /// The same inputs give the same search, and a search told to stop stops at once.
    #[test]
    fn the_search_is_repeatable_and_stops_when_told() {
        let lp = ring_cover(30);
        let rule = PruneRule::for_model(&lp);
        let (a, b) = (
            search(&lp, &rule, &[0.0; 30], 8.0),
            search(&lp, &rule, &[0.0; 30], 8.0),
        );
        assert_eq!((a.steps, a.moves, a.work), (b.steps, b.moves, b.work));
        assert_eq!(a.point, b.point);
        let rows = RowView::new(&lp);
        let out = local_mip(
            &lp,
            &rows,
            &rule,
            &[0.0; 30],
            1e-6,
            1e-4,
            SEED,
            Budget::default(),
            &mut |_| {},
            &|_| true,
        );
        assert_eq!((out.stop, out.steps), (FjStop::Stopped, 0));
    }

    /// Every point handed to the caller beats the one before it, the last one is the search's
    /// best, and the stop reads the best key: `+inf` before the first point of an infeasible
    /// start, and from a feasible one a key no worse than the start's (its first read comes
    /// after the start's lift moves).
    #[test]
    fn points_are_handed_over_in_improving_order_and_the_stop_reads_the_best_key() {
        let lp = ring_cover(12);
        let rule = PruneRule::for_model(&lp);
        let rows = RowView::new(&lp);
        let mut handed: Vec<f64> = Vec::new();
        let first = std::cell::Cell::new(f64::NAN);
        let out = local_mip(
            &lp,
            &rows,
            &rule,
            &[0.0; 12],
            1e-6,
            1e-4,
            SEED,
            Budget::default(),
            &mut |x| handed.push(objective(&lp, x)),
            &|best| {
                if first.get().is_nan() {
                    first.set(best);
                }
                false
            },
        );
        assert_eq!(first.get(), f64::INFINITY);
        assert!(!handed.is_empty());
        assert!(handed.windows(2).all(|w| w[1] < w[0]), "{handed:?}");
        let best = out.point.expect("a cover");
        assert_eq!(*handed.last().unwrap(), objective(&lp, &best));
        let from_feasible = std::cell::Cell::new(f64::NAN);
        local_mip(
            &lp,
            &rows,
            &rule,
            &[1.0; 12],
            1e-6,
            1e-4,
            SEED,
            Budget::default(),
            &mut |_| {},
            &|best| {
                if from_feasible.get().is_nan() {
                    from_feasible.set(best);
                }
                false
            },
        );
        assert!(from_feasible.get() <= 12.0, "{}", from_feasible.get());
    }
}
