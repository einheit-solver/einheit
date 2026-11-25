//! **Domain propagation** — activity-based bound tightening on the linear rows of a node's box
//! (Savelsbergh 1994, *Preprocessing and probing techniques for mixed integer programming
//! problems*; Achterberg 2007, *Constraint Integer Programming*, ch. 7).
//!
//! For a row `L ≤ Σ aⱼxⱼ ≤ U` over the box `lⱼ ≤ xⱼ ≤ uⱼ`, the row's minimum activity is
//! `Σ_{a>0} a·l + Σ_{a<0} a·u` and its maximum the mirror image. Every point of the box that
//! satisfies the row keeps each member inside what the rest of the row leaves it:
//! `aⱼxⱼ ≤ U − (min activity of the others)` and `aⱼxⱼ ≥ L − (max activity of the others)`. A
//! member whose box exceeds that range is tightened — an integer member rounded inward — and a
//! row whose minimum activity already exceeds `U` (or maximum falls short of `L`) proves the box
//! holds no feasible point. A tightened member changes the activities of its other rows, so they
//! are propagated in turn, until nothing tightens or the work cap is spent.
//!
//! **Never remove a feasible point.** Every derived bound carries what the arithmetic can have got
//! wrong, and propagation may tighten less than exact arithmetic would, never more:
//! * activities are summed with Neumaier compensation, infinite contributions counted and never
//!   summed, and a member's residual is read as `(sum − own) + c` — the read that does not cancel
//!   when one term dominates the row;
//! * an **integer** bound is widened before it is rounded inward: by the feasibility tolerance on
//!   the row's side (the one the incumbent check uses), by a relative rounding allowance on
//!   everything summed, and by the integrality tolerance — the widening can only loosen an
//!   integral bound;
//! * a **continuous** bound is applied as derived, unwidened: a widened continuous bound is a
//!   vertex the model does not have, and the LP sits on it (a flow bounded by `10⁻⁶` where the
//!   model forces 0 lets its fixed-charge indicator sit at `10⁻⁷`, integral within tolerance and
//!   rejected by the incumbent check). A continuous bound whose rounding allowance exceeds the
//!   feasibility tolerance is not applied at all, so what it can cut off is within that tolerance;
//! * a bound that would land beyond `±`[`BIG`] is not applied: it cannot help and is exactly where
//!   a residual through a tiny coefficient loses its digits.
//!
//! Infeasibility is decided with the full allowance on both kinds of column, so a box is declared
//! empty only when the proof survives it.
//!
//! **The shape.** Propagation is split so more constraint kinds can join without touching the
//! search loop:
//! * [`NodeBox`] is the node-local bound store and the one sink every tightening goes through
//!   ([`NodeBox::tighten`]), whatever derives it — a linear row, reduced costs, an indicator. It
//!   holds the node's box over every column of the relaxation the nodes solve, keeps the node's
//!   own tightenings (which the search records above the node's children, so the node's LP and
//!   its subtree see them), and logs every changed column for the kinds to react to.
//! * [`Propagate`] is one constraint kind: it reads the changed columns and writes back through
//!   the box. [`LinearRows`] is the first — the model's rows.
//! * [`propagate_row`] and [`activity`] are the linear-row routines, usable on a row that is not
//!   in the LP (a conditional row).
//! * [`Propagator`] is the search's set of kinds over one box, run until none moves it.
//!
//! The box is a copy of the model's bounds plus an undo list, so moving to the next node costs
//! what changed, not the model's width, and a node allocates nothing.

use crate::lp::Model;
use crate::lp::compensated::Compensated;

use crate::mip::conflict::ConflictKind;
use crate::mip::indicator::{IndicatorKind, Sides};
use crate::mip::lexred::{LexOrder, LexPerm, LexRedKind};
use crate::mip::orbital::OrbitalKind;
use crate::mip::orbitope::{OrbitopeKind, PackingOrbitope};

/// Bounds beyond this magnitude are never derived: a residual large enough to produce one came
/// through a tiny coefficient and holds no reliable digits, and such a bound cannot tighten an
/// LP usefully anyway.
pub const BIG: f64 = 1e9;

/// Relative rounding allowance on everything a residual sums: a bound derived from terms of total
/// magnitude `M` may be off by `ROUNDING_REL · M`. A compensated sum is accurate to a few units in
/// the last place of `M` (`~1e-16 · M`); this allows four orders of magnitude more. It widens an
/// integer bound before rounding, and a continuous bound whose allowance exceeds the feasibility
/// tolerance is not applied — so a looser allowance would silently discard the tightenings of
/// every row whose terms run to thousands.
pub const ROUNDING_REL: f64 = 1e-12;

/// A continuous bound moves only when it tightens by at least this share of the column's domain
/// (or of its magnitude, where the domain is unbounded). Integer bounds move by whole units and
/// need no such step. Provisional, a round number: without it a chain of rows can tighten one
/// continuous bound by vanishing amounts for as long as the work cap allows.
pub const CONTINUOUS_STEP: f64 = 0.05;

/// The box proves infeasible: some row cannot be satisfied by any point in it (or an integer
/// column's box holds no integer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Infeasible;

/// The model's rows in compressed-row form, built once per model: `row(i)` lists row `i`'s
/// columns and coefficients. The model stores columns; propagation walks rows.
#[derive(Debug)]
pub struct RowView {
    start: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

impl RowView {
    /// Transpose `lp`'s column-major matrix (zero coefficients dropped).
    #[must_use]
    pub fn new(lp: &Model) -> Self {
        let m = lp.num_rows();
        let mut start = vec![0usize; m + 1];
        for (&i, &a) in lp.row_idx.iter().zip(&lp.val) {
            if a != 0.0 {
                start[i + 1] += 1;
            }
        }
        for i in 0..m {
            start[i + 1] += start[i];
        }
        let nnz = start[m];
        let mut col = vec![0u32; nnz];
        let mut val = vec![0.0f64; nnz];
        let mut fill = start.clone();
        for j in 0..lp.num_cols() {
            let jj = u32::try_from(j).expect("column index outgrew u32");
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let a = lp.val[k];
                if a != 0.0 {
                    let i = lp.row_idx[k];
                    col[fill[i]] = jj;
                    val[fill[i]] = a;
                    fill[i] += 1;
                }
            }
        }
        RowView { start, col, val }
    }

    /// Row `i`'s columns and coefficients.
    #[inline]
    #[must_use]
    pub fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let (s, e) = (self.start[i], self.start[i + 1]);
        (&self.col[s..e], &self.val[s..e])
    }

    /// Nonzeros held.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col.len()
    }
}

/// Tolerances propagation reads: the same two the search verifies incumbents with.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// A row may be violated by this much (absolute, scaled by `max(1, |rhs|)`) and still count
    /// as satisfied.
    pub feas: f64,
    /// A value within this distance of an integer counts as that integer.
    pub int: f64,
}

/// The node-local bound store: the node's box over every column of the model it was built from,
/// the undo list that resets it, the node's own tightenings, and the log of changed columns the
/// constraint kinds react to. Every tightening, from any source, goes through
/// [`tighten`](Self::tighten) (or, for a derived bound with an error allowance,
/// [`propagate_row`]'s rules).
#[derive(Debug)]
pub struct NodeBox {
    base_lo: Vec<f64>,
    base_hi: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    is_int: Vec<bool>,
    /// Columns whose box differs from the model's since the last [`load`](Self::load).
    moved: Vec<u32>,
    moved_mark: Vec<bool>,
    /// Columns tightened since the last load, from any source.
    own: Vec<u32>,
    own_mark: Vec<bool>,
    /// Columns changed (or touched) since the last load, in order; kinds read it from their own
    /// position.
    changed: Vec<u32>,
    /// Loads so far: a kind whose position was taken under another load starts over.
    generation: u64,
    /// Bound changes applied, over the box's life.
    pub tightenings: u64,
    /// Every column whose bound was written since `ExactActivities` last read it, when
    /// `track_dirty` is on; a column may appear more than once.
    dirty: Vec<u32>,
    track_dirty: bool,
    /// The bounds each tightening replaced, `(col, lo, hi)` in write order, when `keep_undo` is
    /// on: [`undo_to`](Self::undo_to) pops back to an earlier box without a load.
    undo: Vec<(u32, f64, f64)>,
    keep_undo: bool,
    /// Every bound move since the last load with what derived it, when `explain` is on
    /// ([`NodeBox::explain`]): what conflict analysis resolves a proof of emptiness through.
    moves: Vec<Move>,
    explain: bool,
    /// The newest move of each column's lower and upper bound, [`NO_MOVE`] when none.
    last_lo: Vec<u32>,
    last_hi: Vec<u32>,
    /// What derives the moves made now ([`NodeBox::set_reason`]).
    reason: u32,
    /// The row that proved the box empty, when a linear or learned row did.
    pub failed: Option<u32>,
}

/// A move derived by nothing conflict analysis can resolve: a branching, a symmetry or
/// reduced-cost fixing, a bound the trail loaded.
pub const NO_REASON: u32 = u32::MAX;

/// A reason with this bit set names a learned row ([`crate::mip::conflict::ConflictKind`]); without
/// it, a row of the model.
pub const LEARNED_REASON: u32 = 1 << 31;

/// No move: a bound that has not moved since the load.
pub const NO_MOVE: u32 = u32::MAX;

/// One bound move: column `col`'s lower or upper bound from `old` to `new`, derived by `reason`,
/// with the column's previous move of the same bound at `prev`.
#[derive(Debug, Clone, Copy)]
pub struct Move {
    pub col: u32,
    pub upper: bool,
    pub old: f64,
    pub new: f64,
    pub prev: u32,
    pub reason: u32,
}

impl NodeBox {
    /// A box over `lp`'s columns, at the model's bounds.
    #[must_use]
    pub fn new(lp: &Model) -> Self {
        let n = lp.num_cols();
        NodeBox {
            base_lo: lp.col_lower.clone(),
            base_hi: lp.col_upper.clone(),
            lo: lp.col_lower.clone(),
            hi: lp.col_upper.clone(),
            is_int: (0..n).map(|j| lp.is_integer(j)).collect(),
            moved: Vec::new(),
            moved_mark: vec![false; n],
            own: Vec::new(),
            own_mark: vec![false; n],
            changed: Vec::new(),
            generation: 0,
            tightenings: 0,
            dirty: Vec::new(),
            track_dirty: false,
            undo: Vec::new(),
            keep_undo: false,
            moves: Vec::new(),
            explain: false,
            last_lo: Vec::new(),
            last_hi: Vec::new(),
            reason: NO_REASON,
            failed: None,
        }
    }

    /// Keep every bound move with what derived it, for conflict analysis
    /// ([`crate::mip::conflict`]). Not kept on a box that keeps an undo trail.
    pub fn explain(&mut self) {
        self.explain = true;
        self.last_lo = vec![NO_MOVE; self.lo.len()];
        self.last_hi = vec![NO_MOVE; self.lo.len()];
    }

    /// Name what derives the moves made from now on: a model row's index, or a learned row's with
    /// [`LEARNED_REASON`] set, or [`NO_REASON`].
    pub fn set_reason(&mut self, reason: u32) {
        self.reason = reason;
    }

    /// The moves since the last load, in order, when [`explain`](Self::explain) is on.
    #[must_use]
    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    /// The newest move of column `j`'s lower (`upper == false`) or upper bound, [`NO_MOVE`] when
    /// none, when [`explain`](Self::explain) is on.
    #[must_use]
    pub fn last_move(&self, j: usize, upper: bool) -> u32 {
        if upper {
            self.last_hi[j]
        } else {
            self.last_lo[j]
        }
    }

    /// Column `j`'s model bounds: those every load starts from.
    #[must_use]
    pub fn global(&self, j: usize) -> (f64, f64) {
        (self.base_lo[j], self.base_hi[j])
    }

    /// Log a move of column `j`'s lower or upper bound from `old`, when explaining.
    fn log_move(&mut self, j: usize, upper: bool, old: f64) {
        if !self.explain || self.keep_undo {
            return;
        }
        let at = u32::try_from(self.moves.len()).expect("moves outgrew u32");
        let last = if upper {
            &mut self.last_hi[j]
        } else {
            &mut self.last_lo[j]
        };
        let prev = *last;
        *last = at;
        let new = if upper { self.hi[j] } else { self.lo[j] };
        self.moves.push(Move {
            col: u32::try_from(j).expect("column index outgrew u32"),
            upper,
            old,
            new,
            prev,
            reason: self.reason,
        });
    }

    /// The current box's lower bounds, one per column.
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        &self.lo
    }

    /// The current box's upper bounds, one per column.
    #[must_use]
    pub fn upper(&self) -> &[f64] {
        &self.hi
    }

    /// Whether column `j` is integer.
    #[must_use]
    pub fn is_integer(&self, j: usize) -> bool {
        self.is_int[j]
    }

    /// Make `[l, h]` column `j`'s model bound: every later [`load`](Self::load) starts from it.
    /// For a caller that establishes bounds valid for the whole search, such as probing, so it
    /// need not replay them as a trail on every load.
    pub fn set_base(&mut self, j: usize, l: f64, h: f64) {
        self.base_lo[j] = l;
        self.base_hi[j] = h;
        self.lo[j] = l;
        self.hi[j] = h;
        self.dirty(j);
    }

    /// Set the box to the model's bounds with `trail` applied — absolute `(col, lo, hi)` bound
    /// changes, in order, later wins — and forget the previous node's own tightenings and change
    /// log. Costs what the previous box changed plus the trail.
    pub fn load(&mut self, trail: &[(usize, f64, f64)]) {
        for &j in &self.moved {
            let j = j as usize;
            self.lo[j] = self.base_lo[j];
            self.hi[j] = self.base_hi[j];
            self.moved_mark[j] = false;
        }
        if self.track_dirty {
            self.dirty.extend_from_slice(&self.moved);
        }
        self.moved.clear();
        for &j in &self.own {
            self.own_mark[j as usize] = false;
        }
        self.own.clear();
        self.changed.clear();
        self.undo.clear();
        for m in &self.moves {
            self.last_lo[m.col as usize] = NO_MOVE;
            self.last_hi[m.col as usize] = NO_MOVE;
        }
        self.moves.clear();
        self.failed = None;
        self.generation += 1;
        for &(j, l, h) in trail {
            self.lo[j] = l;
            self.hi[j] = h;
            self.mark_moved(j);
            self.dirty(j);
        }
    }

    /// Log column `j` as changed without moving its box — the node's own branching change, which
    /// the trail already applied, so the kinds propagate from it.
    pub fn touch(&mut self, j: usize) {
        self.changed
            .push(u32::try_from(j).expect("column index outgrew u32"));
    }

    /// The columns changed since the last load, in order (a column may appear more than once).
    #[must_use]
    pub fn changed(&self) -> &[u32] {
        &self.changed
    }

    /// Loads so far: a kind that read [`changed`](Self::changed) under another load starts over.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Intersect column `j`'s box with `[lo, hi]`, taking the bounds as exact. Integer columns
    /// are rounded inward (within the integrality tolerance); a continuous bound moves only by at
    /// least [`CONTINUOUS_STEP`] of its domain, and a bound beyond `±`[`BIG`] is ignored. A move
    /// is kept as the node's own and logged as changed. `Ok(true)` when the box moved.
    ///
    /// # Errors
    /// [`Infeasible`] when the intersection is empty beyond the feasibility tolerance.
    pub fn tighten(
        &mut self,
        j: usize,
        lo: f64,
        hi: f64,
        tol: Tolerances,
    ) -> Result<bool, Infeasible> {
        let exact = Uncertainty {
            slack: 0.0,
            rounding: 0.0,
        };
        let up = self.tighten_upper(j, hi, exact, tol)?;
        let down = self.tighten_lower(j, lo, exact, tol)?;
        if up || down {
            self.record(j);
        }
        Ok(up || down)
    }

    /// Move column `j`'s box to `[lo, hi]`, which need not lie inside the current one: a repair
    /// move of fix-propagate-repair, which shifts a fixed column's interval instead of undoing it
    /// ([`crate::mip::fixprop`]). Kept on the undo trail, as the node's own, and logged as changed, as a
    /// tightening is. The caller keeps `[lo, hi]` inside the model's bounds and no wider than the
    /// current box, so running exact activities stay valid.
    pub fn shift(&mut self, j: usize, lo: f64, hi: f64) {
        self.save(j);
        self.lo[j] = lo;
        self.hi[j] = hi;
        self.dirty(j);
        self.record(j);
    }

    /// Append the node's own tightenings — every column moved since the last
    /// [`load`](Self::load), with its final box — as absolute `(col, lo, hi)` bound changes.
    pub fn own_tightenings(&self, out: &mut Vec<(usize, f64, f64)>) {
        out.extend(self.own.iter().map(|&j| {
            let j = j as usize;
            (j, self.lo[j], self.hi[j])
        }));
    }

    /// Whether the box has tightenings of its own since the last load.
    #[must_use]
    pub fn has_own(&self) -> bool {
        !self.own.is_empty()
    }

    /// Lower column `j`'s upper bound to `hi`, a bound the true one lies below `hi + u.slack`.
    /// An integer bound is rounded down from `hi + u.slack` (the widening can only loosen it). A
    /// continuous bound takes `hi` itself — a widened continuous bound is a vertex the model does
    /// not have, and the LP would sit on it — and is not taken at all when its rounding error
    /// exceeds the feasibility tolerance. Infeasibility is decided on `hi + u.slack`.
    fn tighten_upper(
        &mut self,
        j: usize,
        hi: f64,
        u: Uncertainty,
        tol: Tolerances,
    ) -> Result<bool, Infeasible> {
        if hi.is_nan() || hi >= self.hi[j] || hi.abs() > BIG {
            return Ok(false);
        }
        let new = if self.is_int[j] {
            (hi + u.slack + tol.int).floor()
        } else if u.rounding > tol.feas * hi.abs().max(1.0) {
            return Ok(false);
        } else {
            hi
        };
        if !self.improves_upper(j, new) {
            return Ok(false);
        }
        self.save(j);
        let lo = self.lo[j];
        let old = self.hi[j];
        if new < lo {
            if self.is_int[j] || hi + u.slack < lo - tol.feas * lo.abs().max(1.0) {
                return Err(Infeasible);
            }
            self.hi[j] = lo;
        } else {
            self.hi[j] = new;
        }
        self.log_move(j, true, old);
        // The box moved: the next load restores it, even when the row that moved it goes on to
        // prove the box empty before the column is recorded as the node's own.
        self.mark_moved(j);
        self.dirty(j);
        Ok(true)
    }

    /// The mirror of [`tighten_upper`](Self::tighten_upper): raise column `j`'s lower bound to
    /// `lo`, a bound the true one lies above `lo − u.slack`.
    fn tighten_lower(
        &mut self,
        j: usize,
        lo: f64,
        u: Uncertainty,
        tol: Tolerances,
    ) -> Result<bool, Infeasible> {
        if lo.is_nan() || lo <= self.lo[j] || lo.abs() > BIG {
            return Ok(false);
        }
        let new = if self.is_int[j] {
            (lo - u.slack - tol.int).ceil()
        } else if u.rounding > tol.feas * lo.abs().max(1.0) {
            return Ok(false);
        } else {
            lo
        };
        if !self.improves_lower(j, new) {
            return Ok(false);
        }
        self.save(j);
        let hi = self.hi[j];
        let old = self.lo[j];
        if new > hi {
            if self.is_int[j] || lo - u.slack > hi + tol.feas * hi.abs().max(1.0) {
                return Err(Infeasible);
            }
            self.lo[j] = hi;
        } else {
            self.lo[j] = new;
        }
        self.log_move(j, false, old);
        // As in `tighten_upper`: the next load restores the box.
        self.mark_moved(j);
        self.dirty(j);
        Ok(true)
    }

    /// Column `j`'s box moved: count it, keep it as the node's own, and log it as changed.
    fn record(&mut self, j: usize) {
        self.tightenings += 1;
        self.mark_moved(j);
        if !self.own_mark[j] {
            self.own_mark[j] = true;
            self.own
                .push(u32::try_from(j).expect("column index outgrew u32"));
        }
        self.touch(j);
    }

    fn improves_upper(&self, j: usize, new: f64) -> bool {
        let h = self.hi[j];
        if self.is_int[j] {
            return new < h;
        }
        if !h.is_finite() {
            return true;
        }
        let l = self.lo[j];
        let scale = if l.is_finite() { h - l } else { h.abs() };
        new < h - CONTINUOUS_STEP * scale.max(1.0)
    }

    fn improves_lower(&self, j: usize, new: f64) -> bool {
        let l = self.lo[j];
        if self.is_int[j] {
            return new > l;
        }
        if !l.is_finite() {
            return true;
        }
        let h = self.hi[j];
        let scale = if h.is_finite() { h - l } else { l.abs() };
        new > l + CONTINUOUS_STEP * scale.max(1.0)
    }

    /// Keep the bounds every tightening replaces from here on, so [`undo_to`](Self::undo_to) can
    /// restore an earlier box of the same load: a constraint solver's trail, for a caller that
    /// steps back one decision at a time instead of reloading the box.
    pub fn keep_undo(&mut self) {
        self.keep_undo = true;
        self.undo.clear();
    }

    /// Stop keeping the undo trail ([`keep_undo`](Self::keep_undo)) and drop it.
    pub fn drop_undo(&mut self) {
        self.keep_undo = false;
        self.undo.clear();
    }

    /// The box as it stands, as a position on the undo trail for [`undo_to`](Self::undo_to).
    #[must_use]
    pub fn undo_mark(&self) -> usize {
        self.undo.len()
    }

    /// Restore the box to what it was at `mark` (an [`undo_mark`](Self::undo_mark) taken under
    /// the same load, with [`keep_undo`](Self::keep_undo) on), every tightening since undone,
    /// latest first. The restored columns stay logged as moved, so the next load still resets
    /// them, and as the node's own.
    pub fn undo_to(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let Some((j, l, h)) = self.undo.pop() else {
                break;
            };
            let j = j as usize;
            self.lo[j] = l;
            self.hi[j] = h;
            self.dirty(j);
        }
    }

    /// Keep column `j`'s bounds on the undo trail before a tightening writes them, when it is on.
    fn save(&mut self, j: usize) {
        if self.keep_undo {
            self.undo.push((
                u32::try_from(j).expect("column index outgrew u32"),
                self.lo[j],
                self.hi[j],
            ));
        }
    }

    /// Log a write to column `j`'s bounds for `ExactActivities`, when it is on.
    fn dirty(&mut self, j: usize) {
        if self.track_dirty {
            self.dirty
                .push(u32::try_from(j).expect("column index outgrew u32"));
        }
    }

    fn mark_moved(&mut self, j: usize) {
        if !self.moved_mark[j] {
            self.moved_mark[j] = true;
            self.moved
                .push(u32::try_from(j).expect("column index outgrew u32"));
        }
    }
}

/// Largest coefficient magnitude, finite bound magnitude and sum of coefficient magnitudes a row
/// may hold for its activity to be kept exactly: every partial sum of its terms is at most
/// [`EXACT_MAX_ABS_SUM`] times [`EXACT_MAX_BOUND`], `2^52`, so each is an integer `f64` adds and
/// subtracts without rounding. A set-partitioning row of thousands of binaries qualifies.
const EXACT_MAX_COEF: f64 = (1u64 << 20) as f64;
const EXACT_MAX_BOUND: f64 = (1u64 << 20) as f64;
const EXACT_MAX_ABS_SUM: f64 = (1u64 << 32) as f64;

/// **Running exact activities** of the rows whose every term is an integer: integer columns,
/// integral coefficients and integral finite bounds, within [`EXACT_MAX_COEF`],
/// [`EXACT_MAX_BOUND`] and [`EXACT_MAX_ABS_SUM`]. Their minimum and maximum activities are sums of
/// integers of magnitude at most `2^52`, so updating them per bound change is exact, and a row's
/// state is known without reading the row.
///
/// A row is **idle** when no member can tighten and no side can prove the box empty. On its
/// upper side that holds when two or more terms of the minimum activity are infinite, or none
/// is and `min + span ≤ U`, where `span` bounds every member's `|a|·(u − l)`. Then each member's
/// bound from that side, `l + (U − min)/a` for `a > 0`, lies at or beyond its own, and the
/// minimum activity does not exceed `U`. The lower side is the mirror image. Since
/// [`propagate_row`] never tightens more than exact arithmetic does, skipping an idle row
/// changes nothing it would have derived.
///
/// `span` is an upper bound, not the current maximum: it is raised when a member's range grows
/// and never lowered, which only lets fewer rows count as idle. A row stops being kept, for good,
/// when a member's bound turns fractional or too large.
#[derive(Debug, Clone)]
struct ExactActivities {
    exact: Vec<bool>,
    min: Vec<f64>,
    max: Vec<f64>,
    inf_min: Vec<u32>,
    inf_max: Vec<u32>,
    span: Vec<f64>,
    /// The bounds the activities describe, per column.
    lo: Vec<f64>,
    hi: Vec<f64>,
}

/// A term's contribution to the minimum and maximum activity, `None` when infinite.
fn terms(a: f64, l: f64, h: f64) -> (Option<f64>, Option<f64>) {
    let (bmin, bmax) = if a > 0.0 { (l, h) } else { (h, l) };
    (
        bmin.is_finite().then_some(a * bmin),
        bmax.is_finite().then_some(a * bmax),
    )
}

/// Whether a finite bound keeps a row's activity exact.
fn exact_bound(b: f64) -> bool {
    !b.is_finite() || (b.fract() == 0.0 && b.abs() <= EXACT_MAX_BOUND)
}

impl ExactActivities {
    fn new(lp: &Model, rows: &RowView, nb: &NodeBox) -> Self {
        let m = lp.num_rows();
        let mut e = ExactActivities {
            exact: vec![false; m],
            min: vec![0.0; m],
            max: vec![0.0; m],
            inf_min: vec![0; m],
            inf_max: vec![0; m],
            span: vec![0.0; m],
            lo: nb.lo.clone(),
            hi: nb.hi.clone(),
        };
        for i in 0..m {
            let (cols, vals) = rows.row(i);
            let integral = vals.iter().map(|a| a.abs()).sum::<f64>() <= EXACT_MAX_ABS_SUM
                && cols.iter().zip(vals).all(|(&j, &a)| {
                    let j = j as usize;
                    nb.is_int[j]
                        && a.fract() == 0.0
                        && a.abs() <= EXACT_MAX_COEF
                        && exact_bound(nb.lo[j])
                        && exact_bound(nb.hi[j])
                });
            if !integral {
                continue;
            }
            e.exact[i] = true;
            for (&j, &a) in cols.iter().zip(vals) {
                let (l, h) = (nb.lo[j as usize], nb.hi[j as usize]);
                e.add(i, a, l, h);
                e.span[i] = e.span[i].max(a.abs() * (h - l));
            }
        }
        e
    }

    fn add(&mut self, i: usize, a: f64, l: f64, h: f64) {
        let (tmin, tmax) = terms(a, l, h);
        match tmin {
            Some(t) => self.min[i] += t,
            None => self.inf_min[i] += 1,
        }
        match tmax {
            Some(t) => self.max[i] += t,
            None => self.inf_max[i] += 1,
        }
    }

    fn remove(&mut self, i: usize, a: f64, l: f64, h: f64) {
        let (tmin, tmax) = terms(a, l, h);
        match tmin {
            Some(t) => self.min[i] -= t,
            None => self.inf_min[i] -= 1,
        }
        match tmax {
            Some(t) => self.max[i] -= t,
            None => self.inf_max[i] -= 1,
        }
    }

    /// Bring the activities to `nb`'s box, from the columns it logged as written.
    fn sync(&mut self, lp: &Model, nb: &mut NodeBox) {
        for &j in &nb.dirty {
            let j = j as usize;
            let (l, h) = (nb.lo[j], nb.hi[j]);
            let (ol, oh) = (self.lo[j], self.hi[j]);
            if l == ol && h == oh {
                continue;
            }
            let keeps = exact_bound(l) && exact_bound(h);
            // A tightening never widens the range, so `span` moves only on a reset to a wider
            // box.
            let widened = h - l > oh - ol;
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a) = (lp.row_idx[k], lp.val[k]);
                if a == 0.0 || !self.exact[i] {
                    continue;
                }
                if !keeps {
                    self.exact[i] = false;
                    continue;
                }
                self.remove(i, a, ol, oh);
                self.add(i, a, l, h);
                if widened {
                    self.span[i] = self.span[i].max(a.abs() * (h - l));
                }
            }
            self.lo[j] = l;
            self.hi[j] = h;
        }
        nb.dirty.clear();
    }

    /// Whether row `i`, with sides `lo` and `hi`, is idle: no member can tighten and no side can
    /// prove the box empty.
    fn idle(&self, i: usize, lo: f64, hi: f64) -> bool {
        if !self.exact[i] {
            return false;
        }
        let upper = !hi.is_finite()
            || self.inf_min[i] >= 2
            || (self.inf_min[i] == 0 && self.min[i] + self.span[i] <= hi);
        let lower = !lo.is_finite()
            || self.inf_max[i] >= 2
            || (self.inf_max[i] == 0 && self.max[i] - self.span[i] >= lo);
        upper && lower
    }
}

/// One constraint kind: reads the columns the box logged as changed and tightens the box
/// through it. Implementations are static-dispatched fields of [`Propagator`].
pub trait Propagate {
    /// Propagate what changed since this kind last ran, spending at most `*work` row nonzeros
    /// (or the kind's own unit) and deducting what it spent.
    ///
    /// # Errors
    /// [`Infeasible`] when the kind proves the box holds no feasible point.
    fn propagate(
        &mut self,
        lp: &Model,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<(), Infeasible>;
}

/// The model's linear rows as a constraint kind: a changed column queues its rows, and each
/// queued row is propagated by [`propagate_row`].
#[derive(Debug)]
pub struct LinearRows<'r> {
    rows: &'r RowView,
    /// Rows waiting to be propagated, first in first out from `head`.
    queue: Vec<u32>,
    head: usize,
    queued: Vec<bool>,
    /// How far into the box's change log this kind has read, and under which load.
    seen: usize,
    generation: u64,
    /// Row visits, over the kind's life.
    pub row_visits: u64,
    /// Propagations that stopped on their work budget with rows still queued, over the kind's
    /// life: the box they left is not a fixed point, and the dropped rows are not revisited.
    pub budget_stops: u64,
    /// Running exact activities, when on ([`LinearRows::exact_activities`]): a row they prove
    /// idle is not scanned.
    exact: Option<ExactActivities>,
}

impl<'r> LinearRows<'r> {
    /// The rows of `lp`, transposed in `rows`.
    #[must_use]
    pub fn new(lp: &Model, rows: &'r RowView) -> Self {
        let m = lp.num_rows();
        LinearRows {
            rows,
            queue: Vec::with_capacity(m),
            head: 0,
            queued: vec![false; m],
            seen: 0,
            generation: u64::MAX,
            row_visits: 0,
            budget_stops: 0,
            exact: None,
        }
    }

    /// Keep running exact activities of `lp`'s integral rows from `nb`'s box on, and skip a
    /// queued row they prove can tighten nothing (`ExactActivities`). The box then logs every
    /// bound write for them. Costs one pass over the matrix here and, per bound change, a pass
    /// over the changed column.
    pub fn exact_activities(&mut self, lp: &Model, nb: &mut NodeBox) {
        nb.track_dirty = true;
        nb.dirty.clear();
        self.exact = Some(ExactActivities::new(lp, self.rows, nb));
    }

    /// Queue every row (the root, where nothing has changed yet and everything may tighten).
    pub fn seed_all(&mut self) {
        for i in 0..self.queued.len() {
            self.enqueue(i);
        }
    }

    /// Queue the rows of every column the box logged since this kind last read it.
    fn take_changes(&mut self, lp: &Model, nb: &NodeBox) {
        if self.generation != nb.generation {
            self.generation = nb.generation;
            self.seen = 0;
        }
        while self.seen < nb.changed.len() {
            let j = nb.changed[self.seen] as usize;
            self.seen += 1;
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                self.enqueue(lp.row_idx[k]);
            }
        }
    }

    fn enqueue(&mut self, i: usize) {
        if !self.queued[i] {
            self.queued[i] = true;
            self.queue
                .push(u32::try_from(i).expect("row index outgrew u32"));
        }
    }

    /// Take every change the box logged as read and drop the queue: the box was restored to one
    /// this kind had already propagated ([`NodeBox::undo_to`]).
    pub(crate) fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation;
        self.seen = nb.changed.len();
        self.clear_queue();
    }

    fn clear_queue(&mut self) {
        for &i in &self.queue[self.head..] {
            self.queued[i as usize] = false;
        }
        self.queue.clear();
        self.head = 0;
    }
}

impl Propagate for LinearRows<'_> {
    fn propagate(
        &mut self,
        lp: &Model,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<(), Infeasible> {
        self.take_changes(lp, nb);
        while self.head < self.queue.len() {
            if *work == 0 {
                self.budget_stops += 1;
                break;
            }
            let i = self.queue[self.head] as usize;
            self.head += 1;
            self.queued[i] = false;
            let (cols, vals) = self.rows.row(i);
            // An idle row is charged as if scanned, so the work cap stops propagation where the
            // plain scan would and the derivations are the same.
            *work = work.saturating_sub(cols.len() as u64);
            if let Some(exact) = self.exact.as_mut() {
                exact.sync(lp, nb);
                if exact.idle(i, lp.row_lower[i], lp.row_upper[i]) {
                    continue;
                }
            }
            self.row_visits += 1;
            nb.reason = u32::try_from(i).expect("row index outgrew u32");
            let done = propagate_row(nb, cols, vals, lp.row_lower[i], lp.row_upper[i], tol);
            nb.reason = NO_REASON;
            if let Err(e) = done {
                nb.failed = Some(u32::try_from(i).expect("row index outgrew u32"));
                self.clear_queue();
                return Err(e);
            }
            self.take_changes(lp, nb);
        }
        self.clear_queue();
        Ok(())
    }
}

/// A row's activity range over a box: the finite parts of its minimum and maximum activity
/// (Neumaier-compensated), how many unbounded contributions each side has, and the summed
/// magnitude of each side's finite terms (what its rounding scales with).
#[derive(Debug, Clone, Copy)]
pub struct Activity {
    min: Compensated,
    max: Compensated,
    /// Unbounded contributions to the minimum and the maximum.
    pub inf_min: u32,
    pub inf_max: u32,
    /// Summed magnitude of the finite terms of the minimum and the maximum.
    pub mag_min: f64,
    pub mag_max: f64,
}

impl Activity {
    /// The minimum activity: `−∞` with an unbounded contribution.
    #[must_use]
    pub fn min(&self) -> f64 {
        if self.inf_min > 0 {
            f64::NEG_INFINITY
        } else {
            self.min.value()
        }
    }

    /// The maximum activity: `+∞` with an unbounded contribution.
    #[must_use]
    pub fn max(&self) -> f64 {
        if self.inf_max > 0 {
            f64::INFINITY
        } else {
            self.max.value()
        }
    }
}

/// The activity range of the row `Σ vals·x[cols]` over the box `nb`.
#[must_use]
pub fn activity(nb: &NodeBox, cols: &[u32], vals: &[f64]) -> Activity {
    let mut act = Activity {
        min: Compensated::default(),
        max: Compensated::default(),
        inf_min: 0,
        inf_max: 0,
        mag_min: 0.0,
        mag_max: 0.0,
    };
    for (&j, &a) in cols.iter().zip(vals) {
        let (l, h) = (nb.lo[j as usize], nb.hi[j as usize]);
        let (bmin, bmax) = if a > 0.0 { (l, h) } else { (h, l) };
        if bmin.is_finite() {
            let t = a * bmin;
            act.min.add(t);
            act.mag_min += t.abs();
        } else {
            act.inf_min += 1;
        }
        if bmax.is_finite() {
            let t = a * bmax;
            act.max.add(t);
            act.mag_max += t.abs();
        } else {
            act.inf_max += 1;
        }
    }
    act
}

/// Propagate one linear row `row_lo ≤ Σ vals·x[cols] ≤ row_hi` over the box `nb`, whether or not
/// the row is in the LP: every member tightened by what the rest of the row leaves it, the moves
/// kept in `nb` as the node's own and logged as changed.
///
/// # Errors
/// [`Infeasible`] when the row cannot hold anywhere in the box.
pub fn propagate_row(
    nb: &mut NodeBox,
    cols: &[u32],
    vals: &[f64],
    row_lo: f64,
    row_hi: f64,
    tol: Tolerances,
) -> Result<(), Infeasible> {
    let (has_lo, has_hi) = (row_lo.is_finite(), row_hi.is_finite());
    let act = activity(nb, cols, vals);
    let (min, max, inf_min, inf_max) = (act.min, act.max, act.inf_min, act.inf_max);
    let (mag_min, mag_max) = (act.mag_min, act.mag_max);
    // The allowance on one side of the row: the feasibility tolerance on its right-hand side
    // plus the rounding allowance on everything summed.
    let slack_hi = tol.feas * row_hi.abs().max(1.0) + ROUNDING_REL * (mag_min + row_hi.abs());
    let slack_lo = tol.feas * row_lo.abs().max(1.0) + ROUNDING_REL * (mag_max + row_lo.abs());
    if has_hi && inf_min == 0 && min.value() > row_hi + slack_hi {
        return Err(Infeasible);
    }
    if has_lo && inf_max == 0 && max.value() < row_lo - slack_lo {
        return Err(Infeasible);
    }
    // Nothing to derive: no finite side with at most one unbounded contribution.
    let from_hi = has_hi && inf_min <= 1;
    let from_lo = has_lo && inf_max <= 1;
    if !from_hi && !from_lo {
        return Ok(());
    }
    for (&j, &a) in cols.iter().zip(vals) {
        let j = j as usize;
        let (l, h) = (nb.lo[j], nb.hi[j]);
        let (bmin, bmax) = if a > 0.0 { (l, h) } else { (h, l) };
        let mut moved = false;
        // aⱼxⱼ ≤ U − (min activity of the others).
        if from_hi && let Some(rest) = residual(min, inf_min, a, bmin) {
            let (q, u) = derived(row_hi, rest, a, slack_hi, mag_min);
            moved |= if a > 0.0 {
                nb.tighten_upper(j, q, u, tol)?
            } else {
                nb.tighten_lower(j, q, u, tol)?
            };
        }
        // aⱼxⱼ ≥ L − (max activity of the others).
        if from_lo && let Some(rest) = residual(max, inf_max, a, bmax) {
            let (q, u) = derived(row_lo, rest, a, slack_lo, mag_max);
            moved |= if a > 0.0 {
                nb.tighten_lower(j, q, u, tol)?
            } else {
                nb.tighten_upper(j, q, u, tol)?
            };
        }
        if moved {
            nb.record(j);
        }
    }
    Ok(())
}

/// The search's constraint kinds over one [`NodeBox`] — the model's linear rows, and its
/// indicators when it has any — run until none moves the box or the work is spent.
#[derive(Debug)]
pub struct Propagator<'r> {
    /// The node's box, and the sink every kind writes through.
    pub nb: NodeBox,
    /// The model's linear rows.
    pub linear: LinearRows<'r>,
    /// Whether the linear rows propagate. Off, only the indicators do: a model with indicators
    /// propagates them whether or not node propagation is on.
    pub linear_on: bool,
    /// The model's indicators, when it has any.
    pub indicators: Option<IndicatorKind<'r>>,
    /// The packing orbitopes symmetry handling found, when it found any.
    pub orbitopes: Option<OrbitopeKind<'r>>,
    /// The permutations lexicographic reduction handles, when there are any.
    pub lexred: Option<LexRedKind<'r>>,
    /// Orbital fixing over the generators no orbitope took, when the search runs it.
    pub orbital: Option<OrbitalKind<'r>>,
    /// The rows conflict analysis learned, when the search runs it.
    pub conflicts: Option<ConflictKind>,
}

impl<'r> Propagator<'r> {
    /// A box over `lp` at the model's bounds, with its rows (`rows`, transposed from `lp`).
    #[must_use]
    pub fn new(lp: &Model, rows: &'r RowView) -> Self {
        Propagator {
            nb: NodeBox::new(lp),
            linear: LinearRows::new(lp, rows),
            linear_on: true,
            indicators: None,
            orbitopes: None,
            lexred: None,
            orbital: None,
            conflicts: None,
        }
    }

    /// The same, with the rows conflict analysis learns ([`crate::mip::conflict`]) as a kind,
    /// holding at most `nnz` nonzeros together, and the box keeping what derived each move.
    #[must_use]
    pub fn with_conflicts(mut self, nnz: usize) -> Self {
        self.conflicts = Some(ConflictKind::new(nnz));
        self.nb.explain();
        self
    }

    /// The same, with lexicographic reduction over `perms` ([`crate::mip::lexred`]) as a kind,
    /// compared in `order`, when there are any.
    #[must_use]
    pub fn with_lexred(mut self, perms: &'r [LexPerm], n: usize, order: LexOrder) -> Self {
        if !perms.is_empty() {
            self.lexred = Some(LexRedKind::new(perms, n, order));
        }
        self
    }

    /// The same, with orbital fixing over `gens` ([`crate::mip::orbital`]) as a kind, when there
    /// are any.
    #[must_use]
    pub fn with_orbital(mut self, gens: &'r [Vec<u32>], n: usize) -> Self {
        if !gens.is_empty() {
            self.orbital = Some(OrbitalKind::new(gens, n));
        }
        self
    }

    /// The same, with orbital fixing also reading the generators that keep the path's
    /// 1-branchings as a set ([`OrbitalKind::with_setwise`]).
    #[must_use]
    pub fn with_orbital_setwise(mut self, setwise: bool) -> Self {
        self.orbital = self.orbital.map(|k| k.with_setwise(setwise));
        self
    }

    /// The columns the path to the node being propagated branched on, root first, for
    /// lexicographic reduction's dynamic order ([`LexRedKind::set_branched`]) and for orbital
    /// fixing's stabiliser ([`OrbitalKind::set_branched`]).
    pub fn set_branched(&mut self, branched: &[u32]) {
        if let Some(lex) = &mut self.lexred {
            lex.set_branched(branched);
        }
        if let Some(orb) = &mut self.orbital {
            orb.set_branched(branched);
        }
    }

    /// Columns orbital fixing set to 0 and nodes it proved empty, over this propagator's life.
    #[must_use]
    pub fn orbital_counts(&self) -> (u64, u64) {
        self.orbital
            .as_ref()
            .map_or((0, 0), |o| (o.fixings, o.prunes))
    }

    /// Bounds lexicographic reduction tightened over this propagator's life.
    #[must_use]
    pub fn lexred_tightenings(&self) -> u64 {
        self.lexred.as_ref().map_or(0, |lex| lex.tightenings)
    }

    /// The same, with orbitopal fixing over `orbitopes` ([`crate::mip::orbitope`]) as a kind, when
    /// there are any.
    #[must_use]
    pub fn with_orbitopes(mut self, orbitopes: &'r [PackingOrbitope], n: usize) -> Self {
        if !orbitopes.is_empty() {
            self.orbitopes = Some(OrbitopeKind::new(orbitopes, n));
        }
        self
    }

    /// The same without orbitopal fixing, for a box that is not a node's: the root's, whose
    /// bounds become the searched model's, and a restart's. The orbitopes' columns stay free in
    /// both ([`crate::mip::symmetry::handle`]).
    #[must_use]
    pub fn without_orbitopes(mut self) -> Self {
        self.orbitopes = None;
        self
    }

    /// The same, with the indicators `sides` as a kind, and the linear rows on or off.
    #[must_use]
    pub fn with_indicators(mut self, sides: &'r Sides, linear_on: bool) -> Self {
        self.indicators = Some(IndicatorKind::new(sides));
        self.linear_on = linear_on;
        self
    }

    /// [`NodeBox::load`].
    pub fn load(&mut self, trail: &[(usize, f64, f64)]) {
        self.nb.load(trail);
    }

    /// Keep running exact activities of the linear rows ([`LinearRows::exact_activities`]).
    pub fn exact_activities(&mut self, lp: &Model) {
        self.linear.exact_activities(lp, &mut self.nb);
    }

    /// Make `[l, h]` column `j`'s model bound for every later load ([`NodeBox::set_base`]).
    pub fn set_base(&mut self, j: usize, l: f64, h: f64) {
        self.nb.set_base(j, l, h);
    }

    /// Keep an undo trail ([`NodeBox::keep_undo`]).
    pub fn keep_undo(&mut self) {
        self.nb.keep_undo();
    }

    /// Stop keeping the undo trail ([`NodeBox::drop_undo`]).
    pub fn drop_undo(&mut self) {
        self.nb.drop_undo();
    }

    /// Propagations of the linear rows that stopped on their work budget
    /// ([`LinearRows::budget_stops`]).
    #[must_use]
    pub fn budget_stops(&self) -> u64 {
        self.linear.budget_stops
    }

    /// [`NodeBox::undo_mark`].
    #[must_use]
    pub fn undo_mark(&self) -> usize {
        self.nb.undo_mark()
    }

    /// Restore the box to `mark` ([`NodeBox::undo_to`]), a box every kind had propagated, so the
    /// changes logged since are taken as read and nothing stays queued.
    pub fn undo_to(&mut self, mark: usize) {
        self.nb.undo_to(mark);
        self.linear.skip_changes(&self.nb);
        if let Some(ind) = &mut self.indicators {
            ind.skip_changes(&self.nb);
        }
        if let Some(orb) = &mut self.orbitopes {
            orb.skip_changes(&self.nb);
        }
        if let Some(lex) = &mut self.lexred {
            lex.skip_changes(&self.nb);
        }
        if let Some(orb) = &mut self.orbital {
            orb.skip_changes(&self.nb);
        }
        if let Some(conflicts) = &mut self.conflicts {
            conflicts.skip_changes(&self.nb);
        }
    }

    /// Propagate from column `j`'s rows ([`NodeBox::touch`]).
    pub fn seed_column(&mut self, j: usize) {
        self.nb.touch(j);
    }

    /// Propagate from every row ([`LinearRows::seed_all`]) and every indicator.
    pub fn seed_all_rows(&mut self) {
        if self.linear_on {
            self.linear.seed_all();
        }
        if let Some(ind) = &mut self.indicators {
            ind.seed_all();
        }
        if let Some(orb) = &mut self.orbitopes {
            orb.seed_all();
        }
        if let Some(lex) = &mut self.lexred {
            lex.seed_all();
        }
        if let Some(orb) = &mut self.orbital {
            orb.seed_all();
        }
    }

    /// Run every kind until none moves the box or `work` row nonzeros are spent; the box stays
    /// valid at the cap, just not at a fixed point. An indicator's slack is fixed whatever the
    /// budget ([`IndicatorKind`]): the indicators run first, and again after every linear pass
    /// that moved the box. Orbitopal fixing ([`OrbitopeKind`]), the symmetry kinds and the
    /// learned rows ([`ConflictKind`]) run after them, and the round repeats while they move the
    /// box.
    ///
    /// # Errors
    /// [`Infeasible`] when a kind proves the box holds no feasible point.
    pub fn propagate(&mut self, lp: &Model, tol: Tolerances, work: u64) -> Result<(), Infeasible> {
        let mut left = work;
        loop {
            self.propagate_rows(lp, tol, &mut left)?;
            if self.orbitopes.is_none()
                && self.lexred.is_none()
                && self.orbital.is_none()
                && self.conflicts.is_none()
            {
                return Ok(());
            }
            let mark = self.nb.changed().len();
            if let Some(orb) = &mut self.orbitopes {
                orb.propagate(&mut self.nb, tol)?;
            }
            if let Some(lex) = &mut self.lexred {
                lex.propagate(&mut self.nb, tol)?;
            }
            if let Some(orb) = &mut self.orbital {
                orb.propagate(&mut self.nb, tol)?;
            }
            if let Some(conflicts) = &mut self.conflicts {
                conflicts.propagate(&mut self.nb, tol, &mut left)?;
            }
            if self.nb.changed().len() == mark || left == 0 {
                return Ok(());
            }
        }
    }

    /// The indicators and the linear rows, as [`propagate`](Self::propagate) runs them.
    fn propagate_rows(
        &mut self,
        lp: &Model,
        tol: Tolerances,
        left: &mut u64,
    ) -> Result<(), Infeasible> {
        let Some(ind) = &mut self.indicators else {
            return self.linear.propagate(lp, &mut self.nb, tol, left);
        };
        loop {
            ind.propagate(lp, &mut self.nb, tol, left)?;
            if !self.linear_on {
                return Ok(());
            }
            let mark = self.nb.changed().len();
            self.linear.propagate(lp, &mut self.nb, tol, left)?;
            if self.nb.changed().len() == mark {
                return Ok(());
            }
        }
    }

    /// [`NodeBox::lower`].
    #[must_use]
    pub fn lower(&self) -> &[f64] {
        self.nb.lower()
    }

    /// [`NodeBox::upper`].
    #[must_use]
    pub fn upper(&self) -> &[f64] {
        self.nb.upper()
    }

    /// [`NodeBox::own_tightenings`].
    pub fn own_tightenings(&self, out: &mut Vec<(usize, f64, f64)>) {
        self.nb.own_tightenings(out);
    }

    /// [`NodeBox::has_own`].
    #[must_use]
    pub fn has_own(&self) -> bool {
        self.nb.has_own()
    }
}

/// How far a derived bound can be from the true one: `slack` bounds the whole distance (the
/// row side's feasibility tolerance plus rounding), `rounding` its floating-point part alone.
#[derive(Debug, Clone, Copy)]
struct Uncertainty {
    slack: f64,
    rounding: f64,
}

/// The bound `(side − rest) / a` a row side leaves a member with coefficient `a`, and its
/// uncertainty: `side_slack` (the side's feasibility tolerance and the rounding of the activity,
/// `mag` its summed magnitude) scaled by `1/|a|`, plus the division's own rounding.
#[inline]
fn derived(side: f64, rest: f64, a: f64, side_slack: f64, mag: f64) -> (f64, Uncertainty) {
    let q = (side - rest) / a;
    let rounding = ROUNDING_REL * ((mag + side.abs()) / a.abs() + q.abs());
    let slack = side_slack / a.abs() + ROUNDING_REL * q.abs();
    (q, Uncertainty { slack, rounding })
}

/// The activity of a row's other members on one side: the row's activity `act` (its finite part,
/// with `inf` unbounded contributions) without member contribution `a·b`. `None` when the others
/// include an unbounded contribution.
#[inline]
fn residual(act: Compensated, inf: u32, a: f64, b: f64) -> Option<f64> {
    if b.is_finite() {
        (inf == 0).then(|| act.value_without(a * b))
    } else {
        (inf == 1).then(|| act.value())
    }
}

#[cfg(test)]
mod tests {
    use super::{Infeasible, Propagate, Propagator, RowView, Tolerances};
    use crate::lp::{Model, VarType};
    use crate::model::ModelBuilder;

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    /// A row: its `(column, coefficient)` entries and its two sides.
    type Row<'a> = (&'a [(usize, f64)], f64, f64);

    /// A row that tightens a column's upper bound and then proves its lower bound above it fails,
    /// and the box it failed in is reloaded for the next node or probe. The reload must restore
    /// the tightened upper bound too: the column moved before the row proved the box empty, so it
    /// was never recorded as the failed box's own.
    #[test]
    fn a_box_a_row_proved_empty_reloads_to_the_model_bounds() {
        // x integer in [0, 3], y in [0, 0.4]; 2.45 ≤ x + y ≤ 2.5 holds for no integer x. From its
        // upper side the row lowers x to 2, then from its lower side it raises x to 3: empty.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 3.0);
        let y = b.add_var("y", 0.0, 0.0, 0.4);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 2.45, 2.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        let mut nb = super::NodeBox::new(&lp);
        nb.load(&[]);
        let r = super::propagate_row(&mut nb, &[0, 1], &[1.0, 1.0], 2.45, 2.5, TOL);
        assert_eq!(r, Err(Infeasible));
        nb.load(&[]);
        assert_eq!(
            (nb.lower()[0], nb.upper()[0]),
            (0.0, 3.0),
            "x is back at its model bounds"
        );
    }

    fn binaries(n: usize, rows: &[Row<'_>]) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for (i, (row, lo, hi)) in rows.iter().enumerate() {
            let r: Vec<_> = row.iter().map(|&(j, a)| (v[j], a)).collect();
            b.add_constraint(format!("r{i}"), &r, *lo, *hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// With running exact activities, a set-packing row one of whose members drops to 0 is idle
    /// (`0 + 1 ≤ 1`) and is not scanned; fixing a member to 1 makes it propagate as before.
    #[test]
    fn exact_activities_skip_a_row_that_cannot_tighten() {
        let row: Vec<(usize, f64)> = (0..6).map(|j| (j, 1.0)).collect();
        let lp = binaries(6, &[(&row, f64::NEG_INFINITY, 1.0)]);
        let rows = RowView::new(&lp);
        for exact in [false, true] {
            let mut p = Propagator::new(&lp, &rows);
            p.load(&[]);
            if exact {
                p.exact_activities(&lp);
            }
            p.load(&[(0, 0.0, 0.0)]);
            p.seed_column(0);
            let mut work = u64::MAX;
            p.linear.propagate(&lp, &mut p.nb, TOL, &mut work).unwrap();
            assert_eq!(p.linear.row_visits, u64::from(!exact), "exact {exact}");
            p.load(&[(0, 1.0, 1.0)]);
            p.seed_column(0);
            p.linear.propagate(&lp, &mut p.nb, TOL, &mut work).unwrap();
            assert!(
                (1..6).all(|j| p.nb.upper()[j] == 0.0),
                "x0 = 1 fixes the others to 0 (exact {exact})"
            );
        }
    }

    /// A set-packing row longer than 4096 members is kept exactly: its activities are sums of at
    /// most its length in unit terms, far below `2^52`, so a member dropping to 0 leaves it idle
    /// and unread, as for a short row.
    #[test]
    fn exact_activities_keep_a_long_packing_row() {
        let n = 5_000;
        let row: Vec<(usize, f64)> = (0..n).map(|j| (j, 1.0)).collect();
        let lp = binaries(n, &[(&row, f64::NEG_INFINITY, 1.0)]);
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[]);
        p.exact_activities(&lp);
        p.load(&[(0, 0.0, 0.0)]);
        p.seed_column(0);
        let mut work = u64::MAX;
        p.linear.propagate(&lp, &mut p.nb, TOL, &mut work).unwrap();
        assert_eq!(p.linear.row_visits, 0, "the idle row was scanned");
    }

    #[test]
    fn a_fixing_propagates_through_a_packing_row() {
        // x0 + x1 + x2 ≤ 1: fixing x0 = 1 fixes x1 = x2 = 0.
        let lp = binaries(
            3,
            &[(&[(0, 1.0), (1, 1.0), (2, 1.0)], f64::NEG_INFINITY, 1.0)],
        );
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[(0, 1.0, 1.0)]);
        p.seed_column(0);
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(p.upper(), &[1.0, 0.0, 0.0]);
        let mut own = Vec::new();
        p.own_tightenings(&mut own);
        assert_eq!(own, vec![(1, 0.0, 0.0), (2, 0.0, 0.0)]);
    }

    #[test]
    fn an_integer_bound_is_rounded_inward() {
        // 2y ≤ 3 over y ∈ [0, 10] integer: y ≤ 1.
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", 0.0, 0.0, 10.0);
        b.add_constraint("r", &[(y, 2.0)], f64::NEG_INFINITY, 3.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[]);
        p.seed_all_rows();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(p.upper(), &[1.0]);
    }

    #[test]
    fn a_continuous_bound_is_applied_as_derived() {
        // x + v ≤ 2000 with v ≥ 2000: x ≤ 0 exactly. Widened by the row's tolerance (2e-3 here)
        // the bound would be a vertex the model lacks, and the LP would sit on it.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 10.0);
        let v = b.add_var("v", 0.0, 2000.0, 5000.0);
        b.add_constraint("r", &[(x, 1.0), (v, 1.0)], f64::NEG_INFINITY, 2000.0);
        let lp = b.build().unwrap();
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[]);
        p.seed_all_rows();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(p.upper()[0], 0.0);
        assert_eq!(p.upper()[1], 2000.0);
    }

    #[test]
    fn a_point_the_incumbent_check_accepts_is_never_cut_off() {
        // 0.001·y ≤ 0.000999 over y ∈ [0, 5] integer: y = 1 violates the row by 1e-6, which the
        // incumbent check accepts (its tolerance is 1e-6 · max(1, |activity|)). Exactly, the
        // bound is y ≤ 0.999; widened by the row's tolerance before rounding, y ≤ 1 keeps it.
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", 1.0, 0.0, 5.0);
        b.add_constraint("r", &[(y, 0.001)], f64::NEG_INFINITY, 0.000_999);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[]);
        p.seed_all_rows();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(p.upper(), &[1.0]);
    }

    #[test]
    fn a_covering_row_the_box_cannot_meet_is_infeasible() {
        // x0 + x1 ≥ 2 with x0 fixed to 0.
        let lp = binaries(2, &[(&[(0, 1.0), (1, 1.0)], 2.0, f64::INFINITY)]);
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[(0, 0.0, 0.0)]);
        p.seed_column(0);
        assert_eq!(p.propagate(&lp, TOL, u64::MAX), Err(Infeasible));
    }

    /// A node's propagation fixes the orbitope's triangle; the root's and a restart's, which run
    /// without orbitopal fixing, leave the orbitope's columns free. Over a 2 × 2 matrix of free
    /// binaries with a packing row on each matrix row, the sorted order zeroes entry (0, 1).
    #[test]
    fn orbitopal_fixing_is_a_nodes_and_not_the_roots() {
        let lp = binaries(
            4,
            &[
                (&[(0, 1.0), (1, 1.0)], f64::NEG_INFINITY, 1.0),
                (&[(2, 1.0), (3, 1.0)], f64::NEG_INFINITY, 1.0),
            ],
        );
        let rows = RowView::new(&lp);
        let orbitopes = [crate::mip::orbitope::PackingOrbitope {
            rows: vec![vec![0, 1], vec![2, 3]],
        }];
        let mut node = Propagator::new(&lp, &rows).with_orbitopes(&orbitopes, 4);
        node.load(&[]);
        node.seed_all_rows();
        node.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(node.upper(), &[1.0, 0.0, 1.0, 1.0], "the triangle");
        let mut root = Propagator::new(&lp, &rows)
            .with_orbitopes(&orbitopes, 4)
            .without_orbitopes();
        root.load(&[]);
        root.seed_all_rows();
        root.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(
            root.upper(),
            &[1.0, 1.0, 1.0, 1.0],
            "every column stays free"
        );
        assert!(!root.has_own());
    }

    #[test]
    fn load_restores_the_model_box() {
        let lp = binaries(
            3,
            &[(&[(0, 1.0), (1, 1.0), (2, 1.0)], f64::NEG_INFINITY, 1.0)],
        );
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.load(&[(0, 1.0, 1.0)]);
        p.seed_column(0);
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        p.load(&[(2, 0.0, 0.0)]);
        assert_eq!(p.lower(), &[0.0, 0.0, 0.0]);
        assert_eq!(p.upper(), &[1.0, 1.0, 0.0]);
        assert!(!p.has_own());
    }

    /// The undo trail restores each earlier box exactly, including one a contradiction left half
    /// tightened, and the kinds propagate the next fixing from the restored box. Over binaries,
    /// x0 + x1 + x2 ≤ 1, x1 + x3 ≥ 1 and x2 + x3 ≤ 1: x2 = 1 zeroes x0, x1 and x3 before the
    /// cover row finds the box empty, and x0 = 1 fixes x1 = x2 = 0 and then x3 = 1.
    #[test]
    fn an_undo_restores_the_box_a_fixing_was_made_in() {
        let lp = binaries(
            4,
            &[
                (&[(0, 1.0), (1, 1.0), (2, 1.0)], f64::NEG_INFINITY, 1.0),
                (&[(1, 1.0), (3, 1.0)], 1.0, f64::INFINITY),
                (&[(2, 1.0), (3, 1.0)], f64::NEG_INFINITY, 1.0),
            ],
        );
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        p.keep_undo();
        p.load(&[]);
        p.seed_all_rows();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        let free = (&[0.0; 4][..], &[1.0; 4][..]);
        assert_eq!((p.lower(), p.upper()), free, "the root propagates nothing");
        let root = p.undo_mark();
        p.nb.tighten(2, 1.0, 1.0, TOL).unwrap();
        assert_eq!(p.propagate(&lp, TOL, u64::MAX), Err(Infeasible));
        assert_ne!(
            p.upper(),
            free.1,
            "the contradiction left the box tightened"
        );
        p.undo_to(root);
        assert_eq!((p.lower(), p.upper()), free);
        p.nb.tighten(0, 1.0, 1.0, TOL).unwrap();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        let fixed = [1.0, 0.0, 0.0, 1.0];
        assert_eq!((p.lower(), p.upper()), (&fixed[..], &fixed[..]));
        p.undo_to(root);
        assert_eq!((p.lower(), p.upper()), free);
        // The next fixing propagates from the restored box, with nothing left queued from the
        // ones undone: x1 = 1 fixes x0 = x2 = 0 and leaves x3 free.
        p.nb.tighten(1, 1.0, 1.0, TOL).unwrap();
        p.propagate(&lp, TOL, u64::MAX).unwrap();
        assert_eq!(
            (p.lower(), p.upper()),
            (&[0.0, 1.0, 0.0, 0.0][..], &[0.0, 1.0, 0.0, 1.0][..])
        );
    }
}
