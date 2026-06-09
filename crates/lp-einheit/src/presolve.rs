//! **Presolve**: a reversible model-reduction stage that runs *before* the
//! [`simplex`](crate::simplex) driver sees the [`Lp`].
//!
//! Presolve shrinks and tightens the model — remove empty/redundant rows, fix
//! variables, fold singleton rows into column bounds, tighten bounds by
//! constraint propagation — so every downstream solve works a smaller, better
//! conditioned problem (`wiki/concepts/presolve.md`,
//! `wiki/architecture/lp-einheit/milestone-4-scope.md` §3). It is **off the
//! simplex hot path**: it runs once, transforms the model, and the driver is
//! unchanged.
//!
//! ## Reversibility (the contract)
//!
//! Every reduction that removes a variable is recorded in an ordered
//! [`Reductions`] log. After the reduced model is solved, [`Reductions::postsolve`]
//! replays the log **in reverse** to map the reduced primal point back to the
//! *original* variable space exactly — same `n`, same column order
//! (`wiki/concepts/presolve.md`: "Presolve must be reversible"). Reductions that
//! only *tighten* a bound (constraint propagation) keep the variable in place and
//! so need no postsolve entry — the tighter box is still a valid box for the
//! original variable.
//!
//! ## Pluggable seam (ADR 0002)
//!
//! Which reductions run is a [`Presolver`] strategy, statically dispatched so it
//! costs nothing when unused. [`IdentityPresolve`] is the no-op oracle (returns
//! the model untouched, an empty log); [`DefaultPresolve`] is the baseline
//! reduction set. Callers that want presolve do
//! `let (reduced, log) = presolver.presolve(&lp); … solve(&reduced) …;
//! let x = log.postsolve(&sol.x);`.

use crate::model::Lp;

/// One recorded, reversible model reduction. The log stores these in the order
/// they were applied; [`Reductions::postsolve`] replays them in reverse.
///
/// Indices are into the **original** variable space — a record is interpreted
/// against the column count *before any reduction*, so postsolve can rebuild the
/// full-width `x` directly without tracking intermediate renumberings.
#[derive(Debug, Clone)]
enum Reduction {
    /// A variable was removed from the model with its value pinned to `value`.
    /// Covers a fixed column (`lower == upper`) and a singleton-row / bound-driven
    /// fix. `orig_col` is the column's index in the original space.
    FixedColumn { orig_col: usize, value: f64 },
}

/// The ordered, replayable log of reductions an explicit presolve produced.
///
/// Hand this to [`Reductions::postsolve`] together with the reduced model's
/// primal point to recover the original-space solution. The log also records the
/// original variable count and which original columns survived into the reduced
/// model, so postsolve needs nothing but the log itself.
#[derive(Debug, Clone)]
pub struct Reductions {
    /// Number of variables in the original model (`postsolve` output length).
    orig_num_cols: usize,
    /// For each reduced-model column, the original column index it came from,
    /// in reduced-model order. Length = the reduced model's `n`.
    kept_cols: Vec<usize>,
    /// Applied reductions, in application order.
    steps: Vec<Reduction>,
}

impl Reductions {
    /// An empty log for a model of `orig_num_cols` variables where every column
    /// survives unchanged — the identity transform.
    #[must_use]
    fn identity(orig_num_cols: usize) -> Self {
        Self {
            orig_num_cols,
            kept_cols: (0..orig_num_cols).collect(),
            steps: Vec::new(),
        }
    }

    /// Number of variables in the **original** model.
    #[must_use]
    pub fn orig_num_cols(&self) -> usize {
        self.orig_num_cols
    }

    /// Map a reduced-model primal point back to the original variable space.
    ///
    /// `reduced_x` must have one entry per surviving column (the reduced model's
    /// `n`, i.e. [`Self`]'s `kept_cols` length). Returns a vector of length
    /// [`Self::orig_num_cols`]: surviving columns get their solved value, removed
    /// columns get the value the reduction pinned them to. This is exact — every
    /// removed variable's value is determined, not re-optimized.
    ///
    /// # Panics
    ///
    /// Panics if `reduced_x.len()` does not match the number of surviving columns
    /// — a programming error (the wrong solution was paired with this log).
    #[must_use]
    pub fn postsolve(&self, reduced_x: &[f64]) -> Vec<f64> {
        assert_eq!(
            reduced_x.len(),
            self.kept_cols.len(),
            "postsolve: reduced solution width {} != surviving columns {}",
            reduced_x.len(),
            self.kept_cols.len(),
        );

        // NaN marks "not yet filled" so a missed column is caught, not silently 0.
        let mut x = vec![f64::NAN; self.orig_num_cols];

        // Surviving columns take their solved values.
        for (reduced_j, &orig_j) in self.kept_cols.iter().enumerate() {
            x[orig_j] = reduced_x[reduced_j];
        }

        // Removed columns take their pinned values. Replaying in reverse keeps the
        // door open for future reductions whose recovered value depends on a
        // later-removed variable (e.g. substitution); fixed columns are
        // order-independent, but reverse replay is the invariant the contract
        // promises.
        for step in self.steps.iter().rev() {
            match *step {
                Reduction::FixedColumn { orig_col, value } => {
                    x[orig_col] = value;
                }
            }
        }

        debug_assert!(
            x.iter().all(|v| v.is_finite()),
            "postsolve left an original column unfilled",
        );
        x
    }
}

/// Outcome of a presolve pass: the reduced model plus its reversible log.
///
/// When [`PresolveResult::status`] is [`PresolveStatus::Reduced`], solve
/// [`PresolveResult::model`] and pass the reduced primal point through
/// [`PresolveResult::reductions`]'s [`Reductions::postsolve`]. When it is
/// [`PresolveStatus::Infeasible`], presolve *proved* the model has no feasible
/// point (e.g. an empty row whose `[lower, upper]` excludes 0, or a variable
/// whose box was emptied) — no solve is needed.
#[derive(Debug, Clone)]
pub struct PresolveResult {
    /// What presolve concluded.
    pub status: PresolveStatus,
    /// The reduced model (equal to the input under [`IdentityPresolve`], or when
    /// nothing could be reduced). Meaningful unless `status` is
    /// [`PresolveStatus::Infeasible`].
    pub model: Lp,
    /// The reversible reduction log mapping the reduced model back to the input.
    pub reductions: Reductions,
}

/// What a presolve pass concluded about the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresolveStatus {
    /// The model was reduced (possibly trivially); solve `model` then postsolve.
    Reduced,
    /// Presolve proved the original model infeasible.
    Infeasible,
}

/// A presolve strategy: turn an [`Lp`] into a reduced [`Lp`] plus a reversible
/// log (ADR 0002, statically dispatched). Built-ins are [`IdentityPresolve`] and
/// [`DefaultPresolve`]; external users can supply their own.
pub trait Presolver {
    /// Run the strategy on `lp`, returning the reduced model and its log.
    fn presolve(&self, lp: &Lp) -> PresolveResult;
}

/// The no-op presolve: returns the model untouched with an identity log. Serves
/// as the oracle the reducing strategies are checked against — solving the
/// identity-presolved model and postsolving must reproduce a plain solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityPresolve;

impl Presolver for IdentityPresolve {
    fn presolve(&self, lp: &Lp) -> PresolveResult {
        PresolveResult {
            status: PresolveStatus::Reduced,
            model: lp.clone(),
            reductions: Reductions::identity(lp.num_cols()),
        }
    }
}

/// The baseline reduction set (`wiki/concepts/presolve.md`, milestone-4 §3):
///
/// 1. **Bound tightening** by constraint propagation — for each row, use the
///    other variables' bounds to bound, then tighten, each variable's box. A
///    forced variable (box collapses to a point) becomes a fixed column.
/// 2. **Fixed columns** (`lower == upper`, incl. those forced in step 1) are
///    removed: the column's constant activity is folded into its rows' bounds and
///    its value is recorded for postsolve.
/// 3. **Empty rows** (no nonzeros after column removal) are dropped — redundant
///    if `0 ∈ [lower, upper]`, infeasible otherwise.
/// 4. **Singleton rows** (one nonzero) are folded into the variable's column box
///    and dropped, turning a row constraint into a bound.
///
/// Every removal is recorded reversibly; bound tightening keeps the variable, so
/// the tighter box is simply a valid (stronger) box for postsolve to respect.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultPresolve;

impl Presolver for DefaultPresolve {
    fn presolve(&self, lp: &Lp) -> PresolveResult {
        run_default(lp)
    }
}

/// Numerical guard for treating two bounds as a single fixed point and for
/// snapping a propagated bound. Matches the solver's feasibility scale (1e-7,
/// `wiki/architecture/lp-einheit/lp-numerics.md`); a column whose box is narrower
/// than this is effectively fixed.
const FIX_TOL: f64 = 1e-9;

/// A working, row-major-friendly mutable copy of the model that presolve edits in
/// place, then re-emits as a clean CSC [`Lp`]. Keeping a scratch form off to the
/// side keeps the reductions readable and never touches the hot-path CSC layout
/// the simplex driver depends on.
struct Working {
    /// Per-column nonzeros as `(row, value)`, original-column-indexed. `None`
    /// marks a removed column.
    cols: Vec<Option<Vec<(usize, f64)>>>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    /// Per-row `[lower, upper]`; `None` marks a removed row.
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    row_alive: Vec<bool>,
    /// Count of live nonzeros per row, maintained as columns are removed so we can
    /// re-detect empty/singleton rows cheaply.
    row_nnz: Vec<usize>,
    /// The single live `(col, value)` of a row, valid when `row_nnz == 1`.
    row_singleton: Vec<Option<(usize, f64)>>,
}

fn run_default(lp: &Lp) -> PresolveResult {
    let n = lp.num_cols();
    let m = lp.num_rows();

    // --- build the scratch working form from CSC ---
    let mut cols: Vec<Option<Vec<(usize, f64)>>> = vec![Some(Vec::new()); n];
    let mut row_nnz = vec![0usize; m];
    for (j, col) in cols.iter_mut().enumerate() {
        let entries = col.as_mut().expect("column just initialized");
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let v = lp.val[k];
            if v == 0.0 {
                continue; // explicit zero carries no constraint
            }
            entries.push((i, v));
            row_nnz[i] += 1;
        }
    }

    let mut w = Working {
        cols,
        col_lower: lp.col_lower.clone(),
        col_upper: lp.col_upper.clone(),
        row_lower: lp.row_lower.clone(),
        row_upper: lp.row_upper.clone(),
        row_alive: vec![true; m],
        row_nnz,
        row_singleton: vec![None; m],
    };
    w.refresh_singletons();

    let mut steps: Vec<Reduction> = Vec::new();
    // Folded into each row's bounds as columns are fixed/removed: the constant
    // `Σ a_ij · fixed_j` already accounted for. We adjust row_lower/row_upper
    // directly instead, so no separate accumulator is needed.

    // Iterate the reductions to a fixpoint: tightening can force a variable, which
    // when removed can leave a row singleton, which tightens another variable, …
    // Bounded by the model size — each pass that changes nothing terminates.
    loop {
        let mut changed = false;

        // (a) Fold singleton rows into column bounds, then drop them.
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 1 {
                continue;
            }
            let (j, a) = w.row_singleton[i].expect("singleton row has its entry");
            // row_lower ≤ a·x_j ≤ row_upper  ⇒  bound on x_j (flip if a < 0).
            let (lo, hi) = bound_from_singleton(w.row_lower[i], w.row_upper[i], a);
            if tighten_col(&mut w, j, lo, hi) == BoundChange::Infeasible {
                return infeasible(n);
            }
            drop_row(&mut w, i);
            changed = true;
        }

        // (b) Drop empty rows (redundant or infeasible).
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 0 {
                continue;
            }
            // 0 must lie in [lower, upper] for an all-zero activity to be feasible.
            if w.row_lower[i] > FIX_TOL || w.row_upper[i] < -FIX_TOL {
                return infeasible(n);
            }
            drop_row(&mut w, i);
            changed = true;
        }

        // (c) Tighten bounds by constraint propagation over the live rows.
        if propagate_bounds(&mut w) == BoundChange::Infeasible {
            return infeasible(n);
        }

        // (d) Remove fixed columns (lower == upper within tol), folding their
        //     constant activity into the rows they touch.
        for j in 0..n {
            if w.cols[j].is_none() {
                continue;
            }
            if w.col_upper[j] < w.col_lower[j] - FIX_TOL {
                return infeasible(n); // emptied box
            }
            if (w.col_upper[j] - w.col_lower[j]).abs() <= FIX_TOL {
                let value = w.col_lower[j];
                remove_fixed_column(&mut w, j, value);
                steps.push(Reduction::FixedColumn { orig_col: j, value });
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    // --- re-emit the surviving model as a clean CSC Lp ---
    let (model, kept_cols) = emit(lp, &w);
    PresolveResult {
        status: PresolveStatus::Reduced,
        model,
        reductions: Reductions {
            orig_num_cols: n,
            kept_cols,
            steps,
        },
    }
}

/// Result of attempting to tighten a bound: did it change, stay, or empty the box?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundChange {
    Unchanged,
    Tightened,
    Infeasible,
}

/// Derive `[lo, hi]` on `x_j` from a singleton row `row_lo ≤ a·x_j ≤ row_hi`.
fn bound_from_singleton(row_lo: f64, row_hi: f64, a: f64) -> (f64, f64) {
    if a > 0.0 {
        (row_lo / a, row_hi / a)
    } else {
        // a < 0 flips the inequality direction.
        (row_hi / a, row_lo / a)
    }
}

/// Intersect column `j`'s box with `[lo, hi]`, tightening it. Returns whether the
/// box changed and whether it became empty (infeasible).
fn tighten_col(w: &mut Working, j: usize, lo: f64, hi: f64) -> BoundChange {
    let mut changed = false;
    if lo > w.col_lower[j] + FIX_TOL {
        w.col_lower[j] = lo;
        changed = true;
    }
    if hi < w.col_upper[j] - FIX_TOL {
        w.col_upper[j] = hi;
        changed = true;
    }
    if w.col_upper[j] < w.col_lower[j] - FIX_TOL {
        return BoundChange::Infeasible;
    }
    if changed {
        BoundChange::Tightened
    } else {
        BoundChange::Unchanged
    }
}

/// Tighten every column bound by constraint propagation: for a live row
/// `lo ≤ Σ a_ij x_j ≤ hi`, the activity of all *other* variables is bracketed by
/// their bounds, leaving an implied bound on each `x_j` in the row. Standard
/// bound propagation (`wiki/concepts/presolve.md`). One sweep per call; the outer
/// fixpoint loop repeats until quiescent.
fn propagate_bounds(w: &mut Working) -> BoundChange {
    let m = w.row_lower.len();
    let mut any = BoundChange::Unchanged;
    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] < 2 {
            continue; // singletons handled separately; empties carry no bound
        }
        // Collect the row's live entries (col, coeff).
        let entries = row_entries(w, i);

        // Min/max of the full row activity from current column boxes.
        let (mut act_min, mut act_max) = (0.0f64, 0.0f64);
        for &(j, a) in &entries {
            let (cl, cu) = (w.col_lower[j], w.col_upper[j]);
            if a > 0.0 {
                act_min += a * cl;
                act_max += a * cu;
            } else {
                act_min += a * cu;
                act_max += a * cl;
            }
        }

        for &(j, a) in &entries {
            let (cl, cu) = (w.col_lower[j], w.col_upper[j]);
            // Activity of the *rest* of the row, removing x_j's own contribution.
            let (rest_min, rest_max) = if a > 0.0 {
                (act_min - a * cl, act_max - a * cu)
            } else {
                (act_min - a * cu, act_max - a * cl)
            };
            // lo ≤ a·x_j + rest ≤ hi  ⇒  (lo - rest_max)/a … bounds on x_j.
            // Only finite implied bounds tighten anything.
            let mut imp_lo = f64::NEG_INFINITY;
            let mut imp_hi = f64::INFINITY;
            if a > 0.0 {
                if w.row_lower[i].is_finite() && rest_max.is_finite() {
                    imp_lo = (w.row_lower[i] - rest_max) / a;
                }
                if w.row_upper[i].is_finite() && rest_min.is_finite() {
                    imp_hi = (w.row_upper[i] - rest_min) / a;
                }
            } else {
                if w.row_upper[i].is_finite() && rest_min.is_finite() {
                    imp_lo = (w.row_upper[i] - rest_min) / a;
                }
                if w.row_lower[i].is_finite() && rest_max.is_finite() {
                    imp_hi = (w.row_lower[i] - rest_max) / a;
                }
            }
            let before = (w.col_lower[j], w.col_upper[j]);
            match tighten_col(w, j, imp_lo, imp_hi) {
                BoundChange::Infeasible => return BoundChange::Infeasible,
                BoundChange::Tightened => {
                    // Keep the row's activity bracket consistent for the rest of
                    // this sweep so later columns see the tightened box.
                    let (nl, nu) = (w.col_lower[j], w.col_upper[j]);
                    if a > 0.0 {
                        act_min += a * (nl - before.0);
                        act_max += a * (nu - before.1);
                    } else {
                        act_min += a * (nu - before.1);
                        act_max += a * (nl - before.0);
                    }
                    any = BoundChange::Tightened;
                }
                BoundChange::Unchanged => {}
            }
        }
    }
    any
}

/// Gather a live row's `(col, coeff)` entries from the column store.
fn row_entries(w: &Working, i: usize) -> Vec<(usize, f64)> {
    let mut out = Vec::with_capacity(w.row_nnz[i]);
    for (j, col) in w.cols.iter().enumerate() {
        if let Some(entries) = col {
            for &(ri, a) in entries {
                if ri == i {
                    out.push((j, a));
                }
            }
        }
    }
    out
}

/// Mark a row removed and zero its nonzero count. Callers have already folded any
/// constraint the row carried into column bounds (singleton) or proven it
/// redundant (empty).
fn drop_row(w: &mut Working, i: usize) {
    w.row_alive[i] = false;
    w.row_nnz[i] = 0;
    w.row_singleton[i] = None;
}

/// Remove a fixed column `j` pinned to `value`: subtract its constant activity
/// `a_ij · value` from every row it touches (so the remaining rows constrain only
/// the still-free variables), drop the column, and update the rows' live-nonzero
/// bookkeeping.
fn remove_fixed_column(w: &mut Working, j: usize, value: f64) {
    let entries = w.cols[j].take().expect("removing a live column");
    for (i, a) in entries {
        if w.row_alive[i] {
            // Move the constant a·value to the RHS: lo - a·v ≤ rest ≤ hi - a·v.
            if w.row_lower[i].is_finite() {
                w.row_lower[i] -= a * value;
            }
            if w.row_upper[i].is_finite() {
                w.row_upper[i] -= a * value;
            }
            w.row_nnz[i] -= 1;
        }
    }
    w.refresh_singletons();
}

impl Working {
    /// Recompute the cached singleton entry for every live row. Cheap relative to
    /// the solve and keeps singleton detection a simple `row_nnz == 1` check.
    fn refresh_singletons(&mut self) {
        for s in &mut self.row_singleton {
            *s = None;
        }
        for col in self.cols.iter().enumerate() {
            let (j, col) = col;
            if let Some(entries) = col {
                for &(i, a) in entries {
                    if self.row_alive[i] && self.row_nnz[i] == 1 {
                        self.row_singleton[i] = Some((j, a));
                    }
                }
            }
        }
    }
}

/// Build a fresh CSC [`Lp`] from the surviving rows and columns of `w`, plus the
/// original-column index of each surviving column (reduced-model order). The
/// objective constant absorbs the fixed columns' contribution so the reduced
/// objective reports the same value.
fn emit(orig: &Lp, w: &Working) -> (Lp, Vec<usize>) {
    let n = orig.num_cols();
    let m = orig.num_rows();

    // Surviving columns, in original order.
    let kept_cols: Vec<usize> = (0..n).filter(|&j| w.cols[j].is_some()).collect();
    // Surviving rows, in original order, with a remap to compact indices.
    let kept_rows: Vec<usize> = (0..m).filter(|&i| w.row_alive[i]).collect();
    let mut row_remap = vec![usize::MAX; m];
    for (new_i, &old_i) in kept_rows.iter().enumerate() {
        row_remap[old_i] = new_i;
    }

    // Objective constant: c₀ plus Σ c_j · value_j over removed columns.
    let mut obj_offset = orig.obj_offset;
    for j in 0..n {
        if w.cols[j].is_none() {
            // Fixed at its (equal) bounds; col_lower holds the pinned value.
            obj_offset += orig.obj[j] * w.col_lower[j];
        }
    }

    let new_n = kept_cols.len();
    let new_m = kept_rows.len();
    let mut col_ptr = vec![0usize; new_n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    let mut obj = Vec::with_capacity(new_n);
    let mut col_lower = Vec::with_capacity(new_n);
    let mut col_upper = Vec::with_capacity(new_n);
    let mut col_names = Vec::with_capacity(new_n);

    for (new_j, &old_j) in kept_cols.iter().enumerate() {
        obj.push(orig.obj[old_j]);
        col_lower.push(w.col_lower[old_j]);
        col_upper.push(w.col_upper[old_j]);
        col_names.push(orig.col_names[old_j].clone());
        let entries = w.cols[old_j].as_ref().expect("kept column is live");
        // Emit in ascending compacted-row order for a tidy CSC column.
        let mut compact: Vec<(usize, f64)> = entries
            .iter()
            .filter(|&&(i, _)| w.row_alive[i])
            .map(|&(i, a)| (row_remap[i], a))
            .collect();
        compact.sort_unstable_by_key(|&(i, _)| i);
        for (i, a) in compact {
            row_idx.push(i);
            val.push(a);
        }
        col_ptr[new_j + 1] = row_idx.len();
    }

    let mut row_lower = Vec::with_capacity(new_m);
    let mut row_upper = Vec::with_capacity(new_m);
    let mut row_names = Vec::with_capacity(new_m);
    for &old_i in &kept_rows {
        row_lower.push(w.row_lower[old_i]);
        row_upper.push(w.row_upper[old_i]);
        row_names.push(orig.row_names[old_i].clone());
    }

    let model = Lp {
        name: orig.name.clone(),
        sense: orig.sense,
        obj,
        obj_offset,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_names,
        row_names,
    };
    (model, kept_cols)
}

/// Build the infeasible result: presolve proved no feasible point exists, so the
/// reduced model is empty and the log is whatever was recorded (unused — callers
/// must check `status` before postsolving).
fn infeasible(orig_num_cols: usize) -> PresolveResult {
    PresolveResult {
        status: PresolveStatus::Infeasible,
        model: Lp::default(),
        reductions: Reductions::identity(orig_num_cols),
    }
}
