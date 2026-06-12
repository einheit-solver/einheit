//! **Presolve**: a reversible model-reduction stage that runs *before* the
//! [`simplex`](crate::simplex) driver sees the [`Lp`].
//!
//! Presolve shrinks and tightens the model — remove empty/redundant rows, fix
//! variables, fold singleton rows into column bounds, tighten bounds by
//! constraint propagation, substitute variables via doubleton equalities, and
//! drop dominated constraints — so every downstream solve works a smaller,
//! better conditioned problem (`wiki/concepts/presolve.md`,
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
    /// A variable was eliminated via a doubleton equality row. The column
    /// `orig_col` was removed by substituting
    ///   `x[orig_col] = intercept - sub_coeff * x[dep_orig_col]`
    /// derived from an equality `a·x_j + b·x_k = rhs` with
    /// `intercept = rhs/a`, `sub_coeff = b/a`. Postsolve replays in reverse, so
    /// `x[dep_orig_col]` is already filled when this step is replayed.
    SubstitutedColumn {
        orig_col: usize,
        dep_orig_col: usize,
        intercept: f64,
        sub_coeff: f64,
    },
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

    /// Number of columns that were **fixed and removed** — contributes to
    /// [`PresolveStats::fixed_columns`].
    #[must_use]
    pub fn fixed_columns(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Reduction::FixedColumn { .. }))
            .count()
    }

    /// Map a reduced-model primal point back to the original variable space.
    ///
    /// `reduced_x` must have one entry per surviving column (the reduced model's
    /// `n`, i.e. [`Self`]'s `kept_cols` length). Returns a vector of length
    /// [`Self::orig_num_cols`]: surviving columns get their solved value, removed
    /// columns get the value the reduction pinned or computed for them. This is
    /// exact — every removed variable's value is determined, not re-optimized.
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

        // Removed columns take their pinned/computed values. Replaying in reverse
        // ensures that when a SubstitutedColumn step is replayed, its dep_orig_col
        // is already filled (it either survived or was removed *later* in forward
        // order, hence *earlier* in this reversed pass).
        for step in self.steps.iter().rev() {
            match *step {
                Reduction::FixedColumn { orig_col, value } => {
                    x[orig_col] = value;
                }
                Reduction::SubstitutedColumn {
                    orig_col,
                    dep_orig_col,
                    intercept,
                    sub_coeff,
                } => {
                    // x[orig_col] = intercept - sub_coeff * x[dep_orig_col].
                    debug_assert!(
                        x[dep_orig_col].is_finite(),
                        "postsolve: dep column {dep_orig_col} not filled when recovering {orig_col}",
                    );
                    x[orig_col] = intercept - sub_coeff * x[dep_orig_col];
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

impl PresolveResult {
    /// Compute the reduction footprint relative to the original model `orig`.
    ///
    /// `orig` is the model that was passed into [`Presolver::presolve`]; `self`
    /// carries the reduced model and the log. The returned [`PresolveStats`]
    /// describes what changed: rows/cols/nnz before→after and per-reduction-type
    /// counts. Useful for `--stats` reporting and debugging.
    ///
    /// When `status` is [`PresolveStatus::Infeasible`], the "after" fields reflect
    /// the (empty/stub) model stored in `self.model` and per-count fields may be
    /// zero — the only meaningful fact in that case is that the model is infeasible.
    #[must_use]
    pub fn stats(&self, orig: &Lp) -> PresolveStats {
        PresolveStats {
            rows_before: orig.num_rows(),
            rows_after: self.model.num_rows(),
            cols_before: orig.num_cols(),
            cols_after: self.model.num_cols(),
            nnz_before: orig.nnz(),
            nnz_after: self.model.nnz(),
            fixed_columns: self.reductions.fixed_columns(),
        }
    }
}

/// Snapshot of what a presolve pass removed from the model. All counts are in
/// terms of the **original** model; "before" is the raw input, "after" is the
/// reduced model handed to the solver. Emitted by [`PresolveResult::stats`].
#[derive(Debug, Clone, Copy)]
pub struct PresolveStats {
    /// Row count before and after the pass.
    pub rows_before: usize,
    /// Row count in the reduced model.
    pub rows_after: usize,
    /// Column count before and after the pass.
    pub cols_before: usize,
    /// Column count in the reduced model.
    pub cols_after: usize,
    /// Non-zero count before and after the pass.
    pub nnz_before: usize,
    /// Non-zero count in the reduced model.
    pub nnz_after: usize,
    /// Number of columns removed by fixing them to a bound value (covers fixed
    /// columns `lb == ub`, singleton-row fixes, and bound-tightening fixes).
    pub fixed_columns: usize,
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

/// The baseline reduction set (`wiki/concepts/presolve.md`, milestone-4 §3),
/// extended with doubleton-equation substitution and dominated-constraint removal:
///
/// 1. **Bound tightening** by constraint propagation.
/// 2. **Fixed columns** (`lower == upper`) removed with value logged.
/// 3. **Empty rows** dropped (redundant or infeasible).
/// 4. **Singleton rows** folded into column bounds and dropped.
/// 5. **Doubleton equality substitution** — an equality with exactly two live
///    nonzeros `a·xⱼ + b·xₖ = rhs` eliminates the variable with the larger
///    |coefficient|: `xⱼ = (rhs − b·xₖ)/a`. Every row touching xⱼ has its
///    coefficient folded into xₖ and the constant subtracted from row bounds.
///    The objective is adjusted (`obj_offset += c_j · rhs/a`,
///    `col_obj[k] −= c_j · b/a`). The step is logged for postsolve.
/// 6. **Dominated constraints** — rows whose full activity interval lies inside
///    `[row_lo, row_hi]` are always satisfied and dropped.
///
/// All removals are logged reversibly; bound tightening needs no log entry.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultPresolve;

impl Presolver for DefaultPresolve {
    fn presolve(&self, lp: &Lp) -> PresolveResult {
        run_default(lp)
    }
}

/// Column whose box is narrower than this is treated as fixed.
const FIX_TOL: f64 = 1e-9;
/// Row with |hi − lo| <= this is treated as an equality.
const EQ_TOL: f64 = 1e-10;
/// Minimum |coeff| to use as a substitution pivot.
const PIVOT_TOL: f64 = 1e-10;
/// Coefficients smaller than this after fill-in are dropped as cancellation.
const FILL_TOL: f64 = 1e-14;
/// Maximum *net* new nonzeros a doubleton substitution may add before it is skipped. A substitution
/// that densifies the reduced matrix can make the smaller LP slower to factorize and solve, so we
/// only substitute when it is fill-neutral-ish (`0` admits the eliminated equality row's reclaim
/// plus one new entry — the common case where `dep_j` is fresh in exactly one of `elim_j`'s rows).
const DOUBLETON_FILL_CAP: isize = 0;

/// Working scratch form. Presolve edits this in place, then emits a clean CSC [`Lp`].
struct Working {
    /// `cols[j]` = `Some(vec[(row, coeff)])` when column j is alive; `None` when removed.
    cols: Vec<Option<Vec<(usize, f64)>>>,
    col_lower: Vec<f64>,
    col_upper: Vec<f64>,
    /// Per-column objective coefficient — adjusted during substitution.
    col_obj: Vec<f64>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    row_alive: Vec<bool>,
    /// Live nonzero count per row.
    row_nnz: Vec<usize>,
    /// Cached singleton `(col, coeff)` for rows where `row_nnz == 1`.
    row_singleton: Vec<Option<(usize, f64)>>,
    /// CSR-style row adjacency: `row_entries[i]` = live `(col, coeff)` for row i.
    /// Maintained in sync with `cols` to avoid O(n*m) column scans.
    row_entries: Vec<Vec<(usize, f64)>>,
    /// Accumulated objective offset from fixed and substituted columns.
    obj_offset: f64,
}

fn run_default(lp: &Lp) -> PresolveResult {
    let n = lp.num_cols();
    let m = lp.num_rows();

    // Build the scratch working form from the input CSC.
    let mut cols: Vec<Option<Vec<(usize, f64)>>> = vec![Some(Vec::new()); n];
    let mut row_nnz = vec![0usize; m];
    let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for (j, col) in cols.iter_mut().enumerate() {
        let entries = col.as_mut().expect("column just initialized");
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let v = lp.val[k];
            if v == 0.0 {
                continue;
            }
            entries.push((i, v));
            row_nnz[i] += 1;
            row_entries[i].push((j, v));
        }
    }

    let mut w = Working {
        cols,
        col_lower: lp.col_lower.clone(),
        col_upper: lp.col_upper.clone(),
        col_obj: lp.obj.clone(),
        row_lower: lp.row_lower.clone(),
        row_upper: lp.row_upper.clone(),
        row_alive: vec![true; m],
        row_nnz,
        row_singleton: vec![None; m],
        row_entries,
        obj_offset: lp.obj_offset,
    };
    w.refresh_singletons();

    let mut steps: Vec<Reduction> = Vec::new();

    loop {
        let mut changed = false;

        // (a) Fold singleton rows into column bounds.
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 1 {
                continue;
            }
            let (j, a) = w.row_singleton[i].expect("singleton row has its entry");
            let (lo, hi) = bound_from_singleton(w.row_lower[i], w.row_upper[i], a);
            if tighten_col(&mut w, j, lo, hi) == BoundChange::Infeasible {
                return infeasible(n);
            }
            drop_row(&mut w, i);
            changed = true;
        }

        // (b) Drop empty rows.
        for i in 0..m {
            if !w.row_alive[i] || w.row_nnz[i] != 0 {
                continue;
            }
            if w.row_lower[i] > FIX_TOL || w.row_upper[i] < -FIX_TOL {
                return infeasible(n);
            }
            drop_row(&mut w, i);
            changed = true;
        }

        // (c) Tighten bounds by constraint propagation.
        if propagate_bounds(&mut w) == BoundChange::Infeasible {
            return infeasible(n);
        }

        // (d) Remove fixed columns.
        for j in 0..n {
            if w.cols[j].is_none() {
                continue;
            }
            if w.col_upper[j] < w.col_lower[j] - FIX_TOL {
                return infeasible(n);
            }
            if (w.col_upper[j] - w.col_lower[j]).abs() <= FIX_TOL {
                let value = w.col_lower[j];
                w.obj_offset += w.col_obj[j] * value;
                remove_fixed_column(&mut w, j, value);
                steps.push(Reduction::FixedColumn { orig_col: j, value });
                changed = true;
            }
        }

        // (e) Substitute one doubleton equality per outer pass (re-enter for fixpoint).
        match reduce_one_doubleton(&mut w, m) {
            Err(()) => return infeasible(n),
            Ok(Some(step)) => {
                steps.push(step);
                changed = true;
            }
            Ok(None) => {}
        }

        // (f) Drop dominated constraints.
        changed |= drop_dominated_constraints(&mut w);

        // (g) Dependent-equation removal — drop equality rows that are scalar
        //     multiples of another live equality row (the redundant row adds no
        //     constraint; dropping it shrinks the basis the solver must maintain).
        match remove_dependent_equations(&mut w) {
            Err(()) => return infeasible(n),
            Ok(dropped) => changed |= dropped,
        }

        if !changed {
            break;
        }
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundChange {
    Unchanged,
    Tightened,
    Infeasible,
}

fn bound_from_singleton(row_lo: f64, row_hi: f64, a: f64) -> (f64, f64) {
    if a > 0.0 {
        (row_lo / a, row_hi / a)
    } else {
        (row_hi / a, row_lo / a)
    }
}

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

fn propagate_bounds(w: &mut Working) -> BoundChange {
    let m = w.row_lower.len();
    let mut any = BoundChange::Unchanged;
    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] < 2 {
            continue;
        }
        // Use the maintained row index; filter stale entries from removed columns.
        let entries: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(j, _)| w.cols[j].is_some())
            .copied()
            .collect();
        if entries.len() < 2 {
            continue;
        }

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
            let (rest_min, rest_max) = if a > 0.0 {
                (act_min - a * cl, act_max - a * cu)
            } else {
                (act_min - a * cu, act_max - a * cl)
            };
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

/// Find the first live equality row with exactly 2 live nonzeros and perform one
/// doubleton substitution. Returns:
/// - `Ok(Some(step))` — substituted one variable; log entry returned.
/// - `Ok(None)` — no qualifying row; no-op.
/// - `Err(())` — substitution proved infeasibility.
///
/// For equality `a*x_j + b*x_k = rhs` with |a| >= |b|, eliminates x_j:
///   `x_j = rhs/a - (b/a)*x_k  =  intercept - sub_coeff*x_k`
///
/// Every row containing x_j with coefficient c:
/// - row bounds shifted by -c*intercept (constant folded out),
/// - x_k's coefficient updated by -c*sub_coeff (fill-in).
///
/// Objective: `obj_offset += c_j*intercept`, `col_obj[k] -= c_j*sub_coeff`.
fn reduce_one_doubleton(w: &mut Working, m: usize) -> Result<Option<Reduction>, ()> {
    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] != 2 {
            continue;
        }
        if (w.row_upper[i] - w.row_lower[i]).abs() > EQ_TOL {
            continue;
        }
        let rhs = w.row_lower[i];

        // Read live entries from the CSR row index.
        let entries: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(j, _)| w.cols[j].is_some())
            .copied()
            .collect();
        if entries.len() != 2 {
            continue; // stale nnz count; will be corrected by the next pass
        }
        let (j0, a0) = entries[0];
        let (j1, a1) = entries[1];

        // Larger |coefficient| is the pivot.
        let (elim_j, elim_a, dep_j, dep_a) = if a0.abs() >= a1.abs() {
            (j0, a0, j1, a1)
        } else {
            (j1, a1, j0, a0)
        };
        if elim_a.abs() < PIVOT_TOL {
            continue;
        }

        // Fill guard. Substituting `elim_j` out via this row folds it into every *other* row it
        // touches, adding `dep_j` there if absent — a new nonzero (fill). A correct substitution
        // that densifies the matrix can make the *smaller* reduced LP *slower* to factorize and
        // solve (measured: ganges −40 % rows but +20 % nnz/row, net wall regression). HiGHS guards
        // substitution by bounded fill; mirror that: count the rows where `elim_j` lives but `dep_j`
        // does not (each is +1 fill; the dropped equality row reclaims one), and skip the
        // substitution when the *net* fill exceeds a small cap. Tie-broken doubletons that don't
        // pass the guard are simply left for the solver — correctness is unaffected, only model size.
        {
            let elim_rows = w.cols[elim_j].as_ref().expect("elim_j is live");
            let net_fill = elim_rows
                .iter()
                .filter(|&&(row_i, _)| {
                    row_i != i
                        && w.row_alive[row_i]
                        && !w.cols[dep_j]
                            .as_ref()
                            .is_some_and(|ce| ce.iter().any(|&(r, _)| r == row_i))
                })
                .count() as isize
                - 1; // the eliminated equality row is dropped, reclaiming one nonzero pair
            if net_fill > DOUBLETON_FILL_CAP {
                continue;
            }
        }

        let intercept = rhs / elim_a;
        let sub_coeff = dep_a / elim_a;

        // Propagate elim_j's bounds onto dep_j.
        if sub_coeff.abs() > FILL_TOL {
            let (lo_e, hi_e) = (w.col_lower[elim_j], w.col_upper[elim_j]);
            let (imp_lo, imp_hi) = if sub_coeff > 0.0 {
                (
                    (intercept - hi_e) / sub_coeff,
                    (intercept - lo_e) / sub_coeff,
                )
            } else {
                (
                    (intercept - lo_e) / sub_coeff,
                    (intercept - hi_e) / sub_coeff,
                )
            };
            if tighten_col(w, dep_j, imp_lo, imp_hi) == BoundChange::Infeasible {
                return Err(());
            }
        }

        // Adjust objective: c_j * x_j -> c_j * intercept + (-c_j * sub_coeff) * x_k.
        let c_elim = w.col_obj[elim_j];
        w.obj_offset += c_elim * intercept;
        w.col_obj[dep_j] -= c_elim * sub_coeff;

        // Fold elim_j out of all other live rows. Clone to avoid borrow conflict.
        let elim_col_rows: Vec<(usize, f64)> =
            w.cols[elim_j].as_ref().expect("elim_j is live").to_vec();

        for (row_i, c) in elim_col_rows {
            if !w.row_alive[row_i] || row_i == i {
                continue;
            }

            // Shift row bounds by the constant c*intercept.
            let constant = c * intercept;
            if w.row_lower[row_i].is_finite() {
                w.row_lower[row_i] -= constant;
            }
            if w.row_upper[row_i].is_finite() {
                w.row_upper[row_i] -= constant;
            }

            // Remove elim_j from row_i's CSR entry and decrement nnz.
            w.row_entries[row_i].retain(|&(col, _)| col != elim_j);
            w.row_nnz[row_i] -= 1;

            // Update dep_j's coefficient in row_i by delta = -c*sub_coeff.
            let delta = -(c * sub_coeff);
            if delta.abs() >= FILL_TOL {
                let pos = w.row_entries[row_i]
                    .iter()
                    .position(|&(col, _)| col == dep_j);
                if let Some(p) = pos {
                    let new_coeff = w.row_entries[row_i][p].1 + delta;
                    if new_coeff.abs() < FILL_TOL {
                        // Cancellation: dep_j drops out of this row.
                        w.row_entries[row_i].remove(p);
                        w.row_nnz[row_i] -= 1;
                        if let Some(ce) = w.cols[dep_j].as_mut() {
                            ce.retain(|&(r, _)| r != row_i);
                        }
                    } else {
                        w.row_entries[row_i][p].1 = new_coeff;
                        if let Some(ce) = w.cols[dep_j].as_mut() {
                            for (r, v) in ce.iter_mut() {
                                if *r == row_i {
                                    *v = new_coeff;
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    // dep_j is new in row_i -- add it.
                    w.row_entries[row_i].push((dep_j, delta));
                    w.row_nnz[row_i] += 1;
                    if let Some(ce) = w.cols[dep_j].as_mut() {
                        ce.push((row_i, delta));
                    }
                }
            }
        }

        // Remove dep_j's entry for the equality row from its column store.
        if let Some(ce) = w.cols[dep_j].as_mut() {
            ce.retain(|&(r, _)| r != i);
        }

        // Drop the equality row and the eliminated column.
        drop_row(w, i);
        w.cols[elim_j] = None;

        w.refresh_singletons();

        return Ok(Some(Reduction::SubstitutedColumn {
            orig_col: elim_j,
            dep_orig_col: dep_j,
            intercept,
            sub_coeff,
        }));
    }
    Ok(None)
}

/// Drop rows whose activity `[act_min, act_max]` (from current column bounds)
/// lies inside `[row_lo, row_hi]`. Returns `true` if any rows were dropped.
fn drop_dominated_constraints(w: &mut Working) -> bool {
    let m = w.row_lower.len();
    let mut any = false;

    for i in 0..m {
        if !w.row_alive[i] || w.row_nnz[i] == 0 {
            continue;
        }
        let entries: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(j, _)| w.cols[j].is_some())
            .copied()
            .collect();
        if entries.is_empty() {
            continue;
        }

        let mut act_min = 0.0f64;
        let mut act_max = 0.0f64;
        let mut min_bounded = true;
        let mut max_bounded = true;

        for &(j, a) in &entries {
            let (cl, cu) = (w.col_lower[j], w.col_upper[j]);
            if a > 0.0 {
                if cl.is_finite() {
                    act_min += a * cl;
                } else {
                    min_bounded = false;
                }
                if cu.is_finite() {
                    act_max += a * cu;
                } else {
                    max_bounded = false;
                }
            } else {
                if cu.is_finite() {
                    act_min += a * cu;
                } else {
                    min_bounded = false;
                }
                if cl.is_finite() {
                    act_max += a * cl;
                } else {
                    max_bounded = false;
                }
            }
        }

        // Lower bound dominated: act_min >= row_lo (or row_lo is -inf).
        let lo_ok =
            !w.row_lower[i].is_finite() || (min_bounded && act_min >= w.row_lower[i] - FIX_TOL);
        // Upper bound dominated: act_max <= row_hi (or row_hi is +inf).
        let hi_ok =
            !w.row_upper[i].is_finite() || (max_bounded && act_max <= w.row_upper[i] + FIX_TOL);

        if lo_ok && hi_ok {
            drop_row(w, i);
            any = true;
        }
    }
    any
}

/// Tolerance for dependent-equation comparisons — coefficient proportionality and
/// RHS consistency. Slightly looser than `FIX_TOL` to tolerate minor round-off in
/// the original data.
const DEP_TOL: f64 = 1e-8;

/// Drop equality rows that are scalar multiples of another live equality row.
///
/// Two live equality rows `i` and `k` (where `row_lower == row_upper`) are
/// **dependent** when every entry of row `i` is `λ` times the corresponding entry
/// of row `k` for some `λ ≠ 0`, AND the right-hand sides satisfy `rhs_i = λ·rhs_k`
/// (so the constraint is truly redundant). When both hold, row `i` is dropped.
///
/// If the patterns are proportional but the RHS is inconsistent, the system has no
/// feasible point — returns `Err(())`. Returns `Ok(true)` if any rows were dropped,
/// `Ok(false)` if no change.
///
/// Restricted to equality rows (`lower == upper`) because the range-inequality
/// implication requires a fuller analysis that is beyond this pass's scope.
fn remove_dependent_equations(w: &mut Working) -> Result<bool, ()> {
    let m = w.row_lower.len();
    // Collect live equality-row indices with their sorted entry snapshots.
    let mut eq_rows: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
    for i in 0..m {
        if !w.row_alive[i] {
            continue;
        }
        if (w.row_lower[i] - w.row_upper[i]).abs() > DEP_TOL {
            continue; // not an equality row
        }
        // Use the maintained row_entries for O(row_nnz) access.
        let mut ents: Vec<(usize, f64)> = w.row_entries[i]
            .iter()
            .filter(|&&(j, _)| w.cols[j].is_some())
            .copied()
            .collect();
        if ents.is_empty() {
            continue; // empty equality rows handled by the empty-row pass
        }
        ents.sort_unstable_by_key(|&(j, _)| j);
        eq_rows.push((i, ents));
    }

    let mut dropped = false;
    for ki in 0..eq_rows.len() {
        for kj in (ki + 1)..eq_rows.len() {
            let (ri, ref ents_i) = eq_rows[ki];
            let (rj, ref ents_j) = eq_rows[kj];
            if !w.row_alive[ri] || !w.row_alive[rj] {
                continue; // one was already dropped in this scan
            }
            if ents_i.len() != ents_j.len() {
                continue; // different sparsity — not proportional
            }
            // Derive proportionality scalar from the first entry pair.
            let lambda = match (ents_i.first(), ents_j.first()) {
                (Some(&(_, ai0)), Some(&(_, aj0))) if aj0.abs() > DEP_TOL => ai0 / aj0,
                _ => continue, // zero pivot — skip
            };
            // Check that every column index and coefficient satisfies the same ratio.
            let proportional = ents_i
                .iter()
                .zip(ents_j.iter())
                .all(|(&(ci, ai), &(cj, aj))| {
                    ci == cj && (ai - lambda * aj).abs() <= DEP_TOL * (1.0 + ai.abs())
                });
            if !proportional {
                continue;
            }
            // Same pattern and scale — check RHS consistency.
            let rhs_i = w.row_lower[ri]; // equality: lower == upper
            let rhs_j = w.row_lower[rj];
            if (rhs_i - lambda * rhs_j).abs() > DEP_TOL * (1.0 + rhs_i.abs()) {
                // Proportional coefficients but inconsistent RHS → infeasible.
                return Err(());
            }
            // Row `ri` is redundant — drop it (rj carries the same constraint).
            drop_row(w, ri);
            dropped = true;
        }
    }
    Ok(dropped)
}

fn drop_row(w: &mut Working, i: usize) {
    w.row_alive[i] = false;
    w.row_nnz[i] = 0;
    w.row_singleton[i] = None;
}

fn remove_fixed_column(w: &mut Working, j: usize, value: f64) {
    let entries = w.cols[j].take().expect("removing a live column");
    for (i, a) in entries {
        if !w.row_alive[i] {
            continue;
        }
        if w.row_lower[i].is_finite() {
            w.row_lower[i] -= a * value;
        }
        if w.row_upper[i].is_finite() {
            w.row_upper[i] -= a * value;
        }
        w.row_nnz[i] -= 1;
        w.row_entries[i].retain(|&(col, _)| col != j);
    }
    w.refresh_singletons();
}

impl Working {
    fn refresh_singletons(&mut self) {
        for s in &mut self.row_singleton {
            *s = None;
        }
        for (j, col) in self.cols.iter().enumerate() {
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

/// Build a fresh CSC [`Lp`] from the surviving rows and columns of `w`. Uses
/// `w.col_obj` (adjusted during substitution) and `w.obj_offset` for the objective.
fn emit(orig: &Lp, w: &Working) -> (Lp, Vec<usize>) {
    let n = orig.num_cols();
    let m = orig.num_rows();

    let kept_cols: Vec<usize> = (0..n).filter(|&j| w.cols[j].is_some()).collect();
    let kept_rows: Vec<usize> = (0..m).filter(|&i| w.row_alive[i]).collect();
    let mut row_remap = vec![usize::MAX; m];
    for (new_i, &old_i) in kept_rows.iter().enumerate() {
        row_remap[old_i] = new_i;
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
        obj.push(w.col_obj[old_j]); // use adjusted objective coefficient
        col_lower.push(w.col_lower[old_j]);
        col_upper.push(w.col_upper[old_j]);
        col_names.push(orig.col_names[old_j].clone());
        let entries = w.cols[old_j].as_ref().expect("kept column is live");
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
        obj_offset: w.obj_offset,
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

fn infeasible(orig_num_cols: usize) -> PresolveResult {
    PresolveResult {
        status: PresolveStatus::Infeasible,
        model: Lp::default(),
        reductions: Reductions::identity(orig_num_cols),
    }
}
